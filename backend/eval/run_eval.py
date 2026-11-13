"""
第一階段評估腳本，整合版：BLEU/ROUGE/Perplexity/source_hit 之外，
額外內建 Faithfulness（忠實度）跟 Context Precision（檢索精確度）兩個指標，
不用再另外跑 check_faithfulness.py / check_context_precision.py 兩支獨立工具。

前提：
1. backend 的 uvicorn 要先跑起來（這支腳本會真的打 /api/query，模擬前端送出問題）
2. Qdrant 要有資料（至少上傳過測試集裡涉及到的手冊）
3. pip install evaluate rouge_score nltk --break-system-packages（在 conda env 裡的話不用加這個旗標）

注意：整合這兩個新指標之後，每一題會多打「1 次 Faithfulness 判斷 + top_k 次
Context Precision 逐段判斷」，跑完整份 15 題的總時間會比之前明顯拉長,
這是「多一項資訊 = 多一段等待時間」這個取捨換來的,不是腳本變慢或出錯。

用法（不再需要手動改檔案內的變數，全部用參數傳入）：
    python run_eval.py --env local --testset eval_testset_zen.json --category-id 2
    python run_eval.py --env local --testset eval_testset_zen.json --category-id 2 --rerank
    python run_eval.py --env cloud --testset eval_testset_zen.json --category-id 3
    python run_eval.py --env local --testset eval_testset_zen.json --category-id 2 --report custom_name.json

裁判（Faithfulness / Context Precision）看的是檢索段落的完整原文（API 回傳的 text 欄位），
並固定 temperature=0。舊報表是用 120 字 snippet 判的，要比較請先用 rejudge_reports.py 重判。

跑完會在同一個資料夾產生報表檔（未用 --report 指定的話，檔名依 env/testset/rerank/rewrite
自動組出，不會互相覆蓋，也不用再手動想檔名）。

續跑功能：預設行為是「接續進度」——如果同一個報表檔案已經存在（不管是正常跑完一半
就中斷，還是被 timeout、資源競爭打斷），會自動讀出裡面已經完成的題目、直接跳過，
只跑測試集裡還沒出現在報表裡的題目。想整份重新跑過（忽略既有報表），加 --force。

裁判選擇（Phase C）：
    --judge qwen    （預設）本地 qwen3:8b 逐題判，免費
    --judge claude  Claude Haiku 4.5 當裁判，結構化輸出，用 Batch API 半價送出
                    流程：先跑完所有題目的檢索與生成 → 最後一次打包送 batch → 回填報表
                    中途中斷重跑會接續等待同一個 batch，不會重複付費
    --limit N       只跑測試集前 N 題（試跑用）

    python run_eval.py --testset eval_testset_caigentan.json --category-id 3 --rerank --judge claude --limit 3

評估哪一套系統（Phase B）：
    --api rag          （預設）原本的 /api/query，qwen3:14b 寫答案
    --api agent        /api/agent/query，Claude 自己決定搜幾次、讀哪幾頁
    --api agent-fixed  對照組：固定撈一次，改由 Claude 寫答案（用來分清楚「換模型」跟「自己查」的效果）

    python run_eval.py --testset eval_testset_caigentan.json --category-id 3 --api agent --judge claude

    agent 模式的 returned_sources 是它看過的「全部」段落與整頁（可能超過 5 筆），
    所以 context_precision 衡量的是「它看過的資料裡有多少是相關的」，
    source_hit / MRR 的排名是「被看到的先後順序」，跟固定撈 5 段的 rag 模式意義不完全相同。

不論哪個裁判，都會額外跑兩項免費的規則檢查：
  - 拒答雙軌：out_of_scope 題同時記錄關鍵字判斷（correctly_declined_keyword）與裁判判斷
  - 引文逐字檢查：答案裡「」『』包住、6 字以上的引文，必須一字不差出現在檢索原文中，
    否則記為 quote_mismatch（只當警示，不併入忠實度分數；LLM 裁判抓不到「引文被改幾個字」）
"""
import argparse
import asyncio
import json
import math
import os
import time
import re
from pathlib import Path

import httpx
import evaluate

SCRIPT_DIR = Path(__file__).parent

# 資料夾分類（腳本本身留在 eval/ 根目錄，彼此會互相 import）：
#   testsets/ 測試集、reports/ 評估報表、rejudge/ 重判結果、logs/ 執行記錄、tools/ 獨立小工具
TESTSET_DIR = SCRIPT_DIR / "testsets"
REPORT_DIR = SCRIPT_DIR / "reports"

API_BASES = {
    "local": "http://127.0.0.1:8000",
    "cloud": "https://dokd4w6bwden.cloudfront.net",
}

# --api：要評估哪一套系統（Phase B）
#   rag         /api/query：固定撈 5 段，qwen3:14b 寫答案（原本的系統）
#   agent       /api/agent/query：Claude 自己決定怎麼查（use_tools=true）
#   agent-fixed /api/agent/query：對照組，固定撈 5 段，只是改由 Claude 寫答案（use_tools=false）
API_PATHS = {"rag": "/api/query", "agent": "/api/agent/query",
             "agent-fixed": "/api/agent/query"}

# 跟 main.py 一樣找 .env：先找 backend/.env，沒有再找專案根目錄的 .env，找到第一個就停
# 跨機器（例如筆電連桌機）在 .env 設定 OLLAMA_URL 即可
from dotenv import load_dotenv
_BACKEND_DIR = Path(__file__).resolve().parent.parent
for _env_path in (_BACKEND_DIR / ".env", _BACKEND_DIR.parent / ".env"):
    if _env_path.exists():
        load_dotenv(_env_path)
        break
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

# 這是專門用來當「裁判」的小模型，判斷 Faithfulness / Context Precision 這種是非題，
# 不用動用主力的 14b 模型，跟 rewrite_query 用同一個等級，省時間也省顯存
DEFAULT_JUDGE_MODEL = "qwen3:8b"

# 裁判固定 temperature=0 + 固定 seed：同一份輸入每次判決都一樣。
# 舊版沒設定，Ollama 預設會隨機取樣，同一個答案重判可能得到不同結果，
# 這也是 qwen3 兩次 baseline 分數不同（0.417 vs 0.333）的可能原因之一
JUDGE_OPTIONS = {"temperature": 0, "seed": 42}


def _source_text(s: dict) -> str:
    """
    裁判要看的段落內容：優先用完整原文 text，舊格式報表沒有 text 才退回 120 字 snippet。
    舊版只用 snippet，導致生成模型看到完整 800 字、裁判只看到前 120 字，
    答案裡出自第 121 字之後的內容全部被誤判成「編造」
    """
    return s.get("text") or s.get("snippet", "")


# perplexity 用哪個模型跑，跟 API_URL 選的生成模型無關（perplexity 是裸問題不經 RAG），
# 兩者對不上時（例如打雲端 Gemini 但這裡填 phi4）這個數字本來就沒有跨環境比較的意義，
# 只在同一個 LLM_MODEL 前後測（比如微調前後）才有意義
DEFAULT_LLM_MODEL = "phi4"

# 用來判斷模型有沒有「老實拒答」的關鍵字，out_of_scope 那三題靠這個判斷對錯
DECLINE_KEYWORDS = ["資料不足", "沒有提到", "無法回答", "不知道",
                    "沒有相關", "未提及", "無相關", "無法得知", "無法確定", "並未", "沒有明確"]


def _char_tokenizer(text):
    return text.split()


def strip_think_tags(text: str) -> str:
    """移除 DeepSeek-R1 等模型輸出的 <think>...</think> 推理段，避免污染 BLEU/ROUGE/faithfulness/context_precision"""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


async def query_rag(api_url: str, question: str, category_id=None, top_k: int = 5,
                    use_rewrite: bool = False, use_rerank: bool = False, api: str = "rag") -> dict:
    """
    真正打 /api/query（或 /api/agent/query），模擬前端行為。
    這支端點回的是 SSE 格式，這裡的解析邏輯跟 useSSE.js 是同一套邏輯，
    只是從 JS 換成 Python 寫一次：累積 buffer、按換行切、認 event/data。
    agent 端點多了 step（工具呼叫）、usage（token 與花費）、error 三種事件。
    """
    sources = []
    answer_parts = []
    steps = []
    usage = None
    if api == "rag":
        body = {"question": question, "category_id": category_id, "top_k": top_k,
                "use_rewrite": use_rewrite, "use_rerank": use_rerank}
    else:
        body = {"question": question, "category_id": category_id, "top_k": top_k,
                "use_tools": api == "agent"}
    # agent 可能要跑好幾輪工具呼叫，給比較長的等待時間
    async with httpx.AsyncClient(timeout=120.0 if api == "rag" else 300.0) as client:
        async with client.stream("POST", api_url, json=body) as resp:
            resp.raise_for_status()
            buffer = ""
            event_type = ""
            async for chunk in resp.aiter_text():
                buffer += chunk
                lines = buffer.split("\n")
                buffer = lines.pop()
                for line in lines:
                    if line.startswith("event:"):
                        event_type = line[6:].strip()
                    elif line.startswith("data:"):
                        data = json.loads(line[5:].strip())
                        if event_type == "sources":
                            sources = data
                        elif event_type == "token":
                            answer_parts.append(data)
                        elif event_type == "step":
                            steps.append(data)
                        elif event_type == "usage":
                            usage = data
                        elif event_type == "error":
                            raise RuntimeError(f"後端回報錯誤：{data.get('detail')}")
    return {"answer": "".join(answer_parts), "sources": sources, "steps": steps, "usage": usage}


def _parse_expected_pages(expected: dict) -> set[int] | None:
    """
    expected_source.page_number 有三種可能：
    - 單一整數（大多數題目）
    - "15, 32" 這種逗號分隔字串（multi_chunk_synthesis 題目，答案橫跨兩頁）
    - "分散於第 7-84 頁，無獨立目錄頁" 這種描述性文字（structural_overview 題目，
      本來就沒有明確頁碼可比對）
    回傳可比對的頁碼集合；描述性文字或沒有 expected 時回傳 None，代表這題不適合
    用 source_hit/MRR 衡量，跟原本「沒有 expected_source 就回傳 None」的邏輯一致。
    """
    if not expected:
        return None
    page = expected.get("page_number")
    if page is None:
        return None
    if isinstance(page, str):
        try:
            return {int(p.strip()) for p in page.split(",")}
        except ValueError:
            return None
    return {page}


def check_source_hit(expected, returned_sources) -> bool | None:
    pages = _parse_expected_pages(expected)
    if pages is None:
        return None
    for s in returned_sources:
        # sources 裡的 filename 是系統內部存檔用的 UUID 檔名，
        # 真正的原始檔名要比對 original_name 這個欄位
        if s.get("original_name") == expected.get("filename") and s.get("page_number") in pages:
            return True
    return False


def compute_mrr(expected, returned_sources) -> float | None:
    """
    MRR（Mean Reciprocal Rank）：正確頁碼出現在第幾個位置，取倒數。
    第 1 名命中 = 1.0，第 3 名命中 = 0.333，完全沒命中 = 0.0。
    跟 source_hit 的差別：source_hit 只看有沒有命中，MRR 還在乎命中的排名多前面。
    """
    pages = _parse_expected_pages(expected)
    if pages is None:
        return None
    for rank, s in enumerate(returned_sources, start=1):
        if s.get("original_name") == expected.get("filename") and s.get("page_number") in pages:
            return 1.0 / rank
    return 0.0


def check_declined(answer: str) -> bool:
    """檢查模型有沒有老實說『資料不足』，而不是硬掰答案"""
    return any(kw in answer for kw in DECLINE_KEYWORDS)


# 引文逐字檢查：抓「」或『』包住的內容，6 字以上才檢查（避免書名、短詞誤判）
QUOTE_PATTERN = re.compile(r"[「『]([^「」『』\n]{6,}?)[」』]")
QUOTE_MIN_LEN = 6
_QUOTE_TRAIL = "。，、！？；：.,!?;: "


def _normalize_for_quote(text: str) -> str:
    """去掉所有空白與 Markdown 粗體/斜體符號（* _），避免 PDF 斷行或答案排版造成的假警報"""
    return re.sub(r"[\s*_]+", "", text)


def check_quotes(answer: str, sources: list[dict]) -> dict | None:
    """
    LLM 裁判的盲點補丁（C-4 發現）：引文被改了幾個字，裁判只看大意會判「有根據」。
    這裡純用程式比對：答案中每段引文，去掉結尾標點後，必須逐字出現在檢索原文裡。
    回傳 None 代表答案裡沒有需要檢查的引文。
    """
    quotes = [q.strip(_QUOTE_TRAIL) for q in QUOTE_PATTERN.findall(answer)]
    quotes = [q for q in quotes if len(
        _normalize_for_quote(q)) >= QUOTE_MIN_LEN]
    if not quotes:
        return None
    haystack = _normalize_for_quote(
        "\n".join(_source_text(s) for s in sources))
    mismatched = [q for q in quotes if _normalize_for_quote(q) not in haystack]
    return {"quotes": quotes, "mismatched": mismatched, "quote_mismatch": bool(mismatched)}


async def get_perplexity(question: str, llm_model: str) -> float | None:
    """
    直接打 Ollama，不經過 RAG 的檢索跟組 prompt，只丟裸問題，
    量的是模型『自己對這個領域熟不熟』，跟檢索品質無關，
    之後微調前後各跑一次，比較這個數字有沒有下降。
    """
    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(f"{OLLAMA_URL}/api/generate", json={
            "model": llm_model,
            "prompt": question,
            "stream": False,
            "logprobs": True,
        })
        resp.raise_for_status()
        data = resp.json()
        logprobs = data.get("logprobs")
        if not logprobs:
            return None
        avg_logprob = sum(lp["logprob"] for lp in logprobs) / len(logprobs)
        return math.exp(-avg_logprob)


async def check_faithfulness(question: str, answer: str, sources: list[dict], judge_model: str) -> dict | None:
    """
    RAGAS 四大指標之一：Faithfulness（忠實度）。
    source_hit 只檢查「有沒有翻到對的那一頁」，這個函式檢查的是完全不同的問題——
    「答案裡的內容，是不是真的能在檢索到的段落裡找到根據，有沒有自己加油添醋」，
    這是 BLEU/ROUGE/source_hit 三個指標加起來都抓不到的一塊真空地帶。
    """
    if not sources:
        return None

    combined_sources = "\n\n".join(
        f"[來源 {i+1}｜第 {s.get('page_number')} 頁]\n{_source_text(s)}"
        for i, s in enumerate(sources)
    )
    prompt = f"""你是一個嚴格的事實查核員。請判斷「模型回答」裡的內容，
是否全部都能在「參考段落」裡找到根據，不可以包含參考段落沒提到的具體細節或編造的內容。

問題：{question}

參考段落：
{combined_sources}

模型回答：
{answer}

請先在第一行只輸出「有憑有據」或「可能編造」其中一種，
接著換行用一句話說明理由。"""

    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(f"{OLLAMA_URL}/api/generate", json={
            "model": judge_model,
            "prompt": prompt,
            "stream": False,
            "options": JUDGE_OPTIONS,
        })
        resp.raise_for_status()
        verdict_text = resp.json()["response"].strip()

    return {
        "faithful": verdict_text.startswith("有憑有據"),
        "verdict_raw": verdict_text,
    }


def _precision_at_k(per_chunk_relevant: list[bool]) -> float:
    """
    RAGAS 標準的 rank-aware Context Precision@K：
    對每個排名為相關的位置 k，算 precision@k（前 k 筆裡有幾筆相關 / k），
    加總後除以「相關筆數總數」——排名越前面的相關片段，對分數的貢獻權重越高，
    這是跟舊版 `relevant_count / total` 最大的差異：舊版只看比例，不看順序。
    """
    relevant_so_far = 0
    weighted_sum = 0.0
    for k, is_relevant in enumerate(per_chunk_relevant, start=1):
        if is_relevant:
            relevant_so_far += 1
            weighted_sum += relevant_so_far / k
    return weighted_sum / relevant_so_far if relevant_so_far else 0.0


async def check_context_precision(question: str, sources: list[dict], judge_model: str) -> dict | None:
    """
    RAGAS 四大指標之一：Context Precision（檢索精確度）。
    跟 source_hit 是完全不同的維度——source_hit 只問「該找的那一頁有沒有出現」，
    這個函式問的是「top_k 撈回來的每一段，各自是不是真的跟問題相關」，
    用來抓出「剛好蒙對目標頁，但其餘幾段根本文不對題」這種被 source_hit 忽略的情況。
    原本設計是每段各自問一次（5 段=5次呼叫），改成一次把所有段落塞進同一個
    prompt 問完，換取單題呼叫次數從 5 次降到 1 次，大幅降低撞到 timeout 的機率，
    代價是模型同時看多段時判斷可能互相干擾，精確度略降，這是速度換一點準確度的取捨。
    """
    if not sources:
        return None

    numbered_chunks = "\n\n".join(
        f"[段落 {i+1}]\n{_source_text(s)}" for i, s in enumerate(sources)
    )
    prompt = f"""請判斷以下每一段參考資料，對回答這個問題是否有幫助、是否相關。

問題：{question}

{numbered_chunks}

請針對每一段，依序輸出「段落N：相關」或「段落N：不相關」，一行一個，不要其他文字。"""

    async with httpx.AsyncClient(timeout=160.0) as client:
        resp = await client.post(f"{OLLAMA_URL}/api/generate", json={
            "model": judge_model,
            "prompt": prompt,
            "stream": False,
            "options": JUDGE_OPTIONS,
        })
        resp.raise_for_status()
        verdict_text = resp.json()["response"].strip()

    judgments = []
    for i, s in enumerate(sources):
        # 從整段回應裡找出「段落N」對應的那一行，看裡面有沒有寫「不相關」
        line_found = next(
            (l for l in verdict_text.split("\n")
             if f"段落{i+1}" in l or f"段落 {i+1}" in l), ""
        )
        is_relevant = "不相關" not in line_found
        judgments.append({"page_number": s.get(
            "page_number"), "relevant": is_relevant})

    relevant_count = sum(1 for j in judgments if j["relevant"])
    return {
        "context_precision": _precision_at_k([j["relevant"] for j in judgments]),
        # 舊版定義：不看順序的平均值，保留供跟舊報表比較
        "context_precision_flat": relevant_count / len(sources),
        "relevant_count": relevant_count,
        "total": len(sources),
        "per_chunk": judgments,
        "verdict_raw": verdict_text,
    }


async def evaluate_one(case: dict, bleu, rouge, api_url: str, args) -> dict:
    result = await query_rag(
        api_url, case["question"], category_id=case.get("category_id"),
        use_rewrite=args.rewrite, use_rerank=args.rerank, api=args.api,
    )
    answer = strip_think_tags(result["answer"])

    row = {
        "id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "generated_answer": answer,
    }

    use_claude = args.judge == "claude"
    row["judge"] = "claude" if use_claude else args.judge_model
    row["api"] = args.api
    if args.api != "rag":
        # agent 的查詢過程與花費：搜了幾次、讀了哪幾頁、花多少錢
        row["agent_steps"] = result["steps"]
        row["agent_usage"] = result["usage"]

    if case["category"] == "out_of_scope":
        # 這類題目不算 BLEU/ROUGE（標準答案本來就是「不知道」，字面比對沒意義），
        # 同樣的道理，Faithfulness/Context Precision 也跳過——這兩個指標本質上是
        # 拿「答案」或「檢索段落」去跟問題比對，out_of_scope 題目沒有這種比對基準
        # 關鍵字判斷一律保留（免費、可對照）；Claude 模式下最終判決改用 Claude，等 batch 回填
        row["correctly_declined_keyword"] = check_declined(answer)
        if use_claude:
            row["correctly_declined"] = None
            row["judge_pending"] = True
        else:
            row["correctly_declined"] = row["correctly_declined_keyword"]
    else:
        ref = case["reference_answer"]
        # BLEU/ROUGE 底層是照空白切詞，中文句子沒有空白會被當成一個巨大 token，
        # 導致重疊率永遠算成 0，這裡在字元之間插入空白，讓底層改用字元層級比對
        answer_tok = " ".join(answer)
        ref_tok = " ".join(ref)
        row["bleu"] = bleu.compute(
            predictions=[answer_tok], references=[[ref_tok]])["bleu"]
        row["rouge_l"] = rouge.compute(
            predictions=[answer_tok], references=[
                ref_tok], tokenizer=_char_tokenizer
        )["rougeL"]
        row["source_hit"] = check_source_hit(
            case.get("expected_source"), result["sources"])
        row["mrr"] = compute_mrr(
            case.get("expected_source"), result["sources"])
        # 存下實際回傳的來源，source_hit 對不上時可以回頭核對是不是差一頁
        row["returned_sources"] = result["sources"]
        # 記錄這題裁判看到的是完整原文還是 120 字預覽，避免新舊報表混在一起比較
        row["judge_context"] = "full_text" if all(
            s.get("text") for s in result["sources"]) else "snippet"

        row["quote_check"] = check_quotes(answer, result["sources"])

        if not result["sources"]:
            # 沒查任何資料就回答（例如 agent 反問使用者），沒有東西可以判，直接算「沒有根據」，
            # 否則這題會被跳過、不算進分母，忠實度看起來反而變高
            row["faithfulness"] = {"faithful": False, "unsupported_claims": [],
                                   "verdict_raw": "沒有查任何資料就回答，視為沒有根據", "no_sources": True}
            row["context_precision"] = None
        elif use_claude:
            # Claude 模式：先不判，全部題目跑完後一次打包成 batch（半價）
            row["faithfulness"] = None
            row["context_precision"] = None
            row["judge_pending"] = bool(result["sources"])
        else:
            # 這兩個指標都要額外呼叫 JUDGE_MODEL 當裁判，是這次整合進來、
            # 讓每題耗時明顯拉長的主要原因
            row["faithfulness"] = await check_faithfulness(case["question"], answer, result["sources"], args.judge_model)
            row["context_precision"] = await check_context_precision(case["question"], result["sources"], args.judge_model)

    row["perplexity"] = await get_perplexity(case["question"], args.llm_model)
    return row


def judge_pending_with_claude(results: list[dict], state_path: Path) -> float:
    """
    把所有 judge_pending 的題目打包成一個 batch 送給 Claude，結果回填到 row。
    回傳這次的花費（美元）。失敗的題目維持 judge_pending=True，下次重跑會再送。
    """
    # 延遲 import：claude_judge 本身會 import run_eval，放在檔案頂端會循環引用；
    # 而且 qwen 模式完全用不到 anthropic，不該因為沒裝 SDK 就整支跑不起來
    import claude_judge as cj

    requests = []
    for row in results:
        if not row.get("judge_pending"):
            continue
        q, a = row["question"], row["generated_answer"]
        if row["category"] == "out_of_scope":
            requests.append((f"d_{row['id']}", "decline", {
                            "question": q, "answer": a}))
        else:
            src = row.get("returned_sources", [])
            requests.append((f"f_{row['id']}", "faithfulness", {
                            "question": q, "answer": a, "sources": src}))
            requests.append((f"cp_{row['id']}", "context_precision", {
                            "question": q, "sources": src}))

    if not requests:
        return 0.0

    est_in = sum(cj.estimate_tokens(cj.build_params(k, p))
                 for _, k, p in requests)
    est_cost = (est_in / 1e6 * cj.PRICE_IN + len(requests) *
                250 / 1e6 * cj.PRICE_OUT) * cj.BATCH_DISCOUNT
    print(
        f"\n[Claude 裁判] 模型={cj.MODEL}  送出 {len(requests)} 個判斷  預估花費約 ${est_cost:.3f}（batch 半價）")

    out = cj.run_batch(requests, state_path)

    usages = []
    by_id = {row["id"]: row for row in results}
    failed = set()
    for cid, res in out.items():
        prefix, qid = cid.split("_", 1)
        row = by_id[qid]
        if "error" in res:
            failed.add(qid)
            row["judge_error"] = res["error"]
            continue
        usages.append(res.pop("usage"))
        if prefix == "d":
            row["correctly_declined"] = res["declined"]
            row["decline_claude_reason"] = res["reason"]
        elif prefix == "f":
            row["faithfulness"] = res
        else:
            res.pop("missing_indices", None)
            row["context_precision"] = res

    for row in results:
        if row.get("judge_pending") and row["id"] not in failed:
            row.pop("judge_pending", None)
            row.pop("judge_error", None)

    # 全部成功就刪掉 batch 狀態檔：否則 --force 重跑時題號組合相同，
    # run_batch 會誤以為是同一批而直接拿「舊答案」的判決回來
    if not failed:
        state_path.unlink(missing_ok=True)

    cost = cj.cost_of(usages, batch=True)
    print(f"[Claude 裁判] 完成，實際花費 ${cost:.4f}"
          + (f"；{len(failed)} 題失敗（{sorted(failed)}），重跑同一指令會只重送失敗的題目" if failed else ""))
    return cost


def summarize(results: list[dict]) -> dict:
    def avg(key):
        vals = [r[key] for r in results if r.get(key) is not None]
        return sum(vals) / len(vals) if vals else None

    def rate(key):
        vals = [r[key] for r in results if r.get(key) is not None]
        return sum(1 for v in vals if v) / len(vals) if vals else None

    # faithfulness 跟 context_precision 存的是巢狀字典（裡面才是真正的數字/布林值），
    # 不是單一數值，上面那組 avg()/rate() 直接對 row[key] 取值沒辦法用在這兩個欄位上，
    # 所以另外寫兩個小函式，專門負責「先進去巢狀結構裡，再把要平均的那個值抓出來」
    def avg_nested(key, subkey):
        vals = [r[key][subkey] for r in results if r.get(key) is not None]
        return sum(vals) / len(vals) if vals else None

    def rate_nested(key, subkey):
        vals = [r[key][subkey] for r in results if r.get(key) is not None]
        return sum(1 for v in vals if v) / len(vals) if vals else None

    oos = [r for r in results if r.get("category") == "out_of_scope"]
    quote_rows = [r for r in results if r.get("quote_check")]
    agent_rows = [r for r in results if r.get("agent_usage")]

    return {
        "judge": sorted({r.get("judge", DEFAULT_JUDGE_MODEL) for r in results}),
        "api": sorted({r.get("api", "rag") for r in results}),
        "judge_pending": sorted(r["id"] for r in results if r.get("judge_pending")),
        "total_cases": len(results),
        "avg_bleu": avg("bleu"),
        "avg_rouge_l": avg("rouge_l"),
        "avg_perplexity": avg("perplexity"),
        "source_hit_rate": rate("source_hit"),
        "avg_mrr": avg("mrr"),
        "decline_accuracy": rate("correctly_declined"),
        # 舊報表沒有 _keyword 欄位，那時 correctly_declined 本身就是關鍵字判斷
        "decline_accuracy_keyword": (
            sum(1 for r in oos if r.get("correctly_declined_keyword",
                r.get("correctly_declined"))) / len(oos)
            if oos else None),
        # 關鍵字與裁判判斷不一致的題目，通常就是關鍵字清單漏掉的說法
        "decline_disagreements": sorted(
            r["id"] for r in oos
            if "correctly_declined_keyword" in r and r.get("correctly_declined") is not None
            and r["correctly_declined_keyword"] != r["correctly_declined"]),
        "quote_checked_cases": len(quote_rows),
        "quote_mismatch_cases": sorted(r["id"] for r in quote_rows if r["quote_check"]["quote_mismatch"]),
        # agent 才有：寫答案花的錢（不含裁判）、平均每題呼叫幾次工具、每題撈了幾段資料
        "agent_cost_usd": (round(sum(r["agent_usage"]["cost_usd"] for r in agent_rows), 4)
                           if agent_rows else None),
        "avg_tool_calls": (sum(r["agent_usage"]["tool_calls"] for r in agent_rows) / len(agent_rows)
                           if agent_rows else None),
        "avg_sources_seen": (sum(len(r.get("returned_sources", [])) for r in agent_rows
                                 if r.get("category") != "out_of_scope")
                             / max(1, sum(1 for r in agent_rows if r.get("category") != "out_of_scope"))
                             if agent_rows else None),
        "faithfulness_rate": rate_nested("faithfulness", "faithful"),
        "avg_context_precision": avg_nested("context_precision", "context_precision"),
        "avg_context_precision_flat": avg_nested("context_precision", "context_precision_flat"),
        # 正常應該只有一種值；同時出現 snippet 跟 full_text 代表這份報表是新舊版本續跑混出來的，
        # 數字不能直接拿來比較，要用 --force 整份重跑
        "judge_context": sorted({r.get("judge_context", "snippet")
                                 for r in results if r.get("category") != "out_of_scope"}),
    }


def build_report_path(args) -> Path:
    if args.report:
        return REPORT_DIR / args.report if not Path(args.report).is_absolute() else Path(args.report)

    # 自動組檔名：env + testset 檔名（去掉 eval_testset_ 前綴跟 .json）+ 開關狀態，
    # 不再需要手動想檔名、也不會不小心覆蓋掉之前的報表
    testset_stem = Path(args.testset).stem.replace(
        "eval_testset_", "").replace("eval_testset", "base")
    parts = [args.env, testset_stem]
    if args.api != "rag":
        parts.append(args.api.replace("-", ""))   # agent / agentfixed
    if args.rerank:
        parts.append("rerank")
    if args.rewrite:
        parts.append("rewrite")
    # Claude 裁判的報表另存一份，避免跟 qwen 裁判的舊報表續跑混在一起
    if args.judge == "claude":
        parts.append("claude")
    return REPORT_DIR / f"eval_report_{'_'.join(parts)}.json"


def parse_args():
    parser = argparse.ArgumentParser(description="RAG 平台評估腳本")
    parser.add_argument("--env", choices=["local", "cloud"], default="local",
                        help="打本機 uvicorn 還是雲端 CloudFront（預設 local）")
    parser.add_argument("--testset", default="eval_testset_zen.json",
                        help="測試集檔名，放在 eval/testsets/ 底下（預設 eval_testset_zen.json）")
    parser.add_argument("--category-id", type=int, default=None,
                        help="覆蓋測試集裡每一題的 category_id，不用手動改 JSON 檔案本身；"
                        "不指定的話沿用測試集裡原本寫的值")
    parser.add_argument("--rerank", action="store_true",
                        help="開啟 rerank（預設關閉）")
    parser.add_argument("--rewrite", action="store_true",
                        help="開啟 query rewriting（預設關閉）")
    parser.add_argument("--report", default=None,
                        help="輸出報表檔名（存到 eval/reports/），不指定的話依 env/testset/開關 自動組出，不會覆蓋既有報表")
    parser.add_argument("--llm-model", default=DEFAULT_LLM_MODEL,
                        help=f"perplexity 用的模型（預設 {DEFAULT_LLM_MODEL}），"
                        "跟 API_URL 實際生成用的模型無關，兩者對不上時這個數字沒有跨環境比較意義")
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL,
                        help=f"faithfulness/context_precision 裁判模型（預設 {DEFAULT_JUDGE_MODEL}）")
    parser.add_argument("--api", choices=list(API_PATHS), default="rag",
                        help="評估哪一套系統：rag（原本的 qwen3 RAG，預設）、agent（Claude 自己查）、"
                        "agent-fixed（對照組：固定撈一次，Claude 寫答案）")
    parser.add_argument("--judge", choices=["qwen", "claude"], default="qwen",
                        help="裁判：qwen（本地免費，預設）或 claude（Haiku 4.5，Batch API 半價，需 backend/.env 的 ANTHROPIC_API_KEY）")
    parser.add_argument("--limit", type=int, default=None,
                        help="只跑測試集前 N 題（試跑用）；之後不加 --limit 重跑同一指令會接續跑完剩下的題目")
    parser.add_argument("--force", action="store_true",
                        help="忽略已存在的報表，整份重新跑過（預設是接續進度，跳過報表裡已經有的題目）")
    return parser.parse_args()


async def main():
    args = parse_args()
    api_url = API_BASES[args.env] + API_PATHS[args.api]
    if args.api != "rag" and (args.rerank or args.rewrite):
        print("[注意] agent 端點固定使用 rerank、不使用 rewrite，--rerank / --rewrite 只影響報表檔名")
    testset_path = TESTSET_DIR / \
        args.testset if not Path(
            args.testset).is_absolute() else Path(args.testset)
    report_path = build_report_path(args)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    testset = json.loads(testset_path.read_text(encoding="utf-8"))
    if args.limit:
        testset["test_cases"] = testset["test_cases"][:args.limit]
        print(f"[limit] 只跑前 {args.limit} 題")

    # Claude batch 的進度檔，跟報表同名放在 claude_judge/ 底下
    batch_state_path = SCRIPT_DIR / "claude_judge" / \
        f"batch_state_{report_path.stem}.json"

    if args.category_id is not None:
        for case in testset["test_cases"]:
            case["category_id"] = args.category_id
        print(f"[category_id] 已覆蓋成 {args.category_id}（原測試集裡寫的值已忽略）")

    print(f"[設定] env={args.env}  api_url={api_url}")
    print(
        f"[設定] testset={testset_path.name}  rerank={args.rerank}  rewrite={args.rewrite}")
    print(
        f"[設定] report={report_path.name}  api={args.api}  judge={args.judge}")

    # 續跑邏輯：預設行為是接續進度。如果同一個 report_path 已經有內容
    # （不管是正常跑完一半就中斷、還是被 timeout 打斷），把裡面已經有
    # 的題目讀出來、直接跳過，只跑測試集裡還沒出現在報表裡的題目。
    # --force 則是忽略既有報表，整份重新跑一次（原本的行為）。
    results = []
    completed_ids = set()
    if report_path.exists() and not args.force:
        try:
            existing = json.loads(report_path.read_text(encoding="utf-8"))
            results = existing.get("details", [])
            completed_ids = {r["id"] for r in results}
        except (json.JSONDecodeError, KeyError):
            print(f"[續跑] 既有報表格式無法解析，改成整份重跑")
            results, completed_ids = [], set()
        if completed_ids:
            print(
                f"[續跑] 已完成 {len(completed_ids)} 題：{sorted(completed_ids)}，接續執行剩下的題目")
            print(f"[續跑] 想整份重新跑過的話，改用 --force")
    elif report_path.exists() and args.force:
        print(f"[強制重跑] --force 已指定，忽略既有報表 {report_path.name}")
    if args.force:
        # 舊答案的 batch 進度不能沿用到新答案上
        batch_state_path.unlink(missing_ok=True)

    bleu = evaluate.load("bleu")
    rouge = evaluate.load("rouge")

    total_start = time.perf_counter()
    newly_run = 0
    for case in testset["test_cases"]:
        if case["id"] in completed_ids:
            continue
        print(f"跑題目 {case['id']}...", end=" ", flush=True)
        case_start = time.perf_counter()
        row = await evaluate_one(case, bleu, rouge, api_url, args)
        elapsed = time.perf_counter() - case_start
        row["elapsed_sec"] = round(elapsed, 1)
        print(f"耗時 {elapsed:.1f} 秒")
        results.append(row)
        newly_run += 1

        # 每跑完一題就先存檔一次，中途斷線或想先看進度都不用等全部跑完
        report_path.write_text(
            json.dumps({"summary": summarize(results),
                       "details": results}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    judge_cost = None
    if args.judge == "claude" and any(r.get("judge_pending") for r in results):
        # 先把「生成完、還沒判」的狀態存檔，batch 等待中斷也不會丟掉生成結果
        report_path.write_text(
            json.dumps({"summary": summarize(results),
                       "details": results}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        judge_cost = judge_pending_with_claude(results, batch_state_path)

    total_elapsed = time.perf_counter() - total_start
    summary = summarize(results)
    if judge_cost is not None:
        summary["judge_cost_usd"] = round(judge_cost, 4)
    # 這次執行（本次 session）花的時間，不含之前中斷前已跑掉的部分
    summary["total_elapsed_sec"] = round(total_elapsed, 1)

    report_path.write_text(
        json.dumps({"summary": summary, "details": results},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n=== 彙總結果 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if newly_run > 0:
        print(
            f"\n本次執行耗時 {total_elapsed:.1f} 秒，新跑了 {newly_run} 題（平均每題 {total_elapsed/newly_run:.1f} 秒）")
    else:
        print(f"\n報表裡的題目已經全部跑完，這次沒有新增生成任何題目（如果想重跑，用 --force）")
    if summary.get("judge_pending"):
        print(f"[注意] 還有題目沒判完：{summary['judge_pending']}，重跑同一指令即可補判")
    print(f"完整報表寫進 {report_path}")


if __name__ == "__main__":
    asyncio.run(main())
