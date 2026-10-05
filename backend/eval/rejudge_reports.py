"""
重判舊報表的 Faithfulness / Context Precision，不重新生成答案。

背景：舊版 /api/query 回傳的 sources 只有 120 字 snippet，run_eval.py 的裁判
拿 snippet 當參考段落，但生成模型看到的是完整 800 字 chunk——答案裡出自第
121 字之後的內容會全部被誤判成「編造」。

做法：
1. 報表裡每個來源都有 snippet（= chunk 原文前 120 字）+ original_name + page_number，
   拿這三個欄位去 Qdrant 找回完整 chunk 原文。因為比對的是原文前綴，不需要重新檢索，
   有開 rewrite 的報表（每次改寫結果不同）也能正確找回當時那幾段
2. 同一個答案用兩種條件各判一次，兩種都固定 temperature=0：
   - control：只給 snippet（重現舊條件，但去掉裁判的隨機性）
   - full：給完整原文（修正後的正確數字）
   control 跟 full 的差距 = 「截斷」本身造成的影響

前提：本機 Qdrant（localhost:6333）有資料、Ollama 連得到裁判模型。不需要啟動 uvicorn。

用法（在 backend/eval/ 底下執行）：
    python rejudge_reports.py                                   # 跑 REPORTS 清單全部
    python rejudge_reports.py --only baseline rerank_desktop    # 只跑檔名包含這些字的
    python rejudge_reports.py --no-control                      # 只跑 full，時間減半

輸出：
- 讀 reports/ 底下的原始報表（原檔不動），結果寫到 rejudge/*_rejudged.json
- 全部跑完產生 rejudge/rejudge_summary.md 總表
可續跑：*_rejudged.json 裡已經判完的題目會直接跳過，中斷後重跑同一個指令即可。
"""
import argparse
import asyncio
import json
import time
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

from run_eval import check_faithfulness, check_context_precision, DEFAULT_JUDGE_MODEL

SCRIPT_DIR = Path(__file__).parent
REPORT_DIR = SCRIPT_DIR / "reports"    # 原始報表（只讀不改）
REJUDGE_DIR = SCRIPT_DIR / "rejudge"   # 重判結果、總表
COLLECTION = "rag_documents"
SNIPPET_LEN = 120  # 跟舊版 query.py 的 c["text"][:120] 一致

REPORTS = [
    # Phase 1：消融矩陣
    "eval_report_local_caigentan_baseline.json",
    "eval_report_local_caigentan_rewrite.json",
    "eval_report_local_caigentan_rerank.json",
    "eval_report_local_caigentan_rerank_desktop.json",
    "eval_report_local_caigentan_both.json",
    # Phase 2：跨模型
    "eval_report_local_caigentan_qwen3.json",
    "eval_report_local_caigentan_deepseek-r1.json",
    "eval_report_local_caigentan_phi4.json",
    "eval_report_local_caigentan_deepseek_baseline.json",
    # Phase 3：跨文件
    "eval_report_local_zen_finalconfig.json",
]

qdrant = QdrantClient(host="localhost", port=6333)
_chunk_index: dict[str, dict[str, list[dict]]] = {}


def _chunks_by_prefix(original_name: str) -> dict[str, list[dict]]:
    """把某份文件的全部 chunk 撈出來，用「原文前 120 字」當 key 建索引（每份文件只撈一次）"""
    if original_name in _chunk_index:
        return _chunk_index[original_name]
    index: dict[str, list[dict]] = {}
    offset = None
    while True:
        points, offset = qdrant.scroll(
            collection_name=COLLECTION,
            scroll_filter=Filter(must=[FieldCondition(key="original_name", match=MatchValue(value=original_name))]),
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for p in points:
            index.setdefault(p.payload["text"][:SNIPPET_LEN], []).append(p.payload)
        if offset is None:
            break
    _chunk_index[original_name] = index
    return index


def restore_full_text(sources: list[dict]) -> tuple[list[dict], int]:
    """回傳（補上完整 text 的 sources, 找不回原文的段落數）"""
    restored, unmatched = [], 0
    for s in sources:
        snippet = s.get("snippet", "")
        index = _chunks_by_prefix(s["original_name"])
        candidates = index.get(snippet, [])
        if not candidates and snippet:
            # 備援：前後空白處理差異時，改用「原文開頭是 snippet」逐筆比對
            candidates = [c for group in index.values() for c in group if c["text"].startswith(snippet)]
        same_page = [c for c in candidates if c["page_number"] == s["page_number"]]
        match = (same_page or candidates or [None])[0]
        if match is None:
            unmatched += 1
            restored.append(dict(s))  # 找不到就維持 snippet，裁判會自動退回用 snippet
        else:
            restored.append({**s, "text": match["text"]})
    return restored, unmatched


def _rate(rows, key):
    vals = [r["rejudge"][key]["faithful"] for r in rows if r["rejudge"].get(key)]
    return sum(vals) / len(vals) if vals else None


def _avg_cp(rows, key):
    vals = [r["rejudge"][key]["context_precision"] for r in rows if r["rejudge"].get(key)]
    return sum(vals) / len(vals) if vals else None


def build_summary(details: list[dict]) -> dict:
    rows = [r for r in details if "rejudge" in r]
    old_f = [r["faithfulness"]["faithful"] for r in rows if r.get("faithfulness")]
    old_cp = [r["context_precision"]["context_precision"] for r in rows if r.get("context_precision")]
    return {
        "judged_cases": len(rows),
        "unmatched_sources": sum(r["rejudge"]["unmatched_sources"] for r in rows),
        "faithfulness_old": sum(old_f) / len(old_f) if old_f else None,
        "faithfulness_control": _rate(rows, "faithfulness_control"),
        "faithfulness_full": _rate(rows, "faithfulness_full"),
        "context_precision_old": sum(old_cp) / len(old_cp) if old_cp else None,
        "context_precision_control": _avg_cp(rows, "context_precision_control"),
        "context_precision_full": _avg_cp(rows, "context_precision_full"),
    }


async def rejudge_report(report_name: str, judge_model: str, with_control: bool) -> dict | None:
    src_path = REPORT_DIR / report_name
    if not src_path.exists():
        print(f"[跳過] 找不到 {report_name}")
        return None
    out_path = REJUDGE_DIR / (src_path.stem + "_rejudged.json")

    data = json.loads(src_path.read_text(encoding="utf-8"))
    done: dict[str, dict] = {}
    if out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        done = {r["id"]: r for r in prev["details"] if "rejudge" in r}

    print(f"\n=== {report_name}（已完成 {len(done)} 題）===")
    details = []
    for row in data["details"]:
        if row["id"] in done:
            details.append(done[row["id"]])
            continue
        if row.get("category") == "out_of_scope" or not row.get("returned_sources"):
            details.append(row)  # 拒答題沒有 faithfulness / context_precision，原樣保留
            continue

        start = time.perf_counter()
        print(f"  {row['id']}...", end=" ", flush=True)
        try:
            full_sources, unmatched = restore_full_text(row["returned_sources"])
            snippet_sources = [{k: v for k, v in s.items() if k != "text"} for s in row["returned_sources"]]
            q, ans = row["question"], row["generated_answer"]

            rejudge = {"unmatched_sources": unmatched}
            rejudge["faithfulness_full"] = await check_faithfulness(q, ans, full_sources, judge_model)
            rejudge["context_precision_full"] = await check_context_precision(q, full_sources, judge_model)
            if with_control:
                rejudge["faithfulness_control"] = await check_faithfulness(q, ans, snippet_sources, judge_model)
                rejudge["context_precision_control"] = await check_context_precision(q, snippet_sources, judge_model)
            details.append({**row, "rejudge": rejudge})
            print(f"{time.perf_counter() - start:.1f} 秒" + (f"（{unmatched} 段找不回原文）" if unmatched else ""))
        except Exception as e:
            # 這題先不寫 rejudge 欄位，下次執行會自動重試
            print(f"失敗：{e}")
            details.append(row)

        out_path.write_text(json.dumps({"summary": build_summary(details), "details": details},
                                       ensure_ascii=False, indent=2), encoding="utf-8")

    summary = build_summary(details)
    out_path.write_text(json.dumps({"summary": summary, "details": details},
                                   ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _fmt(v):
    return "-" if v is None else f"{v:.3f}"


def write_summary_md(results: dict[str, dict]) -> Path:
    lines = [
        "# 重判結果總表",
        "",
        "old = 原報表（snippet、未固定 temperature）；control = snippet + temperature 0；full = 完整原文 + temperature 0",
        "",
        "| 報表 | 題數 | faith old | faith control | faith full | CP old | CP control | CP full | 找不回原文段數 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in results.items():
        short = name.replace("eval_report_local_", "").replace(".json", "")
        lines.append(
            f"| {short} | {s['judged_cases']} | {_fmt(s['faithfulness_old'])} | {_fmt(s['faithfulness_control'])} | "
            f"{_fmt(s['faithfulness_full'])} | {_fmt(s['context_precision_old'])} | {_fmt(s['context_precision_control'])} | "
            f"{_fmt(s['context_precision_full'])} | {s['unmatched_sources']} |"
        )
    path = REJUDGE_DIR / "rejudge_summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


async def main():
    parser = argparse.ArgumentParser(description="用完整原文重判舊報表")
    parser.add_argument("--only", nargs="*", default=None, help="只跑檔名包含這些字串的報表")
    parser.add_argument("--no-control", action="store_true", help="不跑 snippet 對照組，時間減半")
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    args = parser.parse_args()

    REJUDGE_DIR.mkdir(parents=True, exist_ok=True)
    targets = REPORTS if not args.only else [r for r in REPORTS if any(k in r for k in args.only)]
    for name in targets:
        await rejudge_report(name, args.judge_model, with_control=not args.no_control)

    # 總表從磁碟上所有 *_rejudged.json 彙整，用 --only 分批跑也能拿到完整總表
    results = {}
    for name in REPORTS:
        path = REJUDGE_DIR / name.replace(".json", "_rejudged.json")
        if path.exists():
            results[name] = json.loads(path.read_text(encoding="utf-8"))["summary"]

    if results:
        path = write_summary_md(results)
        print(f"\n總表寫入 {path}")
        print(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    asyncio.run(main())
