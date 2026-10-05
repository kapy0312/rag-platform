"""
Phase 1（剩 both 這組）→ Phase 2（跨模型）→ Phase 3（跨文件）全自動編排腳本。
放在跟 run_eval.py 同一個資料夾（backend/eval/）底下執行。

解決三個手動步驟：
1. 換生成模型不用再手動改 backend/services/llm.py 的常數 + 重啟 uvicorn——
   這支腳本會自己帶著 OLLAMA_LLM_MODEL 環境變數啟動/關閉 uvicorn 子行程
   （前提：llm.py 的 OLLAMA_LLM_MODEL 要先改成從環境變數讀，見下方說明）
2. 分類 ID 用「名稱關鍵字」查，不用手動跑 /api/categories 再把數字填回指令裡；
   local/cloud 分類 ID 對不上的問題也一併解決——查不到或查到重複都會直接報錯，
   不會拿錯的 ID 跑下去
3. Phase 1 四組跑完後自動選出「贏家設定」（rewrite/rerank 開關組合），
   判定規則見 decide_winner()，Phase 2/3 直接套用，不用你手動看報表決定

錯誤容忍：任何一組（單一 model、單一文件）失敗，記錄下來後繼續跑下一組，
不會讓整個矩陣停掉；整個腳本本身可以重複執行，已經完整的報表會直接跳過
（沿用 run_eval.py 自己的續跑機制，加上這裡多一層「檔案已經跑滿題數就整組跳過，
連 uvicorn 都不用重啟」的判斷，避免不必要的模型重載）。

用法：
    python orchestrate_eval.py                 # 照 Phase 1 → 2 → 3 順序全部跑
    python orchestrate_eval.py --phase 2        # 只跑指定 phase
    python orchestrate_eval.py --dry-run        # 只印出會執行哪些步驟，不會真的啟動 uvicorn 或打 API

跑之前先確認：
    - 這台機器的 Ollama 裡已經有 qwen3:14b / deepseek-r1:14b / phi4 這三個模型
    - 雲端環境如果要跑 Phase 2 的 Gemini 那組，菜根譚 PDF 要先上傳到雲端、
      分類名稱要包含「菜根譚」四個字（不然 resolve_category_id 會查不到直接跳過這組）
    - Phase 3 的「致富心態」那組，本機分類名稱要能用關鍵字「致富心態」查到；
      目前查到的 id=1 分類名稱只顯示「電子書」，如果沒改名這組會直接失敗並跳過，
      錯誤訊息裡會列出目前實際有的分類名稱，照著改分類名稱或改下面 PHASE3_CASES
      的關鍵字即可
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

SCRIPT_DIR = Path(__file__).parent            # backend/eval/
BACKEND_DIR = SCRIPT_DIR.parent               # backend/
RUN_EVAL_PY = SCRIPT_DIR / "run_eval.py"
TESTSET_DIR = SCRIPT_DIR / "testsets"       # 測試集
REPORT_DIR = SCRIPT_DIR / "reports"         # 評估報表（run_eval.py 也是存到這裡）

UVICORN_CMD = [sys.executable, "-m", "uvicorn",
               "main:app", "--host", "0.0.0.0", "--port", "8000"]
LOCAL_CATEGORIES_URL = "http://127.0.0.1:8000/api/categories"
CLOUD_API_BASE = "https://dokd4w6bwden.cloudfront.net"

LOG_PATH = SCRIPT_DIR / "logs" / "orchestrate_log.txt"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

# 自動選出的贏家不滿意的話，改這裡蓋掉，例如：
# FORCE_WINNER = {"label": "manual", "rewrite": True, "rerank": False}
FORCE_WINNER = None

DRY_RUN = False


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ============================================================
# uvicorn 生命週期管理
# ============================================================
_current_proc: subprocess.Popen | None = None
_current_model: str | None = None


def start_uvicorn(model: str) -> None:
    """啟動 uvicorn 並帶入指定的 OLLAMA_LLM_MODEL；目前已經是這個模型在跑就不重啟。"""
    global _current_proc, _current_model
    if DRY_RUN:
        log(f"[dry-run] 會啟動 uvicorn，OLLAMA_LLM_MODEL={model}")
        return
    if _current_proc is not None and _current_model == model:
        return
    stop_uvicorn()
    log(f"[uvicorn] 啟動中，OLLAMA_LLM_MODEL={model}")
    env = os.environ.copy()
    env["OLLAMA_LLM_MODEL"] = model
    env["RAG_ENV"] = "local"
    _current_proc = subprocess.Popen(
        UVICORN_CMD, cwd=str(BACKEND_DIR), env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    _current_model = model
    _wait_health()


def stop_uvicorn() -> None:
    global _current_proc, _current_model
    if _current_proc is not None:
        log("[uvicorn] 關閉舊行程")
        _current_proc.terminate()
        try:
            _current_proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            _current_proc.kill()
        _current_proc = None
        _current_model = None


def _wait_health(timeout: int = 60) -> None:
    start = time.time()
    while time.time() - start < timeout:
        try:
            r = httpx.get(LOCAL_CATEGORIES_URL, timeout=3)
            if r.status_code == 200:
                log("[uvicorn] health check 通過")
                return
        except httpx.HTTPError:
            pass
        time.sleep(2)
    raise RuntimeError(
        "uvicorn 啟動超過 60 秒仍連不上，檢查 Ollama 是否有回應、port 8000 是否被其他行程占用")


# ============================================================
# 分類 ID：用名稱關鍵字查，不寫死數字
# ============================================================
def resolve_category_id(env: str, name_keyword: str) -> int:
    url = LOCAL_CATEGORIES_URL if env == "local" else f"{CLOUD_API_BASE}/api/categories"
    r = httpx.get(url, timeout=10)
    r.raise_for_status()
    cats = r.json()
    matches = [c for c in cats if name_keyword in c["name"]]
    if not matches:
        names = [c["name"] for c in cats]
        raise RuntimeError(f"[{env}] 分類名稱含「{name_keyword}」的找不到，目前分類：{names}")
    if len(matches) > 1:
        names = [c["name"] for c in matches]
        raise RuntimeError(
            f"[{env}] 分類名稱含「{name_keyword}」的有 {len(matches)} 個，關鍵字不夠明確：{names}")
    return matches[0]["id"]


# ============================================================
# 呼叫既有的 run_eval.py
# ============================================================
def run_eval(env: str, testset: str, category_keyword: str, report: str,
             rewrite: bool = False, rerank: bool = False) -> bool:
    report_path = REPORT_DIR / report
    testset_path = TESTSET_DIR / testset
    total_cases = len(json.loads(
        testset_path.read_text(encoding="utf-8"))["test_cases"])

    if report_path.exists():
        try:
            existing = json.loads(report_path.read_text(encoding="utf-8"))
            done = len(existing.get("details", []))
            if done >= total_cases:
                log(f"[跳過] {report} 已經跑滿 {done}/{total_cases} 題，不重跑也不重啟 uvicorn")
                return True
        except (json.JSONDecodeError, KeyError):
            pass

    if DRY_RUN:
        log(f"[dry-run] 會跑：env={env} testset={testset} category=~{category_keyword} "
            f"rewrite={rewrite} rerank={rerank} report={report}")
        return True

    try:
        category_id = resolve_category_id(env, category_keyword)
    except Exception as e:
        log(f"[失敗] {report} 分類查詢失敗：{e}，跳過這組")
        return False

    cmd = [sys.executable, str(RUN_EVAL_PY), "--env", env, "--testset", testset,
           "--category-id", str(category_id), "--report", report]
    if rewrite:
        cmd.append("--rewrite")
    if rerank:
        cmd.append("--rerank")

    log(f"[執行] {' '.join(cmd)}")
    try:
        result = subprocess.run(cmd, cwd=str(SCRIPT_DIR))
    except Exception as e:
        log(f"[失敗] {report} 執行時噴例外：{e}，跳過這組")
        return False

    if result.returncode != 0:
        log(f"[失敗] {report}（returncode={result.returncode}），跳過這組，繼續跑下一組")
        return False
    log(f"[完成] {report}")
    return True


# ============================================================
# Phase 1：消融矩陣
# ============================================================
PHASE1_CASES = [
    {"label": "baseline", "rewrite": False, "rerank": False,
        "report": "eval_report_local_caigentan_baseline.json"},
    {"label": "rewrite",  "rewrite": True,  "rerank": False,
        "report": "eval_report_local_caigentan_rewrite.json"},
    {"label": "rerank",   "rewrite": False, "rerank": True,
        "report": "eval_report_local_caigentan_rerank_desktop.json"},
    {"label": "both",     "rewrite": True,  "rerank": True,
        "report": "eval_report_local_caigentan_both.json"},
]


def phase1() -> None:
    log("=== Phase 1：消融矩陣（菜根譚，qwen3:14b）===")
    start_uvicorn("qwen3:14b")
    for case in PHASE1_CASES:
        run_eval("local", "eval_testset_caigentan.json", "菜根譚", case["report"],
                 rewrite=case["rewrite"], rerank=case["rerank"])


def decide_winner() -> dict:
    """
    判定規則：faithfulness_rate 優先（生成不能亂編是底線），
    同分才比 avg_context_precision（rank-aware 版）。
    不同意這個規則就在檔案最上面填 FORCE_WINNER 直接蓋掉。
    """
    if FORCE_WINNER is not None:
        log(f"[贏家] 手動指定：{FORCE_WINNER}")
        return FORCE_WINNER

    rows = []
    for case in PHASE1_CASES:
        path = REPORT_DIR / case["report"]
        if not path.exists():
            if DRY_RUN:
                log(f"[dry-run] {case['report']} 尚未產生，比較時先當作 0 分（真的跑的時候這組要跑完才能選贏家）")
                rows.append({**case, "faithfulness_rate": 0.0,
                            "avg_context_precision": 0.0})
                continue
            raise RuntimeError(f"Phase 1 缺 {case['report']}，先跑完 Phase 1 才能選贏家")
        summary = json.loads(path.read_text(encoding="utf-8"))["summary"]
        rows.append({
            **case,
            "faithfulness_rate": summary.get("faithfulness_rate", 0.0),
            "avg_context_precision": summary.get("avg_context_precision", 0.0),
        })

    log("")
    log("[Phase 1 比較表]  設定 / faithfulness_rate / avg_context_precision")
    for r in rows:
        log(f"  {r['label']:<10} {r['faithfulness_rate']:.3f}          {r['avg_context_precision']:.3f}")

    winner = max(rows, key=lambda r: (
        r["faithfulness_rate"], r["avg_context_precision"]))
    log(f"[贏家] {winner['label']}（rewrite={winner['rewrite']}, rerank={winner['rerank']}）")
    log("（想強制指定別組，把檔案最上面的 FORCE_WINNER 填上再重跑）")
    log("")
    return winner


# ============================================================
# Phase 2：跨模型比較
# ============================================================
def phase2(winner: dict) -> None:
    log("=== Phase 2：跨模型比較（菜根譚，套用贏家設定）===")
    for model in ["qwen3:14b", "deepseek-r1:14b", "phi4"]:
        report = f"eval_report_local_caigentan_{model.split(':')[0]}.json"
        start_uvicorn(model)
        run_eval("local", "eval_testset_caigentan.json", "菜根譚", report,
                 rewrite=winner["rewrite"], rerank=winner["rerank"])

    log("[Phase 2] 雲端 Gemini：前提是菜根譚 PDF 已上傳到雲端環境，查不到分類會直接跳過這組")
    run_eval("cloud", "eval_testset_caigentan.json", "菜根譚",
             "eval_report_cloud_caigentan_gemini.json",
             rewrite=winner["rewrite"], rerank=winner["rerank"])


# ============================================================
# Phase 3：跨文件泛化
# ============================================================
PHASE3_CASES = [
    {"testset": "eval_testset_zen.json", "category_keyword": "別對每件事都有反應",
     "report": "eval_report_local_zen_finalconfig.json"},
    {"testset": "eval_testset.json", "category_keyword": "致富心態",
     "report": "eval_report_local_richmind_finalconfig.json"},
]


def phase3(winner: dict) -> None:
    log("=== Phase 3：跨文件泛化（套用贏家設定，換另外兩本書）===")
    start_uvicorn("qwen3:14b")
    for case in PHASE3_CASES:
        run_eval("local", case["testset"], case["category_keyword"], case["report"],
                 rewrite=winner["rewrite"], rerank=winner["rerank"])


# ============================================================
# 進入點
# ============================================================
def main() -> None:
    global DRY_RUN
    parser = argparse.ArgumentParser(description="Phase 1/2/3 全自動編排腳本")
    parser.add_argument("--phase", type=int, choices=[1, 2, 3], default=None,
                        help="只跑指定 phase，不指定就照 1→2→3 順序全部跑")
    parser.add_argument("--dry-run", action="store_true",
                        help="只列出會執行的步驟，不會真的啟動 uvicorn 或打 API")
    args = parser.parse_args()
    DRY_RUN = args.dry_run

    winner = None
    try:
        if args.phase in (None, 1):
            phase1()
        if args.phase in (None, 2, 3):
            winner = decide_winner()
        if args.phase in (None, 2):
            phase2(winner)
        if args.phase in (None, 3):
            phase3(winner)
    finally:
        stop_uvicorn()

    log("=== 全部跑完，詳細記錄在 logs/orchestrate_log.txt ===")


if __name__ == "__main__":
    main()
