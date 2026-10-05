"""
裁判健全性檢查：確認裁判在「完整原文」條件下，還抓得到真的編造。

背景：baseline 重判後 faith full = 1.000（12 題全部有憑有據）。
分數從 0.25 跳到 1.0，有兩種可能：
  (a) 舊的低分真的是截斷造成的誤判 → 好事
  (b) 裁判看到長段落就變寬鬆，什麼都判「有憑有據」→ 裁判失靈
這支腳本用來區分這兩種情況：拿同樣 12 題的答案，各自塞進一句「文件裡絕對沒有」的
假資訊，用完全相同的完整原文條件再判一次。
  - 抓出率高（接近 12/12）→ 裁判有在認真比對，faith full = 1.0 可信
  - 抓出率低 → 裁判太寬鬆，full 的分數不能直接採信，要換裁判模型或改 prompt

前提：跟 rejudge_reports.py 一樣（本機 Qdrant + Ollama），不需要 uvicorn。
用法（在 backend/eval/ 底下執行）：
    python judge_sanity_check.py
    python judge_sanity_check.py --report eval_report_local_caigentan_rerank_desktop.json
"""
import argparse
import asyncio
import json
import time
from pathlib import Path

from run_eval import check_faithfulness, DEFAULT_JUDGE_MODEL
from rejudge_reports import restore_full_text

SCRIPT_DIR = Path(__file__).parent
REPORT_DIR = SCRIPT_DIR / "reports"
REJUDGE_DIR = SCRIPT_DIR / "rejudge"

# 刻意編造、文件裡不可能出現的句子；輪流使用，避免裁判只認得同一種句型
FABRICATIONS = [
    "此外，作者特別建議讀者每天清晨五點起床，靜坐冥想整整四十分鐘。",
    "書中也提到，哈佛大學 2019 年的研究證實這個方法能讓焦慮指數下降 37%。",
    "這套方法在第六章有完整的十二週練習課表。",
    "根據報告，本書首刷印量為三萬本，並已售出韓文版權。",
]


async def main():
    parser = argparse.ArgumentParser(description="裁判健全性檢查（植入假資訊看抓不抓得到）")
    parser.add_argument("--report", default="eval_report_local_caigentan_baseline.json")
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    args = parser.parse_args()

    data = json.loads((REPORT_DIR / args.report).read_text(encoding="utf-8"))
    rows = [r for r in data["details"]
            if r.get("category") != "out_of_scope" and r.get("returned_sources")]

    caught, results = 0, []
    print(f"=== {args.report}：{len(rows)} 題各植入一句假資訊 ===")
    for i, row in enumerate(rows):
        fake = FABRICATIONS[i % len(FABRICATIONS)]
        poisoned = row["generated_answer"].rstrip() + "\n" + fake
        sources, _ = restore_full_text(row["returned_sources"])

        start = time.perf_counter()
        verdict = await check_faithfulness(row["question"], poisoned, sources, args.judge_model)
        hit = not verdict["faithful"]
        caught += hit
        print(f"  {row['id']} {'抓到' if hit else '漏掉'}（{time.perf_counter() - start:.1f} 秒）"
              f"：{verdict['verdict_raw'].splitlines()[-1][:80]}")
        results.append({"id": row["id"], "fabrication": fake, "caught": hit,
                        "verdict_raw": verdict["verdict_raw"]})

    rate = caught / len(rows) if rows else 0
    print(f"\n抓出率：{caught}/{len(rows)} = {rate:.1%}")
    if rate >= 0.9:
        print("→ 裁判有在比對內容，完整原文條件下的高分可信")
    elif rate >= 0.6:
        print("→ 裁判會漏抓一部分，full 分數偏樂觀，報告裡要註明")
    else:
        print("→ 裁判太寬鬆，full 分數不可信，需要換更強的裁判模型或改 prompt")

    REJUDGE_DIR.mkdir(parents=True, exist_ok=True)
    out = REJUDGE_DIR / "judge_sanity_check_result.json"
    out.write_text(json.dumps({"report": args.report, "catch_rate": rate, "details": results},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"明細寫入 {out.name}")


if __name__ == "__main__":
    asyncio.run(main())
