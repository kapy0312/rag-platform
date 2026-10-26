"""
Phase C：用 Claude 重判舊報表，跟原本的判斷方式比較（不重新生成答案）

兩個階段：
  decline  C-2 拒答題：10 份報表的 out_of_scope 題（共 30 題），
           比較「關鍵字判斷」vs「Claude 判斷」
  cross    C-3 交叉驗證：挑 4 份代表性報表，用 Claude 判忠實度與檢索精確度（完整原文），
           跟 qwen3:8b 的重判結果（rejudge/ 裡的 full 欄位）逐題比對，算一致率與 Cohen's kappa
           檢索精確度只跟「撈到哪幾段」有關，撈到相同段落的題目只判一次（省錢）

省錢設計：預設用 Batch API（5 折），先用 --dry-run 看題數與預估費用再決定要不要送出。

前提：
  - backend/.env 有 ANTHROPIC_API_KEY
  - cross 階段需要本機 Qdrant（從 120 字預覽找回完整原文），以及 rejudge/ 裡的重判結果
  - 不需要啟動 uvicorn

用法（在 backend/eval 底下，rag-platform 環境）：
    python claude_judge_reports.py --stage decline --dry-run     # 只看題數與預估費用，不花錢
    python claude_judge_reports.py --stage decline               # 送出批次（通常幾分鐘～一小時）
    python claude_judge_reports.py --stage cross --dry-run
    python claude_judge_reports.py --stage cross
    python claude_judge_reports.py --stage cross --limit 3 --sync   # 只用 3 題、不走批次，快速試跑

輸出（claude_judge/ 資料夾）：
    results_<stage>.json       每一題的 Claude 判決原始結果
    summary_<stage>.md         比較總表 + 判決不一致的題目逐題列出
程式中斷後重跑同一個指令，會接續等待同一個批次，不會重複送出、重複付費。
"""
import argparse
import hashlib
import json
from pathlib import Path

import claude_judge as cj

SCRIPT_DIR = Path(__file__).parent
REPORT_DIR = SCRIPT_DIR / "reports"
REJUDGE_DIR = SCRIPT_DIR / "rejudge"
OUT_DIR = SCRIPT_DIR / "claude_judge"

ALL_REPORTS = [
    "eval_report_local_caigentan_baseline.json",
    "eval_report_local_caigentan_rewrite.json",
    "eval_report_local_caigentan_rerank.json",
    "eval_report_local_caigentan_rerank_desktop.json",
    "eval_report_local_caigentan_both.json",
    "eval_report_local_caigentan_qwen3.json",
    "eval_report_local_caigentan_deepseek-r1.json",
    "eval_report_local_caigentan_phi4.json",
    "eval_report_local_caigentan_deepseek_baseline.json",
    "eval_report_local_zen_finalconfig.json",
]
# C-3 只挑 4 份有代表性的：基準（qwen 滿分）、建議設定、錯誤最多、跨文件
CROSS_REPORTS = [
    "eval_report_local_caigentan_baseline.json",
    "eval_report_local_caigentan_rerank_desktop.json",
    "eval_report_local_caigentan_deepseek_baseline.json",
    "eval_report_local_zen_finalconfig.json",
]


def short(name: str) -> str:
    return name.replace("eval_report_local_", "").replace(".json", "")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 建立請求
def build_decline_requests() -> tuple[list, dict]:
    requests, index = [], {}
    for ri, name in enumerate(ALL_REPORTS):
        path = REPORT_DIR / name
        if not path.exists():
            print(f"[跳過] 找不到 {name}")
            continue
        for row in load(path)["details"]:
            if row.get("category") != "out_of_scope":
                continue
            cid = f"d{ri:02d}_{row['id']}"
            requests.append((cid, "decline", {"question": row["question"], "answer": row["generated_answer"]}))
            index[cid] = {"report": name, "id": row["id"], "keyword": row.get("correctly_declined"),
                          "answer": row["generated_answer"]}
    return requests, index


def build_cross_requests() -> tuple[list, dict]:
    from rejudge_reports import restore_full_text  # 需要 Qdrant，只有 cross 階段才載入

    requests, index, cp_seen = [], {}, {}
    for ri, name in enumerate(CROSS_REPORTS):
        rj_path = REJUDGE_DIR / name.replace(".json", "_rejudged.json")
        if not rj_path.exists():
            print(f"[跳過] 找不到 qwen 重判結果 {rj_path.name}（先跑 rejudge_reports.py）")
            continue
        for row in load(rj_path)["details"]:
            rj = row.get("rejudge")
            if not rj or not rj.get("faithfulness_full"):
                continue
            sources, unmatched = restore_full_text(row["returned_sources"])
            q = row["question"]

            fid = f"f{ri:02d}_{row['id']}"
            requests.append((fid, "faithfulness", {"question": q, "answer": row["generated_answer"], "sources": sources}))

            # 檢索精確度去重複：同一題、撈到同一組段落，只判一次
            key = hashlib.md5((q + "||" + "||".join(s.get("snippet", "") for s in sources)).encode()).hexdigest()[:10]
            cpid = f"cp_{key}"
            if cpid not in cp_seen:
                cp_seen[cpid] = True
                requests.append((cpid, "context_precision", {"question": q, "sources": sources}))

            index[fid] = {
                "report": name, "id": row["id"], "question": q, "answer": row["generated_answer"],
                "cp_id": cpid, "unmatched_sources": unmatched,
                "qwen_faithful": rj["faithfulness_full"]["faithful"],
                "qwen_reason": rj["faithfulness_full"]["verdict_raw"],
                "qwen_cp": rj["context_precision_full"]["context_precision"],
                "qwen_cp_flags": [c["relevant"] for c in rj["context_precision_full"]["per_chunk"]],
            }
    return requests, index


# ---------------------------------------------------------------- 分析
def cohen_kappa(a: list[bool], b: list[bool]) -> float | None:
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa1, pb1 = sum(a) / n, sum(b) / n
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def fmt(v, digits=3):
    return "-" if v is None else f"{v:.{digits}f}"


def analyze_decline(results: dict, index: dict) -> str:
    lines = ["# C-2 拒答判斷：關鍵字 vs Claude", "",
             "| 報表 | 題數 | 關鍵字判斷 | Claude 判斷 |", "|---|---|---|---|"]
    by_report: dict[str, list] = {}
    for cid, meta in index.items():
        by_report.setdefault(meta["report"], []).append((cid, meta))
    diffs = []
    for name in ALL_REPORTS:
        rows = by_report.get(name, [])
        ok = [(cid, m) for cid, m in rows if "error" not in results.get(cid, {"error": 1})]
        if not ok:
            continue
        kw = sum(bool(m["keyword"]) for _, m in ok) / len(ok)
        cl = sum(results[cid]["declined"] for cid, _ in ok) / len(ok)
        lines.append(f"| {short(name)} | {len(ok)} | {kw:.3f} | {cl:.3f} |")
        for cid, m in ok:
            if bool(m["keyword"]) != results[cid]["declined"]:
                diffs.append((name, m, results[cid]))
    lines += ["", f"## 判斷不一致的題目（{len(diffs)} 題）", ""]
    for name, m, r in diffs:
        lines += [f"### {short(name)} {m['id']}",
                  f"- 回答：{m['answer']}",
                  f"- 關鍵字判斷：{'有拒答' if m['keyword'] else '沒拒答'}",
                  f"- Claude 判斷：{'有拒答' if r['declined'] else '沒拒答'}（{r['reason']}）", ""]
    return "\n".join(lines)


def analyze_cross(results: dict, index: dict) -> str:
    lines = ["# C-3 交叉驗證：qwen3:8b vs Claude（完整原文）", "",
             f"Claude 模型：{cj.MODEL}", "",
             "## 忠實度（faithfulness）", "",
             "| 報表 | 題數 | qwen3:8b | Claude | 一致題數 |", "|---|---|---|---|---|"]
    all_q, all_c, diffs = [], [], []
    cp_rows = []
    for name in CROSS_REPORTS:
        rows = [(cid, m) for cid, m in index.items() if m["report"] == name
                and "error" not in results.get(cid, {"error": 1})]
        if not rows:
            continue
        qv = [m["qwen_faithful"] for _, m in rows]
        cv = [results[cid]["faithful"] for cid, _ in rows]
        all_q += qv
        all_c += cv
        agree = sum(a == b for a, b in zip(qv, cv))
        lines.append(f"| {short(name)} | {len(rows)} | {sum(qv)/len(qv):.3f} | {sum(cv)/len(cv):.3f} | {agree}/{len(rows)} |")
        for cid, m in rows:
            r = results[cid]
            if m["qwen_faithful"] != r["faithful"]:
                diffs.append((name, m, r))
            cp = results.get(m["cp_id"], {})
            if "error" not in cp and cp:
                cp_rows.append((name, m, cp))

    n = len(all_q)
    if n:
        agree_rate = sum(a == b for a, b in zip(all_q, all_c)) / n
        lines += ["", f"- 整體一致率：{agree_rate:.1%}（{n} 題）",
                  f"- Cohen's kappa：{fmt(cohen_kappa(all_q, all_c))}"
                  "（1 = 完全一致；0 = 跟亂猜差不多；兩邊幾乎都判「有根據」時 kappa 會偏低，要搭配一致率一起看）"]

    # 檢索精確度
    lines += ["", "## 檢索精確度（context precision，rank-aware）", "",
              "| 報表 | qwen3:8b | Claude |", "|---|---|---|"]
    flags_q, flags_c = [], []
    for name in CROSS_REPORTS:
        rs = [(m, cp) for nm, m, cp in cp_rows if nm == name]
        if not rs:
            continue
        lines.append(f"| {short(name)} | {sum(m['qwen_cp'] for m, _ in rs)/len(rs):.3f} "
                     f"| {sum(cp['context_precision'] for _, cp in rs)/len(rs):.3f} |")
        for m, cp in rs:
            qf = m["qwen_cp_flags"]
            cf = [c["relevant"] for c in cp["per_chunk"]]
            if len(qf) == len(cf):
                flags_q += qf
                flags_c += cf
    if flags_q:
        lines += ["", f"- 逐段相關性一致率：{sum(a == b for a, b in zip(flags_q, flags_c)) / len(flags_q):.1%}"
                      f"（{len(flags_q)} 段），Cohen's kappa：{fmt(cohen_kappa(flags_q, flags_c))}"]

    lines += ["", f"## 忠實度判決不一致的題目（{len(diffs)} 題，需要人工判斷誰對）", ""]
    for name, m, r in diffs:
        lines += [f"### {short(name)} {m['id']}：{m['question']}",
                  f"- qwen3:8b：{'有根據' if m['qwen_faithful'] else '編造'}｜{m['qwen_reason'].strip()}",
                  f"- Claude：{'有根據' if r['faithful'] else '編造'}｜{r['verdict_raw']}",
                  f"- Claude 指出沒根據的句子：{r['unsupported_claims'] or '（無）'}",
                  f"- 答案：{m['answer'][:400]}{'…' if len(m['answer']) > 400 else ''}", ""]

    # Claude 判編造、但 qwen 也判編造的，也列出 Claude 指出的句子（供參考）
    return "\n".join(lines)


# ---------------------------------------------------------------- 主程式
def main():
    ap = argparse.ArgumentParser(description="Phase C：用 Claude 重判舊報表並比較")
    ap.add_argument("--stage", choices=["decline", "cross"], required=True)
    ap.add_argument("--dry-run", action="store_true", help="只列題數與預估費用，不呼叫 API")
    ap.add_argument("--limit", type=int, default=None, help="只送前 N 題（試跑用）")
    ap.add_argument("--sync", action="store_true", help="不走批次，一題一題即時呼叫（價格是批次的 2 倍，只建議少量試跑）")
    args = ap.parse_args()

    requests, index = build_decline_requests() if args.stage == "decline" else build_cross_requests()
    if args.limit:
        requests = requests[:args.limit]
    kinds = {}
    for _, kind, _ in requests:
        kinds[kind] = kinds.get(kind, 0) + 1

    est_in = sum(cj.estimate_tokens(cj.build_params(k, p)) for _, k, p in requests)
    est_out = len(requests) * 200
    est_cost = cj.cost_of([{"input_tokens": est_in, "output_tokens": est_out}], batch=not args.sync)
    print(f"[{args.stage}] 共 {len(requests)} 題 {kinds}，模型 {cj.MODEL}")
    print(f"[預估] 輸入約 {est_in:,} token、輸出約 {est_out:,} token，"
          f"{'即時' if args.sync else '批次 5 折'}約 {est_cost:.3f} 美元")
    if args.dry_run or not requests:
        return

    OUT_DIR.mkdir(exist_ok=True)
    if args.sync:
        results = {}
        for i, (cid, kind, payload) in enumerate(requests, 1):
            print(f"  {i}/{len(requests)} {cid}", flush=True)
            results[cid] = cj.judge_sync(kind, payload)
    else:
        suffix = f"_limit{args.limit}" if args.limit else ""
        results = cj.run_batch(requests, OUT_DIR / f"batch_state_{args.stage}{suffix}.json")

    usages = [r["usage"] for r in results.values() if "usage" in r]
    errors = [cid for cid, r in results.items() if "error" in r]
    actual = cj.cost_of(usages, batch=not args.sync)
    print(f"[完成] 成功 {len(usages)} 題、失敗 {len(errors)} 題；實際用量 "
          f"輸入 {sum(u['input_tokens'] for u in usages):,} / 輸出 {sum(u['output_tokens'] for u in usages):,} token，"
          f"約 {actual:.4f} 美元")
    if errors:
        print(f"[失敗題目] {errors}")

    (OUT_DIR / f"results_{args.stage}.json").write_text(
        json.dumps({"model": cj.MODEL, "batch": not args.sync, "cost_usd": actual,
                    "index": index, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    md = analyze_decline(results, index) if args.stage == "decline" else analyze_cross(results, index)
    md += f"\n\n---\n實際花費：約 {actual:.4f} 美元（{'即時' if args.sync else '批次'}）\n"
    out_md = OUT_DIR / f"summary_{args.stage}.md"
    out_md.write_text(md, encoding="utf-8")
    print(f"\n總表寫入 {out_md}\n")
    print(md)


if __name__ == "__main__":
    main()
