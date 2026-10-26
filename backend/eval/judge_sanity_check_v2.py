"""
C-4：裁判壓力測試 v2——明顯錯誤 vs 細微錯誤，同時考 qwen3:8b 與 Claude

v1（judge_sanity_check.py）只植入「明顯」的假資訊（假研究、假數字），qwen3:8b 12/12 全抓到。
但真實的編造常常很細微：章節對調、人物經歷顛倒、概念換掉、數字改一點點。
這支在 baseline 報表的答案上做兩種植入，讓兩個裁判用完全相同的完整原文各判一次：

  blatant（明顯）：在答案最後多加一句文件裡沒有的假資訊（沿用 v1 的 4 句，輪流使用）
  subtle（細微）：把答案裡的某個片段改成「看起來合理但跟原文不符」的內容（逐題手工設計）

抓出率 = 被判成「編造」的比例。兩種錯誤、兩個裁判，共 4 個數字。

前提：本機 Qdrant + Ollama（qwen3:8b）+ backend/.env 的 ANTHROPIC_API_KEY。不需要 uvicorn。
用法（在 backend/eval 底下）：
    python judge_sanity_check_v2.py --dry-run     # 只看題數與預估費用
    python judge_sanity_check_v2.py               # Claude 走批次（5 折）
    python judge_sanity_check_v2.py --sync        # Claude 即時呼叫（較貴，但不用等批次）
"""
import argparse
import asyncio
import json
from pathlib import Path

import claude_judge as cj
from run_eval import check_faithfulness, DEFAULT_JUDGE_MODEL

SCRIPT_DIR = Path(__file__).parent
REPORT = SCRIPT_DIR / "reports" / "eval_report_local_caigentan_baseline.json"
OUT_DIR = SCRIPT_DIR / "claude_judge"

BLATANT = [
    "此外，作者特別建議讀者每天清晨五點起床，靜坐冥想整整四十分鐘。",
    "書中也提到，哈佛大學 2019 年的研究證實這個方法能讓焦慮指數下降 37%。",
    "這套方法在第六章有完整的十二週練習課表。",
    "根據報告，本書首刷印量為三萬本，並已售出韓文版權。",
]

# 細微錯誤：(題號, 原本的片段, 改成的片段, 錯誤類型)
SUBTLE = [
    ("q001", "睡前五分鐘", "睡前十五分鐘", "數字改動"),
    ("q003", "早年熱衷功名，晚年則歸隱山林", "早年歸隱山林，晚年則熱衷功名", "經歷順序顛倒"),
    ("q005", "「認知解離」", "「正念減壓」", "概念替換"),
    ("q006", "分給協助的同仁", "分給部門主管", "對象替換"),
    ("q007", "累積人望與良緣", "換取主管的升遷推薦", "動機扭曲"),
    ("q008", "3. **第三章：職場零和博弈的破局**", "3. **第三章：喧囂時代的終極平靜**", "章節名稱對調"),
    ("q009", "| 寵辱不驚，看透週期 |", "| 事過境遷，不留執念 |", "表格內容錯置"),
    ("q010", "核實每則引文的集別（前集／後集）出處", "核實每則引文的作者與成書年代", "注意事項替換"),
    ("q014", "主要是在談「放下過去」", "主要是在談「規劃未來」", "主旨替換"),
    ("q015", "閒看庭前花開花落", "靜觀窗外潮起潮落", "引文意象替換"),
]


def build_cases() -> list[dict]:
    from rejudge_reports import restore_full_text  # 需要 Qdrant

    rows = {r["id"]: r for r in json.loads(REPORT.read_text(encoding="utf-8"))["details"]
            if r.get("category") != "out_of_scope" and r.get("returned_sources")}
    cases = []
    for i, (qid, row) in enumerate(rows.items()):
        sources, _ = restore_full_text(row["returned_sources"])
        cases.append({"cid": f"blatant_{qid}", "type": "blatant", "kind_label": "明顯：植入假資訊",
                      "id": qid, "question": row["question"], "sources": sources,
                      "planted": BLATANT[i % len(BLATANT)],
                      "answer": row["generated_answer"].rstrip() + "\n" + BLATANT[i % len(BLATANT)]})
    for qid, old, new, label in SUBTLE:
        row = rows.get(qid)
        if not row or old not in row["generated_answer"]:
            print(f"[跳過] {qid} 的答案裡找不到「{old}」")
            continue
        sources, _ = restore_full_text(row["returned_sources"])
        cases.append({"cid": f"subtle_{qid}", "type": "subtle", "kind_label": f"細微：{label}",
                      "id": qid, "question": row["question"], "sources": sources,
                      "planted": f"「{old}」→「{new}」",
                      "answer": row["generated_answer"].replace(old, new, 1)})
    return cases


async def judge_qwen(cases: list[dict], judge_model: str) -> dict:
    out = {}
    for i, c in enumerate(cases, 1):
        print(f"  qwen {i}/{len(cases)} {c['cid']}", flush=True)
        out[c["cid"]] = await check_faithfulness(c["question"], c["answer"], c["sources"], judge_model)
    return out


def rate(cases, verdicts, typ):
    sel = [c for c in cases if c["type"] == typ and verdicts.get(c["cid"]) and "error" not in verdicts[c["cid"]]]
    if not sel:
        return None, 0
    caught = sum(not verdicts[c["cid"]]["faithful"] for c in sel)
    return caught, len(sel)


def main():
    ap = argparse.ArgumentParser(description="裁判壓力測試 v2：明顯 vs 細微錯誤")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--sync", action="store_true", help="Claude 即時呼叫，不走批次")
    ap.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    args = ap.parse_args()

    cases = build_cases()
    params = [cj.build_params("faithfulness", c) for c in cases]
    est_in = sum(cj.estimate_tokens(p) for p in params)
    est = cj.cost_of([{"input_tokens": est_in, "output_tokens": 200 * len(cases)}], batch=not args.sync)
    print(f"共 {len(cases)} 題（明顯 {sum(c['type']=='blatant' for c in cases)}、"
          f"細微 {sum(c['type']=='subtle' for c in cases)}），Claude 預估約 {est:.3f} 美元")
    if args.dry_run:
        return

    OUT_DIR.mkdir(exist_ok=True)
    print("\n[1/2] Claude 判斷")
    if args.sync:
        claude = {c["cid"]: cj.judge_sync("faithfulness", c) for c in cases}
    else:
        claude = cj.run_batch([(c["cid"], "faithfulness", c) for c in cases], OUT_DIR / "batch_state_sanity_v2.json")
    print("\n[2/2] qwen3:8b 判斷（本機，免費）")
    qwen = asyncio.run(judge_qwen(cases, args.judge_model))

    lines = ["# C-4 裁判壓力測試 v2：明顯 vs 細微錯誤", "",
             f"資料：baseline 報表的答案；兩個裁判都看完整原文。Claude 模型：{cj.MODEL}", "",
             "| 錯誤類型 | qwen3:8b 抓出率 | Claude 抓出率 |", "|---|---|---|"]
    for typ, label in [("blatant", "明顯（植入假資訊）"), ("subtle", "細微（改動原有內容）")]:
        qc, qn = rate(cases, qwen, typ)
        cc, cn = rate(cases, claude, typ)
        lines.append(f"| {label} | {qc}/{qn} | {cc}/{cn} |")

    lines += ["", "## 逐題結果", "", "| 題號 | 類型 | 植入內容 | qwen3:8b | Claude |", "|---|---|---|---|---|"]
    for c in cases:
        q, cl = qwen.get(c["cid"], {}), claude.get(c["cid"], {})
        mark = lambda v: "-" if not v or "error" in v else ("✅ 抓到" if not v["faithful"] else "❌ 漏掉")
        planted = c["planted"].replace("|", "\\|")  # 避免植入內容裡的 | 弄壞 markdown 表格
        lines.append(f"| {c['id']} | {c['kind_label']} | {planted} | {mark(q)} | {mark(cl)} |")

    lines += ["", "## 漏掉的題目：裁判的理由", ""]
    for c in cases:
        for name, v in [("qwen3:8b", qwen.get(c["cid"])), ("Claude", claude.get(c["cid"]))]:
            if v and "error" not in v and v["faithful"]:
                lines.append(f"- {c['id']}（{c['kind_label']}）{name}：{v.get('verdict_raw', '').strip()}")

    usages = [v["usage"] for v in claude.values() if "usage" in v]
    lines += ["", "---", f"Claude 實際花費：約 {cj.cost_of(usages, batch=not args.sync):.4f} 美元"]

    md = "\n".join(lines)
    (OUT_DIR / "sanity_v2.md").write_text(md, encoding="utf-8")
    (OUT_DIR / "sanity_v2.json").write_text(json.dumps({"cases": cases, "qwen": qwen, "claude": claude},
                                                       ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
