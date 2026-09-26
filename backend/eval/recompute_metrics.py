"""
回溯重算舊報表的三項指標，不需要重新打任何 API、不需要重跑評估：
1. source_hit 的型別 bug 修正（expected page_number 是 "15, 32" 這種字串時的比對）
2. MRR（Mean Reciprocal Rank）
3. Context Precision 改成 RAGAS 標準的 rank-aware 版本

用法：
    python recompute_metrics.py eval_testset_zen.json eval_report_local_norerank.json eval_report_local_rerank.json

會在每份報表旁邊各自產生一份 *_recomputed.json，原始報表不會被覆蓋或修改。
"""
import json
import sys
from pathlib import Path


def _parse_expected_pages(expected: dict) -> set[int] | None:
    if not expected:
        return None
    page = expected.get("page_number")
    if page is None:
        return None
    if isinstance(page, str):
        try:
            return {int(p.strip()) for p in page.split(",")}
        except ValueError:
            return None  # 描述性文字（如「分散於第 7-84 頁」），無法比對
    return {page}


def recompute_source_hit(expected, returned_sources) -> bool | None:
    pages = _parse_expected_pages(expected)
    if pages is None:
        return None
    for s in returned_sources:
        if s.get("original_name") == expected.get("filename") and s.get("page_number") in pages:
            return True
    return False


def recompute_mrr(expected, returned_sources) -> float | None:
    pages = _parse_expected_pages(expected)
    if pages is None:
        return None
    for rank, s in enumerate(returned_sources, start=1):
        if s.get("original_name") == expected.get("filename") and s.get("page_number") in pages:
            return 1.0 / rank
    return 0.0


def recompute_context_precision(per_chunk: list[dict]) -> float:
    relevant_so_far = 0
    weighted_sum = 0.0
    for k, chunk in enumerate(per_chunk, start=1):
        if chunk["relevant"]:
            relevant_so_far += 1
            weighted_sum += relevant_so_far / k
    return weighted_sum / relevant_so_far if relevant_so_far else 0.0


def process_report(cases_by_id: dict, report_path: Path):
    data = json.loads(report_path.read_text(encoding="utf-8"))
    details = data["details"]

    for row in details:
        case = cases_by_id.get(row["id"])
        expected = case.get("expected_source") if case else None
        returned = row.get("returned_sources")

        if returned is not None:
            row["source_hit"] = recompute_source_hit(expected, returned)
            row["mrr"] = recompute_mrr(expected, returned)

        if row.get("context_precision"):
            per_chunk = row["context_precision"]["per_chunk"]
            row["context_precision"]["context_precision_flat"] = row["context_precision"]["context_precision"]
            row["context_precision"]["context_precision"] = recompute_context_precision(per_chunk)

    def avg(key, nested=None):
        vals = []
        for r in details:
            v = r.get(key)
            if nested and isinstance(v, dict):
                v = v.get(nested)
            if v is not None:
                vals.append(v)
        return sum(vals) / len(vals) if vals else None

    def rate(key):
        vals = [r[key] for r in details if r.get(key) is not None]
        return sum(1 for v in vals if v) / len(vals) if vals else None

    data["summary"]["source_hit_rate"] = rate("source_hit")
    data["summary"]["avg_mrr"] = avg("mrr")
    data["summary"]["avg_context_precision"] = avg("context_precision", "context_precision")
    data["summary"]["avg_context_precision_flat"] = avg("context_precision", "context_precision_flat")

    out_path = report_path.with_name(report_path.stem + "_recomputed.json")
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{report_path.name} → {out_path.name}")
    print(f"  source_hit_rate: {data['summary']['source_hit_rate']}")
    print(f"  avg_mrr: {data['summary']['avg_mrr']}")
    print(f"  avg_context_precision (rank-aware): {data['summary']['avg_context_precision']}")
    print(f"  avg_context_precision (flat, 舊版): {data['summary']['avg_context_precision_flat']}")


if __name__ == "__main__":
    testset_path = Path(sys.argv[1])
    cases_by_id = {c["id"]: c for c in json.loads(testset_path.read_text(encoding="utf-8"))["test_cases"]}

    for report_arg in sys.argv[2:]:
        process_report(cases_by_id, Path(report_arg))