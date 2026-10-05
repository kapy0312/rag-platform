"""
Phase 0 驗證腳本：確認 /api/search、整頁 API、/api/query 三支都正常。
前提：uvicorn 已在 127.0.0.1:8000 啟動。

用法（在 backend/eval/ 底下執行）：
    python verify_phase0.py
"""
import json
import sys

import httpx

BASE = "http://127.0.0.1:8000"
CATEGORY_KEYWORD = "菜根譚"
QUESTION = "第三章怎麼面對搶功勞"


def main():
    # 1. 用名稱找出菜根譚的分類 id
    cats = httpx.get(f"{BASE}/api/categories", timeout=10).json()
    matches = [c for c in cats if CATEGORY_KEYWORD in c["name"]]
    if len(matches) != 1:
        sys.exit(f"[失敗] 找不到唯一的「{CATEGORY_KEYWORD}」分類，目前分類：{[c['name'] for c in cats]}")
    cat_id = matches[0]["id"]
    print(f"[1] 分類 id = {cat_id}")

    # 2. /api/search：應該回傳完整原文（長度遠大於 120 字）
    r = httpx.post(f"{BASE}/api/search", json={"question": QUESTION, "category_id": cat_id}, timeout=60)
    r.raise_for_status()
    chunks = r.json()["chunks"]
    print(f"\n[2] /api/search 回傳 {len(chunks)} 段")
    for i, c in enumerate(chunks, 1):
        print(f"    {i}. 第 {c['page_number']} 頁，{len(c['text'])} 字：{c['text'][:40]!r}")
    lengths_ok = any(len(c["text"]) > 120 for c in chunks)
    print("    → 通過：有超過 120 字的完整段落" if lengths_ok else "    → 異常：全部 ≤120 字，檢查 search.py 是否有覆蓋到")

    # 3. 整頁 API：source 應該是 pdf（是 chunks_approx 代表 uploads/ 裡沒有 PDF）
    doc_id = chunks[0]["document_id"]
    r = httpx.get(f"{BASE}/api/documents/{doc_id}/pages/1", timeout=30)
    r.raise_for_status()
    page = r.json()
    print(f"\n[3] 整頁 API：source={page['source']}，總頁數={page['total_pages']}，第 1 頁 {len(page['text'])} 字")
    print(f"    開頭：{page['text'][:60]!r}")
    if page["source"] == "pdf":
        print("    → 通過：讀到原始 PDF")
    else:
        print("    → 注意：讀不到 PDF，用 chunk 拼的近似內容。確認 backend/uploads/ 有沒有搬過來")

    # 4. /api/query：確認原本的問答流程沒被改壞，sources 多了 text 欄位
    sources, answer = [], []
    event = ""
    with httpx.stream("POST", f"{BASE}/api/query",
                      json={"question": QUESTION, "category_id": cat_id}, timeout=180) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data = json.loads(line[5:].strip())
                if event == "sources":
                    sources = data
                elif event == "token":
                    answer.append(data)
    has_text = all(s.get("text") for s in sources)
    print(f"\n[4] /api/query：{len(sources)} 個來源，sources 含完整 text：{has_text}")
    print(f"    回答開頭：{''.join(answer)[:150]!r}")
    print("    → 通過" if sources and answer and has_text else "    → 異常：檢查 uvicorn 視窗的錯誤訊息")


if __name__ == "__main__":
    main()