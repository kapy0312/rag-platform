"""
檢索管線（只檢索、不生成）。

原本這段邏輯直接寫在 routers/query.py 裡，跟 qwen3 生成綁在一起，
外部（MCP Server、Claude agent）想「只拿段落、不要答案」就沒辦法。
抽出來之後 /api/query 跟 /api/search 共用同一份程式碼，
保證網頁版問答、MCP、agent 三邊拿到的段落是同一套檢索結果。

流程：(可選)query rewrite → dense 檢索 + BM25 檢索 → RRF 融合 → (可選)rerank 精排
"""
import os
from typing import Optional

from services.embedding import get_dense_embedding, bm25_scores, reciprocal_rank_fusion
from services.vector_store import search_dense, get_bm25_index
from services.llm import rewrite_query

# rerank 只在本機開：reranker 模型約 2GB、靠 FlagEmbedding 本機載入，
# 雲端 Lambda 沒裝這個套件（塞進去冷啟動太慢、映像檔太大）。
# 不能在檔案開頭 import reranker，否則雲端一載入這支模組就整個後端起不來
RAG_ENV = os.getenv("RAG_ENV", "local")
RERANK_AVAILABLE = RAG_ENV != "cloud"


class EmptyCategoryError(Exception):
    """該分類底下沒有任何 chunk（還沒上傳文件），由呼叫端轉成 HTTP 400"""


async def retrieve(
    question: str,
    category_id: Optional[int] = None,
    top_k: int = 5,
    use_rewrite: bool = False,
    use_rerank: bool = False,
) -> dict:
    """
    回傳 {"search_text": 實際拿去檢索的句子, "chunks": [chunk, ...]}
    每個 chunk 是 Qdrant payload 再加上 chunk_id，欄位有：
    chunk_id / document_id / category_id / chunk_index / page_number /
    text（完整原文）/ filename / original_name
    """
    if use_rerank and not RERANK_AVAILABLE:
        print("[rerank] 雲端環境沒有 reranker，這次改用 RRF 排序結果")
        use_rerank = False

    search_text = question
    if use_rewrite:
        search_text = await rewrite_query(question)
        print(f"[rewrite] 原問題：{question} → 改寫後：{search_text}")

    # 1. Dense embedding（改寫後的句子同時餵給 dense 跟 BM25 兩條路）
    query_vector = await get_dense_embedding(search_text)

    # 2. Dense search（開 rerank 時撈更大候選集給精排挑，關閉時照舊撈 10）
    recall_k = 30 if use_rerank else 10
    dense_results = await search_dense(query_vector, top_k=recall_k, category_id=category_id)
    dense_ids = [str(r.id) for r in dense_results]
    dense_map = {str(r.id): r.payload for r in dense_results}

    # 3. BM25 sparse search（走快取，不再每次查詢都重建索引）
    bm25, all_chunks = await get_bm25_index(category_id)
    if not all_chunks:
        raise EmptyCategoryError("該類別尚無文件，請先上傳 PDF")

    top_bm25_indices = bm25_scores(bm25, search_text, n=recall_k)
    sparse_ids = [all_chunks[i]["id"] for i in top_bm25_indices]
    sparse_map = {all_chunks[i]["id"]: all_chunks[i]
                  ["payload"] for i in top_bm25_indices}

    # 4. RRF fusion
    fused_ids = reciprocal_rank_fusion(dense_ids, sparse_ids)
    merged_map = {**sparse_map, **dense_map}

    # 5. 精排關閉：RRF 排序直接截斷取 top_k；精排開啟：留 30 筆候選給 rerank 重新排序
    #    {**payload, "chunk_id": id} 是複製一份新的 dict，不會改到 BM25 快取裡的原始 payload
    candidate_size = 30 if use_rerank else top_k
    candidate_ids = fused_ids[:candidate_size]
    candidates = [{**merged_map[id], "chunk_id": id}
                  for id in candidate_ids if id in merged_map]

    if use_rerank:
        # 延遲載入：只有真的要 rerank 時才 import FlagEmbedding
        from services.reranker import rerank
        # rerank 用「原問題」而不是改寫後的句子，跟重構前的行為一致
        top_chunks = rerank(question, candidates, top_k=top_k)
        rrf_order = [
            f"{c['original_name']} p.{c['page_number']}" for c in candidates[:top_k]]
        rerank_order = [
            f"{c['original_name']} p.{c['page_number']}" for c in top_chunks]
        print(f"[rerank] RRF 前 {top_k}：{rrf_order}")
        print(f"[rerank] rerank 後前 {top_k}：{rerank_order}")
    else:
        top_chunks = candidates

    # log dense scores
    print("\n=== Dense Search Scores ===")
    for r in dense_results:
        p = r.payload
        print(
            f"  [{r.score:.4f}] {p['original_name']} p.{p['page_number']} chunk{p['chunk_index']}")
    print(f"=== Top {top_k} after RRF/rerank ===")
    for i, c in enumerate(top_chunks):
        print(f"  [{i+1}] {c['original_name']} p.{c['page_number']}")

    return {"search_text": search_text, "chunks": top_chunks}
