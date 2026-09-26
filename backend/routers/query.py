from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from models import QueryRequest
from services.embedding import get_dense_embedding, bm25_scores, reciprocal_rank_fusion
from services.vector_store import search_dense, get_bm25_index
from services.reranker import rerank
from services.llm import stream_llm, rewrite_query
import json

router = APIRouter(prefix="/api/query", tags=["query"])


@router.post("")
async def query(body: QueryRequest):
    search_text = body.question
    if body.use_rewrite:
        search_text = await rewrite_query(body.question)
        print(f"[rewrite] 原問題：{body.question} → 改寫後：{search_text}")

    # 1. Dense embedding（改寫後的句子同時餵給 dense 跟 BM25 兩條路）
    query_vector = await get_dense_embedding(search_text)

    # 2. Dense search（開 rerank 時撈更大候選集給精排挑，關閉時照舊撈 10）
    recall_k = 30 if body.use_rerank else 10
    dense_results = await search_dense(query_vector, top_k=recall_k, category_id=body.category_id)
    dense_ids = [str(r.id) for r in dense_results]
    dense_map = {str(r.id): r.payload for r in dense_results}

    # 3. BM25 sparse search（走快取，不再每次查詢都重建索引）
    bm25, all_chunks = await get_bm25_index(body.category_id)
    if not all_chunks:
        raise HTTPException(status_code=400, detail="該類別尚無文件，請先上傳 PDF")

    top_bm25_indices = bm25_scores(bm25, search_text, n=recall_k)
    sparse_ids = [all_chunks[i]["id"] for i in top_bm25_indices]
    sparse_map = {all_chunks[i]["id"]: all_chunks[i]
                  ["payload"] for i in top_bm25_indices}

    # 4. RRF fusion
    fused_ids = reciprocal_rank_fusion(dense_ids, sparse_ids)
    merged_map = {**sparse_map, **dense_map}

    # 5. 精排關閉：RRF 排序直接截斷取 top_k；精排開啟：留 30 筆候選給 rerank 重新排序
    candidate_size = 30 if body.use_rerank else body.top_k
    candidate_ids = fused_ids[:candidate_size]
    candidates = [merged_map[id] for id in candidate_ids if id in merged_map]

    if body.use_rerank:
        top_chunks = rerank(body.question, candidates, top_k=body.top_k)
        rrf_order = [f"{c['original_name']} p.{c['page_number']}" for c in candidates[:body.top_k]]
        rerank_order = [f"{c['original_name']} p.{c['page_number']}" for c in top_chunks]
        print(f"[rerank] RRF 前 {body.top_k}：{rrf_order}")
        print(f"[rerank] rerank 後前 {body.top_k}：{rerank_order}")
    else:
        top_chunks = candidates

    # log dense scores
    print("\n=== Dense Search Scores ===")
    for r in dense_results:
        p = r.payload
        print(f"  [{r.score:.4f}] {p['original_name']} p.{p['page_number']} chunk{p['chunk_index']}")
    print(f"=== Top {body.top_k} after RRF/rerank ===")
    for i, c in enumerate(top_chunks):
        print(f"  [{i+1}] {c['original_name']} p.{c['page_number']}")

    # 6. SSE streaming
    sources = [
        {
            "filename": c["filename"],
            "original_name": c["original_name"],
            "page_number": c["page_number"],
            "snippet": c["text"][:120],
        }
        for c in top_chunks
    ]

    async def event_stream():
        yield f"event: sources\ndata: {json.dumps(sources, ensure_ascii=False)}\n\n"
        async for token in stream_llm(body.question, top_chunks):
            yield f"event: token\ndata: {json.dumps(token, ensure_ascii=False)}\n\n"
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")