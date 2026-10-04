from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from models import QueryRequest
from services.retrieval import retrieve, EmptyCategoryError
from services.llm import stream_llm
import json

router = APIRouter(prefix="/api/query", tags=["query"])


@router.post("")
async def query(body: QueryRequest):
    # 1~5. 檢索（rewrite / dense / BM25 / RRF / rerank）全部交給 services/retrieval.py，
    #      跟 /api/search 共用同一份邏輯
    try:
        result = await retrieve(
            body.question,
            category_id=body.category_id,
            top_k=body.top_k,
            use_rewrite=body.use_rewrite,
            use_rerank=body.use_rerank,
        )
    except EmptyCategoryError as e:
        raise HTTPException(status_code=400, detail=str(e))

    top_chunks = result["chunks"]

    # 6. SSE streaming
    # snippet：給前端顯示預覽用（維持原本的 120 字）
    # text：完整原文，給 run_eval.py 的裁判用——舊版裁判只拿得到 snippet，
    #       導致答案裡出自第 121 字之後的內容全部被誤判成「編造」
    # 前端只讀自己認得的欄位，多出來的欄位不影響畫面
    sources = [
        {
            "filename": c["filename"],
            "original_name": c["original_name"],
            "page_number": c["page_number"],
            "snippet": c["text"][:120],
            "text": c["text"],
            "document_id": c["document_id"],
            "chunk_index": c["chunk_index"],
        }
        for c in top_chunks
    ]

    async def event_stream():
        yield f"event: sources\ndata: {json.dumps(sources, ensure_ascii=False)}\n\n"
        async for token in stream_llm(body.question, top_chunks):
            yield f"event: token\ndata: {json.dumps(token, ensure_ascii=False)}\n\n"
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
