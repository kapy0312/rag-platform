"""
只檢索、不生成的 API。

給 MCP Server（Claude Desktop）跟 Claude agent 用：它們只需要「找到哪些段落」，
答案由 Claude 自己寫，不需要等本地 qwen3 生成。
回傳完整原文（不是 120 字預覽），外部 LLM 才有足夠的資料可以根據。
"""
from fastapi import APIRouter, HTTPException
from models import QueryRequest
from services.retrieval import retrieve, EmptyCategoryError

router = APIRouter(prefix="/api/search", tags=["search"])

MAX_TOP_K = 20  # 上限：避免外部呼叫一次要太多段落，塞爆呼叫端 LLM 的 context


@router.post("")
async def search(body: QueryRequest):
    if not 1 <= body.top_k <= MAX_TOP_K:
        raise HTTPException(status_code=400, detail=f"top_k 必須介於 1 到 {MAX_TOP_K}")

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

    return {
        "question": body.question,
        "search_text": result["search_text"],
        "chunks": [
            {
                "chunk_id": c["chunk_id"],
                "document_id": c["document_id"],
                "original_name": c["original_name"],
                "page_number": c["page_number"],
                "chunk_index": c["chunk_index"],
                "text": c["text"],
            }
            for c in result["chunks"]
        ],
    }
