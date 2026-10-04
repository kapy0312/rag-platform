import json
import os
import uuid

import fitz  # PyMuPDF
from fastapi import APIRouter, HTTPException, UploadFile, File, Form, BackgroundTasks
from models import DocumentOut
from services.processor import process_document
from services.vector_store import delete_by_document_id, get_chunks_by_document
import database

router = APIRouter(prefix="/api/documents", tags=["documents"])

# ============================================================
# 本地端／雲端切換：跟其他服務模組共用同一個 RAG_ENV
#   RAG_ENV=local（預設）-> 存本機磁碟 + FastAPI BackgroundTasks 背景處理
#   RAG_ENV=cloud         -> 存 S3 + 非同步呼叫 processor Lambda 背景處理
#   （Lambda 每次請求可能是全新執行環境，且 HTTP 回應送出後背景任務可能被
#   凍結，BackgroundTasks 跟本機磁碟寫入在 Lambda 上都不可靠，所以雲端路徑
#   改成「馬上回應 + 交給另一個獨立 Lambda 非同步處理」）
# ============================================================
RAG_ENV = os.getenv("RAG_ENV", "local")

if RAG_ENV == "local":
    import aiofiles
    UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "..", "uploads")
    os.makedirs(UPLOAD_DIR, exist_ok=True)
else:
    import boto3
    from botocore.exceptions import ClientError
    s3_client = boto3.client("s3")
    lambda_client = boto3.client("lambda")
    S3_BUCKET = os.environ["S3_BUCKET_NAME"]
    PROCESSOR_LAMBDA_NAME = os.environ["PROCESSOR_LAMBDA_NAME"]


async def _run_processing_local(pdf_path, doc_id, category_id, filename, original_name):
    """RAG_ENV=local 專用：跟原本一模一樣的背景處理邏輯"""
    database.update_document_status(doc_id, "processing")
    try:
        chunk_count = await process_document(pdf_path, doc_id, category_id, filename, original_name)
        database.update_document_status(doc_id, "done", chunk_count=chunk_count)
    except Exception as e:
        database.update_document_status(doc_id, "error", error_msg=str(e))


@router.get("", response_model=list[DocumentOut])
async def list_documents(category_id: int):
    return database.list_documents(category_id)


@router.post("/upload", response_model=DocumentOut, status_code=201)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    category_id: int = Form(...),
):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="只接受 PDF 檔案")

    if database.get_category(category_id) is None:
        raise HTTPException(status_code=404, detail="類別不存在")

    doc_id = str(uuid.uuid4())
    filename = f"{doc_id}.pdf"
    content = await file.read()

    item = database.create_document(doc_id, category_id, filename, file.filename)

    if RAG_ENV == "cloud":
        s3_key = f"uploads/{filename}"
        s3_client.put_object(Bucket=S3_BUCKET, Key=s3_key, Body=content)

        # InvocationType="Event" = 非同步呼叫，丟出去就馬上返回，
        # 不等 processor Lambda 處理完成，跟原本 BackgroundTasks「不等待」的
        # 語意一致，只是換成兩個獨立 Lambda 之間的呼叫
        lambda_client.invoke(
            FunctionName=PROCESSOR_LAMBDA_NAME,
            InvocationType="Event",
            Payload=json.dumps({
                "doc_id": doc_id,
                "category_id": category_id,
                "filename": filename,
                "original_name": file.filename,
                "s3_key": s3_key,
            }),
        )
    else:
        pdf_path = os.path.join(UPLOAD_DIR, filename)
        async with aiofiles.open(pdf_path, "wb") as f:
            await f.write(content)

        background_tasks.add_task(
            _run_processing_local, pdf_path, doc_id, category_id, filename, file.filename
        )

    return item


@router.get("/{doc_id}/status")
async def get_status(doc_id: str):
    item = database.get_document(doc_id)
    if not item:
        raise HTTPException(status_code=404, detail="文件不存在")
    return {
        "id": item["id"],
        "status": item["status"],
        "chunk_count": item["chunk_count"],
        "error_msg": item.get("error_msg"),
    }


@router.delete("/{doc_id}", status_code=204)
async def delete_document(doc_id: str):
    item = database.get_document(doc_id)
    if not item:
        raise HTTPException(status_code=404, detail="文件不存在")

    await delete_by_document_id(doc_id)

    if RAG_ENV == "cloud":
        s3_key = f"uploads/{item['filename']}"
        s3_client.delete_object(Bucket=S3_BUCKET, Key=s3_key)
    else:
        pdf_path = os.path.join(UPLOAD_DIR, item["filename"])
        if os.path.exists(pdf_path):
            os.remove(pdf_path)

    database.delete_document(doc_id)


# ============================================================
# 整頁原文：給 MCP / agent 的 get_page 工具用
# 檢索回來的 chunk 是 800 字的片段，表格或段落可能被切斷；
# 呼叫端發現資料不完整時，可以用 document_id + page_number 拿整頁原文補齊
# ============================================================
def _load_pdf_bytes(filename: str) -> bytes | None:
    """讀原始 PDF；檔案不存在回傳 None（交給備援路徑處理）"""
    if RAG_ENV == "cloud":
        try:
            obj = s3_client.get_object(Bucket=S3_BUCKET, Key=f"uploads/{filename}")
            return obj["Body"].read()
        except ClientError as e:
            if e.response["Error"]["Code"] in ("NoSuchKey", "404"):
                return None
            raise
    pdf_path = os.path.join(UPLOAD_DIR, filename)
    if not os.path.exists(pdf_path):
        return None
    with open(pdf_path, "rb") as f:
        return f.read()


def _merge_overlapping(texts: list[str]) -> str:
    """相鄰 chunk 之間有 150 字重疊（processor.py 的 CHUNK_OVERLAP），串接時把重疊段去掉"""
    merged = texts[0]
    for t in texts[1:]:
        overlap = 0
        for k in range(min(len(merged), len(t), 200), 20, -1):
            if merged.endswith(t[:k]):
                overlap = k
                break
        merged += t[overlap:] if overlap else "\n" + t
    return merged


def _rebuild_page_from_chunks(chunks: list[dict], page_number: int) -> str | None:
    """
    備援路徑：原始 PDF 不在時，用 Qdrant 裡的 chunk 拼回這一頁（近似值）。
    chunk 的 page_number 記的是「起始位置所在頁」，所以除了 page_number == 這頁的 chunk，
    前一個 chunk 的尾巴也可能落在這頁，一起帶上；結果可能混到前後頁的少量文字。
    """
    idx = [i for i, c in enumerate(chunks) if c["page_number"] == page_number]
    if not idx:
        # 這頁太短，整頁都落在前一頁開頭的 chunk 裡
        before = [i for i, c in enumerate(chunks) if c["page_number"] < page_number]
        after = [i for i, c in enumerate(chunks) if c["page_number"] > page_number]
        if not before or not after:
            return None
        idx = [before[-1]]
    elif idx[0] > 0:
        idx = [idx[0] - 1] + idx
    return _merge_overlapping([chunks[i]["text"] for i in idx])


@router.get("/{doc_id}/pages/{page_number}")
async def get_page(doc_id: str, page_number: int):
    item = database.get_document(doc_id)
    if not item:
        raise HTTPException(status_code=404, detail="文件不存在")

    base = {
        "document_id": doc_id,
        "original_name": item["original_name"],
        "page_number": page_number,
    }

    pdf_bytes = _load_pdf_bytes(item["filename"])
    if pdf_bytes is not None:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        try:
            total = doc.page_count
            if not 1 <= page_number <= total:
                raise HTTPException(status_code=404, detail=f"頁碼超出範圍（這份文件共 {total} 頁）")
            text = doc[page_number - 1].get_text("text").strip()
        finally:
            doc.close()
        return {**base, "total_pages": total, "text": text, "source": "pdf"}

    # 原始 PDF 不在（例如換電腦時 uploads/ 沒一起搬）→ 用 Qdrant 的 chunk 拼回近似內容
    chunks = await get_chunks_by_document(doc_id)
    if not chunks:
        raise HTTPException(status_code=404, detail="找不到原始 PDF，Qdrant 裡也沒有這份文件的段落")
    text = _rebuild_page_from_chunks(chunks, page_number)
    if text is None:
        raise HTTPException(status_code=404, detail="這個頁碼沒有對應的段落")
    return {**base, "total_pages": None, "text": text, "source": "chunks_approx"}
