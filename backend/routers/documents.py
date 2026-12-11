import json
import os
import uuid

from fastapi import APIRouter, HTTPException, UploadFile, File, Form, BackgroundTasks, Depends
from models import DocumentOut
from services.processor import process_document
from services.vector_store import delete_by_document_id
from services.pages import get_page_content, PageNotFound
from services.auth import require_admin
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

# 單檔上傳上限（MB）。雲端預設 5MB：Lambda Function URL 本身最多只收 6MB，
# 先在程式裡講清楚，超過回 413 而不是莫名失敗；本機預設 0 = 不限制
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "5" if RAG_ENV == "cloud" else "0"))


def remove_stored_file(filename: str) -> None:
    """刪掉上傳的原始 PDF（雲端 S3、本機 uploads/），刪文件跟刪分類共用"""
    if RAG_ENV == "cloud":
        s3_client.delete_object(Bucket=S3_BUCKET, Key=f"uploads/{filename}")
    else:
        pdf_path = os.path.join(UPLOAD_DIR, filename)
        if os.path.exists(pdf_path):
            os.remove(pdf_path)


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


@router.post("/upload", response_model=DocumentOut, status_code=201,
             dependencies=[Depends(require_admin)])
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    category_id: int = Form(...),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="只接受 PDF 檔案")

    if database.get_category(category_id) is None:
        raise HTTPException(status_code=404, detail="類別不存在")

    content = await file.read()
    if MAX_UPLOAD_MB > 0 and len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"檔案超過 {MAX_UPLOAD_MB:g}MB 上限")
    # 副檔名可以亂取，真正的 PDF 檔頭一定是 %PDF-（空檔、改副檔名的圖片都會在這裡被擋）
    if not content.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="檔案內容不是有效的 PDF")

    doc_id = str(uuid.uuid4())
    filename = f"{doc_id}.pdf"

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


@router.delete("/{doc_id}", status_code=204, dependencies=[Depends(require_admin)])
async def delete_document(doc_id: str):
    item = database.get_document(doc_id)
    if not item:
        raise HTTPException(status_code=404, detail="文件不存在")

    await delete_by_document_id(doc_id)
    remove_stored_file(item["filename"])
    database.delete_document(doc_id)

# ============================================================
# 整頁原文：給 MCP / agent 的 get_page 工具用
# 實際讀取邏輯在 services/pages.py（Phase B 抽出來給 Claude agent 共用），
# 這裡只負責把「找不到」轉成 HTTP 404
# ============================================================
@router.get("/{doc_id}/pages/{page_number}")
async def get_page(doc_id: str, page_number: int):
    try:
        return await get_page_content(doc_id, page_number)
    except PageNotFound as e:
        raise HTTPException(status_code=404, detail=str(e))