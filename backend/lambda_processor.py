"""
第二個 Lambda 的進入點。跟 api Lambda（main.py + FastAPI）是完全獨立的
兩個部署單位，這支不需要 HTTP 介面，不透過 Lambda Web Adapter，直接用
AWS 官方 Lambda Python base image 搭配這個 handler 函式運作。

觸發方式：被 documents.py 的 upload_document 用 InvocationType="Event"
非同步呼叫，收到的 event 長這樣：
{
    "doc_id": "...",
    "category_id": 1,
    "filename": "uuid.pdf",
    "original_name": "原始檔名.pdf",
    "s3_key": "uploads/uuid.pdf",
}
"""
import asyncio
import os

import boto3

import database
from services.processor import process_document

s3_client = boto3.client("s3")
S3_BUCKET = os.environ["S3_BUCKET_NAME"]


def handler(event, context):
    doc_id = event["doc_id"]
    category_id = event["category_id"]
    filename = event["filename"]
    original_name = event["original_name"]
    s3_key = event["s3_key"]

    database.update_document_status(doc_id, "processing")

    # Lambda 只有 /tmp 可以寫，處理完要記得清掉，避免同一個執行環境被
    # 後續請求重複使用時，/tmp 累積上一次沒清乾淨的檔案
    pdf_path = f"/tmp/{filename}"

    try:
        s3_client.download_file(S3_BUCKET, s3_key, pdf_path)

        # process_document 是 async function，Lambda handler 本身是同步的，
        # 用 asyncio.run 包起來跑，這是唯一需要跟本機版不一樣寫法的地方，
        # process_document 內部邏輯完全沒改
        chunk_count = asyncio.run(
            process_document(pdf_path, doc_id, category_id, filename, original_name)
        )

        database.update_document_status(doc_id, "done", chunk_count=chunk_count)
    except Exception as e:
        database.update_document_status(doc_id, "error", error_msg=str(e))
    finally:
        if os.path.exists(pdf_path):
            os.remove(pdf_path)

    return {"statusCode": 200}