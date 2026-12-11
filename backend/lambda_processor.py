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
import traceback

import boto3

import database
from services.processor import process_document

s3_client = boto3.client("s3")
S3_BUCKET = os.environ["S3_BUCKET_NAME"]

# 常駐事件迴圈：整個執行環境只建一次，暖啟動的每個請求都用同一個。
# 舊寫法每次 asyncio.run() 會建一個新迴圈、用完就關掉，但 vector_store 的
# AsyncQdrantClient、litellm 這類「模組層級建立、內部有連線池或快取」的物件會留在
# 執行環境裡，下一個請求拿到的是綁在已關閉迴圈上的舊東西 -> Event loop is closed
_loop = asyncio.new_event_loop()
asyncio.set_event_loop(_loop)


def handler(event, context):
    doc_id = event["doc_id"]
    category_id = event["category_id"]
    filename = event["filename"]
    original_name = event["original_name"]
    s3_key = event["s3_key"]

    # 防重複執行：只處理還在 pending 的文件。AWS 非同步呼叫失敗會自動重送事件，
    # 上次如果是 OOM 被砍（except 接不到），狀態會停在 processing；不擋的話
    # 同一份有問題的檔案會被重跑、重複燒錢。已刪除的文件（None）也直接略過
    doc = database.get_document(doc_id)
    if doc is None or doc.get("status") != "pending":
        status = doc.get("status") if doc else "已刪除"
        print(f"[processor] 略過 {doc_id}：狀態是 {status}，不是 pending")
        if doc is not None and status == "processing":
            database.update_document_status(
                doc_id, "error", error_msg="上次處理中途中斷（可能是記憶體不足或逾時），請刪除後重新上傳")
        return {"statusCode": 200}

    database.update_document_status(doc_id, "processing")

    # Lambda 只有 /tmp 可以寫，處理完要記得清掉，避免同一個執行環境被
    # 後續請求重複使用時，/tmp 累積上一次沒清乾淨的檔案
    pdf_path = f"/tmp/{filename}"

    try:
        s3_client.download_file(S3_BUCKET, s3_key, pdf_path)

        # process_document 是 async function，Lambda handler 本身是同步的，
        # 交給上面的常駐迴圈跑（不要用 asyncio.run，原因見 _loop 的註解），
        # process_document 內部邏輯完全沒改
        chunk_count = _loop.run_until_complete(
            process_document(pdf_path, doc_id, category_id, filename, original_name)
        )

        database.update_document_status(doc_id, "done", chunk_count=chunk_count)
    except Exception as e:
        traceback.print_exc()  # 完整錯誤堆疊寫進 CloudWatch，DynamoDB 只存一行訊息不夠查問題
        database.update_document_status(doc_id, "error", error_msg=str(e) or type(e).__name__)
    finally:
        if os.path.exists(pdf_path):
            os.remove(pdf_path)

    return {"statusCode": 200}