"""
整頁原文讀取（從 routers/documents.py 搬出來）。

原本這段只給 GET /api/documents/{id}/pages/{n} 用；Phase B 的 Claude agent 也需要
「讀整頁原文」這個工具，抽成共用模組後兩邊呼叫同一份程式碼，行為保證一致。

檢索回來的 chunk 是 800 字的片段，表格或段落可能被切斷；
呼叫端發現資料不完整時，可以用 document_id + page_number 拿整頁原文補齊。
"""
import os

import fitz  # PyMuPDF

import database
from services.vector_store import get_chunks_by_document

RAG_ENV = os.getenv("RAG_ENV", "local")

if RAG_ENV == "local":
    # services/ 的上一層就是 backend/，跟 routers/documents.py 指到同一個 uploads 資料夾
    UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "..", "uploads")
else:
    import boto3
    from botocore.exceptions import ClientError
    s3_client = boto3.client("s3")
    S3_BUCKET = os.environ["S3_BUCKET_NAME"]


class PageNotFound(Exception):
    """文件或頁碼不存在，由呼叫端轉成 HTTP 404 或 agent 的工具錯誤訊息"""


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


async def get_page_content(doc_id: str, page_number: int) -> dict:
    """
    回傳 {document_id, original_name, page_number, total_pages, text, source}
    source = "pdf"（讀原始 PDF）或 "chunks_approx"（原始 PDF 不在，用段落拼回）
    找不到文件或頁碼時丟 PageNotFound
    """
    item = database.get_document(doc_id)
    if not item:
        raise PageNotFound("文件不存在")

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
                raise PageNotFound(f"頁碼超出範圍（這份文件共 {total} 頁）")
            text = doc[page_number - 1].get_text("text").strip()
        finally:
            doc.close()
        return {**base, "total_pages": total, "text": text, "source": "pdf"}

    # 原始 PDF 不在（例如換電腦時 uploads/ 沒一起搬）→ 用 Qdrant 的 chunk 拼回近似內容
    chunks = await get_chunks_by_document(doc_id)
    if not chunks:
        raise PageNotFound("找不到原始 PDF，Qdrant 裡也沒有這份文件的段落")
    text = _rebuild_page_from_chunks(chunks, page_number)
    if text is None:
        raise PageNotFound("這個頁碼沒有對應的段落")
    return {**base, "total_pages": None, "text": text, "source": "chunks_approx"}
