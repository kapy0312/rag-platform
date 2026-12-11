import fitz  # PyMuPDF
import os
import uuid
import asyncio
from typing import List
from services.embedding import get_dense_embeddings_batch
from services.vector_store import upsert_chunks
from services.ocr import needs_ocr, ocr_pages

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# 每份 PDF 最多幾頁。雲端預設 200（公開網站防止超大檔拖垮 Lambda），本機預設 0 = 不限制
RAG_ENV = os.getenv("RAG_ENV", "local")
MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "200" if RAG_ENV == "cloud" else "0"))


def extract_text_by_page(pdf_path: str) -> List[dict]:
    """
    回傳每一頁 [{page_number, text, needs_ocr}]。
    needs_ocr=True 代表這頁幾乎讀不到文字、但頁面上有圖片，判定是掃描頁。
    舊版會直接略過沒文字的頁，混合型 PDF 的掃描頁因此悄悄消失；現在改成標記起來交給 OCR。
    """
    doc = fitz.open(pdf_path)
    if MAX_PDF_PAGES > 0 and doc.page_count > MAX_PDF_PAGES:
        total = doc.page_count
        doc.close()
        raise ValueError(f"PDF 共 {total} 頁，超過每份 {MAX_PDF_PAGES} 頁上限")
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text("text").strip()
        pages.append({
            "page_number": i + 1,
            "text": text,
            "needs_ocr": needs_ocr(page, text),
        })
    doc.close()
    return pages


def sliding_window_chunks(pages: List[dict]) -> List[dict]:
    """
    把所有 page 文字串接後做 sliding window chunking，
    同時保留來源 page_number（取 chunk 起始位置對應的 page）
    """
    # 建立 (cumulative_char_index, page_number) 映射
    full_text = ""
    page_boundaries = []  # (start_char, page_number)
    for p in pages:
        page_boundaries.append((len(full_text), p["page_number"]))
        full_text += p["text"] + "\n"

    def char_to_page(char_idx: int) -> int:
        page_num = 1
        for start, pn in page_boundaries:
            if char_idx >= start:
                page_num = pn
            else:
                break
        return page_num

    chunks = []
    start = 0
    chunk_index = 0
    while start < len(full_text):
        end = min(start + CHUNK_SIZE, len(full_text))
        text = full_text[start:end].strip()
        if text:
            chunks.append({
                "chunk_index": chunk_index,
                "page_number": char_to_page(start),
                "text": text,
            })
            chunk_index += 1
        start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


async def process_document(
    pdf_path: str,
    document_id: str,
    category_id: int,
    filename: str,
    original_name: str,
) -> int:
    """
    完整 pipeline：解析 → chunking → embedding → 寫入 Qdrant
    回傳 chunk 數量
    """
    pages = extract_text_by_page(pdf_path)

    # 掃描頁交給 OCR，拿回的文字放回原本的頁碼，後面切段流程完全不變
    scan_pages = [p["page_number"] for p in pages if p["needs_ocr"]]
    if scan_pages:
        print(f"[processor] {original_name}：{len(scan_pages)} 頁需要 OCR")
        ocr_texts = await ocr_pages(pdf_path, scan_pages)
        for p in pages:
            ocr_text = ocr_texts.get(p["page_number"], "")
            # OCR 結果比原本抽到的少（例如辨識失敗回空字串），就保留原本的文字
            if len(ocr_text) > len(p["text"]):
                p["text"] = ocr_text

    pages = [p for p in pages if p["text"]]
    if not pages:
        raise ValueError("PDF 無可解析文字（OCR 後仍沒有文字）")

    chunks = sliding_window_chunks(pages)
    if not chunks:
        raise ValueError("chunking 結果為空")

    # 批次 embedding（每批 16 個避免 OOM）
    BATCH = 16
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i:i + BATCH]
        texts = [c["text"] for c in batch]
        embeddings = await get_dense_embeddings_batch(texts)
        for j, emb in enumerate(embeddings):
            chunks[i + j]["embedding"] = emb

    await upsert_chunks(
        document_id=document_id,
        category_id=category_id,
        chunks=chunks,
        filename=filename,
        original_name=original_name,
    )

    return len(chunks)
