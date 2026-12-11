"""
掃描頁 OCR：PDF 裡讀不到文字層的頁面，轉成圖片後交給 OCR 辨識，拿回文字。

本地端／雲端切換，跟其他服務模組共用 RAG_ENV：
  RAG_ENV=local（預設）-> 呼叫本機 OCR 服務（ocr_service/，PaddleOCR-VL），位址由 OCR_URL 設定
                           例如 OCR_URL=http://localhost:3010；沒設定就不做 OCR
  RAG_ENV=cloud         -> 呼叫 Gemini 2.5 Flash-Lite 看圖轉文字（透過 LiteLLM）
                           Lambda 沒有 GPU 跑不動 PaddleOCR，AWS Textract 又不支援中文

本機 OCR 服務的介面（ocr_service/app.py 的 /ocr_page）：
  POST {OCR_URL}/ocr_page，multipart 欄位 image（PNG）
  成功回 200 {"text": "..."}；失敗回非 200 {"error": "..."}
"""
import asyncio
import base64
import os
import re
from typing import Dict, List

import fitz  # PyMuPDF
import httpx

RAG_ENV = os.getenv("RAG_ENV", "local")

# 一頁抽出來的文字少於這個字數、而且頁面上有圖片，才當成掃描頁
# （沒有圖片的短頁通常是空白頁或章名頁，不需要 OCR）
OCR_MIN_CHARS = 30

# 本機：ocr_service 的位址
LOCAL_OCR_URL = os.getenv("OCR_URL")
LOCAL_RENDER_ZOOM = 3       # 放大 3 倍，掃描頁的小字辨識率較好
LOCAL_TIMEOUT_SEC = 300     # PaddleOCR-VL 第一次要載入模型，給寬一點
LOCAL_MAX_SIDE_PX = 4000    # 轉出來的圖長邊上限（A4 放大 3 倍約 2526px，正常頁面碰不到）

# 雲端：每份文件最多 OCR 幾頁（防止公開網站被大量上傳刷掉 Gemini 額度）
CLOUD_OCR_MAX_PAGES = int(os.getenv("CLOUD_OCR_MAX_PAGES", "100"))
# 同時送幾頁給 Gemini（Lambda 最多跑 15 分鐘，一頁一頁送 100 頁會太久）
CLOUD_OCR_CONCURRENCY = int(os.getenv("CLOUD_OCR_CONCURRENCY", "6"))
CLOUD_RENDER_ZOOM = 2       # 2 倍已足夠辨識，再大只會多花圖片 token
CLOUD_MAX_SIDE_PX = 2000    # 轉出來的圖長邊上限（A4 放大 2 倍約 1684px，正常頁面碰不到）
CLOUD_OCR_MODEL = "gemini/gemini-2.5-flash-lite"

CLOUD_OCR_PROMPT = """這是一份文件的掃描頁圖片。請逐字轉錄頁面上的文字，只輸出轉錄結果。
規則：
1. 照原文逐字轉錄，不要摘要、不要翻譯、不要改寫。
2. 看不清楚的字直接略過，不要猜、不要補字。
3. 直排文字請依閱讀順序（由右至左、每行由上至下）轉成一般橫排文字。
4. 略過頁首、頁尾與頁碼。
5. 不要加任何說明或 Markdown 格式。頁面沒有文字就輸出空白。"""

if RAG_ENV == "cloud":
    # litellm 等到真的要 OCR 才 import（_ocr_cloud 裡），沒有掃描頁的文件不用多付載入時間
    from services.secrets_loader import load_secret

    _secrets = load_secret(os.environ["SECRETS_NAME"])
    if "GEMINI_API_KEY" in _secrets:
        os.environ["GEMINI_API_KEY"] = _secrets["GEMINI_API_KEY"]


def needs_ocr(page: "fitz.Page", text: str) -> bool:
    """文字太少、而且頁面上有圖片 -> 判定是掃描頁"""
    return len(text.strip()) < OCR_MIN_CHARS and len(page.get_images()) > 0


def capped_zoom(width_pt: float, height_pt: float, zoom: float, max_side_px: int) -> float:
    """
    算出實際要用的放大倍率：頁面長邊 × zoom 超過 max_side_px 就自動縮小倍率。
    圖片記憶體 = 寬 × 高 × 3 bytes，頁面尺寸放大 10 倍記憶體就放大 100 倍，
    沒上限的話一頁超大頁面就能把 Lambda 記憶體撐爆（例：24000×24000px ≈ 1.7GB）。
    """
    long_side = max(width_pt, height_pt)
    if long_side <= 0:
        return zoom
    return min(zoom, max_side_px / long_side)


def render_page_png(pdf_path: str, page_number: int, zoom: float, max_side_px: int) -> bytes:
    """把第 page_number 頁（從 1 開始）轉成 PNG，長邊不超過 max_side_px"""
    doc = fitz.open(pdf_path)
    try:
        page = doc[page_number - 1]
        z = capped_zoom(page.rect.width, page.rect.height, zoom, max_side_px)
        pix = page.get_pixmap(matrix=fitz.Matrix(z, z))
        return pix.tobytes("png")
    finally:
        doc.close()


def _format_pages(page_numbers: List[int], limit: int = 10) -> str:
    shown = "、".join(str(n) for n in page_numbers[:limit])
    return shown + ("…" if len(page_numbers) > limit else "")


async def ocr_pages(pdf_path: str, page_numbers: List[int]) -> Dict[int, str]:
    """
    對指定頁面做 OCR，回傳 {頁碼: 文字}。
    任何一頁失敗就整份失敗（拋出 ValueError，錯誤訊息會顯示在前端的文件列表）。
    不採用「跳過失敗的頁」，避免知識庫缺頁卻沒人發現。
    """
    if not page_numbers:
        return {}
    if RAG_ENV == "cloud":
        return await _ocr_cloud(pdf_path, page_numbers)
    return await _ocr_local(pdf_path, page_numbers)


# ---------------- 本機：PaddleOCR-VL 服務 ----------------

async def _ocr_local(pdf_path: str, page_numbers: List[int]) -> Dict[int, str]:
    if not LOCAL_OCR_URL:
        raise ValueError(
            f"有 {len(page_numbers)} 頁是掃描頁（第 {_format_pages(page_numbers)} 頁），"
            "需要 OCR：請啟動 ocr_service 並在 .env 設定 OCR_URL（見 ocr_service/README.md）"
        )

    url = LOCAL_OCR_URL.rstrip("/") + "/ocr_page"
    results: Dict[int, str] = {}
    # 本機只有一張顯卡，OCR 服務一次也只處理一張圖，所以一頁一頁送
    async with httpx.AsyncClient(timeout=LOCAL_TIMEOUT_SEC) as client:
        for n in page_numbers:
            png = render_page_png(pdf_path, n, LOCAL_RENDER_ZOOM, LOCAL_MAX_SIDE_PX)
            try:
                resp = await client.post(
                    url, files={"image": (f"page_{n}.png", png, "image/png")}
                )
            except httpx.ConnectError:
                raise ValueError(
                    f"連不到 OCR 服務（{LOCAL_OCR_URL}），請先啟動 ocr_service"
                )
            except httpx.TimeoutException:
                raise ValueError(f"OCR 服務處理第 {n} 頁逾時")
            if resp.status_code != 200:
                raise ValueError(f"OCR 服務處理第 {n} 頁失敗：{_error_detail(resp)}")
            results[n] = (resp.json().get("text") or "").strip()
    return results


def _error_detail(resp: httpx.Response) -> str:
    try:
        return resp.json().get("error") or resp.text[:200]
    except ValueError:
        return f"HTTP {resp.status_code}"


# ---------------- 雲端：Gemini 看圖轉文字 ----------------

async def _ocr_cloud(pdf_path: str, page_numbers: List[int]) -> Dict[int, str]:
    # 先檢查頁數，超過上限就在呼叫 Gemini 之前停下來，一毛錢都不花
    if len(page_numbers) > CLOUD_OCR_MAX_PAGES:
        raise ValueError(
            f"這份文件有 {len(page_numbers)} 頁是掃描頁，"
            f"雲端版每份最多處理 {CLOUD_OCR_MAX_PAGES} 頁，請改用本機版處理"
        )
    if not os.getenv("GEMINI_API_KEY"):
        raise ValueError("雲端 OCR 需要 GEMINI_API_KEY，請加到這支 Lambda 的 Secrets Manager 設定")

    import litellm

    semaphore = asyncio.Semaphore(CLOUD_OCR_CONCURRENCY)

    async def one_page(n: int) -> tuple:
        async with semaphore:
            png = render_page_png(pdf_path, n, CLOUD_RENDER_ZOOM, CLOUD_MAX_SIDE_PX)
            b64 = base64.b64encode(png).decode("ascii")
            try:
                resp = await litellm.acompletion(
                    model=CLOUD_OCR_MODEL,
                    messages=[{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": CLOUD_OCR_PROMPT},
                            {"type": "image_url",
                             "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        ],
                    }],
                    temperature=0,
                    max_tokens=4096,
                    num_retries=2,
                )
            except Exception as e:
                raise ValueError(f"Gemini OCR 處理第 {n} 頁失敗：{e}")
            return n, _clean_model_output(resp.choices[0].message.content or "")

    pairs = await asyncio.gather(*(one_page(n) for n in page_numbers))
    return dict(pairs)


def _clean_model_output(text: str) -> str:
    """模型偶爾會把結果包在 ``` 裡，拿掉外框"""
    text = text.strip()
    text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
    text = re.sub(r"\n?```$", "", text)
    return text.strip()
