"""
rag-platform 的本機 OCR 服務：收一張頁面圖片，回傳辨識出的文字。

rag-platform 後端處理 PDF 時，遇到讀不到文字層的掃描頁，會把那一頁轉成 PNG
送到這裡（設定見 backend/services/ocr.py 的 OCR_URL）。

為什麼獨立成一個服務，而不是直接寫進後端：
  1. PaddlePaddle 在 RTX 50 系列（Blackwell）要用特定的 GPU 版本，跟後端 reranker 用的
     PyTorch 放同一個 conda 環境容易互相弄壞，所以分開成獨立的 conda 環境
  2. 模型用到才載入、閒置自動卸載，不會一直佔著顯存跟 Ollama 搶
  3. 沒有 GPU 的電腦（例如筆電）可以透過網路呼叫桌機上的這個服務

模型載入與辨識的寫法沿用已在 RTX 5060 Ti 上驗證過的 PDF_ORC 專案。

API：
  GET  /health    -> {"status": "ok", "model_loaded": true/false}
  POST /ocr_page  multipart 欄位 image（PNG/JPG）
                  成功 200 {"text": "..."}；失敗 400/500 {"error": "..."}

啟動：python app.py（預設 port 3010，可用環境變數 OCR_SERVICE_PORT 改）
"""
import logging
import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
import time
import traceback
import uuid

from flask import Flask, jsonify, request

PORT = int(os.getenv("OCR_SERVICE_PORT", "3010"))
HOST = os.getenv("OCR_SERVICE_HOST", "0.0.0.0")
IDLE_UNLOAD_MINUTES = int(os.getenv("OCR_IDLE_UNLOAD_MINUTES", "10"))  # 閒置多久卸載模型釋放顯存

# PaddleOCR-VL 版面分析的區塊類型裡，這幾種不是正文，丟掉
SKIP_LABELS = ("header", "footer", "number")

app = Flask(__name__)
# 不印每個請求的存取紀錄（paddlex 會讓它重複印兩次），辨識結果另外自己印
logging.getLogger("werkzeug").setLevel(logging.ERROR)


class LazyModel:
    """
    延遲載入 + 閒置卸載。

    重點：載入、辨識、卸載全部固定在「同一條專用執行緒」上執行。
    Paddle 的動態圖模式是每條執行緒各自一份的設定，Flask 每個請求都用不同的執行緒，
    如果在請求的執行緒裡直接辨識，第二個請求會落在沒有開啟動態圖的執行緒上，
    PaddleOCR-VL 就會報「int(Tensor) is not supported in static graph mode」。
    PDF_ORC 專案沒遇到，是因為它的批次任務一直在同一條 worker 執行緒上跑。
    單一執行緒同時也保證一次只跑一張圖，不會把顯存擠爆。
    """

    def __init__(self, name, factory):
        self.name = name
        self.factory = factory
        self.model = None
        self.last_used = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=name)

    def _load(self):
        import paddle  # 重量級 import 延後到真正需要時才執行，服務啟動只要 1～2 秒
        paddle.set_device("gpu")
        if self.model is None:
            t0 = time.time()
            print(f"[{self.name}] 載入模型中...")
            self.model = self.factory()
            print(f"[{self.name}] 模型載入完成，耗時 {time.time() - t0:.1f} 秒")
        self.last_used = time.time()

    def _predict(self, img_path):
        self._load()
        result = list(self.model.predict(img_path))
        self.last_used = time.time()
        return result

    def _unload_if_idle(self):
        if self.model is None or self.last_used is None:
            return
        if (time.time() - self.last_used) / 60 < IDLE_UNLOAD_MINUTES:
            return
        print(f"[{self.name}] 閒置超過 {IDLE_UNLOAD_MINUTES} 分鐘，卸載模型釋放顯存")
        self.model = None
        import gc
        gc.collect()
        try:
            import paddle
            paddle.device.cuda.empty_cache()
        except Exception:
            pass

    def predict(self, img_path):
        # 交給專用執行緒處理，請求的執行緒在這裡等結果（排隊，一次一張）
        return self._executor.submit(self._predict, img_path).result()

    def unload_if_idle(self):
        self._executor.submit(self._unload_if_idle).result()


def _create_vl():
    from paddleocr import PaddleOCRVL
    return PaddleOCRVL(device="gpu")


vl_model = LazyModel("PaddleOCR-VL", _create_vl)


def predict_text(img_path):
    """辨識一張圖，只保留正文區塊（去掉頁首、頁尾、頁碼），依閱讀順序串起來"""
    blocks = []
    for res in vl_model.predict(img_path):
        for block in res["parsing_res_list"]:
            if block.label in SKIP_LABELS:
                continue
            blocks.append(block.content)
    return "\n".join(blocks)


def idle_unload_watcher():
    while True:
        time.sleep(60)
        vl_model.unload_if_idle()


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": vl_model.model is not None})


@app.post("/ocr_page")
def ocr_page():
    if "image" not in request.files:
        return jsonify({"error": "缺少 image 欄位"}), 400

    suffix = os.path.splitext(request.files["image"].filename or "")[1] or ".png"
    temp_path = os.path.join(tempfile.gettempdir(), f"rag_ocr_{uuid.uuid4().hex}{suffix}")
    request.files["image"].save(temp_path)

    try:
        t0 = time.time()
        text = predict_text(temp_path)
        print(f"辨識完成：{request.files['image'].filename}，{len(text)} 字，{time.time() - t0:.1f} 秒")
        return jsonify({"text": text})
    except Exception as e:
        traceback.print_exc()  # 完整錯誤印在服務視窗，方便查是哪一行出錯
        return jsonify({"error": str(e)}), 500
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


if __name__ == "__main__":
    threading.Thread(target=idle_unload_watcher, daemon=True).start()
    print(f"OCR 服務啟動：http://localhost:{PORT}（PaddleOCR-VL 第一次辨識時才載入）")
    app.run(host=HOST, port=PORT, debug=False, threaded=True)
