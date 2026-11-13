# ocr_service

rag-platform 的本機 OCR 服務。後端處理 PDF 時，遇到讀不到文字層的掃描頁，會把那一頁轉成圖片送到這裡，拿回文字後照一般流程切段、向量化。

雲端版不需要這個服務：雲端改用 Gemini 看圖轉文字（見 `backend/services/ocr.py`）。

## 為什麼是獨立服務

| 原因 | 說明 |
|---|---|
| 套件環境隔離 | PaddlePaddle 跟後端 reranker 用的 PyTorch 各自綁定不同的 CUDA 套件，放同一個 conda 環境容易互相弄壞 |
| 顯存 | 模型第一次辨識時才載入，閒置 10 分鐘自動卸載，平常不佔顯存 |
| 跨機器 | 沒有 GPU 的電腦可以把 `OCR_URL` 指向有 GPU 的電腦 |
| 啟動速度 | 重量級的 paddle import 延到第一次辨識，服務 1～2 秒就能啟動 |

## 安裝

需要 NVIDIA GPU。以下是在 RTX 5060 Ti（Blackwell）+ Windows 11 實際跑通的版本組合。

```powershell
conda create -n ocr python=3.10 -y
conda activate ocr

# PaddlePaddle GPU 版不在 PyPI 預設來源，要指定 PaddlePaddle 的套件來源
# RTX 50 系列要用 CUDA 12.9 版（cu129）；其他顯卡請依官方安裝說明選擇對應的 CUDA 版本
python -m pip install paddlepaddle-gpu==3.2.1 -i https://www.paddlepaddle.org.cn/packages/stable/cu129/

pip install -r ocr_service/requirements.txt
```

確認 GPU 版安裝成功：

```powershell
python -c "import paddle; paddle.utils.run_check()"
```

## 啟動

```powershell
conda activate ocr
python ocr_service/app.py
```

預設 port 3010，可用環境變數 `OCR_SERVICE_PORT` 修改。啟動後在 rag-platform 的 `.env` 設定：

```
OCR_URL=http://localhost:3010
```

設定完要重啟後端，`.env` 只在啟動時讀取。

## API

| 方法 | 路徑 | 說明 |
|---|---|---|
| GET | `/health` | `{"status": "ok", "model_loaded": true/false}` |
| POST | `/ocr_page` | multipart 欄位 `image`（PNG/JPG）。成功回 200 `{"text": "..."}`；失敗回 400/500 `{"error": "..."}` |

手動測試：

```powershell
curl.exe http://localhost:3010/health
curl.exe -F "image=@page.png" http://localhost:3010/ocr_page
```

第一次辨識要載入 PaddleOCR-VL，約需數十秒；之後每頁數秒。辨識結果只保留正文，頁首、頁尾、頁碼會被濾掉。

## 注意

- 一次只處理一張圖（推論在鎖內執行），避免顯存爆掉。
- 跟 Ollama 共用顯卡時，同時跑 qwen3:14b 生成可能會變慢；上傳大量掃描檔時建議先不要問答。
