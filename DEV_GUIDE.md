# rag-platform 開發指南

本機開發的啟動、驗證、評估指令與常見問題。

---

## 1. 環境需求

| 項目 | 說明 |
|---|---|
| Conda 環境 | `rag-platform`（Python 3.11）。不是 `base`，也不是 `siemens-ai` |
| Qdrant | Docker 容器，port 6333，collection `rag_documents` |
| Ollama | 預設 `http://localhost:11434`；筆電連桌機時在 `backend/.env` 設定 `OLLAMA_URL=http://<桌機 Tailscale IP>:11434`，需要 `bge-m3`、`qwen3:14b`、`qwen3:8b` |
| Node.js | 前端用，不需要 conda |
| 原始 PDF | `backend/uploads/`（不進 git，換電腦要手動複製） |
| 機密設定 | `backend/.env`（不進 git） |

---

## 2. 啟動

以下指令都從 `rag-platform` 根目錄開始（`C:\Users\User\Documents\GitHub\rag-platform`）。

**後端**（視窗 1，不要關）：
```powershell
cd backend
conda activate rag-platform
uvicorn main:app --host 0.0.0.0 --port 8000
```

**前端**（視窗 2，不要關）：
```powershell
cd frontend
npm install      # 第一次或 package.json 有變動時才需要
npm run dev
```

API 文件：`http://127.0.0.1:8000/docs`

---

## 3. 驗證系統正常

後端啟動後：

```powershell
cd backend\eval\tools
conda activate rag-platform
python verify_phase0.py
```

檢查四項：分類查詢、`/api/search` 回傳完整原文、整頁 API 讀得到 PDF、`/api/query` 正常回答。全部「通過」即可。

---

## 4. 評估

在 `backend\eval` 底下執行。`--testset`、`--report` 只寫檔名，程式會自動到 `testsets/`、`reports/` 找。

| 要做什麼 | 指令 |
|---|---|
| 跑一份評估（需要後端在跑） | `python run_eval.py --testset eval_testset_caigentan.json --category-id 3 --rerank` |
| 預覽整個測試矩陣 | `python orchestrate_eval.py --dry-run` |
| 重判舊報告 / 重新產生總表 | `python rejudge_reports.py` |
| 只重判某一份 | `python rejudge_reports.py --only caigentan_baseline` |
| 測裁判抓不抓得到假資訊 | `python judge_sanity_check.py` |

分類 ID 用 `GET /api/categories` 查（菜根譚目前是 3）。

注意：新版 `run_eval.py` 的裁判看完整原文並固定 temperature，跟舊報告不能直接比較，要跟 `rejudge/rejudge_summary.md` 的 full 欄位比。

---

## 5. 常見問題

| 狀況 | 解法 |
|---|---|
| `ModuleNotFoundError` | conda 環境不對，改用 `rag-platform` |
| uvicorn 突然 `Shutting down` | 在終端機按了 Ctrl+C。複製文字要先反白再按右鍵，或用 Ctrl+Shift+C |
| 問 A 書卻回答 B 書 | 檢查右上角「查詢範圍」；點左邊分類會自動切換 |
| 整頁 API 回 `chunks_approx` | `backend/uploads/` 裡沒有原始 PDF |
| PowerShell 打 API 中文亂碼 | 用 Python 腳本代替 `Invoke-RestMethod` |
| `--only baseline` 多跑一份 | 是部分字串比對，寫完整一點，例如 `caigentan_baseline` |
| commit 訊息中文亂碼 | commit 後先 `git log -1` 確認，再 push |

---

## 6. MCP Server（Claude Desktop 整合）

`backend/mcp_server/server.py` 讓 Claude Desktop 可以直接查詢知識庫。

| 項目 | 說明 |
|---|---|
| Conda 環境 | `rag-mcp`（Python 3.12）。**不能裝在 `rag-platform`**，mcp 套件需要的 starlette 版本跟後端的 fastapi 衝突 |
| 安裝 | `pip install -r backend\mcp_server\requirements.txt` |
| 前提 | 後端（uvicorn）要先啟動，MCP Server 透過 HTTP 呼叫它 |
| Claude Desktop 設定檔 | `C:\Users\User\AppData\Local\Claude-Data\claude_pzs8sxrjxfjjc\claude_desktop_config.json`（用 Settings → Developer → Edit Config 打開），範例見 `backend/mcp_server/claude_desktop_config.example.json` |
| 改完設定 | 系統匣圖示按右鍵 Quit，再重開 Claude Desktop |

測試工具（不經過 Claude Desktop），在 `backend\mcp_server` 底下：

```powershell
npx @modelcontextprotocol/inspector C:\Users\User\miniconda3\envs\rag-mcp\python.exe server.py
```

不要用 `mcp dev server.py`：它需要另外安裝 `uv`，而且建立的臨時環境裡沒有 `httpx`。

---

## 7. 換電腦 / 兩台機器同步

- 程式碼：`git push` / `git pull`
- 不在 git 裡、要手動搬的：`backend/uploads/`、`backend/rag.db`、`backend/.env`、Qdrant 資料（用 snapshot API 匯出匯入）
