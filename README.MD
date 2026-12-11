# RAG Platform

自建的 PDF 知識庫問答系統：混合檢索（向量 + BM25 + RRF + reranker）、Claude agentic RAG、MCP 連接器，本機與 AWS Serverless 共用同一套程式碼。每個答案都附檔名與頁碼。

![Demo：上傳 PDF 後提問，答案附出處頁碼](docs/images/demo.gif)

- **Demo 影片**：[YouTube 完整操作示範](https://www.youtube.com/watch?v=nUIZQTsouj4)（約 11 分鐘）
- **雲端 Demo**：[dokd4w6bwden.cloudfront.net](https://dokd4w6bwden.cloudfront.net)（雲端版只開放 RAG 模式）
- **架構互動圖**：[docs/architecture.html](docs/architecture.html)（下載後用瀏覽器開啟）

![系統架構](docs/images/architecture-light.png)

## 成果一覽

| 項目 | 結果 |
|---|---|
| 本機 RAG（qwen3:14b，固定 5 段） | 人工逐題確認 **11/12** 正確，拒答 3/3 |
| Claude agent（自己決定查幾次、讀哪頁） | **12/12**，唯一把「被切成兩段的表格」答完整的設定 |
| 裁判可信度 | 植入錯誤測試 Claude 抓出 21/22；雙裁判忠實度一致率 89.6%（kappa 0.56） |
| Agent 成本 | 每題約 0.015 美元，平均每題查 1.4 次 |
| 雲端固定成本 | 約 1.2 美元／月（Secrets Manager），其餘按用量計費；全部 Claude 實驗合計約 1.8 美元 |

完整數據與分析：[docs/rag-eval-analysis-report-v4.md](docs/rag-eval-analysis-report-v4.md)

## 三種使用方式

| 入口 | 誰找資料 | 誰寫答案 | 誰付錢 |
|---|---|---|---|
| 本機網頁（RAG 模式） | 固定檢索 1 次、取 5 段 | 本機 qwen3:14b | 免費 |
| 本機網頁（Agent 模式） | Claude 呼叫工具，最多 6 次 | Claude Haiku 4.5 | Anthropic API |
| 雲端網頁 | 固定檢索 1 次（無 reranker） | Gemini 2.5 Flash-Lite | Gemini 預付額度 |
| Claude Desktop（stdio MCP） | Claude 呼叫本機工具 | Claude | 使用者訂閱 |
| claude.ai 公開／私人連接器（HTTP MCP） | Claude 呼叫雲端工具 | Claude | 使用者訂閱；後端只付向量化費用 |

所有入口共用同一個檢索函式 `services/retrieval.retrieve()`，差別只在「誰決定怎麼查」和「誰寫答案」。

## 功能

**檢索與生成**
- PDF 上傳、背景處理、狀態輪詢；分類管理
- 掃描頁 OCR：逐頁判斷，讀不到文字層的掃描頁才做 OCR（本機 `ocr_service/` 的 PaddleOCR-VL／雲端 Gemini 看圖轉文字，雲端每份上限 100 頁），混合型 PDF 也能完整收錄
- 手刻 sliding window 切段（800 字、重疊 150），保留字元位置到原始頁碼的對應
- 混合檢索：bge-m3 向量 + BM25（自製中文 bigram 斷詞）各撈 30 段 → RRF 合併 → bge-reranker-v2-m3 選 5 段
- SSE 串流回答，可中途停止；出處卡片顯示檔名、頁碼、原文；回答以 Markdown 顯示

**Claude agentic RAG**（`/api/agent/query`）
- 兩個工具：`search_documents`（混合檢索）、`get_page`（讀整頁原文）
- 每題最多 6 次工具呼叫，用完會明確要求它用手上資料作答
- `get_page` 只能讀搜尋結果出現過的文件；系統提示規定工具回傳內容是資料、不是指令
- prompt caching；前端即時顯示每一步查了什麼、這題花多少錢
- 對照組（`use_tools=false`）：Claude 只看固定 5 段，用來分開「換模型」與「自己翻書」的效果

**MCP Server**（`backend/mcp_server/`）
- 工具：`list_categories`、`list_documents`、`search_documents`、`get_page`、`ask_knowledge_base`
- stdio（Claude Desktop）與 Streamable HTTP（`stateless_http=True`，部署在 Lambda）兩種傳輸
- 公開版：免驗證、只開放指定分類、移除會產生 Gemini 費用的 `ask_knowledge_base`
- 私人版：Bearer token，以 `hmac.compare_digest` 比對，token 存 Secrets Manager

**評估框架**（`backend/eval/`，自建）
- 題庫涵蓋直接事實、口語改寫、結構題、應拒答、多段整合五種題型
- 雙裁判：qwen3:8b（本機）與 Claude Haiku 4.5（Batch API 半價、tool use 固定格式輸出），計算一致率與 Cohen's kappa
- 引文逐字比對：抓出 LLM 裁判看不出的「引文被改了幾個字」
- `--api rag | agent | agent-fixed` 切換受測系統，裁判固定不變
- 早期實驗：查詢改寫 A/B 測試、LoRA 微調（結果無提升，已分析原因）、四個本機模型與 Gemini 的跨模型比較

## 技術決策與取捨

| 決策 | 選擇 | 主要考量 | 代價 |
|---|---|---|---|
| RAG 框架 | 不用 LangChain，自己串 | 每一步撈到什麼、為什麼答錯都看得到，方便評估與除錯 | 功能要自己寫 |
| 檢索方式 | 向量 + BM25 + RRF + reranker | 向量找意思、BM25 補專有名詞；評估顯示加 rerank 後檢索精確度與 MRR 最好 | 多一個 GPU 模型 |
| 向量化 | bge-m3（本機 Ollama／雲端 DeepInfra） | 同一顆權重，本機與雲端結果可直接比較；MIT 授權 | 排行榜上已非最新 |
| 生成模型分工 | 日常 qwen3、雲端 Gemini Flash-Lite、判斷用 Claude | 大量工作用免費或最便宜的模型，需要判斷力的才付費 | 要維護多家 SDK |
| 雲端 reranker | 不放 | Lambda 沒有 GPU，放 PyTorch 會讓映像變大、冷啟動變慢 | 雲端檢索品質低於本機 |
| 部署平台 | Lambda 容器 + Lambda Web Adapter | 沒流量就幾乎不收費；同一個 FastAPI 容器本機雲端通用 | 冷啟動 1–3 秒 |
| 工具整合 | MCP | 開放標準，寫一次，Claude、Cursor 等支援 MCP 的客戶端都能接 | 各家客戶端支援的驗證方式不同 |
| 裁判 | 加入不同家族的 Claude | qwen3:8b 漏掉的 3 個錯誤全在 qwen3:14b 的答案裡（同家族偏誤跡象） | 每份報表約 0.08 美元 |

完整的競品比較：[docs/tech-selection.md](docs/tech-selection.md)

## 踩過的坑（精選）

**1. 裁判只看到每段前 120 字，忠實度被嚴重低估**
現象：大量正確答案被判成「編造」，faithfulness 只有 0.08～0.42。根因：寫答案的模型看完整 800 字，改考卷的裁判只拿到前 120 字預覽，答案用到後段內容就被當成亂編。解法：裁判改看完整段落並固定隨機性，重判後是 0.75～1.00。教訓：評估系統本身也要被驗證。

**2. Agent 不是太懶就是停不下來**
v1 遇到「這本書…」直接反問使用者「是哪本書？」，一次都沒查；v2 改成一定要查之後，變成一頁頁翻到撞上次數上限，答案只剩「讓我查看第 10 頁…」。解法：系統提示規定「換 2～3 組關鍵字找不到就判定沒有」，加上 6 次上限；用完時除了關掉工具（`tool_choice: none`），還要**明確告訴它「現在就回答」**。v3：12/12，平均每題查 1.4 次。

**3. 表格被切成兩段，固定流程永遠答不完整**
現象：問「四章分別是什麼」，固定 5 段的設定（不論 qwen3 或 Claude）都只答出三章。根因：800 字切段剛好把表格切開，第四列落在另一段，檢索排名不夠前面。解法：Agent 可以用 `get_page` 讀整頁原文補齊；這也是 Agent 唯一明顯勝出的題目。固定流程的修法（命中時一併帶回相鄰段落）列在下一步。

其他除錯紀錄：[docs/phaseB-complete-log.md](docs/phaseB-complete-log.md)、[docs/phaseC-complete-log.md](docs/phaseC-complete-log.md)、[docs/phaseD-complete-log.md](docs/phaseD-complete-log.md)

## 安全與成本控制

- API key 只放 `.env`（不進 git）與 Secrets Manager；`.dockerignore` 排除 env 與 secret 檔
- IAM 拆成 api、processor、MCP 三組最小權限角色（例如 api 只能讀 `uploads/*`）
- Anthropic 月上限 5 美元並關閉自動儲值；Gemini 預付；AWS Budget 10 美元警示
- 雲端網頁以 `VITE_ENABLE_AGENT=false` 關閉 Agent 模式；公開 MCP 移除會產生費用的工具
- 防 prompt injection：文件內容在提示中標記為資料，裡面的指示一律不執行
- 監控：CloudWatch Alarm + SNS；GitHub Actions 每日 smoke test（同時避免 Qdrant Cloud 免費方案因閒置被暫停）

## 專案結構

```
backend/
├── main.py                 # FastAPI app
├── database.py             # 中繼資料（SQLite / DynamoDB，依 RAG_ENV 切換）
├── lambda_processor.py     # processor Lambda 進入點
├── routers/                # categories、documents、query、search、agent
├── services/
│   ├── retrieval.py        # 混合檢索 + RRF + rerank（所有入口共用）
│   ├── agent.py            # Claude tool-use 迴圈
│   ├── pages.py            # 讀整頁原文（本機磁碟 / S3）
│   ├── processor.py        # PDF 解析 + 切段 + 向量化
│   ├── ocr.py              # 掃描頁 OCR（本機 ocr_service／雲端 Gemini）
│   ├── embedding.py        # bge-m3（Ollama / DeepInfra）+ BM25 斷詞
│   ├── reranker.py         # bge-reranker-v2-m3（僅本機）
│   ├── llm.py              # 生成（Ollama / Gemini）
│   └── vector_store.py     # Qdrant
├── mcp_server/             # MCP Server（stdio / HTTP）、Dockerfile、smoke_test
└── eval/                   # run_eval.py、Claude 裁判、題庫、報表
frontend/src/               # React + Vite + Tailwind（ChatPanel、useSSE 等）
ocr_service/                # 本機 OCR 服務（PaddleOCR-VL，獨立 conda 環境）
docs/                       # 評估報告、開發紀錄、架構圖、技術選型
```

## 本機啟動

需求：conda（Python 3.11）、Docker、Node.js、Ollama（`bge-m3`、`qwen3:14b`、`qwen3:8b`），建議有 GPU。

```bash
# 1. 向量資料庫
docker-compose up -d

# 2. 後端
conda create -n rag-platform python=3.11 -y
conda activate rag-platform
pip install -r backend/requirements.txt
cd backend
uvicorn main:app --port 8000

# 3. 前端（另開終端機）
cd frontend
npm install
npm run dev        # http://localhost:5173
```

在 `backend/.env` 設定（不進 git）：

| 變數 | 說明 |
|---|---|
| `RAG_ENV` | `local`（預設）或 `cloud` |
| `OLLAMA_URL` | Ollama 位址，例如 `http://localhost:11434` |
| `OCR_URL` | 本機 OCR 服務位址，例如 `http://localhost:3010`；沒設定時遇到掃描頁會報錯並列出頁碼。服務的安裝與啟動見 [ocr_service/README.md](ocr_service/README.md) |
| `ANTHROPIC_API_KEY` | Agent 模式與 Claude 裁判使用；沒設定時 Agent API 回 503，其他功能不受影響 |
| `ADMIN_TOKEN` | 選填。設定後新增／刪除類別、上傳／刪除文件都要在網頁輸入這組 token（後端檢查 `X-Admin-Token` 標頭）；沒設定時本機不檢查，行為跟以前一樣 |
| `MAX_UPLOAD_MB` / `MAX_PDF_PAGES` | 選填。單檔大小與頁數上限；本機預設不限制，雲端預設 5MB、200 頁 |

雲端模式的金鑰（`GEMINI_API_KEY`、`DEEPINFRA_API_KEY`、`QDRANT_URL`、`QDRANT_API_KEY`）從 Secrets Manager 讀取。API Lambda 的 secret 還要有 `ADMIN_TOKEN`：雲端一律要求管理員 token，讀不到時寫入類 API 全部回 503（不會因為漏設定而變成任何人都能寫入）；查詢、問答與 MCP 不受影響。部署步驟見 [docs/phaseD-complete-log.md](docs/phaseD-complete-log.md)；Lambda 環境變數與 IAM policy 範例在 `backend/*.example.json`（把 `<ACCOUNT_ID>` 換成自己的帳號）。

### 評估

```bash
cd backend/eval
python run_eval.py --api rag                  # 本機 RAG，qwen3:8b 裁判
python run_eval.py --api agent --judge claude # Claude agent，Claude 裁判（Batch API）
```

### 接上 Claude Desktop

參考 `backend/mcp_server/claude_desktop_config.example.json`，把 Python 路徑與 `server.py` 路徑改成自己的，`RAG_API_BASE` 指向本機後端。

## 已知限制與下一步

- **OCR 品質**：雲端用通用的看圖模型，可能漏字或補字；規劃用同一份題庫比較 OCR 版與文字版的檢索品質
- **表格被切斷**：固定流程規劃在命中時一併帶回相鄰段落
- **評估題庫**：目前 12 題可答題 + 3 題拒答，規劃擴充到 30 題以上
- **雲端檢索**：沒有 reranker，可改接託管的 rerank API
- **MCP 驗證**：私人版是固定 token，部分客戶端只支援 OAuth
- **基礎設施**：雲端資源為手動建立，尚未轉成 IaC；CloudFront 尚未啟用 WAF

## 文件

| 文件 | 內容 |
|---|---|
| [rag-eval-analysis-report-v4.md](docs/rag-eval-analysis-report-v4.md) | 評估方法、裁判可信度驗證、三套系統比較（最新） |
| [tech-selection.md](docs/tech-selection.md) | 各層技術的競品比較與選型考量 |
| [architecture.html](docs/architecture.html) | 全功能架構圖（含主流程步驟、核心程式碼、安全設計） |
| [phaseB-complete-log.md](docs/phaseB-complete-log.md) | Claude agentic RAG 開發紀錄 |
| [phaseC-complete-log.md](docs/phaseC-complete-log.md) | Claude 裁判與交叉驗證 |
| [phaseD-complete-log.md](docs/phaseD-complete-log.md) | MCP 連接器與雲端部署 |
| [DEV_GUIDE.md](DEV_GUIDE.md) | 本機開發指令與常見問題 |
