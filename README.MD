# RAG Platform

多類別 PDF 文件問答系統，支援本地與 AWS Serverless 雲端雙環境，共用同一套程式碼、以 `RAG_ENV` 環境變數切換。作為 CIM/Industrial AI 工程師的作品集專案，同時涵蓋檢索系統設計、評估框架自建、LoRA 微調、跨模型 benchmark 與雲端部署的完整流程。

## 目錄

- [功能特色](#功能特色)
- [技術架構](#技術架構)
- [目錄結構](#目錄結構)
- [環境需求](#環境需求)
- [環境變數與設定檔](#環境變數與設定檔)
- [本地開發](#本地開發)
- [雲端部署（AWS Serverless）](#雲端部署aws-serverless)
- [評估框架與 Benchmark 結果](#評估框架與-benchmark-結果)
- [已知問題與除錯記錄](#已知問題與除錯記錄)
- [待改善方向](#待改善方向)

## 功能特色

**核心 RAG pipeline**

- 多類別文件管理：分類 CRUD（含顏色標籤）
- PDF 上傳、背景處理、狀態輪詢（每 2 秒查詢一次處理進度）
- 混合檢索：Dense（bge-m3 embedding）+ BM25 稀疏檢索（自製中文 bigram tokenizer）+ RRF（Reciprocal Rank Fusion）融合，不是單純向量搜尋
- Sliding window chunking（800 字、150 字重疊）手刻實作，同時維護字元位置對應原始頁碼的映射，讓來源引用能標出正確頁數
- SSE（Server-Sent Events）串流生成，前端可即時中斷（abort）
- 來源引用卡片：顯示檔名、頁碼、內容片段，答案可回頭核對根據
- Query rewriting：把口語化問題改寫成適合檢索的詞彙（qwen3:8b），A/B 測試驗證 `source_hit_rate` 從 0.25 提升到 0.417，代價是延遲拉長至 3 倍

**評估框架（自建，非套件）**

- 15 題測試集，涵蓋五種問題類型：`direct_fact` / `colloquial_rephrase` / `structural_overview` / `out_of_scope` / `multi_chunk_synthesis`
- 七項指標：`bleu`、`rouge_l`、`source_hit`、`decline_accuracy`（純本機比對，零額外呼叫）、`faithfulness`、`context_precision`（LLM-as-judge，額外打本機 Ollama `qwen3:8b`）、`perplexity`
- 關鍵設計：評估「被測系統」（靠 `API_URL` 決定打本機或雲端）跟「裁判機制」（固定打本機 Ollama）分離，換版本比較時只改被測系統，裁判基準保持一致

**模型微調**

- LoRA fine-tuning（Unsloth，r=16、7 個 target modules、3 epochs、learning rate 2e-4，base 為 `qwen3:14b`）
- 合併 + GGUF 量化（q4_k_m）+ Ollama 匯入，產出 `qwen3-money:14b`

**跨模型 / 跨環境 Benchmark**

- 本機四模型（`qwen3:14b`、`qwen3-money:14b`、`deepseek-r1:14b`、`phi4`）+ 雲端 `Gemini 2.5 Flash-Lite`，五組結果互相對照

**雲端部署（AWS Serverless）**

- 雙 Lambda 架構：api Lambda（容器化 + Lambda Web Adapter + Function URL streaming）+ processor Lambda（非同步文件處理）
- DynamoDB 取代 SQLite、Qdrant Cloud 取代自架 Qdrant、S3 + CloudFront 託管前端
- Secrets Manager 集中管理 API Key、IAM 拆分最小權限角色
- CloudWatch Alarm + SNS 通知、GitHub Actions 每日煙霧測試、ECR image lifecycle policy

## 技術架構

```mermaid
graph TD
    subgraph Frontend["前端 React + Vite + Tailwind"]
        UI["ChatPanel / DocumentPanel / CategoryPanel"]
    end

    subgraph Backend["後端 FastAPI"]
        Router["routers: categories / documents / query"]
        Service["services: embedding / vector_store / llm / processor"]
    end

    subgraph Local["本地環境 RAG_ENV=local"]
        SQLite[("SQLite\nrag.db")]
        OllamaEmbed["Ollama bge-m3"]
        OllamaLLM["Ollama qwen3:14b"]
        QdrantLocal[("Qdrant\nDocker 本機")]
    end

    subgraph Cloud["雲端環境 RAG_ENV=cloud"]
        DynamoDB[("DynamoDB\nrag_categories / rag_documents_meta")]
        DeepInfra["DeepInfra bge-m3 API"]
        Gemini["Gemini 2.5 Flash-Lite\nvia LiteLLM"]
        QdrantCloud[("Qdrant Cloud")]
        S3[("S3")]
        LambdaAPI["api Lambda\nWeb Adapter + Function URL"]
        LambdaProc["processor Lambda\n非同步觸發"]
        Secrets["Secrets Manager"]
        CloudFront["CloudFront"]
    end

    UI -->|/api| Router
    Router --> Service
    Service -.本機.-> SQLite
    Service -.本機.-> OllamaEmbed
    Service -.本機.-> OllamaLLM
    Service -.本機.-> QdrantLocal
    Service -.雲端.-> DynamoDB
    Service -.雲端.-> DeepInfra
    Service -.雲端.-> Gemini
    Service -.雲端.-> QdrantCloud
    Router -.雲端上傳.-> S3
    S3 --> LambdaProc
    LambdaProc --> QdrantCloud
    LambdaProc --> DynamoDB
    LambdaAPI -.讀取.-> Secrets
    LambdaProc -.讀取.-> Secrets
    CloudFront -->|/api/*| LambdaAPI
    CloudFront -->|預設行為| S3
```

**檢索邏輯（`routers/query.py`）**：Dense embedding → Qdrant dense search（top 10）→ BM25 sparse search（top 10）→ RRF 融合 → 取 top_k → 組 prompt → SSE 串流生成。

**本地／雲端切換**：`database.py`、`vector_store.py`、`embedding.py`、`llm.py`、`documents.py` 五個模組各自依 `RAG_ENV` 分支，對外暴露完全一致的函式介面，呼叫端（routers）不需要知道目前是哪個環境。

## 目錄結構

```
backend/
├── main.py                  # FastAPI app、CORS、router 掛載
├── database.py               # 中繼資料層（SQLite local / DynamoDB cloud）
├── models.py                  # Pydantic schema
├── lambda_processor.py         # processor Lambda 進入點
├── routers/
│   ├── categories.py
│   ├── documents.py
│   └── query.py
├── services/
│   ├── embedding.py            # dense embedding + BM25 tokenizer/fusion
│   ├── vector_store.py         # Qdrant CRUD
│   ├── llm.py                  # 生成 + query rewriting
│   ├── processor.py            # PDF 解析 + chunking pipeline
│   └── secrets_loader.py       # Secrets Manager 快取讀取
└── eval/
    ├── eval_testset_zen.json   # 15 題測試集
    └── run_eval.py             # 評估腳本

frontend/
└── src/
    ├── App.jsx
    ├── api.js
    ├── components/
    │   ├── CategoryPanel.jsx
    │   ├── DocumentPanel.jsx
    │   ├── ChatPanel.jsx
    │   └── SourceCard.jsx
    └── hooks/
        └── useSSE.js
```

## 環境需求

| 項目 | 本地開發 | 雲端部署 |
|---|---|---|
| OS | Windows 11（Anaconda Prompt） | — |
| Python | conda env `rag-platform`，3.11 | Lambda container（Python） |
| Node.js | 前端開發 | — |
| GPU | 建議有 GPU 跑 Ollama（本專案用 RTX 5060 Ti 16GB） | 不需要，生成走 Gemini API |
| 向量庫 | Docker 跑 Qdrant | Qdrant Cloud（free tier） |
| 其他 | Ollama（bge-m3 + qwen3 系列） | AWS 帳號、Secrets Manager |

## 環境變數與設定檔

| 變數 | 適用環境 | 說明 |
|---|---|---|
| `RAG_ENV` | 全部 | `local`（預設）或 `cloud`，決定五個服務模組走哪條分支 |
| `OLLAMA_URL` | local / 評估腳本 | Ollama 服務位址，例如 `http://100.89.23.28:11434`（跨機器用 Tailscale 存取） |
| `AWS_REGION` | cloud | 預設 `us-east-1` |
| `S3_BUCKET_NAME` | cloud | 存放上傳 PDF 的 S3 bucket |
| `PROCESSOR_LAMBDA_NAME` | cloud（api Lambda） | 非同步呼叫 processor Lambda 的函式名稱 |
| `SECRETS_NAME` | cloud | Secrets Manager 密鑰名稱（`rag-platform/api-keys` 或 `rag-platform/processor-keys`） |

Secrets Manager 內容（不進 Lambda 環境變數明文）：`QDRANT_URL`、`QDRANT_API_KEY`、`DEEPINFRA_API_KEY`、`GEMINI_API_KEY`。

## 本地開發

```bash
# 1. 啟動 Qdrant
docker-compose up -d

# 2. 後端
conda activate rag-platform
pip install -r backend/requirements.txt
cd backend
uvicorn main:app --reload --port 8000

# 3. 前端（另開終端機）
cd frontend
npm install
npm run dev
```

後端預設監聽 `8000`，前端 Vite dev server 監聽 `5173`，`frontend/src/api.js` 走相對路徑 `/api`，部署環境切換不需要改前端程式碼。

## 雲端部署（AWS Serverless）

目前架構（已完整部署並驗證）：

- **生成模型**：Gemini 2.5 Flash-Lite，透過 LiteLLM 呼叫（原訂 Bedrock DeepSeek-R1，因帳號配額卡在 0 而改用）
- **Embedding**：DeepInfra 代管的 bge-m3（與本機 Ollama 同一顆權重，OpenAI 相容端點）
- **向量庫**：Qdrant Cloud free tier（`us-east-1`），閒置 1 週自動暫停、4 週刪除，靠每日 GitHub Actions 煙霧測試自動保活
- **中繼資料**：DynamoDB 三張表 `rag_categories` / `rag_categories_by_name` / `rag_documents_meta`，含 GSI `category_id-created_at-index`
- **後端**：api Lambda（`main.py`，Lambda Web Adapter + Function URL `RESPONSE_STREAM`，支援 SSE）+ processor Lambda（`lambda_processor.py`，非同步觸發背景處理）
- **前端**：S3（私有，OAC）+ CloudFront 雙 origin（預設行為 → S3；`/api/*` → Lambda Function URL，`CachingDisabled` + `AllViewerExceptHostHeader`）
- **安全性**：四把 API Key 全部存 Secrets Manager；IAM 拆 `rag-platform-api-role` / `rag-platform-processor-role` 兩個最小權限角色
- **監控**：CloudWatch Alarm（兩個 Lambda 的 Errors 指標）+ SNS email；GitHub Actions 每日打 `/api/categories` 健康檢查與 `/api/query` SSE 完整流程
- **映像檔管理**：ECR 兩個 repo（`rag-platform-backend` / `rag-platform-processor`）設定 lifecycle policy 只留最新 5 版
- **費用**：唯一固定成本是 Secrets Manager（約 $0.80/月），其餘按用量計費，AWS Budget 護欄 $10/月

> 目前部署流程是手動透過 AWS CLI／Console 操作，尚未寫成 Infrastructure as Code（見〈待改善方向〉）。

## 評估框架與 Benchmark 結果

15 題測試集在 5 組設定下的結果（`avg_perplexity` 因跨環境比較基準不一致，不列入比較）：

| 指標 | qwen3:14b | qwen3-money:14b | deepseek-r1:14b | phi4 | Gemini 2.5 Flash-Lite（雲端） |
|---|---|---|---|---|---|
| avg_bleu | 0.140 | 0.144 | 0.142 | 0.137 | 0.107 |
| avg_rouge_l | 0.281 | 0.282 | 0.281 | 0.275 | 0.221 |
| source_hit_rate | 0.667 | 0.667 | 0.667 | 0.667 | 0.667 |
| decline_accuracy | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| faithfulness_rate | 0.25 | 0.25 | 0.417 | 0.25 | 0.167 |
| avg_context_precision | 0.233 | 0.233 | 0.25 | 0.25 | 0.30 |

**主要發現**：`source_hit_rate` 五組完全打平在 0.667，代表換生成模型、甚至換整個 embedding provider（本機 Ollama → 雲端 DeepInfra）都不影響檢索命中率——瓶頸確實卡在檢索端（`context_precision` 全部落在 0.23~0.30），不是生成模型選擇。`faithfulness_rate` 是唯一有明顯區分度的指標：`deepseek-r1` 最高（0.417，推測跟其 `<think>` 推理過程有關），Gemini 最低（0.167，傾向把資訊組織成流暢段落、容易做合理延伸而被判定編造）。LoRA 微調（`qwen3-money:14b`）在五項指標上與基準幾乎打平，判定訓練資料與測試集章節無重疊、資料量過小，決定不繼續迭代。

## 已知問題與除錯記錄

| 問題 | 根源 | 處理方式 |
|---|---|---|
| PowerShell 下 `mkdir -p` 失敗 | PowerShell 不支援 bash 語法的多層建立 | 改用 Anaconda Prompt 或分開下 `mkdir` |
| Qdrant 刪除操作報錯 | qdrant-client 新版 API 要求 `FilterSelector` 包裝 filter | 補上 wrapper |
| 分類刪除後 Qdrant 出現重複資料 | 刪除流程中途靜默失敗 | 修正刪除邏輯的錯誤處理 |
| `check_source_hit` 永遠比對失敗 | 比對到系統內部 UUID 檔名（`filename`）而非原始檔名（`original_name`） | 改比對正確欄位 |
| BLEU/ROUGE 中文永遠算出 0 | 底層照空白斷詞，中文句子沒空白會被當成一個巨大 token | 在字元之間插入空白，改用字元層級比對 |
| q007 檢索不到正確段落 | chunk 跨了三個章節邊界，bge-m3 向量被稀釋成「三個主題的平均值」，BM25 關鍵詞密度也被稀釋 | 診斷確認是檢索端問題，非生成模型問題；記錄為已知限制，留待之後優化 chunking 策略 |
| Lambda Function URL 回 403 Forbidden | post-2025 AWS 規則變更，需要額外的 `lambda:InvokeFunction` 權限（與原本的 resource policy 分開） | 補上對應 IAM 權限 |
| DynamoDB Query 在 GSI 上失敗，文件列表無預警變空 | Query 一個 GSI 時，index 的 ARN 需要額外授權，不能只給 table ARN | IAM policy 補上 GSI ARN |
| DeepSeek-R1 生成內容污染指標 | `<think>...</think>` 推理標籤混入 BLEU/ROUGE/faithfulness 判斷的文字 | 在算分前用 `strip_think_tags()` 移除 |

## 待改善方向

- **檢索效能**：`get_all_chunks` 每次查詢都把整個分類的 chunk 全部撈出來重建 BM25 索引，文件量越大越慢，可考慮增量索引或快取
- **Chunking 策略**：目前是固定字數的 sliding window，不管句子/段落邊界，已證實會造成跨章節內容混雜（見 q007）；較好方向是偵測句號/換行/章節標題再切
- **上傳管理**：無檔案大小上限、無重複上傳偵測、無孤兒檔案清理（本機 `backend/uploads/`、雲端 S3 皆是）
- **檢索過濾**：目前無相關度分數門檻，不論分數高低都送進 prompt
- **前端**：無 error boundary、LLM 回應無 Markdown 渲染
- **CI/CD**：`deploy.yml`（GitHub Actions 自動 build + push ECR + 更新 Lambda）架構討論過但未實作，需先建立 OIDC 信任的 IAM 角色
- **安全**：CloudFront 尚未啟用 WAF
- **Infrastructure as Code**：目前雲端資源是手動透過 AWS CLI/Console 建立，尚未轉成 CDK 或 Terraform
- **評估框架**：RAGAS 四大核心指標裡 Context Recall（答案需要的資訊有沒有全部被撈到）尚未實作；`perplexity` 指標跨模型比較時效度有限，較適合同一模型微調前後自比