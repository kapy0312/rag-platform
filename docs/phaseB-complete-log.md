# Phase B 完整紀錄：讓 Claude 自己查資料（新手版）

> 日期：2026-10-29 ～ 2026-10-30
> 專案：rag-platform（github.com/kapy0312/rag-platform）
> 相關 commit：`5dc1e20`（B-1 後端 agent）、B-2 評估與 agent 修正、B-3 前端
> 花費：約 1.32 美元（Phase C + B 合計約 1.8 美元，儲值 5 美元剩約 3.2 美元）

---

## 1. 這個階段在幹嘛？一句話版

**原本是「老師幫你翻好 5 頁，你只能看這 5 頁作答」；Phase B 改成「整本書給你，你想翻哪就翻哪」。**

用開書考來比喻：

| | 原本的 RAG | Phase B 的 agent |
|---|---|---|
| 誰找資料 | 系統搜一次，固定挑 5 段 | Claude 自己決定搜什麼、搜幾次 |
| 資料不夠怎麼辦 | 沒辦法，只能硬寫 | 換關鍵字再搜，或直接讀整頁 |
| 誰寫答案 | qwen3:14b | Claude Haiku 4.5 |

為什麼要做？

1. **補 Phase 0、C 發現的弱點**：q009 那張表被切成兩半，只撈到前半，qwen3 就自己編了第四列。
2. **職缺要求**：Claude API 的 tool use（讓模型呼叫你寫的工具）實作經驗。

---

## 2. 用到了哪些技術？

### 2.1 Agent 是什麼

**agent = 會自己決定下一步要做什麼的 AI。**

一般的 AI 呼叫是「問一次、答一次」。agent 是一個迴圈：

```
Claude 想：我需要什麼資料？
  ↓
呼叫工具（例如搜尋）
  ↓
看結果：夠了嗎？
  ├─ 不夠 → 回到第一步
  └─ 夠了 → 寫答案
```

### 2.2 Tool use（工具呼叫）

Phase C 也用過 tool use，但用法不一樣：

| | Phase C（裁判） | Phase B（agent） |
|---|---|---|
| 目的 | 強制 Claude 用固定格式填表 | 讓 Claude 真的去查資料 |
| 工具做什麼 | 什麼都不做，只是一張表格 | 真的去執行搜尋、讀頁面 |
| 呼叫幾次 | 一定一次（`tool_choice` 強制） | 它自己決定，0 次到很多次 |

這次給 Claude 兩個工具：

| 工具 | 白話 | 背後做什麼 |
|---|---|---|
| `search_documents` | 搜尋知識庫 | 呼叫 `retrieve()`：bge-m3 + BM25 + rerank |
| `get_page` | 讀某一頁完整原文 | 呼叫 `get_page_content()`：讀 PDF 那一頁 |

**重點：找資料還是在你電腦上跑的**（bge-m3、BM25、reranker）。Claude 只負責動腦。

### 2.3 一輪對話長什麼樣

```
你 → Claude：「列出表格裡每章的解藥」
Claude → 你：「我要呼叫 search_documents(核心內容架構表格 解藥)」  ← stop_reason = tool_use
你的程式：真的去搜，把 5 段資料回給 Claude
Claude → 你：「我要呼叫 get_page(第 1 頁)」
你的程式：讀第 1 頁，回給 Claude
Claude → 你：「答案是……」                                      ← stop_reason = end_turn，結束
```

程式只要看 `stop_reason`：是 `tool_use` 就幫它執行工具、繼續迴圈；不是就代表它寫完了。

### 2.4 Prompt caching（快取）

agent 每一輪都要把**前面所有對話重送一次**給 Claude，越後面越長、越貴。

prompt caching：在訊息上打一個「快取標記」，下一輪重送時，標記之前的內容只收 **一成價格**。實測一題讀了 6500 個快取 token，那部分幾乎不花錢。

為什麼不用 Phase C 的 Batch API 半價？因為 agent 每一輪都要**等上一輪的結果**才知道下一步，沒辦法一次全部送出去。

### 2.5 SSE 事件

`/api/query` 原本用 SSE（伺服器一段一段推資料給前端）送三種事件：`sources`、`token`、`done`。

agent 多了三種：

| 事件 | 內容 |
|---|---|
| `step` | 每次呼叫工具：搜了什麼、撈到哪幾頁 |
| `usage` | 用了多少 token、花多少錢 |
| `error` | 中途出錯 |

舊事件格式不變，所以 `run_eval.py` 跟前端原本的解析邏輯可以沿用。

---

## 3. 每一步做了什麼

### B-0：小試腳本（確認做法可行）

**檔案**：`backend/eval/tools/agent_demo.py`

一支獨立腳本，透過 HTTP 呼叫已經存在的 `/api/search` 跟整頁 API，**完全不改後端**。試錯了刪掉就好。

```powershell
python tools\agent_demo.py
```

**結果**：q009 搜 1 次、讀第 1 頁 1 次，四章完整正確。我拿原始 PDF 逐字核對，第四列「鬧中取靜，忙裡偷閒（動靜平衡與情緒調節）」一字不差。花費 0.0154 美元。

但輸出只印了搜尋結果的前幾個字，**看不出第一次搜尋有沒有撈到第四列**，所以 B-1 加上了「撈到哪幾頁、哪個 chunk」的紀錄。

### B-1：做成正式的後端 API

**為什麼要搬進後端**：B-0 的腳本在後端「外面」，每次查資料都要像打電話一樣發 HTTP 請求。搬進後端「裡面」之後：

- 前端才能用（網頁只能呼叫後端 API）
- 直接呼叫函式，少一層網路出錯的機會
- 跟 `/api/query`、`/api/search`、MCP Server 用同一個 `retrieve()`，檢索結果保證一致

**新增／修改的檔案**：

| 檔案 | 做什麼 |
|---|---|
| `services/agent.py`（新） | agent 迴圈、兩個工具、收集資料來源、算花費 |
| `services/pages.py`（新） | 讀整頁原文，從 `documents.py` 搬出來共用 |
| `routers/agent.py`（新） | `POST /api/agent/query` |
| `routers/documents.py` | 整頁 API 改成呼叫 `pages.py`，行為不變 |
| `main.py` | 掛上新 router |
| `requirements.txt` | 加 `anthropic==2.3.0` |

**`use_tools` 參數**：
- `true`：agent 模式
- `false`：對照組，跟 `/api/query` 一樣固定撈 5 段，只是改由 Claude 寫答案

**測試**：

```powershell
python tools\agent_api_test.py          # agent
python tools\agent_api_test.py --fixed  # 對照組
```

**結果**：

| | 第一次搜尋撈到 | 答案 |
|---|---|---|
| agent | p.1 chunk0、**p.1 chunk1**、p.7、p.10、p.10 | 四章完整 |
| 對照組 | p.1 chunk0、p.10、p.10、p.5、p.3（沒有 chunk1） | 只列三章 |

**意外發現**：agent 不是「發現表格不完整才補讀」，而是自己把問題改寫成「核心內容架構表格 章節 菜根譚 解藥 正念機制」，**第一次搜尋就撈到了 chunk1**。後面讀整頁只是確認。

### B-2：用評估腳本跑完整 15 題

**`run_eval.py` 新增 `--api` 參數**：

| 參數 | 評估哪一套 |
|---|---|
| `--api rag`（預設） | 原本的 qwen3 RAG |
| `--api agent-fixed` | Claude 對照組 |
| `--api agent` | Claude agent |

```powershell
python run_eval.py --testset eval_testset_caigentan.json --category-id 3 --api agent-fixed --judge claude
python run_eval.py --testset eval_testset_caigentan.json --category-id 3 --api agent --judge claude
```

報表多記錄 `agent_steps`（查詢過程）跟 `agent_usage`（花費），彙總多了寫答案總花費、平均查詢次數。

#### agent 修了三版

**v1：反問使用者**

q002 問「這本書是設計給什麼時候看的？」，agent 一次都沒搜尋，直接回答：

> 「我需要先了解一下這是哪一本書。您能告訴我是哪本書嗎？」

而且**評估程式漏算了這題**：沒查資料就沒有來源，程式跳過不判、也不算進分母，忠實度變成 11/11 = 1.000，看起來完美。

修正：
- 指令加上「『這本書』『這份報告』都是指知識庫文件，一律先搜尋，不要反問」
- `run_eval.py`：沒查資料就回答，直接算「沒有根據」

**v2：查太多，被強制停下時答案只剩半句**

q002 修好了，但分數反而掉到 10/12、拒答 2/3：

- q011（定價，書裡沒有）：查了 **11 次**，把第 1～9 頁一頁一頁翻完，最後答案只有「讓我查看第 10 頁和之後的內容。」
- q008：找不存在的第五章，答案只剩「讓我搜尋確認是否有第五章」

**根本原因**：「查到上限就強制停」只做了一半。用 `tool_choice: none` 禁止它再用工具，但**沒告訴它次數用完了**。Claude 不知道，還在說「讓我再查…」，話講到一半就被當成最終答案。

修正：
- 每題最多查 6 次（`MAX_TOOL_CALLS`）
- 次數用完時，除了禁止工具，還附上一段「系統通知：查詢次數已用完，立刻根據目前資料回答」
- 指令：「換 2～3 種關鍵字找不到就判定資料中沒有」「get_page 只讀搜尋結果指向的頁，不要逐頁翻」

**v3：穩定**

q011 查 2 次就回答「資料中沒有這項資訊」，花費從 0.043 降到 0.019 美元。整體 12/12、拒答 3/3、平均每題查 1.4 次。

#### 最終比較

| | qwen3 RAG | Claude 對照組 | Claude agent |
|---|---|---|---|
| 人工逐題確認的忠實度 | 11/12 | 12/12 | **12/12** |
| q009 表格第四列 | ❌ | ❌ | ✅ |
| 拒答 | 3/3 | 3/3 | 3/3 |
| 平均每題查幾次 | 1 | 1 | 1.4 |
| 每題寫答案花費 | 0 | 0.0066 美元 | 0.0148 美元 |
| 每題耗時 | 約 85 秒 | 約 32 秒 | 約 37 秒 |

- **換成 Claude**（qwen3 → 對照組）：錯字與亂編不見了
- **自己翻書**（對照組 → agent）：結構題答完整了
- **代價**：每題貴一倍多

#### 順便發現的評估問題

| 發現 | 說明 |
|---|---|
| Claude 裁判漏看錯字 | qwen3 把「終極平靜」寫成「終極靜」，Claude 判「逐字有根據」 |
| Claude 裁判有浮動 | 對照組跟 qwen3 RAG 段落完全一樣，檢索精確度卻判成 0.900 vs 0.914 |
| 關鍵字拒答對 Claude 完全失效 | 對照組 3 題全被關鍵字誤判（0/3） |
| 引文檢查抓到真的改字 | 「不受外界**評價與物質波動影響**的」被引成「不受外界**干擾**的」，兩位裁判都沒發現 |
| 引文檢查被 Markdown 誤導 | Claude 在引文裡用 `**粗體**`，比對前沒拿掉星號；已修正 |

### B-3：前端

**檔案**：`ChatPanel.jsx`、`useSSE.js`、`vite.config.js`

**新功能**：
- 右上角「本地 RAG｜Claude Agent」切換，查詢中不能切；Agent 模式送出按鈕變紫色
- Agent 查詢時即時顯示每一步（搜什麼、撈到哪幾頁、讀了哪頁），查完收合成「查詢過程（N 步）」
- 回答下方顯示「Claude Agent · 查詢 2 次 · 約 $0.0152」
- 參考來源區分段落與「p.1（整頁）」
- 回答用 `react-markdown` + `remark-gfm` 顯示：表格有格線、標題、粗體

**修掉的舊 bug**：`useSSE.js` 的 `eventType` 放在迴圈裡，每收到一塊串流資料就被清空。如果 `event: sources` 跟 `data: …` 剛好被切在兩塊，前端不知道那段資料是什麼，參考來源整個消失。原本 sources 很短很少遇到，agent 的 sources 是好幾段完整原文，很容易被切開。

**筆電連不上**：Vite 預設只接受本機連線。`vite.config.js` 加 `host: true` 後，筆電透過 Tailscale 連 桌機的 Tailscale 位址（port 5173） 就能用。後端維持只聽本機，由 Vite 的 proxy 轉發，比較安全。

---

## 4. 遇到的問題與解法

| 問題 | 原因 | 解法 |
|---|---|---|
| agent 反問「是哪本書」 | 「這本書」對 Claude 來說沒有上下文 | 指令規定一律先搜尋、不准反問 |
| 評估程式漏算沒查資料的題目 | 沒有來源就跳過、不算進分母 | 沒查資料就回答直接算沒有根據 |
| agent 逐頁翻整本書 | 「一律先搜尋」讓它太積極 | 每題最多 6 次、換 2～3 種關鍵字找不到就停 |
| 強制停止後答案只剩「讓我再查」 | 只禁止工具，沒告訴它要回答 | 附上「次數用完，立刻回答」的系統通知 |
| 引文檢查假警報 | Markdown 粗體符號 | 比對前移除 `*`、`_` |
| 前端參考來源可能消失 | `eventType` 每塊資料被清空 | 移到迴圈外 |
| 回答顯示一堆 `##`、`|` | 前端沒轉換 Markdown | 加 react-markdown + remark-gfm |
| 筆電連不上前端 | Vite 預設只聽 localhost | `host: true` |
| 開頭老是「完美！」 | Haiku 不太遵守這種小規定 | 不影響內容，沒處理 |

---

## 5. 這個階段的結論

1. **agentic RAG 做出來了，而且有用**：被切成兩半的表格，只有 agent 答完整。
2. **三組對照才分得出效果來自哪裡**：換 Claude 解決錯字與亂編，自主檢索解決資料不齊。
3. **做 agent 最難的是「何時該停」**：修了三版，從反問、逐頁亂翻，到每題平均 1.4 次就收手。
4. **評估 agent 有專屬的坑**：裁判要看到 agent 看過的全部資料；沒查資料的答案不能被跳過。
5. **Claude 裁判也會浮動、會漏看**：分數要搭配規則檢查與人工抽查。

---

## 6. 花費

| 步驟 | 花費（美元） |
|---|---|
| B-0 小試 | 0.015 |
| B-1 API 測試 | 0.04 |
| B-2 對照組 | 0.185 |
| B-2 agent v1 | 0.349 |
| B-2 agent v2 | 0.387 |
| B-2 agent v3 | 0.318 |
| B-3 前端測試 | 0.03 |
| **合計** | **約 1.32** |

agent 重跑三版是超出預估的主因。Phase C + B 合計約 1.8 美元。

---

## 7. 新增與修改的檔案

| 檔案 | 狀態 | 說明 |
|---|---|---|
| `backend/services/agent.py` | 新增 | agent 迴圈、工具、停止條件、快取、花費 |
| `backend/services/pages.py` | 新增 | 整頁原文讀取（共用） |
| `backend/routers/agent.py` | 新增 | `POST /api/agent/query` |
| `backend/routers/documents.py` | 修改 | 整頁 API 改呼叫 `pages.py` |
| `backend/main.py` | 修改 | 掛上 agent router |
| `backend/requirements.txt` | 修改 | `anthropic==2.3.0` |
| `backend/eval/run_eval.py` | 修改 | `--api`、沒查資料算沒有根據、引文比對去 Markdown |
| `backend/eval/tools/agent_demo.py` | 新增 | B-0 小試 |
| `backend/eval/tools/agent_api_test.py` | 新增 | 打 agent API 印出過程 |
| `backend/eval/reports/*_agentfixed_claude.json` | 新增 | 對照組報表 |
| `backend/eval/reports/*_agent_claude.json`（含 v1、v2） | 新增 | agent 三版報表 |
| `frontend/src/components/ChatPanel.jsx` | 修改 | 模式切換、查詢過程、花費、Markdown |
| `frontend/src/hooks/useSSE.js` | 修改 | agent 事件、修 eventType bug |
| `frontend/vite.config.js` | 修改 | `host: true` |
| `frontend/package.json` | 修改 | react-markdown、remark-gfm |

---

## 8. 下一步：Phase D（遠端 MCP）

Phase A 做的 MCP Server 只能在你電腦上的 Claude Desktop 用（stdio，本機程式對本機程式）。Phase D 要把它搬上 AWS，改成 Streamable HTTP，讓任何地方的 Claude 都能連到你的知識庫。雲端版要用 agent 的話，Anthropic key 也要一起放進 Secrets Manager。
