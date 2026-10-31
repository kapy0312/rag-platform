import { useState, useRef, useEffect } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { useSSE } from "../hooks/useSSE";
import SourceCard from "./SourceCard";

// 回答的 Markdown 樣式：專案沒有裝 Tailwind typography，表格、標題等要自己指定外觀
const MD_COMPONENTS = {
  h1: (p) => (
    <h3 className="text-base font-semibold text-slate-100 mt-3 mb-2" {...p} />
  ),
  h2: (p) => (
    <h3 className="text-base font-semibold text-slate-100 mt-3 mb-2" {...p} />
  ),
  h3: (p) => (
    <h4 className="text-sm font-semibold text-slate-100 mt-3 mb-1" {...p} />
  ),
  p: (p) => <p className="my-2 first:mt-0 last:mb-0" {...p} />,
  strong: (p) => <strong className="font-semibold text-slate-50" {...p} />,
  ul: (p) => <ul className="list-disc pl-5 my-2 space-y-1" {...p} />,
  ol: (p) => <ol className="list-decimal pl-5 my-2 space-y-1" {...p} />,
  table: (p) => (
    <div className="overflow-x-auto my-3">
      <table className="w-full border-collapse text-xs" {...p} />
    </div>
  ),
  th: (p) => (
    <th
      className="border border-slate-600 bg-slate-700/60 px-2 py-1.5 text-left font-semibold"
      {...p}
    />
  ),
  td: (p) => (
    <td className="border border-slate-700 px-2 py-1.5 align-top" {...p} />
  ),
  code: (p) => (
    <code className="bg-slate-900/60 rounded px-1 text-cyan-300" {...p} />
  ),
};

// 距離底部多少 px 以內，算是「使用者正停在最底部」
const NEAR_BOTTOM_PX = 80;

// 回答模式：本地 RAG（固定撈 5 段，qwen3 寫答案）或 Claude agent（自己決定怎麼查）
const MODES = [
  { value: "rag", label: "本地 RAG", hint: "qwen3，免費" },
  { value: "agent", label: "Claude Agent", hint: "自己查資料，付費" },
];

// 雲端版沒有 Anthropic 金鑰（避免公開網站被亂打而花錢），build 時用 VITE_ENABLE_AGENT=false 隱藏 agent 切換。
// 本機 npm run dev 沒設定這個變數，預設顯示
const AGENT_ENABLED = import.meta.env.VITE_ENABLE_AGENT !== "false";

// 收合狀態下的一行摘要：依檔名分組列出頁碼，例如「納瓦爾寶典.pdf p.186、p.173」
// agent 讀過的整頁原文標成「p.1（整頁）」，跟搜尋到的段落區分
function summarizeSources(sources) {
  const byFile = new Map();
  for (const s of sources) {
    if (!byFile.has(s.original_name)) byFile.set(s.original_name, []);
    byFile
      .get(s.original_name)
      .push(`p.${s.page_number}${s.kind === "page" ? "（整頁）" : ""}`);
  }
  return [...byFile.entries()]
    .map(([name, pages]) => `${name} ${pages.join("、")}`)
    .join("；");
}

// agent 的一個查詢步驟，轉成一行人看得懂的文字
function describeStep(step) {
  if (step.error) return `⚠ ${step.message}`;
  if (step.tool === "search_documents") {
    const hits = (step.hits ?? []).join("、") || "沒有結果";
    return `搜尋「${step.input?.query}」→ ${hits}`;
  }
  if (step.tool === "get_page") {
    return `讀取第 ${step.input?.page_number} 頁完整原文（${step.chars ?? 0} 字）`;
  }
  return step.tool;
}

// agent 查詢過程：查詢中整個展開即時更新；查完收合成一行，點開可以回看
function AgentSteps({ steps, live }) {
  if (!steps?.length) return null;
  const list = (
    <ol className="space-y-1 text-[11px] text-slate-400">
      {steps.map((s, i) => (
        <li key={i} className="flex gap-2">
          <span className="text-slate-600 flex-shrink-0">{i + 1}.</span>
          <span className={s.error ? "text-amber-400" : ""}>
            {describeStep(s)}
          </span>
        </li>
      ))}
    </ol>
  );
  if (live) {
    return (
      <div className="w-full rounded-lg border border-violet-500/20 bg-violet-500/5 px-3 py-2">
        {list}
      </div>
    );
  }
  return (
    <details className="w-full group">
      <summary className="flex items-center gap-2 cursor-pointer select-none list-none text-[11px] text-violet-400/70 hover:text-violet-300 [&::-webkit-details-marker]:hidden">
        <span className="transition-transform group-open:rotate-90">▶</span>
        <span>查詢過程（{steps.length} 步）</span>
      </summary>
      <div className="mt-2 rounded-lg border border-violet-500/20 bg-violet-500/5 px-3 py-2">
        {list}
      </div>
    </details>
  );
}

export default function ChatPanel({ categories, selectedCategory }) {
  const [queryCategory, setQueryCategory] = useState(null);
  const [mode, setMode] = useState("rag");
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const { query, streaming, abort } = useSSE();
  const scrollRef = useRef(null);
  const stickToBottomRef = useRef(true);

  // 左邊點選分類時，查詢範圍跟著切換；取消選取則回到「全部類別」。
  // 之後仍可手動改下拉選單覆蓋
  useEffect(() => {
    setQueryCategory(selectedCategory ? selectedCategory.id : null);
  }, [selectedCategory]);

  // 使用者捲動時記錄「是否停在最底部」：往上捲著看舊內容時，新字進來不會把畫面拉走
  function handleScroll() {
    const el = scrollRef.current;
    if (!el) return;
    stickToBottomRef.current =
      el.scrollHeight - el.scrollTop - el.clientHeight < NEAR_BOTTOM_PX;
  }

  // 每次訊息更新（包含每個跳出來的字、agent 的每個查詢步驟）：只有停在最底部時才跟著往下捲。
  // 直接設定 scrollTop（不用 smooth），避免每個字都觸發一次捲動動畫造成畫面抖動
  useEffect(() => {
    const el = scrollRef.current;
    if (el && stickToBottomRef.current) {
      el.scrollTop = el.scrollHeight;
    }
  }, [messages]);

  async function handleSend() {
    const q = input.trim();
    if (!q || streaming) return;
    setInput("");
    stickToBottomRef.current = true; // 自己送出新問題時，一定捲到最底看回答

    const userMsg = { role: "user", text: q };
    const assistantMsg = {
      role: "assistant",
      text: "",
      sources: [],
      mode,
      steps: [],
      usage: null,
      error: null,
    };
    setMessages((v) => [...v, userMsg, assistantMsg]);
    const idx = messages.length + 1;
    const update = (fn) =>
      setMessages((v) => v.map((m, i) => (i === idx ? fn(m) : m)));

    await query({
      question: q,
      categoryId: queryCategory,
      mode,
      onSources: (sources) => update((m) => ({ ...m, sources })),
      onToken: (token) => update((m) => ({ ...m, text: m.text + token })),
      onStep: (step) => update((m) => ({ ...m, steps: [...m.steps, step] })),
      onUsage: (usage) => update((m) => ({ ...m, usage })),
      onError: (error) => update((m) => ({ ...m, error })),
      onDone: () => {},
    });
  }

  return (
    <div
      className="flex flex-col flex-1 h-full"
      style={{ background: "#0a0e1a" }}
    >
      {/* Header */}
      <div className="flex items-center gap-3 px-4 py-3 border-b border-slate-800 flex-wrap">
        <span className="text-xs text-slate-400">查詢範圍：</span>
        <select
          value={queryCategory ?? ""}
          onChange={(e) =>
            setQueryCategory(
              e.target.value === "" ? null : Number(e.target.value),
            )
          }
          className="text-sm bg-slate-800 border border-slate-700 rounded px-2 py-1 outline-none focus:border-cyan-500 text-slate-200"
        >
          <option value="">全部類別</option>
          {categories.map((c) => (
            <option key={c.id} value={c.id}>
              {c.name}
            </option>
          ))}
        </select>

        {/* 回答模式切換：查詢中不能切，避免同一則回答混到兩種模式；雲端版不顯示 */}
        {AGENT_ENABLED && (
        <div className="flex items-center gap-2 ml-auto">
          <span className="text-xs text-slate-400">回答模式：</span>
          <div className="flex rounded-lg border border-slate-700 overflow-hidden">
            {MODES.map((m) => (
              <button
                key={m.value}
                onClick={() => setMode(m.value)}
                disabled={streaming}
                title={m.hint}
                className={`px-3 py-1 text-xs transition-colors disabled:cursor-not-allowed ${
                  mode === m.value
                    ? m.value === "agent"
                      ? "bg-violet-500/30 text-violet-200"
                      : "bg-cyan-500/20 text-cyan-200"
                    : "bg-slate-800 text-slate-400 hover:text-slate-200"
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>
        </div>
        )}
      </div>

      {/* Messages */}
      <div
        ref={scrollRef}
        onScroll={handleScroll}
        className="flex-1 overflow-y-auto p-4 space-y-6"
      >
        {messages.length === 0 && (
          <div className="flex flex-col items-center justify-center h-full text-slate-600 space-y-2">
            <p className="text-2xl">⚡</p>
            <p className="text-sm">上傳 PDF 後輸入問題開始查詢</p>
          </div>
        )}
        {messages.map((msg, i) => {
          const isLive =
            msg.role === "assistant" && streaming && i === messages.length - 1;
          const isAgent = msg.mode === "agent";
          return (
            <div
              key={i}
              className={`flex ${msg.role === "user" ? "justify-end" : "justify-start"}`}
            >
              <div
                className={`max-w-[75%] space-y-3 ${msg.role === "user" ? "items-end" : "items-start"} flex flex-col`}
              >
                {isAgent && <AgentSteps steps={msg.steps} live={isLive} />}

                <div
                  className={`rounded-xl px-4 py-2.5 text-sm leading-relaxed ${
                    msg.role === "user"
                      ? "bg-cyan-500/20 text-cyan-100 border border-cyan-500/30 whitespace-pre-wrap"
                      : "bg-slate-800/60 text-slate-200"
                  }`}
                >
                  {msg.role === "assistant" && msg.text ? (
                    <ReactMarkdown
                      remarkPlugins={[remarkGfm]}
                      components={MD_COMPONENTS}
                    >
                      {msg.text}
                    </ReactMarkdown>
                  ) : null}
                  {msg.role === "user" && msg.text}
                  {!msg.text &&
                    (isLive ? (
                      <span className="animate-pulse text-slate-500">
                        {isAgent ? "Claude 查詢資料中..." : "思考中..."}
                      </span>
                    ) : null)}
                  {msg.error && (
                    <span className="block text-red-400 text-xs mt-1">
                      發生錯誤：{msg.error}
                    </span>
                  )}
                </div>

                {msg.role === "assistant" && msg.sources?.length > 0 && (
                  // 參考來源預設收合，只佔一行；點標題才展開完整卡片
                  <details className="w-full group">
                    <summary className="flex items-center gap-2 cursor-pointer select-none list-none text-[11px] text-slate-500 hover:text-slate-300 [&::-webkit-details-marker]:hidden">
                      <span className="transition-transform group-open:rotate-90">
                        ▶
                      </span>
                      <span className="flex-shrink-0">
                        參考來源（{msg.sources.length}）
                      </span>
                      <span className="truncate text-slate-600 group-hover:text-slate-400">
                        {summarizeSources(msg.sources)}
                      </span>
                    </summary>
                    <div className="mt-2 space-y-2">
                      {msg.sources.map((s, j) => (
                        <SourceCard key={j} source={s} />
                      ))}
                    </div>
                  </details>
                )}

                {/* agent 才有：用了哪個模型、查了幾次、這題花多少錢 */}
                {isAgent && msg.usage && (
                  <div className="text-[11px] text-slate-600">
                    Claude Agent · 查詢 {msg.usage.tool_calls} 次 · 約 $
                    {msg.usage.cost_usd.toFixed(4)}
                  </div>
                )}
              </div>
            </div>
          );
        })}
      </div>

      {/* Input */}
      <div className="p-4 border-t border-slate-800">
        <div className="flex gap-2">
          <input
            className="flex-1 bg-slate-800 border border-slate-700 rounded-lg px-4 py-2.5 text-sm outline-none focus:border-cyan-500 text-slate-200 placeholder-slate-500"
            placeholder={
              mode === "agent"
                ? "輸入問題（Claude Agent 模式）..."
                : "輸入問題..."
            }
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && !e.shiftKey && handleSend()}
            disabled={streaming}
          />
          <button
            onClick={streaming ? abort : handleSend}
            className={`px-4 py-2.5 rounded-lg text-sm font-medium transition-colors ${
              streaming
                ? "bg-red-500/20 text-red-400 border border-red-500/30 hover:bg-red-500/30"
                : mode === "agent"
                  ? "bg-violet-500 text-white hover:bg-violet-400"
                  : "bg-cyan-500 text-slate-900 hover:bg-cyan-400"
            }`}
          >
            {streaming ? "停止" : "送出"}
          </button>
        </div>
      </div>
    </div>
  );
}
