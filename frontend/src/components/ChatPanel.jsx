import { useState, useRef, useEffect } from "react";
import { useSSE } from "../hooks/useSSE";
import SourceCard from "./SourceCard";

// 距離底部多少 px 以內，算是「使用者正停在最底部」
const NEAR_BOTTOM_PX = 80;

// 收合狀態下的一行摘要：依檔名分組列出頁碼，例如「納瓦爾寶典.pdf p.186、p.173」
function summarizeSources(sources) {
  const byFile = new Map();
  for (const s of sources) {
    if (!byFile.has(s.original_name)) byFile.set(s.original_name, []);
    byFile.get(s.original_name).push(`p.${s.page_number}`);
  }
  return [...byFile.entries()]
    .map(([name, pages]) => `${name} ${pages.join("、")}`)
    .join("；");
}

export default function ChatPanel({ categories, selectedCategory }) {
  const [queryCategory, setQueryCategory] = useState(null);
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

  // 每次訊息更新（包含每個跳出來的字）：只有停在最底部時才跟著往下捲。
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
    const assistantMsg = { role: "assistant", text: "", sources: [] };
    setMessages((v) => [...v, userMsg, assistantMsg]);
    const idx = messages.length + 1;

    await query({
      question: q,
      categoryId: queryCategory,
      onSources: (sources) => {
        setMessages((v) =>
          v.map((m, i) => (i === idx ? { ...m, sources } : m)),
        );
      },
      onToken: (token) => {
        setMessages((v) =>
          v.map((m, i) => (i === idx ? { ...m, text: m.text + token } : m)),
        );
      },
      onDone: () => {},
    });
  }

  return (
    <div
      className="flex flex-col flex-1 h-full"
      style={{ background: "#0a0e1a" }}
    >
      {/* Header */}
      <div className="flex items-center gap-3 px-4 py-3 border-b border-slate-800">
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
        {messages.map((msg, i) => (
          <div
            key={i}
            className={`flex ${msg.role === "user" ? "justify-end" : "justify-start"}`}
          >
            <div
              className={`max-w-[75%] space-y-3 ${msg.role === "user" ? "items-end" : "items-start"} flex flex-col`}
            >
              <div
                className={`rounded-xl px-4 py-2.5 text-sm leading-relaxed whitespace-pre-wrap ${
                  msg.role === "user"
                    ? "bg-cyan-500/20 text-cyan-100 border border-cyan-500/30"
                    : "bg-slate-800/60 text-slate-200"
                }`}
              >
                {msg.text ||
                  (msg.role === "assistant" &&
                  streaming &&
                  i === messages.length - 1 ? (
                    <span className="animate-pulse text-slate-500">
                      思考中...
                    </span>
                  ) : null)}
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
            </div>
          </div>
        ))}
      </div>

      {/* Input */}
      <div className="p-4 border-t border-slate-800">
        <div className="flex gap-2">
          <input
            className="flex-1 bg-slate-800 border border-slate-700 rounded-lg px-4 py-2.5 text-sm outline-none focus:border-cyan-500 text-slate-200 placeholder-slate-500"
            placeholder="輸入問題..."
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