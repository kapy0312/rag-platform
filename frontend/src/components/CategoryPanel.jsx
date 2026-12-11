import { useState } from "react";
import { createCategory, deleteCategory } from "../api";

const PRESET_COLORS = [
  "#00D4FF",
  "#7C3AED",
  "#059669",
  "#DC2626",
  "#D97706",
  "#DB2777",
];

// 管理員登入區塊：雲端版（要 token）才顯示；本機沒設 token 時整塊不出現
function AdminBox({ isAdmin, onLogin, onLogout }) {
  const [open, setOpen] = useState(false);
  const [token, setToken] = useState("");
  const [msg, setMsg] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(e) {
    e.preventDefault();
    if (!token.trim()) return;
    setBusy(true);
    setMsg("");
    try {
      const ok = await onLogin(token.trim());
      if (ok) {
        setToken("");
        setOpen(false);
      } else {
        setMsg("token 錯誤");
      }
    } catch (err) {
      setMsg(err.message);
    } finally {
      setBusy(false);
    }
  }

  if (isAdmin) {
    return (
      <div className="flex items-center justify-between text-xs">
        <span className="text-amber-400">🔓 管理模式</span>
        <button onClick={onLogout} className="text-slate-400 hover:text-slate-200">
          登出
        </button>
      </div>
    );
  }

  if (!open) {
    return (
      <button
        onClick={() => setOpen(true)}
        className="w-full text-xs text-slate-500 hover:text-slate-300"
      >
        🔒 管理員登入
      </button>
    );
  }

  return (
    <form onSubmit={submit} className="space-y-1.5">
      <input
        type="password"
        autoComplete="current-password"
        className="w-full bg-slate-800 text-xs rounded px-2 py-1.5 outline-none border border-slate-700 focus:border-amber-500"
        placeholder="管理員 token"
        value={token}
        onChange={(e) => setToken(e.target.value)}
        autoFocus
      />
      {msg && <p className="text-[11px] text-red-400">{msg}</p>}
      <div className="flex gap-1.5">
        <button
          type="submit"
          disabled={busy}
          className="flex-1 text-xs py-1 rounded bg-amber-500 text-slate-900 font-semibold hover:bg-amber-400 disabled:opacity-50"
        >
          {busy ? "驗證中..." : "登入"}
        </button>
        <button
          type="button"
          onClick={() => {
            setOpen(false);
            setToken("");
            setMsg("");
          }}
          className="flex-1 text-xs py-1 rounded border border-slate-700 text-slate-400 hover:text-slate-200"
        >
          取消
        </button>
      </div>
    </form>
  );
}

export default function CategoryPanel({
  categories,
  selected,
  onSelect,
  onRefresh,
  loadError,
  isAdmin,
  adminRequired,
  onLogin,
  onLogout,
}) {
  const [showForm, setShowForm] = useState(false);
  const [form, setForm] = useState({
    name: "",
    description: "",
    color: "#00D4FF",
  });
  const [loading, setLoading] = useState(false);

  async function handleCreate(e) {
    e.preventDefault();
    if (!form.name.trim()) return;
    setLoading(true);
    try {
      await createCategory(form);
      setForm({ name: "", description: "", color: "#00D4FF" });
      setShowForm(false);
      onRefresh();
    } catch (err) {
      alert(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function handleDelete(e, id) {
    e.stopPropagation();
    if (!confirm("刪除此類別將同時刪除所有文件與向量，確定？")) return;
    try {
      await deleteCategory(id);
      if (selected?.id === id) onSelect(null); // 刪掉的正好是選中的類別，右邊不要再顯示它
      onRefresh();
    } catch (err) {
      alert(err.message);
    }
  }

  return (
    <div
      className="flex flex-col h-full"
      style={{
        width: 220,
        background: "#0f1320",
        borderRight: "1px solid #1e2a3a",
      }}
    >
      <div className="p-4 border-b border-slate-800">
        <h2 className="text-xs font-semibold tracking-widest text-slate-400 uppercase mb-3">
          類別
        </h2>
        {isAdmin && (
          <button
            onClick={() => setShowForm((v) => !v)}
            className="w-full text-sm py-1.5 rounded border border-cyan-500 text-cyan-400 hover:bg-cyan-500/10 transition-colors"
          >
            {showForm ? "取消" : "＋ 新增類別"}
          </button>
        )}
      </div>

      {isAdmin && showForm && (
        <form
          onSubmit={handleCreate}
          className="p-4 border-b border-slate-800 space-y-2"
        >
          <input
            className="w-full bg-slate-800 text-sm rounded px-2 py-1.5 outline-none border border-slate-700 focus:border-cyan-500"
            placeholder="類別名稱"
            value={form.name}
            onChange={(e) => setForm((v) => ({ ...v, name: e.target.value }))}
          />
          <input
            className="w-full bg-slate-800 text-sm rounded px-2 py-1.5 outline-none border border-slate-700 focus:border-cyan-500"
            placeholder="描述（選填）"
            value={form.description}
            onChange={(e) =>
              setForm((v) => ({ ...v, description: e.target.value }))
            }
          />
          <div className="flex gap-1.5 flex-wrap">
            {PRESET_COLORS.map((c) => (
              <button
                key={c}
                type="button"
                onClick={() => setForm((v) => ({ ...v, color: c }))}
                className="w-5 h-5 rounded-full transition-transform hover:scale-110"
                style={{
                  background: c,
                  outline: form.color === c ? `2px solid ${c}` : "none",
                  outlineOffset: 2,
                }}
              />
            ))}
          </div>
          <button
            type="submit"
            disabled={loading}
            className="w-full text-sm py-1.5 rounded bg-cyan-500 text-slate-900 font-semibold hover:bg-cyan-400 disabled:opacity-50"
          >
            {loading ? "建立中..." : "建立"}
          </button>
        </form>
      )}

      <div className="flex-1 overflow-y-auto py-2">
        {categories.length === 0 && (
          <p className="text-center text-xs mt-8 px-3 text-slate-600">
            {loadError ? (
              <span className="text-red-400">類別載入失敗</span>
            ) : (
              "尚無類別"
            )}
          </p>
        )}
        {categories.map((cat) => (
          <div
            key={cat.id}
            onClick={() => onSelect(selected?.id === cat.id ? null : cat)}
            className={`flex items-center gap-2 px-3 py-2 mx-2 rounded cursor-pointer group transition-colors ${
              selected?.id === cat.id
                ? "bg-slate-700/60"
                : "hover:bg-slate-800/60"
            }`}
          >
            <span
              className="w-2 h-2 rounded-full flex-shrink-0"
              style={{ background: cat.color }}
            />
            <span className="text-sm flex-1 truncate">{cat.name}</span>
            {isAdmin && (
              <button
                onClick={(e) => handleDelete(e, cat.id)}
                className="opacity-0 group-hover:opacity-100 text-slate-500 hover:text-red-400 text-xs transition-opacity"
              >
                ✕
              </button>
            )}
          </div>
        ))}
      </div>

      {adminRequired && (
        <div className="p-3 border-t border-slate-800">
          <AdminBox isAdmin={isAdmin} onLogin={onLogin} onLogout={onLogout} />
        </div>
      )}
    </div>
  );
}
