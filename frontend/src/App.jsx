import { useState, useEffect, useCallback } from "react";
import {
  getCategories,
  getAdminStatus,
  getAdminToken,
  setAdminToken,
  verifyAdminToken,
} from "./api";
import CategoryPanel from "./components/CategoryPanel";
import DocumentPanel from "./components/DocumentPanel";
import ChatPanel from "./components/ChatPanel";

export default function App() {
  const [categories, setCategories] = useState([]);
  const [selectedCategory, setSelectedCategory] = useState(null);
  const [loadError, setLoadError] = useState(null);
  // adminRequired：null = 還不知道；false = 本機沒設 token（直接是管理模式）；true = 要輸入 token
  const [adminRequired, setAdminRequired] = useState(null);
  const [isAdmin, setIsAdmin] = useState(false);

  const loadCategories = useCallback(async () => {
    try {
      const data = await getCategories();
      setCategories(data);
      setLoadError(null);
    } catch (err) {
      // 舊版只 console.error，畫面看起來像「沒有資料」；現在明確顯示連線失敗
      setLoadError(err.message);
    }
  }, []);

  const checkAdmin = useCallback(async () => {
    try {
      const { auth_required } = await getAdminStatus();
      setAdminRequired(auth_required);
      if (!auth_required) {
        setIsAdmin(true); // 本機沒設 ADMIN_TOKEN：跟以前一樣全部功能直接可用
        return;
      }
      // 這個分頁之前輸入過 token（sessionStorage）：重新整理後再驗證一次
      const saved = getAdminToken();
      if (saved && (await verifyAdminToken(saved))) setIsAdmin(true);
      else {
        setAdminToken("");
        setIsAdmin(false);
      }
    } catch {
      // 連不上後端：先當成一般訪客，錯誤訊息由 loadCategories 的橫幅顯示
      setIsAdmin(false);
    }
  }, []);

  useEffect(() => {
    loadCategories();
    checkAdmin();
  }, [loadCategories, checkAdmin]);

  // api.js 收到 401（token 失效）時會發出這個事件：自動退出管理模式
  useEffect(() => {
    const onUnauthorized = () => setIsAdmin(false);
    window.addEventListener("admin-unauthorized", onUnauthorized);
    return () => window.removeEventListener("admin-unauthorized", onUnauthorized);
  }, []);

  async function handleLogin(token) {
    const ok = await verifyAdminToken(token); // 連不上會丟 Error，交給呼叫端顯示
    if (ok) {
      setAdminToken(token);
      setIsAdmin(true);
    }
    return ok;
  }

  function handleLogout() {
    setAdminToken("");
    setIsAdmin(false);
  }

  function retry() {
    loadCategories();
    checkAdmin();
  }

  return (
    <div style={{ display: "flex", height: "100vh", overflow: "hidden" }}>
      {loadError && (
        <div
          className="fixed top-16 left-1/2 -translate-x-1/2 z-50 flex items-center gap-3 px-4 py-2 rounded border border-red-500/60 bg-red-950/90 text-sm text-red-200 shadow-lg"
          role="alert"
        >
          <span>⚠ 無法載入資料：{loadError}</span>
          <button
            onClick={retry}
            className="px-2 py-0.5 rounded border border-red-400 text-red-100 hover:bg-red-500/20"
          >
            重試
          </button>
        </div>
      )}
      <CategoryPanel
        categories={categories}
        selected={selectedCategory}
        onSelect={setSelectedCategory}
        onRefresh={loadCategories}
        loadError={loadError}
        isAdmin={isAdmin}
        adminRequired={adminRequired}
        onLogin={handleLogin}
        onLogout={handleLogout}
      />
      <DocumentPanel
        category={selectedCategory}
        isAdmin={isAdmin}
        onDocumentsChange={() => {}}
      />
      <ChatPanel categories={categories} selectedCategory={selectedCategory} />
    </div>
  );
}
