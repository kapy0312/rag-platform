"""
管理員驗證：會改資料的 API（新增／刪除分類、上傳／刪除文件）才需要。
查詢、問答、Agent、MCP 用的讀取 API 維持公開，不經過這裡。

token 從哪裡來：
  RAG_ENV=cloud -> Secrets Manager（SECRETS_NAME 指向的 secret）裡的 ADMIN_TOKEN 欄位
                   讀不到就「鎖死」：寫入一律回 503，不會因為忘了設定就變成全開
  RAG_ENV=local -> backend/.env 的 ADMIN_TOKEN
                   沒設就不檢查（本機開發照舊）；有設就跟雲端一樣要帶 token

前端用 HTTP 標頭 X-Admin-Token 送 token。
"""
import hmac
import os
from typing import Optional

from fastapi import Header, HTTPException

RAG_ENV = os.getenv("RAG_ENV", "local")
ADMIN_HEADER = "X-Admin-Token"


def _load_admin_token() -> Optional[str]:
    if RAG_ENV == "cloud":
        from services.secrets_loader import load_secret
        token = load_secret(os.environ["SECRETS_NAME"]).get("ADMIN_TOKEN")
    else:
        token = os.getenv("ADMIN_TOKEN")
    token = (token or "").strip()
    return token or None   # 空字串當成沒設定


# 模組載入時讀一次（雲端是 Lambda 冷啟動時讀一次），之後每個請求直接比對
ADMIN_TOKEN = _load_admin_token()


def auth_required() -> bool:
    """這個環境要不要管理員 token。雲端一律要；本機有設 ADMIN_TOKEN 才要"""
    return RAG_ENV == "cloud" or ADMIN_TOKEN is not None


async def require_admin(x_admin_token: Optional[str] = Header(default=None)) -> None:
    """FastAPI 依賴：掛在寫入類 API 上，token 不對就擋下來"""
    if not auth_required():
        return  # 本機沒設 token：不檢查

    if ADMIN_TOKEN is None:
        # 雲端卻讀不到 token = 設定有缺，寧可全部擋下也不能放行
        raise HTTPException(status_code=503, detail="伺服器未設定管理員 token，暫停寫入功能")

    # compare_digest：比對時間跟「猜對幾個字」無關，避免用回應快慢一個字一個字猜 token
    if not x_admin_token or not hmac.compare_digest(
        x_admin_token.encode("utf-8"), ADMIN_TOKEN.encode("utf-8")
    ):
        raise HTTPException(status_code=401, detail="管理員 token 無效")
