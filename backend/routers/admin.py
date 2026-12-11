"""
管理員模式用的兩支小 API：
  GET  /api/admin/status  公開：告訴前端「這個環境要不要 token」，本機沒設 token 時前端直接進管理模式
  POST /api/admin/verify  要帶 X-Admin-Token：前端輸入 token 時先驗證，對了才顯示上傳／刪除按鈕
"""
from fastapi import APIRouter, Depends, Response

from services.auth import auth_required, require_admin

router = APIRouter(prefix="/api/admin", tags=["admin"])


@router.get("/status")
async def admin_status():
    return {"auth_required": auth_required()}


@router.post("/verify", status_code=204, dependencies=[Depends(require_admin)])
async def admin_verify():
    return Response(status_code=204)
