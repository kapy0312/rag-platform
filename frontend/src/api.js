const BASE = '/api'

// ============================================================
// 管理員 token：存在 sessionStorage
//   - 重新整理頁面不用重打；關掉分頁就自動清掉
//   - 不用 localStorage（關掉瀏覽器也不會清，留在電腦上的時間太長）
//   - 真正的防線在後端：前端藏按鈕只是介面，沒帶對 token 後端一律回 401
// ============================================================
const TOKEN_KEY = 'rag_admin_token'

export function getAdminToken() {
    try { return sessionStorage.getItem(TOKEN_KEY) || '' } catch { return '' }
}

export function setAdminToken(token) {
    try {
        if (token) sessionStorage.setItem(TOKEN_KEY, token)
        else sessionStorage.removeItem(TOKEN_KEY)
    } catch { /* 瀏覽器禁用 storage 時就只是不記住 */ }
}

// 把失敗的回應轉成看得懂的一句話：後端 FastAPI 回 {"detail": "..."}；
// Lambda 被限流或掛掉時 CloudFront 回的是 HTML，不能整包顯示給使用者
export async function readError(r) {
    let text = ''
    try { text = await r.text() } catch { /* 讀不到內容就只看狀態碼 */ }
    try {
        const detail = JSON.parse(text).detail
        if (detail) return typeof detail === 'string' ? detail : JSON.stringify(detail)
    } catch { /* 不是 JSON */ }
    if (r.status === 401) return '管理員 token 無效，請重新輸入'
    if (r.status === 413) return '檔案太大'
    if (r.status === 429 || r.status === 503) return `伺服器忙碌或暫停服務中（HTTP ${r.status}），請稍後再試`
    if (r.status >= 500) return `伺服器錯誤（HTTP ${r.status}），請稍後再試`
    return `請求失敗（HTTP ${r.status}）`
}

// 所有 API 共用：admin=true 的請求自動帶 token；連不上、回錯誤都轉成 Error(訊息)
async function request(path, { admin = false, headers = {}, ...opts } = {}) {
    const h = { ...headers }
    if (admin) {
        const token = getAdminToken()
        if (token) h['X-Admin-Token'] = token   // 本機沒設 token 時不送，後端也不檢查
    }
    let r
    try {
        r = await fetch(`${BASE}${path}`, { ...opts, headers: h })
    } catch {
        throw new Error('連不上伺服器，請確認網路或稍後再試')
    }
    if (!r.ok) {
        if (r.status === 401 && admin) {
            // token 失效（例如後端換了 token）：清掉並通知 App 退出管理模式
            setAdminToken('')
            window.dispatchEvent(new Event('admin-unauthorized'))
        }
        throw new Error(await readError(r))
    }
    return r
}

// ---------------- 管理員 ----------------
export async function getAdminStatus() {
    return (await request('/admin/status')).json()   // { auth_required: true/false }
}

// 驗證 token：對了回 true、錯了回 false；其他錯誤（連不上等）丟出 Error
export async function verifyAdminToken(token) {
    let r
    try {
        r = await fetch(`${BASE}/admin/verify`, { method: 'POST', headers: { 'X-Admin-Token': token } })
    } catch {
        throw new Error('連不上伺服器，請確認網路或稍後再試')
    }
    if (r.status === 204) return true
    if (r.status === 401) return false
    throw new Error(await readError(r))
}

// ---------------- 類別 ----------------
export async function getCategories() {
    return (await request('/categories')).json()
}

export async function createCategory(data) {
    const r = await request('/categories', {
        admin: true,
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(data),
    })
    return r.json()
}

export async function deleteCategory(id) {
    await request(`/categories/${id}`, { admin: true, method: 'DELETE' })
}

// ---------------- 文件 ----------------
export async function getDocuments(categoryId) {
    return (await request(`/documents?category_id=${categoryId}`)).json()
}

export async function uploadDocument(file, categoryId) {
    const fd = new FormData()
    fd.append('file', file)
    fd.append('category_id', categoryId)
    return (await request('/documents/upload', { admin: true, method: 'POST', body: fd })).json()
}

export async function deleteDocument(id) {
    await request(`/documents/${id}`, { admin: true, method: 'DELETE' })
}

export async function getDocumentStatus(id) {
    return (await request(`/documents/${id}/status`)).json()
}
