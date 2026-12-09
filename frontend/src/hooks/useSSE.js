import { useState, useRef, useCallback } from 'react'

// mode：
//   'rag'   → /api/query：固定撈 5 段，本地 qwen3 逐字串流回答（原本的行為）
//   'agent' → /api/agent/query：Claude 自己決定搜幾次、讀哪頁，查完才一次回答
//             查詢過程用 step 事件即時回報，最後附 usage（token 與花費）
export function useSSE() {
    const [streaming, setStreaming] = useState(false)
    const abortRef = useRef(null)

    const query = useCallback(async ({
        question, categoryId, topK = 5, mode = 'rag',
        onSources, onToken, onStep, onUsage, onError, onDone,
    }) => {
        setStreaming(true)
        const controller = new AbortController()
        abortRef.current = controller

        const url = mode === 'agent' ? '/api/agent/query' : '/api/query'
        // RAG 模式開 rerank（評估結果的建議設定）；雲端沒有 reranker，後端會自動略過
        const body = mode === 'agent'
            ? { question, category_id: categoryId ?? null, use_tools: true }
            : { question, category_id: categoryId ?? null, top_k: topK, use_rerank: true }

        try {
            const resp = await fetch(url, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(body),
                signal: controller.signal,
            })

            if (!resp.ok) {
                // 例如 agent 模式沒設定 API key 時後端回 503，把 detail 顯示給使用者
                let detail = await resp.text()
                try { detail = JSON.parse(detail).detail ?? detail } catch { /* 不是 JSON 就用原文 */ }
                throw new Error(detail)
            }

            const reader = resp.body.getReader()
            const decoder = new TextDecoder()
            let buffer = ''
            // eventType 要放在 while 迴圈外面：
            // 舊版放在迴圈裡，每收到一塊資料就被清空。如果「event: sources」那一行跟
            // 「data: ...」那一行剛好被切在兩塊資料裡，data 就會因為不知道事件類型而被丟掉。
            // 原本 /api/query 的 sources 很短，很少遇到；agent 的 sources 是好幾段完整原文，很容易被切開
            let eventType = ''

            while (true) {
                const { done, value } = await reader.read()
                if (done) break
                buffer += decoder.decode(value, { stream: true })
                const lines = buffer.split('\n')
                buffer = lines.pop()

                for (const line of lines) {
                    if (line.startsWith('event:')) {
                        eventType = line.slice(6).trim()
                    } else if (line.startsWith('data:')) {
                        const data = JSON.parse(line.slice(5).trim())
                        if (eventType === 'sources') onSources?.(data)
                        else if (eventType === 'token') onToken?.(data)
                        else if (eventType === 'step') onStep?.(data)
                        else if (eventType === 'usage') onUsage?.(data)
                        else if (eventType === 'error') onError?.(data.detail)
                        else if (eventType === 'done') onDone?.()
                    }
                }
            }
        } catch (e) {
            if (e.name !== 'AbortError') {
                console.error(e)
                onError?.(e.message)
            }
        } finally {
            setStreaming(false)
        }
    }, [])

    const abort = useCallback(() => abortRef.current?.abort(), [])

    return { query, streaming, abort }
}