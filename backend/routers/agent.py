"""
POST /api/agent/query：Claude agentic RAG（Phase B）

SSE 格式跟 /api/query 相容（sources / token / done），前端跟 run_eval.py 原本的解析邏輯可以直接用；
另外多三種事件：
  step   每次工具呼叫（搜了什麼、讀了哪頁），前端可以顯示 agent 的查詢過程
  usage  token 數與花費
  error  串流途中出錯（例如 Anthropic API 失敗），前端顯示錯誤而不是卡住

跟 /api/query 的差別：答案不是逐字串流，而是 Claude 全部查完、寫完後一次送出
（agent 要先跑完所有工具呼叫才知道最終答案；查詢過程用 step 事件即時回報）。
"""
import json
from typing import Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from services.agent import run_agent, check_ready, AgentConfigError
from services.retrieval import EmptyCategoryError

router = APIRouter(prefix="/api/agent", tags=["agent"])


class AgentQueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    category_id: Optional[int] = None
    top_k: int = Field(5, ge=1, le=10)   # 只用在對照組（use_tools=false）；agent 模式由 Claude 自己決定
    use_tools: bool = True               # false = 對照組：固定撈一次，Claude 只負責寫答案


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/query")
async def agent_query(body: AgentQueryRequest):
    try:
        check_ready()
    except AgentConfigError as e:
        raise HTTPException(status_code=503, detail=str(e))

    async def event_stream():
        try:
            async for event, data in run_agent(body.question, body.category_id,
                                               use_tools=body.use_tools, top_k=body.top_k):
                if event == "answer":
                    # 沿用 /api/query 的 token 事件，前端跟 run_eval 不用改解析邏輯
                    yield _sse("token", data["text"])
                else:
                    yield _sse(event, data)
        except EmptyCategoryError as e:
            yield _sse("error", {"detail": str(e)})
        except Exception as e:  # noqa: BLE001  串流已開始，只能用事件回報錯誤，不能再改 HTTP 狀態碼
            print(f"[agent] 錯誤：{type(e).__name__}: {e}")
            yield _sse("error", {"detail": f"{type(e).__name__}: {e}"})
        yield _sse("done", {})

    return StreamingResponse(event_stream(), media_type="text/event-stream")