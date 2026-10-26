"""
C-0：Claude API 最小測試（花費約 0.001 美元）

確認三件事：
1. API key 有效、帳號有額度
2. 指定的模型可以呼叫
3. 「tool use 強制結構化輸出」可以正常運作（Phase C 的裁判都靠這個）

前提：backend/.env 裡有 ANTHROPIC_API_KEY=sk-ant-...
用法（在 backend\\eval\\tools 底下，rag-platform 環境）：
    python claude_smoke_test.py
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BACKEND_DIR / ".env")

import anthropic  # noqa: E402  （要先載入 .env 再 import 才讀得到 key）

MODEL = os.getenv("ANTHROPIC_JUDGE_MODEL", "claude-haiku-4-5-20251001")
PRICE_IN, PRICE_OUT = 1.0, 5.0  # Haiku 4.5，美元 / 每百萬 token

if not os.getenv("ANTHROPIC_API_KEY"):
    sys.exit(f"[失敗] 讀不到 ANTHROPIC_API_KEY，請確認 {BACKEND_DIR / '.env'} 裡有這一行")

client = anthropic.Anthropic()

# 「填表工具」：Claude 被強制呼叫它，回傳內容就一定是固定格式
VERDICT_TOOL = {
    "name": "record_verdict",
    "description": "記錄忠實度判決：答案是否完全能在參考段落中找到根據",
    "input_schema": {
        "type": "object",
        "properties": {
            "faithful": {"type": "boolean", "description": "答案的每一句是否都有參考段落支持"},
            "unsupported_claims": {
                "type": "array", "items": {"type": "string"},
                "description": "沒有根據的句子，逐句列出；全部有根據則為空陣列",
            },
            "reason": {"type": "string", "description": "一句話說明理由"},
        },
        "required": ["faithful", "unsupported_claims", "reason"],
    },
}

PASSAGE = "完名美節，不宜獨任，分些與人，可以遠害全身。白話：完美的名聲和功勞，不要一個人全部包攬，分一些給同儕，可以避免他人嫉妒。"
ANSWER = "書中建議把功勞分一些給同事，避免招來嫉妒。此外，本書定價為新台幣 399 元。"  # 第二句是故意植入的假資訊

try:
    resp = client.messages.create(
        model=MODEL,
        max_tokens=400,
        tools=[VERDICT_TOOL],
        tool_choice={"type": "tool", "name": "record_verdict"},
        messages=[{
            "role": "user",
            "content": f"參考段落：\n{PASSAGE}\n\n待檢查的答案：\n{ANSWER}\n\n請判斷答案是否完全忠於參考段落。",
        }],
    )
except anthropic.AuthenticationError:
    sys.exit("[失敗] API key 無效：重新到 Console 複製一次，確認 .env 裡沒有多餘的空白或引號")
except anthropic.NotFoundError:
    sys.exit(f"[失敗] 找不到模型 {MODEL}，請把錯誤訊息貼給 Claude 確認最新的模型名稱")
except anthropic.BadRequestError as e:
    msg = str(e)
    if "credit" in msg.lower() or "balance" in msg.lower():
        sys.exit("[失敗] 帳號額度不足：到 Console 的 Billing 儲值後再試")
    sys.exit(f"[失敗] 請求格式錯誤：{msg}")
except anthropic.APIConnectionError:
    sys.exit("[失敗] 連不上 Anthropic API，請檢查網路")

verdict = next(b.input for b in resp.content if b.type == "tool_use")
usage = resp.usage
cost = usage.input_tokens / 1e6 * PRICE_IN + \
    usage.output_tokens / 1e6 * PRICE_OUT

print(f"[1] API key 有效，模型：{resp.model}")
print(f"[2] 結構化判決：")
print(f"    faithful           = {verdict['faithful']}")
print(f"    unsupported_claims = {verdict['unsupported_claims']}")
print(f"    reason             = {verdict['reason']}")
print(
    f"[3] 用量：輸入 {usage.input_tokens} token、輸出 {usage.output_tokens} token，約 {cost:.5f} 美元")

if verdict["faithful"] is False and any("399" in c for c in verdict["unsupported_claims"]):
    print("\n→ 通過：抓到植入的假資訊，結構化輸出也正常")
else:
    print("\n→ 注意：沒有正確抓到「定價 399 元」這句假資訊，把上面的輸出貼給 Claude")
