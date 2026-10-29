"""
Phase B-1 驗證：打 /api/agent/query，把 SSE 事件一行一行印出來。

用法（在 backend/eval 底下，uvicorn 要開著）：
  python tools/agent_api_test.py                 # agent 模式，預設 q009
  python tools/agent_api_test.py --fixed         # 對照組：固定撈一次，Claude 只寫答案
  python tools/agent_api_test.py --question "第二章在講什麼？"
"""
import argparse
import json

import httpx

API = "http://127.0.0.1:8000/api/agent/query"
DEFAULT_QUESTION = "幫我列出這份報告核心內容架構表格裡，每一章對應的《菜根譚》解藥與正念機制是什麼？"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--question", default=DEFAULT_QUESTION)
    p.add_argument("--category-id", type=int, default=3)
    p.add_argument("--fixed", action="store_true", help="對照組（use_tools=false）")
    args = p.parse_args()

    body = {"question": args.question, "category_id": args.category_id, "use_tools": not args.fixed}
    print(f"[模式] {'對照組（固定撈一次）' if args.fixed else 'agent（Claude 自己查）'}")
    print(f"[問題] {args.question}\n")

    with httpx.Client(timeout=300.0) as client:
        with client.stream("POST", API, json=body) as resp:
            if resp.status_code != 200:
                resp.read()
                print(f"[失敗] HTTP {resp.status_code}：{resp.text}")
                return
            event = ""
            for line in resp.iter_lines():
                if line.startswith("event:"):
                    event = line[6:].strip()
                elif line.startswith("data:"):
                    data = json.loads(line[5:].strip())
                    if event == "step":
                        if data.get("thought"):
                            print(f"[第 {data['turn']} 輪] Claude：{data['thought'][:100]}")
                        status = f"錯誤：{data['message']}" if data["error"] else \
                            (f"撈到 {data.get('hits')}" if data["tool"] == "search_documents"
                             else f"讀到 {data.get('chars')} 字（{data.get('source')}）")
                        print(f"[第 {data['turn']} 輪] {data['tool']}({json.dumps(data['input'], ensure_ascii=False)})")
                        print(f"          → {status}")
                    elif event == "sources":
                        kinds = [f"{s['kind']}:p.{s['page_number']}" for s in data]
                        print(f"\n[sources] 共 {len(data)} 筆（裁判會看到這些）：{kinds}")
                    elif event == "token":
                        print("\n================ 最終回答 ================")
                        print(data)
                        print("==========================================")
                    elif event == "usage":
                        print(f"工具呼叫 {data['tool_calls']} 次、{data['turns']} 輪；"
                              f"輸入 {data['input_tokens']}、快取寫入 {data['cache_write_tokens']}、"
                              f"快取讀取 {data['cache_read_tokens']}、輸出 {data['output_tokens']}")
                        print(f"花費約 ${data['cost_usd']:.4f}")
                    elif event == "error":
                        print(f"[錯誤] {data['detail']}")


if __name__ == "__main__":
    main()
