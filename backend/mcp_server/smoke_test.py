"""
Phase D：遠端 MCP Server 冒煙測試（只用 Python 標準函式庫，不用另外裝套件）

用法：
  python smoke_test.py <MCP 網址>                 # 公開入口
  python smoke_test.py <MCP 網址> --token        # 私人入口：從環境變數 MCP_AUTH_TOKEN 讀密碼
                                                   （不要把密碼寫在指令裡，會留在終端機歷史紀錄）
網址要包含 /mcp，例如 https://xxxx.lambda-url.us-east-1.on.aws/mcp
"""
import json
import os
import sys
import urllib.error
import urllib.request


def call(url, payload, token=None):
    headers = {"Content-Type": "application/json",
               "Accept": "application/json, text/event-stream",
               "mcp-protocol-version": "2025-06-18"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    url = sys.argv[1].rstrip("/")
    token = None
    if "--token" in sys.argv:
        token = os.getenv("MCP_AUTH_TOKEN")
        if not token:
            sys.exit("請先設定環境變數 MCP_AUTH_TOKEN")

    print("1) 不帶密碼呼叫：", call(url, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})[0],
          "（私人入口應為 401，公開入口應為 200）")

    status, data = call(url, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, token)
    if status != 200:
        sys.exit(f"2) 列出工具失敗：HTTP {status} {data}")
    print("2) 工具：", [t["name"] for t in data["result"]["tools"]])

    status, data = call(url, {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                              "params": {"name": "list_categories", "arguments": {}}}, token)
    print("3) 分類：", data["result"]["content"][0]["text"].replace("\n", " ") if status == 200 else (status, data))

    status, data = call(url, {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                              "params": {"name": "search_documents",
                                         "arguments": {"query": "核心內容架構表格", "top_k": 2}}}, token)
    text = data["result"]["content"][0]["text"] if status == 200 else str((status, data))
    print("4) 搜尋（前 200 字）：", text[:200].replace("\n", " "))


if __name__ == "__main__":
    main()
