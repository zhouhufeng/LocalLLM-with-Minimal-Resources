#!/usr/bin/env python3
"""Free web search as an MCP server (stdio) for Qwen Code, OpenCode or any MCP client.

Same tools as Llama Chat gets from the Bonsai server (Docs/web_tools.py): web_search
(DuckDuckGo, no API key) and web_fetch (a page's readable text). Speaks MCP directly
(newline-delimited JSON-RPC), so it needs only `ddgs`, which is in the repo's .venv:

    .venv/bin/python Docs/search_mcp.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import web_tools  # noqa: E402

TOOLS = [
    {
        "name": t["definition"]["function"]["name"],
        "description": t["definition"]["function"]["description"],
        "inputSchema": t["definition"]["function"]["parameters"],
    }
    for t in web_tools.TOOLS
]


def handle(msg):
    method, params = msg.get("method"), msg.get("params") or {}
    if method == "initialize":
        return {
            "protocolVersion": params.get("protocolVersion", "2025-06-18"),
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "free-web-search", "version": "1.0"},
        }
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": TOOLS}
    if method == "tools/call":
        result = web_tools.run(params.get("name"), params.get("arguments") or {})
        if "error" in result:
            return {"content": [{"type": "text", "text": f"Error: {result['error']}"}],
                    "isError": True}
        return {"content": [{"type": "text", "text": result["plain_text_response"]}]}
    raise LookupError(method)


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        if "id" not in msg:  # a notification, e.g. notifications/initialized
            continue
        try:
            reply = {"jsonrpc": "2.0", "id": msg["id"], "result": handle(msg)}
        except LookupError:
            reply = {"jsonrpc": "2.0", "id": msg["id"],
                     "error": {"code": -32601, "message": f"Method not found: {msg.get('method')}"}}
        sys.stdout.write(json.dumps(reply) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
