"""Free web search for the Bonsai server: DuckDuckGo results + a page reader, no API key.

Offered to Llama Chat as llama-server-style "server tools" (GET /tools lists them, POST /tools
runs one); the chat app runs the tool loop itself. Searches go to DuckDuckGo, so queries leave
this machine. Needs the `ddgs` package (installed in .venv).
"""
import datetime
import html
import re
import urllib.request
from html.parser import HTMLParser

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko)"
MAX_PAGE_CHARS = 6000  # ~1,500 tokens: about 25 s of prompt processing on an M1 Pro

SEARCH_DESCRIPTION = (
    "Search the web (DuckDuckGo). Returns titles, URLs and snippets. Use it for anything "
    "recent or time-sensitive (news, people, prices, releases, results) and for facts you "
    "are not sure of."
)
FETCH_DESCRIPTION = (
    "Read the text of a web page. Use it after web_search when the snippets are not enough."
)

TOOLS = [
    {
        "tool": "web_search",
        "display_name": "Web search",
        "type": "builtin",
        "definition": {"type": "function", "function": {
            "name": "web_search",
            "description": SEARCH_DESCRIPTION,
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "max_results": {"type": "integer", "description": "1-10, default 5"},
                },
                "required": ["query"],
            },
        }},
    },
    {
        "tool": "web_fetch",
        "display_name": "Read web page",
        "type": "builtin",
        "definition": {"type": "function", "function": {
            "name": "web_fetch",
            "description": FETCH_DESCRIPTION,
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string", "description": "Full http(s) URL"}},
                "required": ["url"],
            },
        }},
    },
]


def system_note():
    """Added to chats that carry these tools: the model does not know today's date and
    otherwise tends to answer "I can't browse the internet" from habit."""
    today = datetime.date.today().strftime("%A, %d %B %Y")
    return (
        f"Today is {today}. You have live web access through the web_search tool (and "
        "web_fetch to read a page). For anything recent, time-sensitive or that you are not "
        "sure of, call web_search before answering instead of relying on memory; never say "
        "you cannot browse. Never claim you searched unless you called the tool. End with "
        "the URLs you used."
    )


def uses_these_tools(tools):
    return any((t.get("function") or {}).get("description") == SEARCH_DESCRIPTION
               for t in tools or [])


def web_search(query, max_results=5):
    from ddgs import DDGS

    query = (query or "").strip()
    if not query:
        raise ValueError("query is empty")
    max_results = max(1, min(int(max_results or 5), 10))
    results = DDGS().text(query, max_results=max_results) or []
    if not results:
        return f'No results for "{query}".'
    lines = [f'Web results for "{query}":']
    for i, r in enumerate(results, 1):
        lines.append(f"\n{i}. {r.get('title', '').strip()}\n   {r.get('href', '')}\n"
                     f"   {(r.get('body') or '').strip()}")
    return "\n".join(lines)


class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "header", "form"}

    def __init__(self):
        super().__init__()
        self.parts, self.depth, self.title, self._in_title = [], 0, "", False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.depth += 1
        elif tag == "title":
            self._in_title = True
        elif tag in ("p", "br", "li", "h1", "h2", "h3", "h4", "tr", "div"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.depth:
            self.depth -= 1
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self.depth:
            self.parts.append(data)


def web_fetch(url):
    url = (url or "").strip()
    if not re.match(r"^https?://", url):
        raise ValueError("url must start with http:// or https://")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=20) as resp:
        ctype = resp.headers.get("Content-Type", "")
        raw = resp.read(3_000_000).decode(resp.headers.get_content_charset() or "utf-8",
                                          "replace")
    if "html" in ctype:
        p = _TextExtractor()
        p.feed(raw)
        title, text = p.title.strip(), html.unescape("".join(p.parts))
    else:
        title, text = "", raw
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
    cut = len(text) > MAX_PAGE_CHARS
    body = text[:MAX_PAGE_CHARS] + ("\n\n[page truncated]" if cut else "")
    return f"{title}\n{url}\n\n{body}" if title else f"{url}\n\n{body}"


def run(tool, params):
    """Run one tool; returns llama-server's reply shape for the chat app."""
    params = params or {}
    try:
        if tool == "web_search":
            return {"plain_text_response": web_search(params.get("query"),
                                                      params.get("max_results", 5))}
        if tool == "web_fetch":
            return {"plain_text_response": web_fetch(params.get("url"))}
        return {"error": f"unknown tool {tool}"}
    except Exception as e:  # report failures to the model instead of breaking the chat
        return {"error": f"{type(e).__name__}: {e}"}
