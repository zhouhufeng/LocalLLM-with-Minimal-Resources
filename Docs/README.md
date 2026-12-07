# Local Bonsai 2.5 27B on a Mac: Qwen Code + chat

Runs [prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit)
([release post](https://prismml.com/news/bonsai-2-5-27b)) fully offline. The model is served
as an OpenAI-compatible API, so any OpenAI-compatible client can use it. Two are set up here:

- **Qwen Code** (coding agent in the terminal): `bonsai` or plain `qwen` (web search set up, see below)
- **OpenCode** (optional, not installed yet): `bonsai opencode`, config ready in `Docs/opencode.json`
- **Llama Chat** (llama.cpp's web chat, in the browser): http://127.0.0.1:8080, with free web search

`http://127.0.0.1:8080/v1` is the API's base URL, the address clients are configured with (they
add `/chat/completions`, `/models`, ...). It is not a page: in a browser it only shows a short
status message. The chat page is http://127.0.0.1:8080.

## Layout

| Path | What |
|---|---|
| `Data/bonsai-25-mlx/` | Model pack (8.6 GB weights + PrismML's bundled loader in `runtime/`) |
| `Docs/serve_bonsai.py` | Server: loads the pack, serves `http://127.0.0.1:8080/v1` via `mlx_lm.server` |
| `Docs/web_tools.py` | Free web search (DuckDuckGo) + page reader, offered to Llama Chat as tools |
| `Docs/search_mcp.py` | The same search as an MCP server, for Qwen Code and OpenCode |
| `Docs/opencode.json` | OpenCode config: Bonsai provider + the search MCP server |
| `Docs/bonsai` | One command: start/stop the server, open Qwen Code or the chat |
| `Docs/Shortcuts/` | Double-click launchers for Finder |
| `Docs/start-server.sh` | Starts the server in the foreground |
| `Docs/qwen-settings-bonsai.json` | Qwen Code settings merged into `~/.qwen/settings.json`: Bonsai provider, search MCP server, CodeMode off |
| `Docs/webui/` | llama.cpp's Llama Chat app (npm `@ggml-org/llama-chat` 0.4.0, MIT), served at http://127.0.0.1:8080 |
| `.venv/` | Python 3.12 env with the pack's pinned deps (mlx 0.32.0, mlx-lm 0.31.3, mlx-vlm 0.6.3) |

## Daily use

The `bonsai` command (installed as `~/.local/bin/bonsai`, a link to `Docs/bonsai`) does everything:

```zsh
bonsai            # start the server if needed, then Qwen Code in the current folder
bonsai chat       # start the server if needed, then open Llama Chat in the browser
bonsai opencode   # start the server if needed, then OpenCode (once installed)
bonsai start      # start the server for Qwen Code / plain qwen (background, survives closing Terminal)
bonsai stop       # stop it and free ~9-13 GB of memory
bonsai status     # running? memory?
bonsai log        # follow the server log
```

Plain `qwen` also uses Bonsai: `~/.qwen/settings.json` has the `bonsai` provider as the default
model (backup: `~/.qwen/settings.json.bak-before-bonsai`; switch back with `/model` inside qwen).
It needs the server running (`bonsai start`).

**Chat in the browser:** http://127.0.0.1:8080 (served by the model server itself).

**Double-click launchers** in `Docs/Shortcuts/` (drag them to the Dock or Desktop if you like):
- `Bonsai Qwen Code.command`: asks for a project folder, opens Qwen Code there
- `Bonsai Chat.command`: opens Llama Chat
- `Bonsai Stop.command`: stops the server

The first time, macOS may ask to confirm opening a `.command` file: right-click it and choose Open.

`Docs/start-server.sh` runs the server in the foreground instead (Ctrl-C stops it).

## Performance on this Mac (M1 Pro, 32 GB), measured

| | |
|---|---|
| Server startup (model load) | ~3 min from the external USB SSD (it reads at ~45 MB/s); ~10 s when the file is in macOS's cache |
| Memory | ~9 GB weights + up to ~4 GB cached prompts (capped; see below) |
| Generation | ~10 tok/s |
| Prompt processing | ~60 tok/s |
| Qwen Code, the very first request ever | ~5 min: its system prompt + tool definitions are ~18,000 tokens |
| After that: server start | `bonsai` / `bonsai start` have the server pre-read those 18k tokens in the background (~5 min); `bonsai` waits for it, then opens Qwen Code |
| Qwen Code, once warm | first request ~20–35 s, each further turn ~6–10 s plus generation |
| Example: "read calc.py and say what the fix is" (2 tool calls + answer), warm | 36 s |

Llama Chat has a small prompt, so it answers within seconds (a web search adds ~30–60 s).

**One request at a time.** The server queues requests and runs each alone at full speed. So
while Qwen Code is reading a long prompt (or the warm-up runs), a chat message waits for it to
finish. mlx-lm's default is to run them together, but on this Mac a long prompt then slowed
every other reply to ~1 token per 40 s. If the chat seems stuck, `bonsai log` shows what the
server is working on, and an old Qwen Code window left open may be what it is busy with.

**Why the first Qwen Code request is slow:** prompt processing on an M1 Pro is ~60 tok/s, and
Qwen Code sends ~18k tokens before your question. The server keeps that prefix cached for as
long as it runs, so **leave the server running**.

**Agent warm-up:** the first time a coding agent (Qwen Code, OpenCode, ...) sends its prompt,
the server saves the fixed part (system prompt + tool list) to `Data/agent-warmup.json`. After
that, `bonsai` and `bonsai start` ask the server to process it once in the background (`POST
/bonsai/warmup`; `GET` shows the state), so the agent's first real request only has to read your
message. `bonsai chat` skips the warm-up, so the chat is never queued behind it. That part is the same in every
folder (Qwen Code puts the folder and date in the first user message), so one warm-up serves all
projects. If you change Qwen Code's tools or MCP servers, the file is updated automatically.

Two settings matter a lot for speed (both already set):
- **Qwen Code `contextWindow: 65536`** in `~/.qwen/settings.json` (copy: `Docs/qwen-settings-bonsai.json`). With 32768, Qwen
  Code's ~19k-token prompt made it "compact" the conversation after every tool call, and each
  compaction had the model write a ~1,000-token summary (~2 min). 36 s vs 355 s on the same task.
- **Server memory caps** in `serve_bonsai.py`: at most 4 cached prompts / 4 GB, 1024-token
  prefill chunks, 2 GB MLX buffer cache. With mlx_lm's defaults the server grew to 23 GB, macOS
  swapped, and prompt processing slowed 3–5x. Close big browser tabs if memory is tight.

## Thinking mode

The server starts with thinking **off** (faster, better for agent loops at 10 tok/s).
`BONSAI_THINKING=1 Docs/start-server.sh` turns it on by default. Llama Chat has its own (lightbulb button)
"Thinking" checkbox per message.

## Web search in Llama Chat

The model can search the web for free: the server offers two tools to Llama Chat, `web_search`
(DuckDuckGo, no account or API key) and `web_fetch` (reads a page's text). Llama Chat lists them
under Tools as "Server Tools" and runs the search loop itself. Each search shows up in the chat
as a tool call, so you can see when the model really searched.

- The first time the model uses a tool, Llama Chat asks for permission: choose **Always allow**.
- Chats that have these tools also get a short note with today's date (the model doesn't know
  it) and an instruction to search instead of answering recent questions from memory.
- To chat without search, turn the tools off in Llama Chat's Tools menu.
- Searches go to DuckDuckGo, so queries leave this machine. Pages are cut to 6,000 characters
  (~25 s of reading) to keep answers quick; change `MAX_PAGE_CHARS` in `Docs/web_tools.py`.

Qwen Code and OpenCode get the same search through an MCP server (next section).

## Coding agents: Qwen Code and OpenCode

Both talk to the server's OpenAI-compatible API at `http://127.0.0.1:8080/v1` (model name
`bonsai-2.5-27b`; any API key works) and get web search from `Docs/search_mcp.py`, a small MCP
server with the same `web_search` / `web_fetch` tools as the chat (it uses this repo's `.venv`).

### Qwen Code (installed, set up)

```zsh
cd ~/some/project
bonsai                       # start the server if needed, pre-read Qwen Code's prompt, open Qwen Code
bonsai -p "explain this repo"  # one-shot, no interactive session
qwen                         # also Bonsai, once the server runs (bonsai start)
```

Everything is in `~/.qwen/settings.json` (a copy of the relevant parts:
`Docs/qwen-settings-bonsai.json`; backups: `~/.qwen/settings.json.bak-*`):

- `providers.bonsai` + `model.name: "bonsai/bonsai-2.5-27b"`: Bonsai is the default model, with
  long timeouts (the first request can take minutes) and `contextWindow: 65536` (see Performance).
- `mcpServers.search`: the web search. Check it with `qwen mcp list` (should say Connected).
- `codeMode.mode: "off"`, `mcp.lazyLoad: false` and `toolOverrides` with `alwaysLoad: true`
  for both search tools: Qwen Code 1.0 hides MCP tools from the model by default, behind
  CodeMode scripts or three helper tools (`mcp_list` / `mcp_get` / `mcp_call`). These settings
  ask it to offer `web_search` / `web_fetch` directly, which is much easier for a 2-bit model.

**Status of search in Qwen Code: set up but not yet confirmed working.** The search server
connects (`qwen mcp list` shows Connected, and it answers in 0.15 s). In one-shot tests
(`qwen -p`), however, Qwen Code still offered the tools only through `mcp_list` / `mcp_call`
(CodeMode is gone). It is not yet clear whether the model then finds and uses search that way,
or whether interactive sessions offer the tools directly. If Qwen Code doesn't search, ask it
explicitly ("use the search MCP server's web_search tool to look up ..."), or use Llama Chat,
where search is confirmed. The first time, Qwen Code asks permission for the search tool; allow
it. Qwen Code's own `WebFetch` tool can read a URL you give it. To switch models: `/model`.

### OpenCode (not installed yet)

`Docs/opencode.json` has the Bonsai provider (`@ai-sdk/openai-compatible`, base URL above,
request timeout off because the first request can take minutes) and the search MCP server.
It is untested here because OpenCode isn't installed. To use it:

```zsh
curl -fsSL https://opencode.ai/install | bash   # or: npm i -g opencode-ai / brew install sst/tap/opencode
cd ~/some/project
bonsai opencode              # = start the server, then OPENCODE_CONFIG=Docs/opencode.json opencode
```

OpenCode downloads the provider package from npm the first time (needs internet once). Its
first request also takes ~5 min: like Qwen Code it sends a long system prompt + tool list. The
server saves it for the warm-up too, but only one agent's prompt is kept, so alternating between
Qwen Code and OpenCode means the other one starts cold.

## Llama Chat (web UI)

http://127.0.0.1:8080 serves llama.cpp's own chat app (the one `llama-server` shows), copied
from the npm package into `Docs/webui/`. `serve_bonsai.py` adds the few llama-server endpoints it
reads (`/props`, `/slots`, `/tools`, `/models`; `/tools` serves the web search above) and also
sends thinking as `reasoning_content`, so
the reasoning blocks and the lightbulb (thinking on/off) work. Conversations are stored in the
browser. To update the app: download the newer `@ggml-org/llama-chat` tarball from npm and copy its
`dist/` over `Docs/webui/`.

## Why a custom server (and not Ollama / LM Studio / plain mlx_lm)

The pack's weights are stored in a rotated (Hadamard) basis. Only PrismML's bundled loader
(`Data/bonsai-25-mlx/runtime/`) applies the matching transforms; stock `mlx_lm.load()` rejects
the model type, and Ollama/LM Studio can't load it. `serve_bonsai.py` builds mlx-lm's
`qwen3_5` model, swaps in the pack's `Packed` layers, and hands it to the stock `mlx_lm.server`
(streaming, prompt cache, Qwen3-Coder XML tool-call parsing). The vision tower is skipped
(text only).

Fixes in `serve_bonsai.py`:
- Weights are read tensor by tensor and the model is loaded on the main thread before the
  server starts. Loading all 8 GB at once from the slow USB drive triggered a Metal GPU
  watchdog timeout (`kIOGPUCommandBufferCallbackErrorTimeout`).
- Sampling is truly random. mlx-lm's compiled sampler doesn't advance its random state on the
  server's worker thread, so every reply was effectively greedy and identical prompts gave
  word-for-word identical answers. A thread-safe sampler replaces it. Defaults are Qwen's
  non-thinking values (temperature 0.7, top-p 0.8, top-k 20); `BONSAI_THINKING=1` uses 1.0/0.95.
- Every requested model name maps to the one pack (stock mlx_lm.server would try to load an
  unknown name as a path).
- Requests are served one at a time (see "One request at a time" above).
- A request whose client went away (chat page reloaded, Qwen Code interrupted) is dropped
  within one prompt chunk (~16 s). mlx-lm stops such a request only once it starts writing the
  answer, so before this fix the server kept reading an abandoned prompt for up to 10 minutes
  while everything else waited.

The harmless warnings at startup ("incorrect regex pattern", "model of type
prism_hadamard_qwen35") come from transformers; output quality was checked.

## Reinstall from scratch

```zsh
cd /Volumes/SSD/projects/GitHub/LocalLLM-with-Minimal-Resources
python3 -m venv .bootstrap && .bootstrap/bin/pip install uv
.bootstrap/bin/uv venv --python 3.12 .venv
.bootstrap/bin/uv pip install --python .venv/bin/python huggingface_hub
.venv/bin/hf download prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit --local-dir Data/bonsai-25-mlx
.bootstrap/bin/uv pip install --python .venv/bin/python -r Data/bonsai-25-mlx/runtime/requirements.txt
.bootstrap/bin/uv pip install --python .venv/bin/python ddgs   # web search (chat + MCP server)
```

## Faster startup (optional)

Model load is limited by the USB SSD. Copying `Data/bonsai-25-mlx` to the internal disk and
editing `PACK` in `Docs/serve_bonsai.py` cuts startup to ~10 s.
