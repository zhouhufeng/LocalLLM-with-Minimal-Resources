#!/usr/bin/env python3
"""OpenAI-compatible server for prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit on Apple Silicon.

Stock `mlx_lm.server` cannot load this pack: its weights are stored in a rotated (Hadamard)
basis and need the pack's own `Packed` layers. This script builds mlx-lm's qwen3_5 TextModel,
swaps in those layers from the pack's bundled runtime, and then hands the model to the stock
mlx-lm server, which provides /v1/chat/completions with streaming and tool calls.

Text only: the FP16 vision tower in the pack is skipped (saves ~1 GB of RAM).

Usage (from the repo root):
    .venv/bin/python Docs/serve_bonsai.py                 # http://127.0.0.1:8080/v1
    .venv/bin/python Docs/serve_bonsai.py --port 8081 --max-tokens 8192
Any other mlx_lm.server flag (--temp, --top-p, --chat-template-args, ...) is passed through.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # repo root (this file lives in Docs/)
PACK = ROOT / "Data" / "bonsai-25-mlx"
sys.path.insert(0, str(PACK / "runtime"))

import mlx.core as mx  # noqa: E402
from mlx.utils import tree_map  # noqa: E402
from mlx_lm import server  # noqa: E402
from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs  # noqa: E402
from mlx_lm.utils import load_tokenizer  # noqa: E402

import runtime  # noqa: E402  (the pack's own runtime/runtime.py)
import web_tools  # noqa: E402  (Docs/web_tools.py: free web search for Llama Chat)
import random  # noqa: E402

import mlx_lm.sample_utils as sample_utils  # noqa: E402

PREFIX = "language_model."


def _categorical_sampling_keyed(logits, temp):
    """Thread-safe replacement for mlx-lm's compiled categorical sampler.

    mlx-lm's sampler is compiled with the global random state as input/output, but on any
    thread other than the main one that state never advances: every draw returns the same
    token, so the server (which generates on a worker thread) was silently greedy and gave
    identical answers to identical prompts. An explicit fresh key per draw fixes that.
    """
    return mx.random.categorical(logits * (1 / temp), key=mx.random.key(random.getrandbits(32)))


sample_utils.categorical_sampling = _categorical_sampling_keyed


_CACHE = {}


def load_bonsai(path, tokenizer_config=None, **_):
    """mlx_lm-compatible `load`: returns the model preloaded by main(), or builds it."""
    key = str(Path(path).resolve())
    if key not in _CACHE:
        _CACHE[key] = build_bonsai(path, tokenizer_config)
    return _CACHE[key]


def build_bonsai(path, tokenizer_config=None):
    path = Path(path)
    config = json.loads((path / "config.json").read_text())
    if config.get("model_type") != "prism_hadamard_qwen35":
        raise ValueError(f"{path} is not a Bonsai Hadamard pack")

    model = TextModel(TextModelArgs.from_dict(config["text_config"]))
    weights = {
        k[len(PREFIX):]: v
        for k, v in mx.load(str(path / "model.safetensors")).items()
        if k.startswith(PREFIX)
    }
    # Read tensors from disk one at a time. Evaluating all ~8 GB in one go can stall a Metal
    # command buffer on slow (external SSD) reads long enough to hit the GPU watchdog timeout.
    for v in weights.values():
        mx.eval(v)

    for record in config["modules"]:
        name = record["path"]
        parts = name.split(".")
        parent = model
        for part in parts[:-1]:
            parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
        arrays = [weights[f"{name}.{s}"] for s in ("weight", "scales", "biases")]
        signs = weights.get(f"{name}.signs")
        if record["block"] and signs is None:
            raise ValueError(f"Missing sign vector for {name}")
        setattr(
            parent,
            parts[-1],
            runtime.Packed(arrays, record["block"], signs, record["embedding"], mx.float16),
        )

    model.load_weights(list(weights.items()), strict=True)
    # Keep the whole forward pass in float16 (norms/GDN params load as float32 otherwise).
    model.update(
        tree_map(
            lambda v: v.astype(mx.float16) if mx.issubdtype(v.dtype, mx.floating) else v,
            model.parameters(),
        )
    )
    model.eval()
    mx.eval(model.parameters())
    if runtime.SHARE_HADAMARD:
        runtime.install_shared_rotations(model)

    gen = json.loads((path / "generation_config.json").read_text())
    eos = gen.get("eos_token_id")
    tokenizer = load_tokenizer(
        path, tokenizer_config or {}, eos_token_ids=eos if isinstance(eos, list) else [eos]
    )
    return model, tokenizer


class BonsaiProvider(server.ModelProvider):
    """Serve the one Bonsai pack whatever `model` name a client sends.

    Stock mlx_lm.server treats an unknown model name as a path to load, so a client asking
    for e.g. "bonsai-2.5-27b" would fail. Map every name to the pack instead.
    """

    def load(self, model_path, adapter_path=None, draft_model_path=None):
        result = super().load("default_model", adapter_path, draft_model_path)
        # Serve one request at a time. mlx-lm's batching interleaves a long prompt (Qwen Code's
        # ~20k tokens) with every other request's generation, so on an M1 Pro a short chat
        # reply crawled at ~1 token per 40 s behind it. Queued requests each run at full speed.
        self.is_batchable = False
        return result


# ---------------------------------------------------------------------------------------------
# Web chat: llama.cpp's "Llama Chat" app (Docs/webui, from npm @ggml-org/llama-chat, MIT),
# served at http://127.0.0.1:8080/ with the few llama-server endpoints it reads.
# ---------------------------------------------------------------------------------------------
WEBUI = Path(__file__).resolve().parent / "webui"
CONTEXT_SIZE = 65536
MIME = {
    ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".mjs": "text/javascript",
    ".css": "text/css", ".json": "application/json", ".webmanifest": "application/manifest+json",
    ".svg": "image/svg+xml", ".png": "image/png", ".ico": "image/x-icon", ".woff2": "font/woff2",
    ".woff": "font/woff", ".ttf": "font/ttf", ".wasm": "application/wasm", ".txt": "text/plain",
}
_api_get = server.APIHandler.do_GET
_api_generate_response = server.APIHandler.generate_response


def _send(self, status, body, content_type, extra=None):
    self.send_response(status)
    self.send_header("Content-Type", content_type)
    self.send_header("Content-Length", str(len(body)))
    for k, v in (extra or {}).items():
        self.send_header(k, v)
    self.end_headers()
    self.wfile.write(body)


def _send_json(self, obj):
    _send(self, 200, json.dumps(obj).encode(), "application/json")


def _props(self):
    cli = self.response_generator.cli_args
    template = (PACK / "chat_template.jinja").read_text()
    return {
        "role": "model",
        "model_alias": "Bonsai 2.5 27B",
        "model_path": str(PACK),
        "total_slots": 1,
        "build_info": "mlx-lm + Bonsai Hadamard runtime",
        "modalities": {"vision": False, "audio": False},
        "chat_template": template,
        "default_generation_settings": {
            "n_ctx": CONTEXT_SIZE,
            "params": {
                "temperature": cli.temp,
                "top_p": cli.top_p,
                "top_k": cli.top_k,
                "n_predict": cli.max_tokens,
                "max_tokens": cli.max_tokens,
            },
        },
    }


def do_GET_with_webui(self):
    path = self.path.split("?")[0].split("#")[0]
    if path in ("/v1", "/v1/"):
        # The API's base URL (what clients are configured with), not a page.
        return _send_json(self, {
            "status": "ok",
            "message": "Bonsai 2.5 27B OpenAI-compatible API. This is the base URL for "
                       "clients; the chat app is at http://127.0.0.1:8080/",
            "endpoints": ["/v1/models", "/v1/chat/completions", "/v1/completions"]})
    if path.startswith("/v1/") or path == "/health":
        return _api_get(self)
    if path == "/props":
        return _send_json(self, _props(self))
    if path == "/bonsai/warmup":
        return _send_json(self, WARMUP)
    if path == "/slots":
        return _send_json(self, [{"id": 0, "n_ctx": CONTEXT_SIZE, "is_processing": False}])
    if path == "/tools":  # server tools for Llama Chat: web_search, web_fetch
        return _send_json(self, web_tools.TOOLS)
    if path == "/models":
        return _send_json(self, {"object": "list", "data": [
            {"id": "bonsai-2.5-27b", "object": "model", "owned_by": "local"}]})
    # Static files of the chat app.
    rel = "index.html" if path in ("/", "") else path.lstrip("/")
    file = (WEBUI / rel).resolve()
    if WEBUI.resolve() not in file.parents or not file.is_file():
        return _send(self, 404, b"Not Found", "text/plain")
    extra = {"Cache-Control": "no-cache"}
    if file.name == "index.html":
        # llama-server serves the app cross-origin isolated.
        extra.update({"Cross-Origin-Opener-Policy": "same-origin",
                      "Cross-Origin-Embedder-Policy": "credentialless"})
    elif "/immutable/" in rel:
        extra = {"Cache-Control": "public, max-age=31536000, immutable"}
    _send(self, 200, file.read_bytes(), MIME.get(file.suffix, "application/octet-stream"), extra)


def generate_response_with_reasoning_content(self, *args, **kwargs):
    """mlx-lm names the thinking stream `reasoning`; llama.cpp clients read `reasoning_content`."""
    response = _api_generate_response(self, *args, **kwargs)
    if response.get("model") in (None, "default_model") or str(response.get("model", "")).startswith("/"):
        response["model"] = "bonsai-2.5-27b"
    for choice in response.get("choices", []):
        for key in ("delta", "message"):
            part = choice.get(key)
            if isinstance(part, dict) and "reasoning" in part:
                part["reasoning_content"] = part["reasoning"]
    return response


# ---------------------------------------------------------------------------------------------
# Agent warm-up. Coding agents (Qwen Code, OpenCode) open every session with the same large
# system prompt + tool list (~17k tokens for Qwen Code), which takes ~5 min to process on an
# M1 Pro. The first time the server sees such a request it saves that fixed part. POST
# /bonsai/warmup (sent by `bonsai` and `bonsai start`, not by `bonsai chat`) processes it once
# in the background, so the prompt cache is warm before the agent's first request arrives.
# ---------------------------------------------------------------------------------------------
WARMUP_FILE = ROOT / "Data" / "agent-warmup.json"
WARMUP = {"state": "none", "tokens": 0}  # none (nothing saved yet), idle, running, done, failed
_api_handle_chat = server.APIHandler.handle_chat_completions


def handle_chat_with_capture(self):
    body = self.body
    msgs, tools = body.get("messages") or [], body.get("tools") or []
    # Llama Chat (browser) requests carry llama-server fields; they are not agent prompts.
    from_chat_app = web_tools.uses_these_tools(tools) or any(
        k in body for k in ("timings_per_token", "return_progress", "sse_ping_interval"))
    if web_tools.uses_these_tools(tools):  # a Llama Chat request with web search enabled
        note = web_tools.system_note()
        if msgs and msgs[0].get("role") == "system" and isinstance(msgs[0].get("content"), str):
            msgs[0] = {**msgs[0], "content": msgs[0]["content"].rstrip() + "\n\n" + note}
        else:
            msgs.insert(0, {"role": "system", "content": note})
        body["messages"] = msgs
    if (len(tools) >= 5 and msgs and msgs[0].get("role") == "system"
            and not body.get("_bonsai_warmup") and not from_chat_app):
        prefix = {"messages": [msgs[0]], "tools": tools}
        try:
            old = json.loads(WARMUP_FILE.read_text()) if WARMUP_FILE.exists() else None
            if old != prefix:
                WARMUP_FILE.write_text(json.dumps(prefix))
                print("Saved agent prompt for warm-up at next start.", flush=True)
        except Exception as e:  # never break a request over this
            print(f"warm-up capture failed: {e}", flush=True)
    return _api_handle_chat(self)


def start_warmup(port):
    import threading

    if WARMUP["state"] in ("idle", "failed"):
        WARMUP["state"] = "running"
        threading.Thread(target=run_warmup, args=(port,), daemon=True).start()
    return WARMUP


def run_warmup(port):
    import time
    import urllib.request

    prefix = json.loads(WARMUP_FILE.read_text())
    body = {
        "model": "bonsai-2.5-27b",
        "messages": prefix["messages"] + [{"role": "user", "content": "hi"}],
        "tools": prefix["tools"],
        "max_tokens": 1,
        "_bonsai_warmup": True,
    }
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    t0 = time.time()
    print("Warming up the agent prompt cache in the background ...", flush=True)
    try:
        req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        usage = json.load(urllib.request.urlopen(req, timeout=3600)).get("usage", {})
        WARMUP.update(state="done", tokens=usage.get("prompt_tokens", 0))
        print(f"Agent warm-up done: {WARMUP['tokens']} tokens in {time.time() - t0:.0f}s.",
              flush=True)
    except Exception as e:
        WARMUP["state"] = "failed"
        print(f"Agent warm-up failed: {e}", flush=True)


class _CancellableQueue(server.Queue):
    """Per-request response queue that lets an abandoned request stop while its prompt is
    still being read.

    mlx-lm stops generating once a client disconnects, but not during prompt processing,
    which here can take 10 minutes (a long chat or Qwen Code's prompt at ~60 tok/s). With one
    request at a time, everything else waited behind that wasted work, e.g. after reloading
    the chat page. The generation thread reports progress after every prefill chunk through
    this queue; once the request's context is stopped (the client is gone), it raises there.
    """

    ctx = None

    def put(self, item, *args, **kwargs):
        if isinstance(item, server.GenerationContext):
            self.ctx = item
        elif isinstance(item, tuple) and self.ctx is not None and self.ctx._should_stop:
            print("Client disconnected: stopped processing its prompt.", flush=True)
            raise RuntimeError("client disconnected")
        return super().put(item, *args, **kwargs)


def _quiet_handle_error(self, request, client_address):
    """A client that disconnects mid-reply is normal (page reload, Ctrl-C in Qwen Code);
    don't print a traceback for it."""
    import sys as _sys
    if isinstance(_sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
        return
    _default_handle_error(self, request, client_address)


_default_handle_error = server.ThreadingHTTPServer.handle_error
_api_post = server.APIHandler.do_POST


def do_POST_with_webui(self):
    # Llama Chat asks which of its streams are still running (to resume after a reload).
    # mlx-lm has no resumable streams: report none.
    if self.path.split("?")[0] == "/v1/streams/lookup":
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        return _send_json(self, [])
    if self.path.split("?")[0] == "/bonsai/warmup":
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        return _send_json(self, start_warmup(self.server.server_address[1]))
    # Llama Chat runs a server tool (web_search / web_fetch): {"tool": ..., "params": {...}}.
    if self.path.split("?")[0] == "/tools":
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
        except ValueError:
            return _send(self, 400, b'{"error": "invalid JSON"}', "application/json")
        tool, params = req.get("tool"), req.get("params") or {}
        if tool in ("web_search", "web_fetch"):  # (the app also probes for llama-server's file tools)
            print(f"[tool] {tool} {json.dumps(params, ensure_ascii=False)[:200]}", flush=True)
        return _send_json(self, web_tools.run(tool, params))
    return _api_post(self)


def main():
    server.load = load_bonsai  # the server resolves `load` from its module globals
    server.ModelProvider = BonsaiProvider
    server.APIHandler.do_GET = do_GET_with_webui
    server.APIHandler.do_POST = do_POST_with_webui
    server.APIHandler.generate_response = generate_response_with_reasoning_content
    server.APIHandler.handle_chat_completions = handle_chat_with_capture
    server.Queue = _CancellableQueue
    server.ThreadingHTTPServer.handle_error = _quiet_handle_error
    argv = sys.argv[1:]
    defaults = {
        "--model": str(PACK),
        "--host": "127.0.0.1",
        "--port": "8080",
        # Qwen's recommended sampling for non-thinking mode (steadier tool calls). With
        # thinking on, `bonsai start` passes the thinking values: --temp 1.0 --top-p 0.95.
        "--temp": "0.7",
        "--top-p": "0.8",
        "--top-k": "20",
        "--max-tokens": "8192",
        # Memory caps for a 32 GB Mac. Defaults (10 cached prompts, 2048-token prefill chunks)
        # pushed the process past 23 GB with Qwen Code's ~18k-token prompts and made macOS swap,
        # which slowed prompt processing 3-5x.
        "--prompt-cache-size": "4",
        "--prompt-cache-bytes": "4GB",
        "--prefill-step-size": "1024",
    }
    for flag, value in defaults.items():
        if flag not in argv:
            argv += [flag, value]

    # Load and warm up on the main thread before the server starts. Loading lazily inside the
    # server's generation thread triggers a Metal GPU timeout on M1-class Macs.
    # Cap MLX's pool of freed GPU buffers (by default it may keep many GB around).
    mx.set_cache_limit(2 * 1024**3)

    model_path = argv[argv.index("--model") + 1]
    print(f"Loading {model_path} ...", flush=True)
    model, _ = load_bonsai(model_path)
    mx.eval(model(mx.array([[0] * 8]), cache=model.make_cache()))
    print("Model ready.", flush=True)
    if WARMUP_FILE.exists():
        WARMUP["state"] = "idle"

    sys.argv = [sys.argv[0]] + argv
    server.main()


if __name__ == "__main__":
    main()
