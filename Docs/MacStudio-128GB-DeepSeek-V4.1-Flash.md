# Mac Studio (M1 Ultra, 128 GB): DeepSeek-V4.1-Flash at 1-bit on llama.cpp

**Status: plan, not yet run on a Mac.** Written December 20, 2026 from the model cards, the GGUF
file headers (read directly from Hugging Face), and what we learned running Qwen4-35B-A3B on the
MacBook (`Docs/qwen4`). Numbers marked *estimate* still need measuring: fill in
[Results](#results-to-record) as you go.

## Which model

DeepSeek-V4.1-Flash is a 763B-parameter mixture-of-experts model (40 layers, 384 experts per
layer, 6 used per token, 1M context, MIT license). The full model is 510 GB, so on 128 GB only
the 1-bit builds fit. Two are worth trying:

| | **A. 1214, unsloth UD-IQ1_S (try first)** | B. 1017, ISTA GSQ-RCO IQ1_M (backup) |
|---|---|---|
| Model version | DeepSeek-V4.1-Flash-**1214** (December 14) | DeepSeek-V4.1-Flash-**1017** (October 17) |
| Repo | [unsloth/DeepSeek-V4.1-Flash-1214-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF), folder `UD-IQ1_S/` | [ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) |
| Model part (must fit in RAM) | **122.38 GB** | **120.72 GB** |
| Engram table (read from disk) | 110.60 GB, IQ4_NL, already shard 5 of 5 | 110.60 GB, IQ4_NL, separate file linked as shard 6 |
| Download | 232.97 GB | 231.32 GB |
| Expert formats | IQ1_S (88 tensors), IQ2_XXS (32) | IQ1_S, IQ1_M, IQ2_XXS, IQ2_S (per-layer search) |
| Quality at 1-bit | not published on the card | measured: 98.7% of the original (AIME25 100.0, GPQA-Diamond 88.4, LiveCodeBench v6 88.6) |
| Why | Much better at coding agents: DeepSeek reports Terminal-Bench 4.1 **61.1 vs 39.2** and SWE-sweep **13.1 vs 4.9** for 1214 vs 1017 (full-precision models) | Smallest; its 1-bit quality is measured |

Both use only standard llama.cpp formats (checked in the file headers) and the same architecture
(`deepseek41`), so llama.cpp b11870 or newer loads either. (Some *other* unsloth builds, such as
UD-Q8_K_XL, use MXFP8, which only loads in unsloth's own app; UD-IQ1_S does not.)

### Why only 1-bit fits

The cards' GB are 10^9 bytes; 128 GB of Mac memory is 128 x 2^30 = 137.4 x 10^9 bytes. The model
part must fit in memory with room for macOS, the context and work buffers (~15-17 GB left).
The next sizes up don't fit: ISTA IQ2_XXS 138.24 GB, unsloth UD-IQ1_M ~140 GB.

The Engram file is not a model of its own. It holds two n-gram lookup tables that the model
needs. llama.cpp reads it from disk one row per token (`--lazy-mode auto`, for tensors over
4 GiB), so it needs a fast disk, not RAM.

### Expected speed (*estimate*)

Each token reads ~7-8 GB of weights (computed from the IQ1_M tensor list). The M1 Ultra moves
~800 GB/s, so writing should be roughly **10-25 tokens/s**. Prompt reading speed is unknown.

### Lessons from the MacBook (they apply here)

- **Keep the files on the internal SSD.** From a 40 MB/s USB drive, Qwen4 took 14 min to load and
  froze 3-6 min whenever macOS had pushed model pages out of memory. From the internal disk it
  loads in 10 s.
- **Don't interrupt a slow download.** The `.incomplete` file's size is not progress (pieces are
  written in parallel), and a restart began a 41 GB file again from zero.
- **Lower reasoning effort for coding agents.** At maximum effort, single agent steps thought for
  3,000-10,000 tokens (2-7 min each).
- **Give the server more context than the agent uses.** Qwen Code overflowed a 64k server once
  its conversation reached the limit.
- **Qwen Code reads providers only from `~/.qwen/settings.json`**, not from `qwen --settings FILE`.

## 0. Check the Mac

```zsh
sysctl -n hw.memsize      # 137438953472 = 128 GB
sw_vers                   # macOS version
df -h ~                   # need ~240 GB available for one model
diskutil info / | grep -E "File System Personality|Solid State"   # APFS, internal SSD
```

Quit large apps before the first start; the model needs nearly all memory. Download one model at
a time: the two Engram tables differ (1017 vs 1214), so both models together need ~465 GB.

## 1. Get this repository

```zsh
git clone https://github.com/zhouhufeng/LocalLLM-with-Minimal-Resources.git
cd LocalLLM-with-Minimal-Resources     # or `git pull` in an existing copy
```

## 2. Install llama.cpp (official macOS build, no compiling)

```zsh
mkdir -p ~/.local/opt/llama.cpp ~/.local/bin && cd /tmp
curl -LO https://github.com/ggml-org/llama.cpp/releases/download/b13467/llama-b13467-bin-macos-arm64.tar.gz
shasum -a 256 llama-b13467-bin-macos-arm64.tar.gz
# expect 222cafe2982f0f5b51a3337e1fc2b88d4f314cb67a0616746c043ef41032e522
tar -xzf llama-b13467-bin-macos-arm64.tar.gz
mv llama-b13467 ~/.local/opt/llama.cpp/b13467
ln -sfn b13467 ~/.local/opt/llama.cpp/current
ln -sf ~/.local/opt/llama.cpp/current/llama-server ~/.local/bin/llama-server
ln -sf ~/.local/opt/llama.cpp/current/llama-cli ~/.local/bin/llama-cli
```

If `llama-server` is not found afterwards, add `export PATH="$HOME/.local/bin:$PATH"` to
`~/.zshrc` and open a new Terminal window. Then:

```zsh
llama-server --version        # build 13467 (any build >= 11870 supports these models)
llama-server --list-devices   # "MTL0: Apple M1 Ultra (NNNNN MiB, ...)": NNNNN is the GPU memory limit
```

Write down that MiB number (needed in step 5).

## 3. Install the Hugging Face downloader

```zsh
python3 -m venv ~/.venvs/hf          # macOS may offer to install the Command Line Tools first: accept
~/.venvs/hf/bin/pip install -U "huggingface_hub[cli]"
~/.venvs/hf/bin/hf version
```

Optional but faster and less throttled: a free Hugging Face account token,
`export HF_TOKEN=hf_...` in the same Terminal (never commit it).

## 4. Download (~233 GB)

Time: ~2 h at 33 MB/s, ~40 min at 100 MB/s. To see the real speed, watch Activity Monitor >
Network, not the file sizes. If it truly stops (0 bytes/s for minutes), run the same command
again: finished files are kept.

### A. 1214, unsloth UD-IQ1_S

```zsh
M=~/Models/DeepSeek-V4.1-Flash-1214
mkdir -p $M
~/.venvs/hf/bin/hf download unsloth/DeepSeek-V4.1-Flash-1214-GGUF \
  --include "UD-IQ1_S/*" --local-dir $M
ls -l $M/UD-IQ1_S
MODEL=$M/UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf
```

| File in `UD-IQ1_S/` | Size |
|---|---|
| `...-UD-IQ1_S-00001-of-00005.gguf` | 5.8 MB (settings only) |
| `...-00002-of-00005.gguf` | 49.12 GB |
| `...-00003-of-00005.gguf` | 48.90 GB |
| `...-00004-of-00005.gguf` | 24.36 GB |
| `...-00005-of-00005.gguf` | 110.60 GB (Engram table) |

### B. 1017, ISTA GSQ-RCO IQ1_M

```zsh
M=~/Models/DeepSeek-V4.1-Flash-1017
mkdir -p $M
~/.venvs/hf/bin/hf download ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF \
  --include "*IQ1_M-0000*" "*Engram*" --local-dir $M
cd $M
ln -s DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-00006-of-00006.gguf
ls -l
MODEL=$M/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-00001-of-00006.gguf
```

Shards: 00001 5.8 MB, 00002 39.34 GB, 00003 38.70 GB, 00004 39.71 GB, 00005 2.97 GB, Engram file
110.60 GB, plus the 00006 link. (On a drive that can't hold links, such as exFAT, skip the link and
add `--shard $M/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` to the start command.)

Images are optional for either: download the repo's `mmproj-*` file (~1 GB) and pass `--mmproj`.

## 5. Let the GPU use more memory

macOS lets the GPU use only part of RAM (the MiB number from step 2, typically ~75%). The model
part needs ~114 GiB on the GPU plus work buffers. Raise the limit to 120 GiB, leaving ~8 GiB for
macOS:

```zsh
sudo sysctl iogpu.wired_limit_mb=122880
llama-server --list-devices        # should now show ~122880 MiB
```

This lasts until the next restart of the Mac (undo: `sudo sysctl iogpu.wired_limit_mb=0`).
If `sysctl iogpu.wired_limit_mb` says the setting is unknown on this macOS version, skip this
step: llama.cpp's `--fit` (on by default) then keeps the layers that don't fit on the CPU, which
works but is slower.

## 6. First start: small context

`$MODEL` is the first shard from step 4 (A or B):

```zsh
llama-server -m "$MODEL" \
  -ngl 99 -c 16384 -np 1 \
  --reasoning on --reasoning-effort 50 \
  --temp 1.0 --top-p 1.0 \
  --host 127.0.0.1 --port 8082 -a deepseek-v4.1-flash \
  2>&1 | tee ~/deepseek-server.log
```

- `-ngl 99`: everything on the GPU. `-np 1`: one request at a time (chat and agent queue).
- `--reasoning-effort 50`: ISTA's benchmark setting. DeepSeek accepts 1-100 or `low`/`high`/`max`
  (50/75/100); its default is 75.
- `--temp 1.0 --top-p 1.0`: DeepSeek's recommended sampling for 1214 (built into the unsloth
  file; the ISTA file has none).
- Port 8082 keeps it apart from Bonsai (8080) and Qwen4 (8081).

Loading reads ~122 GB from the SSD: expect a few minutes. It's ready at `listening on`. In the
log, look for the Metal model buffer size, and for `failed to allocate` (see
[Troubleshooting](#troubleshooting)).

## 7. Smoke test and measurements

In a second Terminal:

```zsh
curl -s localhost:8082/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages":[{"role":"user","content":"In two sentences: what is a mixture-of-experts model?"}],
  "max_tokens":2000}' | python3 -c '
import sys,json; d=json.load(sys.stdin); m=d["choices"][0]["message"]
print(m.get("content")); t=d["timings"]
print("writing:", round(t["predicted_per_second"],1), "tok/s | prompt:", round(t["prompt_per_second"],1), "tok/s")'
memory_pressure | tail -1     # system-wide free %
sysctl vm.swapusage           # swap should not keep growing
```

Then measure prompt reading on a long input: paste a long text (a few thousand words) into the
chat page at http://127.0.0.1:8082 and read the speed from the log's `prompt eval time` line.

**Go / no-go:** usable if writing is >= 8 tok/s, a long prompt reads at >= 50 tok/s, and swap
stays flat. Otherwise see [Fallbacks](#fallbacks).

## 8. Grow the context

Stop the server (Ctrl-C) and restart with `-c 32768`, then `-c 65536`, checking memory each time.
The context cache should be small for this model (1 key/value head of 512, compressed attention,
and only 4 layers write the cache), but that is not measured yet. Stop at the largest size that
keeps swap flat.

## 9. Use it from Qwen Code

Add a provider to `~/.qwen/settings.json` (back it up first; providers in `qwen --settings FILE`
are ignored). Set `contextWindow` below the server's `-c`, e.g. server 65536 -> Qwen Code 49152:

```json
"providers": {
  "deepseek": {
    "type": "openai-compatible",
    "displayName": "DeepSeek-V4.1-Flash 1-bit (local llama.cpp)",
    "baseUrl": "http://127.0.0.1:8082/v1",
    "apiKey": "local",
    "firstPayloadTimeoutMs": 900000,
    "streamIdleTimeoutMs": 600000,
    "models": [{ "model": "deepseek-v4.1-flash", "contextWindow": 49152 }]
  }
}
```

(Merge it into the existing `providers` object; don't replace the others.) Then:

```zsh
cd ~/some/project
qwen -m deepseek/deepseek-v4.1-flash
```

The first request after a server start reads Qwen Code's ~17,000-token instructions, which may
take minutes; later sessions reuse them as long as the server keeps running. If agent steps think
too long, restart the server with `--reasoning-effort low` (25) or a number like 30.

## Keeping it fast

- Leave the server running; restarts cost the load plus Qwen Code's first long read.
- Run nothing heavy alongside it: only ~8-15 GB is left for everything else.
- After a few idle minutes, Metal releases its hold on the model's memory, and macOS may then
  push pages out; the next request re-reads them (seconds from the internal SSD). This build has
  `GGML_METAL_RESIDENCY_KEEP_ALIVE_S` (seconds to keep the hold after the last request); on a
  dedicated machine, try `GGML_METAL_RESIDENCY_KEEP_ALIVE_S=86400 llama-server ...`. Untested.
- Not on 128 GB: the repos' DSpark draft models (~8 GB, for speculative decoding) don't fit next
  to the model.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `unknown model architecture: 'deepseek41'` | llama.cpp older than b11870; install b13467 (step 2) |
| Error about a missing split / shard or `per_layer_token_embd` | A shard is missing; for B, the shard-6 link is missing or wrong (step 4) |
| `failed to allocate` / out of memory at load | Raise the GPU limit (step 5), lower `-c`, or try `-ngl 35` (some layers on the CPU) |
| Load sits at ~0% CPU for many minutes | It's reading from disk: check `iostat -d -w 2`; the files must be on the internal SSD |
| First reply after idle is slow | Pages were pushed out of memory; see Keeping it fast |
| Swap keeps growing, everything slows | Quit other apps; lower `-c` |
| Garbled output or wrong chat format | Use the template in the GGUF (default `--jinja`); note the llama.cpp build and model |

## Fallbacks

- If A disappoints (quality or speed), try B, or the other way round.
- **Qwen4-35B-A3B** (`Docs/qwen4`): its Q3_K build ran at 24 tok/s on the MacBook's M1 Pro. On the
  Mac Studio, the higher-precision Q4_K_S build (20.9 GB) leaves almost all memory free.
- Larger DeepSeek builds (ISTA IQ2_XXS, unsloth UD-IQ1_M and up) need a Mac with ~192 GB or more.

## Results to record

| Measurement | A (1214 UD-IQ1_S) | B (1017 IQ1_M) |
|---|---|---|
| macOS version / llama.cpp build | | |
| GPU limit before / after step 5 (MiB) | | |
| Load time (cold) | | |
| Memory after load (`memory_pressure`, swap) | | |
| Writing speed, short prompt (tok/s) | | |
| Prompt reading, long input (tok/s) | | |
| Largest context with flat swap | | |
| Qwen Code: first request / later sessions | | |
| Answer quality notes | | |
