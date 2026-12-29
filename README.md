# Strata & Strata-X

**Universal, max-performance local LLM launcher, hardware auto-profiler, Terminal UI, and Web Control Room for `llama.cpp`.**

Run small models blazingly fast **or** run huge 35B+ MoE models on 16 GB RAM laptops with automatic hardware tuning on **Windows, Linux, and macOS**.

---

## Highlights

- **Universal Hardware Auto-Profiler (`strata_core.py`)**
  - Detects exact **CPU physical cores, P-cores vs E-cores (Intel 12th–15th Gen Hybrid), and SMT bitmasks** via Windows `GetLogicalProcessorInformationEx`, Linux `/sys/devices/system/cpu`, and macOS `sysctl`.
  - **Split Physical-Core Decode vs SMT Batch Affinity**: Pins single-token decode (`-t` / `-C`) to **1 thread per physical P-core** (eliminating 2-way SMT AVX-512/AVX2 thrashing) while letting prompt prefill (`-tb` / `-Cb`) burst across SMT threads. Even custom thread counts pick distinct physical cores first before SMT siblings.
  - **Smart GPU / UMA Routing**: Automatically queries `llama-server --list-devices` and `llama-bench` to distinguish **integrated UMA iGPUs** (e.g., Intel Iris Xe, AMD Radeon APUs) from **discrete GPUs** (NVIDIA CUDA, AMD ROCm/Vulkan, Intel Arc, Apple Silicon Metal):
    - UMA / CPU-only PCs: automatically bypasses the iGPU (`--device none --no-op-offload -ngl 0`) to avoid slow CPU-GPU memory barrier stalls over shared RAM.
    - Discrete GPUs (model fits in VRAM): Full GPU offload (`-ngl 99 -fit on`), with `-sm row` across multiple discrete GPUs.
    - Discrete GPUs (large MoE exceeds VRAM): Hybrid GPU attention + CPU MoE (`--cpu-moe --moe-cache-mib <auto>`).
  - **Adaptive Memory & Lazy PLE Streaming**: Inspects GGUF v2/v3 headers at tensor-offset granularity (for both single-file and split-shard models, including `PTQ1_0` ternary lookup tables) to detect `PLE` (Per-Layer Embeddings), `MTP`, and `SSM` tensors. Enables `-lzm on` automatically when RAM cannot hold the full model, scales `-cram` and `--ctx-checkpoints` to your RAM budget, supports comma-separated `--alias` names, and enables `--cache-reuse 256` for faster multi-turn chats.
  - **OS-Level Process Acceleration (Windows)**: Disables Windows 11 **EcoQoS** power throttling, sets `MEMORY_PRIORITY_NORMAL` so Windows doesn't trim `mmap` pages prematurely, applies `HIGH_PRIORITY_CLASS` (`MAX BEAST`), enables 1 ms timer resolution, and attaches `llama-server` to a kill-on-close Job Object so zero orphan processes linger.
- **Inference-Aware Auto Pre-Warm**
  - After `/health` turns ready, warms always-active dense layers first and routed MoE experts second into OS page cache while skipping embedded or sharded lazy `PLE` lookup tables, **automatically yielding whenever a prompt is generating** and stopping safely above a RAM headroom floor.
- **1-Click Empirical Auto-Tuner**
  - Click **Auto-Tune This PC** in Strata-X (or press `[T]` in the TUI) to benchmark candidate CPU/GPU profiles on your actual hardware and model, record results, and auto-save the fastest winner.
- **Two UIs + Headless Server**
  - **Strata Terminal UI (`strata-ui.py`)**: 4-tab Rich dashboard (`Overview`, `Controls`, `Bench & Tune`, `Logs`) with live speedometer, sparklines, presets (`F1`–`F3`), and API verification.
  - **Strata-X Web Control Room (`strata-x/strata-x.py`)**: **Zero external dependencies** (pure Python stdlib + HTML/JS). Live canvas charts, hardware profile cards, clickable controls, model switcher, persistent benchmark history, a **streaming chat playground**, and the built-in **Night Agent (`Strata Night-Builder`)** tab.
  - **Strata Night-Builder (`strata_agent.py` / `strata-agent.py` / `start-agent.bat`)**: Low-context autonomous overnight coding agent with atomic task decomposition, fresh-context resets per subtask, universal 4-layer tool parsing (OpenAI `tool_calls`, LFM2 native `<|tool_call_start|>`, XML, JSON), fuzzy indentation-tolerant patching, kill-tree command timeouts, fingerprinted loop breaking, 3-stage retry/pivot escalation, automatic Git checkpoints/rollbacks, engine watchdog auto-recovery, and `MORNING_REPORT.md` generation.
  - **Headless Mode (`start-server.bat` / `--headless`)**: Clean OpenAI-compatible `/v1` server with auto-profiling, `--reasoning-budget` control, persistent NVMe disk KV cache (`-cdisk`), and auto-prewarm.

---

## Real-World Benchmark (Intel Core i7-1165G7 4C/8T, 16 GB RAM, Iris Xe, NVMe)

Model: `Qwen4-35B-A3B` IQ2_XXS (21.55 GB split 2-shard MoE + PLE + SSM, `llama.cpp` b13335):

| Configuration | Cold Prefill | Warm Prefill | Decode Speed | Notes |
| --- | ---: | ---: | ---: | --- |
| Naive `-t 6 --cpu-strict 1 --poll 50` | 3.69 t/s | 15.89 t/s | 5.84–6.04 t/s | Pins 6 threads onto 3 physical cores (SMT thrashing) |
| **Strata `auto_max` (Split `0x55`/`0xff`, `--device none --no-op-offload`)** | **4.32 t/s** | **16.53–19.95 t/s** | **6.84–6.87 t/s** | **+13% to +18% faster decode, lower RAM footprint** |
| Iris Xe UMA Hybrid (`-dev Vulkan0 -ngl 99 -ncmoe 99`) | — | 13.22 t/s | 2.92 t/s | **-58% slower** (why Strata auto-bypasses UMA iGPUs!) |

---

## Quick Start

### 1. Prerequisites
- **Python 3.10+**
- **`llama-server`** from `llama.cpp`:
  - **Windows**: `winget install ggml.llamacpp`
  - **macOS**: `brew install llama.cpp`
  - **Linux**: Build from [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) or place `llama-server` in `./bin/`
- Put one or more `.gguf` models inside `./models/` (split shards like `*-00001-of-00002.gguf` and nested subfolders `models/my-model/*.gguf` are detected automatically).

### 2. Launch

| Mode | Windows | Linux / macOS |
| --- | --- | --- |
| **Terminal UI** (`rich`) | `start-ui.bat` | `./start-ui.sh` |
| **Strata-X Web UI** (zero pip deps) | `start-ui-x.bat` | `./start-ui-x.sh` |
| **Headless API Server** | `start-server.bat` | `python3 strata-ui.py --headless` |

### 3. Connect Any OpenAI-Compatible Client
Works out of the box with **Cherry Studio**, **Cursor**, **Cline**, **Open WebUI**, and the OpenAI Python/JS SDKs:

- **Base URL**: `http://127.0.0.1:8080/v1`
- **API Key**: `strata-local` (configurable in `config.json` or via `--api-key`)
- **Model ID**: auto-derived slug from your GGUF metadata (or set `"alias"` in `config.json` / `--alias`)

---

## Configuration

Copy `config.example.json` to `config.json` (or `strata-x/config.json`) to customize defaults. Local `config.json` and `models/*.gguf` files are gitignored so you never leak API keys or commit massive model weights.

```json
{
  "mode_id": "auto_max",
  "perf_id": "max_beast",
  "ctx": 20480,
  "threads": "auto",
  "cpu_strict": true,
  "auto_prewarm": true,
  "kv": "q4_0",
  "flash_attn": true,
  "spec": "none",
  "reasoning": "off",
  "slots": 1,
  "api_key": "strata-local",
  "alias": "auto"
}
```

### Useful CLI Flags
```bash
python strata-ui.py --models-dir /path/to/models --port 8080 --ctx 32768 --autotune
python strata-ui.py --web
python strata-x/strata-x.py --no-open --engine-port 8080 --port 8090
```

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

Tests run with pure Python stdlib across Windows, Linux, and macOS (CPU topology bitmasks, hybrid P/E cores, synthetic GGUF v3 split-shard parsing, UMA vs dGPU auto-routing, flag generation, and repository privacy checks).

---

## License

MIT — see [LICENSE](LICENSE).
