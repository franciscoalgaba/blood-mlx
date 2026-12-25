# blood-mlx

A high-performance Apple Silicon LLM inference engine written in **[Blood](https://github.com/blood-lang/blood)** with custom Metal shaders over `mlx-c`, built for **`Qwen4-35B-A3B-oQ4e-mtp`** with lossless speculative decoding (`DFlash2` + Prompt Lookup Decoding), O(1) sparse QSA long-context attention, and compile-time GPU memory safety via linear types.

On an **Apple M3 Ultra (96 GB)**, `blood-mlx` reaches **361.6 tok/s** on sustained decode (**`+39.6%`** faster than `mlx-serve` and **`3.15×`** faster short-prompt TTFT), **201.0 tok/s** on 4K sparse-QSA prompts (**`+65.8%`** vs `mlx-serve`, **`2.61×`** vs `oMLX`), and **60.8 ms** warm prefix-cache TTFT (`21.1×` speedup) — with **exact character-for-character greedy parity** and **0 GPU memory leaks**.

---

## Highlights

- **Linear-type GPU memory safety:** Every MLX tensor handle (`Tensor`), KV/GDN/QSA layer cache, prefix cache, model weight bundle, and SSE stream (`SseWriter`) is a Blood `linear struct` enforced at compile time (`0` leaks verified by property tests).
- **Hardware `simdgroup_matrix` SG8 (4/6-bit) & MMA-8row (8-bit) Metal kernels:** Custom BF16 register-unpacking QMM (`(128 + q) = 0x4300 | q`) for `M = 4..8`, running `lm_head(M=8)` in **`0.64 ms`** (`5.18×` faster than stock MLX `quantized_matmul`) within 1 BF16 ULP, plus 8-bit g64 MMA for GDN and QSA projections.
- **Zero-spill fused MoE:** Eliminates MLX's 50 MB command-buffer commit spills via zero-copy 1-expert slice bindings, fusing router GEMV, top-k, 64-thread bitonic expert sorting (`S=2..8`), routed + shared SwiGLU (`group_size=64` / `128`), and 9-simdgroup down + combine + residual (`1.40 ms` for 40 MoE layers at `S=1`).
- **2-launch fused Hyper-Connections:** Replaces multi-op residual projections with 2 L2-friendly tiled launches (`1.21 ms` across all 80 Hyper-Connections at `S=1`).
- **Cached O(1) Sparse QSA (`bmlx_qwen4_qsa_sparse_sdpa`):** Incrementally caches RoPE'd pooled index keys in `QsaLayerCache` with O(1) speculative rollback and 1-launch 1024-thread GPU Radix-Select top-K gathering (`<= 2051` tokens attended even at 16K–128K context).
- **Accelerated `DFlash2` (`Q4-SG8`) + `0.002 ms` Prompt Lookup Decoding (PLD):** Quantizes only the 5-layer DFlash2 drafter linear weights at load time (535 MB → 134 MB) while keeping target verification **100% lossless**, fuses all-5-layer context K/V prep into 1 launch, and pairs it with instant CPU n-gram prompt lookup drafting + automatic cooldown fallback.
- **OpenAI-compatible HTTP/SSE server (`bmlx-serve`):** Implements `/health`, `/v1/models`, and streaming/non-streaming `/v1/chat/completions` with automatic warm prefix caching.

---

## Benchmarks vs Other MLX Frameworks

Measured head-to-head with [`bench/bench_qwen4.py`](bench/bench_qwen4.py) (`nonce=run20261225`, `temperature=0`, `enable_thinking=false`, cold cache start) on **Mac Studio M3 Ultra (96 GB unified memory)** running the identical **`Qwen4-35B-A3B-oQ4e-mtp`** checkpoint (`mlx 0.33.0`, `mlx-c 0.8.0_3`, `blood 0.0.23`):

| Benchmark | **`blood-mlx`** (DFlash2 + PLD) | **`mlx-serve 26.12.5`** (Zig · DFlash2) | **`oMLX 0.8.6rc2`** (Python · MTP/DFlash2) | **`blood-mlx`** (AR) | **`mlx-serve 26.12.5`** (Zig · AR) | `blood-mlx` vs `mlx-serve` |
|---|---:|---:|---:|---:|---:|---:|
| **`decode_256`** | **`361.6 t/s` · `57.0 ms`** | `259.0 t/s` · `179.6 ms` | `346.9 t/s` · `176.9 ms` | `106.9 t/s` · `56.0 ms` | `121.9 t/s` · `100.2 ms` | **`+39.6%` · `3.15×` TTFT** |
| **`short_code`** | **`274.9 t/s` · `56.9 ms`** | `223.2 t/s` · `161.5 ms` | `219.3 t/s` · `139.6 ms` | `106.0 t/s` · `56.0 ms` | `120.3 t/s` · `94.8 ms` | **`+23.1%` · `2.84×` TTFT** |
| **`prefill_2k_cold`** | **`203.1 t/s` · `1281.6 ms`** | `163.7 t/s` · `1313.7 ms` | `88.7 t/s` · `1229.4 ms` | `88.2 t/s` · `1272.5 ms` | `123.9 t/s` · `1288.4 ms` | **`+24.0%` · `−32 ms` TTFT** |
| **`prefill_2k_warm`** | **`60.8 ms` (`21.1×`)** | `65.2 ms` (`20.2×`) | `1282.0 ms` (`0.96×`) | `61.1 ms` (`20.8×`) | `64.0 ms` (`20.1×`) | **`−6.7%` TTFT** |
| **`prefill_4k_qsa`** | **`201.0 t/s` · `2812.8 ms`** | `121.2 t/s` · `2833.1 ms` | `77.0 t/s` · `2703.2 ms` | `88.7 t/s` · `2800.7 ms` | `146.8 t/s` · `2749.6 ms` | **`+65.8%` · `−20 ms` TTFT** |
| **`16K sparse QSA`** | **`63.8 t/s` · needle OK** | — | — | — | — | O(1) radix top-2051 |

### Streaming Smoothness & Ecosystem Notes

- **Tail inter-token latency (`decode_256` `itl_p95`):** `blood-mlx` achieves **`21.2 ms`** (`9.5 ms` in pure AR), matching `mlx-serve` (`20.8 ms`) while delivering **39.6% higher throughput** and **`9.9×` lower SSE tail latency** than `oMLX` (`209.5 ms`, which buffers tokens into 5 large SSE bursts).
- **Other Python MLX frameworks (`mlx-lm 0.32.2`, `vllm-mlx 0.7.0`, upstream `mlx-vlm 0.8.1`):** Do not currently ship native `qwen4_moe` architecture support (GDN + Hyper-Connections + sparse QSA), so they cannot load `Qwen4-35B-A3B-oQ4e-mtp` out of the box. `oMLX` bundles a custom `qwen4_moe` engine on top of `mlx 0.32.5` and is included directly above.
- **Internal Metal latency breakdown (`--profile`):**
  - Pipelined `S=1` GPU ceiling: **`6.07 ms/tok` (`164.7 tok/s`)**
  - Synchronous `S=1` AR: **`9.31 ms/tok` (`107.4 tok/s`)**
  - Speculative `S=8` round: **`21.79 ms`** (`40× MoE 5.51 ms`, `80× HC 3.06 ms`, `30× GDN + 10× QSA 4.54 ms`, `lm_head 0.64 ms`, `DFlash2 draft 2.43 ms`; `PLD` CPU draft: `0.002 ms`).

All raw benchmark JSON outputs (`res_blood_mlx.json`, `res_blood_mlx_ar.json`, `res_mlx_serve.json`, `res_mlx_serve_ar.json`, `res_omlx.json`) and the interactive comparison dashboard ([`bench/comparison.html`](bench/comparison.html)) are committed under [`bench/`](bench/).

---

## Architecture

```text
blood-mlx/
├── workspace.blood                 # Blood 0.0.23 workspace definition
├── bin/bmlx-serve/                 # HTTP/SSE OpenAI server, CLI bench & profiler
├── pkg/
│   ├── ffi/                        # Linear Tensor wrapper + C23/Metal kernels
│   │   ├── ffi.blood               # Effect-typed MlxC FFI bindings
│   │   ├── ffi_tests.blood         # FFI & memory safety tests
│   │   └── csrc/                   # MLX-C shim & custom Metal kernels (SG8, MMA, MoE/HC, QSA radix, DF2)
│   ├── core/                       # Sampling params, metrics, telemetry & error types
│   ├── tok/                        # Native Tiktoken BPE + Qwen4 chat template + UTF-8 streamer
│   ├── cache/                      # Linear GDN/QSA sequence cache + warm prefix cache
│   ├── models/
│   │   ├── qwen4.blood             # Qwen4-35B-A3B forward, speculative verify & PLD
│   │   └── dflash2.blood           # Q4-SG8 DFlash2 block-diffusion drafter
│   └── scheduler/                  # Paged KV allocator & speculative accounting (+ property tests)
└── bench/
    ├── bench_qwen4.py              # Reproducible multi-framework OpenAI SSE benchmark
    ├── comparison.html             # Visual benchmark comparison dashboard
    └── res_*.json                  # Recorded benchmark runs (blood-mlx, mlx-serve, oMLX)
```

---

## Prerequisites

- **macOS on Apple Silicon** (tested on M3 Ultra 96 GB; Metal GPU)
- **Blood toolchain `0.0.23`** (`blood` in `$PATH`)
- **Homebrew `mlx` and `mlx-c`** (tested with `mlx 0.33.0`, `mlx-c 0.8.0_3`):
  ```bash
  brew install mlx mlx-c
  ```
- A local **`Qwen4-35B-A3B-oQ4e-mtp`** MLX model directory containing `tiktoken.model`, safetensors shards, and optionally `<model_dir>/drafter/model.safetensors` for `DFlash2` speculative decoding.

---

## Build & Test

```bash
# Type-check workspace (including linear ownership & effect verification)
blood check

# Run unit & property tests (11/11 tests, including KV zero-leak property suite)
blood test

# Build optimized server binary (outputs ./bmlx-serve)
blood build bmlx.serve.main --release -o bmlx-serve
```

---

## Usage

### Start the OpenAI-Compatible Server

```bash
./bmlx-serve --model /path/to/Qwen4-35B-A3B-oQ4e-mtp --port 11235
```

If `<model_dir>/drafter/model.safetensors` is present, `DFlash2 (Q4-SG8) + PLD` is enabled automatically. Pass `--no-drafter` for pure autoregressive mode.

#### CLI Options

| Flag | Default | Description |
|---|---:|---|
| `--model <dir>` | *(required)* | Path to Qwen4 MLX model directory |
| `--name <id>` | directory basename | Model ID returned by `/v1/models` and completions |
| `--port <port>` | `11235` | HTTP listen port (`127.0.0.1`) |
| `--chunk <tokens>` | `1024` | Prefill chunk size |
| `--no-drafter` | off | Disable `DFlash2` speculative decoding (pure AR) |
| `--prompt <text>` | — | Run a single CLI prompt benchmark and exit |
| `--max-tokens <n>` | `64` | Token limit for `--prompt` mode |
| `--thinking` | off | Enable thinking tokens in `--prompt` mode |
| `--profile` | off | Run internal per-subsystem Metal latency breakdown and exit |

### API Endpoints

- `GET /health` (or `/healthz`) — health status and active Metal GPU memory
- `GET /v1/models` — available model listing
- `POST /v1/chat/completions` — OpenAI-compatible chat completions (`stream: true` SSE or non-streaming JSON with `usage` and `timings`)

Example request:

```bash
curl -s http://127.0.0.1:11235/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B-oQ4e-mtp",
    "messages": [{"role": "user", "content": "Write an LRU cache in Rust."}],
    "max_tokens": 256,
    "temperature": 0.0,
    "stream": true
  }'
```

---

## Reproducing the Benchmark

Run `bench/bench_qwen4.py` against any OpenAI-compatible MLX server (`blood-mlx`, `mlx-serve`, `oMLX`, etc.):

```bash
# Example: blood-mlx on :11235
python3 bench/bench_qwen4.py \
  --url http://127.0.0.1:11235 \
  --engine blood-mlx \
  --model Qwen4-35B-A3B-oQ4e-mtp \
  --nonce run20261225 \
  --out bench/my_run.json
```

---

## License

[MIT](LICENSE)
