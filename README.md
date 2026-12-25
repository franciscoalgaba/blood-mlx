# blood-mlx

A high-performance Apple Silicon LLM inference engine written in **[Blood](https://github.com/blood-lang/blood)** with custom Metal shaders over `mlx-c`, built for **`Qwen4-35B-A3B-oQ4e-mtp`** with lossless speculative decoding (`DFlash2` + Prompt Lookup Decoding), O(1) sparse QSA long-context attention, and compile-time GPU memory safety via linear types.

On an **Apple M3 Ultra (96 GB)**, `blood-mlx v3` reaches **361.6 tok/s** on sustained decode (`+39.6%` over `mlx-serve`, `6.32×` over `blood-mlx v1`), **201.0 tok/s** on 4K sparse-QSA prompts (`+65.8%` over `mlx-serve`), and **57–61 ms** short/warm TTFT — with **exact character-for-character greedy parity** against `mlx-serve` and **0 GPU memory leaks**.

---

## Highlights

- **Linear-type GPU memory safety:** Every MLX tensor handle (`Tensor`), KV/GDN/QSA layer cache, prefix cache, model weight bundle, and SSE stream (`SseWriter`) is a Blood `linear struct` enforced at compile time (`0` leaks verified across property tests).
- **Hardware `simdgroup_matrix` SG8 (4/6-bit) & MMA-8row (8-bit) Metal kernels:** Custom BF16 register-unpacking QMM (`(128 + q) = 0x4300 | q`) for `M = 4..8`, cutting `lm_head(M=8)` from `3.30 ms` → **`0.64 ms` (`5.18×`)** within 1 BF16 ULP.
- **Zero-spill fused MoE (`bmlx_qwen4_moe_v3_fused`):** Eliminates all 80 forced 50 MB MLX Metal command-buffer commits per decode step via zero-copy 1-expert slice bindings, fusing router GEMV, top-k, 64-thread bitonic expert sorting (`S=2..8`), routed + shared SwiGLU (`group_size=64` / `128`), and 9-simdgroup down + combine + residual (`S=1` MoE: `3.32 ms` → **`1.40 ms`**).
- **2-launch fused Hyper-Connections (`bmlx_qwen4_hc_fused_v3`):** Replaces 4–5 launches per Hyper-Connection with 2 L2-friendly tiled launches (`80× HC`: `1.99 ms` → **`1.21 ms`** at `S=1`).
- **Cached O(1) Sparse QSA (`bmlx_qwen4_qsa_sparse_sdpa`):** Incrementally caches RoPE'd pooled index keys in `QsaLayerCache` with O(1) speculative rollback and 1-launch 1024-thread GPU Radix-Select top-K gathering (`<= 2051` tokens attended even at 16K–128K context).
- **Accelerated `DFlash2` (`Q4-SG8`) + `0.002 ms` Prompt Lookup Decoding (PLD):** Quantizes only the 5-layer DFlash2 drafter linear weights at load time (535 MB → 134 MB) while keeping target verification **100% lossless**, fuses all-5-layer context K/V prep into 1 launch, and pairs it with instant CPU n-gram prompt lookup drafting + automatic cooldown fallback.
- **OpenAI-compatible HTTP/SSE server (`bmlx-serve`):** Implements `/health`, `/v1/models`, and streaming/non-streaming `/v1/chat/completions` with automatic warm prefix caching (`21.1×` warm TTFT speedup).

---

## Benchmarks

Measured head-to-head via [`bench/bench_qwen4.py`](bench/bench_qwen4.py) (`nonce=run20261225`, `temperature=0`, `enable_thinking=false`) on **Mac Studio M3 Ultra (96 GB unified memory)** running **`Qwen4-35B-A3B-oQ4e-mtp`** (`mlx 0.33.0`, `mlx-c 0.8.0_3`, `blood 0.0.23`):

| Benchmark | `blood-mlx v1` (AR) | `mlx-serve` (Zig DF2) | `blood-mlx v2` (DF2) | `blood-mlx v3` (AR) | **`blood-mlx v3` (DF2+PLD)** | vs `mlx-serve` |
|---|---:|---:|---:|---:|---:|---:|
| **`decode_256`** | `57.2 t/s` · `67.8 ms` | `259.0 t/s` · `179.6 ms` | `277.9 t/s` · `56.3 ms` | `106.9 t/s` · `56.0 ms` | **`361.6 t/s` · `57.0 ms`** | **`+39.6%` · `3.15×` TTFT** |
| **`short_code`** | `57.1 t/s` · `67.7 ms` | `223.2 t/s` · `161.5 ms` | `240.3 t/s` · `56.4 ms` | `106.0 t/s` · `56.0 ms` | **`274.9 t/s` · `56.9 ms`** | **`+23.1%` · `2.84×` TTFT** |
| **`prefill_2k_cold`** | `47.1 t/s` · `1356 ms` | `163.7 t/s` · `1314 ms` | `132.5 t/s` · `1283 ms` | `88.2 t/s` · `1273 ms` | **`203.1 t/s` · `1282 ms`** | **`+24.0%` · `−32 ms` TTFT** |
| **`prefill_2k_warm`** | `84.4 ms` (`16.1×`) | `65.2 ms` (`20.2×`) | `66.5 ms` (`19.3×`) | `61.1 ms` (`20.8×`) | **`60.8 ms` (`21.1×`)** | **`−6.7%` TTFT** |
| **`prefill_4k_qsa`** | `46.9 t/s` · `2969 ms` | `121.2 t/s` · `2833 ms` | `53.9 t/s` · `2812 ms` | `88.7 t/s` · `2801 ms` | **`201.0 t/s` · `2813 ms`** | **`+65.8%` · `3.73×` vs v2** |
| **`16K sparse QSA`** | — | — | — | — | **`63.8 t/s` · needle OK** | O(1) radix top-2051 |

### Pure GPU & Speculative Round Breakdown (`--profile`)

- **Pipelined `S=1` GPU ceiling (`PIPE_32`):** `11.01 ms` → **`6.07 ms/tok` (`164.7 tok/s`)**
- **Synchronous `S=1` AR (`SYNC_32`):** `12.44 ms` → **`9.31 ms/tok` (`107.4 tok/s`)**
- **Speculative `S=8` round (`WARM_SPEC_16`):** `28.34 ms` → **`21.79 ms` (`−23.1%`)**
  - `40× MoE (S=8)`: `7.19 ms` → `5.51 ms` (`S=1`: `3.32 ms` → `1.40 ms`)
  - `80× Hyper-Connection (S=8)`: `3.79 ms` → `3.06 ms` (`S=1`: `1.99 ms` → `1.21 ms`)
  - `30× GDN + 10× QSA (S=8)`: `5.46 ms` → `4.54 ms`
  - `lm_head (M=8)`: `3.30 ms` → `0.64 ms` (`5.18×`)
  - `DFlash2 draft`: `4.44 ms` → `2.43 ms` (`1.83×`); `PLD` CPU draft: `0.002 ms`

Raw JSON results and an interactive HTML chart are included under [`bench/`](bench/) (`bench/comparison_v3.html`).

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
│   │   └── csrc/
│   │       ├── bmlx_shim.{h,c}     # MLX-C shim, GDN/SSM & base Metal kernels
│   │       └── bmlx_v3_kernels.c   # SG8 4/6-bit, MMA 8-bit, fused MoE/HC, QSA radix, DF2
│   ├── core/                       # Sampling params, metrics, telemetry & error types
│   ├── tok/                        # Native Tiktoken BPE + Qwen4 chat template + UTF-8 streamer
│   ├── cache/                      # Linear GDN/QSA sequence cache + warm prefix cache
│   ├── models/
│   │   ├── qwen4.blood             # Qwen4-35B-A3B forward, speculative verify & PLD
│   │   └── dflash2.blood           # Q4-SG8 DFlash2 block-diffusion drafter
│   └── scheduler/                  # Paged KV allocator & speculative accounting (+ property tests)
└── bench/
    ├── bench_qwen4.py              # Reproducible OpenAI SSE head-to-head benchmark
    ├── comparison_v3.html          # Visual comparison chart (v1 → v2 → v3 vs mlx-serve)
    └── res_*.json                  # Recorded benchmark runs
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

Start `bmlx-serve` on port `11235`, then run:

```bash
python3 bench/bench_qwen4.py \
  --url http://127.0.0.1:11235 \
  --engine blood-mlx-v3-df2 \
  --model Qwen4-35B-A3B-oQ4e-mtp \
  --nonce run20261225 \
  --out bench/my_run.json
```

---

## License

[MIT](LICENSE)
