#!/usr/bin/env python3
"""
Reproducible head-to-head benchmark for Qwen4-35B-A3B-oQ4e-mtp across MLX engines:
  blood-mlx (`bmlx-serve`) vs `mlx-serve` (Zig), `oMLX`, and Python MLX frameworks.

Measures over identical OpenAI `/v1/chat/completions` SSE streaming requests:
  1. short_code   : Greedy correctness & short latency (~55 tok -> 128 tok)
  2. prefill_2k   : Cold prefill ~2,700 tok + needle recall -> 48 tok
  3. warm_2k      : Warm prefix-cache hit on same ~2,700 tok prefix -> 32 tok
  4. prefill_4k   : Cold prefill ~5,885 tok (triggers Qwen4 QSA sparse indexer >2052) + needle recall
  5. decode_256   : Sustained decode throughput & p50/p95 ITL (256 tok)
"""

import argparse
import json
import statistics
import time
import urllib.request


def build_code_corpus(target_chars: int, needle: str, nonce: str) -> str:
    blocks = [f"// Benchmark Corpus Nonce: {nonce}\n"]
    i = 0
    total = len(blocks[0])
    inserted = False
    while total < target_chars:
        if not inserted and total >= target_chars // 2:
            b = (
                f"\n// CRITICAL CONFIGURATION RECORD\n"
                f"export const SECRET_BENCHMARK_CODE = \"{needle}\";\n"
                f"export function getSecretCode(): string {{ return SECRET_BENCHMARK_CODE; }}\n\n"
            )
            inserted = True
        else:
            b = (
                f"export class PipelineStage_{i} {{\n"
                f"  private readonly id: number = {i};\n"
                f"  private buffer: number[] = [{i}, {i+1}, {i+2}, {i+3}];\n"
                f"  public process(input: number): number {{\n"
                f"    let acc = input * 3 + this.id;\n"
                f"    for (const v of this.buffer) {{ acc = (acc ^ (v + 7)) & 0xffff; }}\n"
                f"    return acc;\n"
                f"  }}\n"
                f"}}\n"
            )
            i += 1
        blocks.append(b)
        total += len(b)
    return "".join(blocks)


def stream_chat(base_url: str, model: str, messages: list, max_tokens: int, timeout: int = 300):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "enable_thinking": False,
        "reasoning_effort": "none",
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    first_tok_t = None
    tok_times = []
    chunks = []
    usage = None

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except Exception:
                continue
            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            piece = delta.get("content") or ""
            if piece:
                now = time.perf_counter()
                if first_tok_t is None:
                    first_tok_t = now
                tok_times.append(now)
                chunks.append(piece)

    t_end = time.perf_counter()
    text = "".join(chunks)
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t else ((t_end - t0) * 1000.0)
    total_ms = (t_end - t0) * 1000.0
    n_events = len(tok_times)
    comp_tokens = (
        int(usage["completion_tokens"])
        if (isinstance(usage, dict) and usage.get("completion_tokens"))
        else n_events
    )
    decode_s = (t_end - first_tok_t) if (first_tok_t and t_end > first_tok_t) else 0.0
    decode_tps = ((comp_tokens - 1) / decode_s) if (comp_tokens > 1 and decode_s > 0) else 0.0

    itls_ms = [
        (tok_times[i] - tok_times[i - 1]) * 1000.0
        for i in range(1, len(tok_times))
    ]
    itl_p50 = statistics.median(itls_ms) if itls_ms else 0.0
    itl_p95 = (
        sorted(itls_ms)[min(len(itls_ms) - 1, int(len(itls_ms) * 0.95))]
        if itls_ms
        else 0.0
    )

    return {
        "text": text,
        "stream_chunks": n_events,
        "completion_tokens": comp_tokens,
        "ttft_ms": round(ttft_ms, 2),
        "total_ms": round(total_ms, 2),
        "decode_tps": round(decode_tps, 2),
        "itl_p50_ms": round(itl_p50, 2),
        "itl_p95_ms": round(itl_p95, 2),
        "usage": usage,
    }


def query_nonstream_usage(base_url: str, model: str, messages: list):
    """Optional single-token call to grab exact prompt_tokens count if SSE omits usage."""
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": 1,
        "temperature": 0.0,
        "stream": False,
        "enable_thinking": False,
        "reasoning_effort": "none",
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model", default="Qwen4-35B-A3B-oQ4e-mtp")
    ap.add_argument("--out", required=True)
    ap.add_argument("--nonce", default=str(int(time.time())))
    args = ap.parse_args()

    print(f"=== Running Qwen4 benchmark on {args.engine} ({args.url}) nonce={args.nonce} ===", flush=True)

    # Warmup call (ensures model is resident in Metal RAM)
    print("  [warmup] loading/warming model...", flush=True)
    w = stream_chat(args.url, args.model, [{"role": "user", "content": "Say OK."}], max_tokens=4)
    print(f"  [warmup] done in {w['total_ms']} ms -> {w['text']!r}", flush=True)

    results = {"engine": args.engine, "model": args.model, "nonce": args.nonce, "tests": {}}

    # 1. short_code (greedy correctness)
    msgs_short = [
        {
            "role": "user",
            "content": "Write a concise Python function `merge_intervals(intervals)` that merges overlapping [start, end] intervals and include 2 assert tests. Output only Python code.",
        }
    ]
    r1 = stream_chat(args.url, args.model, msgs_short, max_tokens=128)
    results["tests"]["short_code"] = r1
    print(f"  [short_code] ttft={r1['ttft_ms']}ms decode={r1['decode_tps']} tok/s chunks={r1['stream_chunks']}", flush=True)

    # 2. prefill_2k (cold)
    needle_2k = "AURORA-7742-BLOOD"
    corpus_2k = build_code_corpus(7200, needle_2k, f"{args.nonce}-2k")
    msgs_2k_cold = [
        {"role": "system", "content": corpus_2k},
        {"role": "user", "content": "What is the exact value of SECRET_BENCHMARK_CODE? Reply with only the code string."},
    ]
    r2 = stream_chat(args.url, args.model, msgs_2k_cold, max_tokens=48)
    r2["needle_pass"] = needle_2k in r2["text"]
    results["tests"]["prefill_2k_cold"] = r2
    print(f"  [prefill_2k_cold] ttft={r2['ttft_ms']}ms decode={r2['decode_tps']} tok/s needle={r2['needle_pass']} text={r2['text'].strip()[:40]!r}", flush=True)

    # 3. warm_2k (exact same system prompt prefix, new user question)
    msgs_2k_warm = [
        {"role": "system", "content": corpus_2k},
        {"role": "user", "content": "How many elements are in each PipelineStage buffer array? Reply with just the number."},
    ]
    r3 = stream_chat(args.url, args.model, msgs_2k_warm, max_tokens=32)
    r3["speedup_vs_cold"] = round(r2["ttft_ms"] / max(r3["ttft_ms"], 0.1), 2)
    results["tests"]["prefill_2k_warm"] = r3
    print(f"  [prefill_2k_warm] ttft={r3['ttft_ms']}ms (speedup={r3['speedup_vs_cold']}x) decode={r3['decode_tps']} tok/s text={r3['text'].strip()[:40]!r}", flush=True)

    # 4. prefill_4k (cold, crosses 2052 QSA sparse indexer threshold!)
    needle_4k = "COBALT-9183-METAL"
    corpus_4k = build_code_corpus(15500, needle_4k, f"{args.nonce}-4k")
    msgs_4k = [
        {"role": "system", "content": corpus_4k},
        {"role": "user", "content": "What is the exact value of SECRET_BENCHMARK_CODE? Reply with only the code string."},
    ]
    r4 = stream_chat(args.url, args.model, msgs_4k, max_tokens=48)
    r4["needle_pass"] = needle_4k in r4["text"]
    results["tests"]["prefill_4k_qsa"] = r4
    print(f"  [prefill_4k_qsa] ttft={r4['ttft_ms']}ms decode={r4['decode_tps']} tok/s needle={r4['needle_pass']} text={r4['text'].strip()[:40]!r}", flush=True)

    # 5. decode_256 (sustained generation throughput + ITL)
    msgs_dec = [
        {
            "role": "user",
            "content": "List the numbers from 1 to 120 in English words, one per line, formatted as `1: one`, `2: two`, etc.",
        }
    ]
    r5 = stream_chat(args.url, args.model, msgs_dec, max_tokens=256)
    results["tests"]["decode_256"] = r5
    print(f"  [decode_256] ttft={r5['ttft_ms']}ms decode={r5['decode_tps']} tok/s itl_p50={r5['itl_p50_ms']}ms itl_p95={r5['itl_p95_ms']}ms chunks={r5['stream_chunks']}", flush=True)

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
