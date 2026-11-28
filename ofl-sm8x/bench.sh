#!/usr/bin/env bash
# bench.sh <tag> <input_len> <output_len> <concurrency...>   -> /workspace/sglang/results/<tag>.jsonl
# Fixed seed, random prompts, --disable-ignore-eos not set (ignore EOS so output length is exact).
set -euo pipefail
TAG="${1:?tag}"; IN="${2:?input len}"; OUT="${3:?output len}"; shift 3
source /workspace/sglang/env/bin/activate
mkdir -p /workspace/sglang/results
# Warm-up pass (not recorded): triton/JIT kernels compile lazily on first use of each shape and
# would otherwise be charged to the first measured concurrencies.
for C in 1 4 16 64; do
  python -m sglang.benchmark.serving --backend sglang-oai-chat --base-url http://127.0.0.1:30000 \
    --dataset-name random --random-input-len "$IN" --random-output-len 32 --random-range-ratio 1.0 \
    --num-prompts $(( C * 2 )) --max-concurrency "$C" --seed 99 --warmup-requests 0 >/dev/null 2>&1 || true
done
# Warm-up pass (not recorded): triton/JIT kernels compile lazily on first use of each shape and
# would otherwise be charged to the first measured concurrencies.
for C in 1 4 16 64; do
  python -m sglang.benchmark.serving --backend sglang-oai-chat --base-url http://127.0.0.1:30000 \
    --dataset-name random --random-input-len "$IN" --random-output-len 32 --random-range-ratio 1.0 \
    --num-prompts $(( C * 2 )) --max-concurrency "$C" --seed 99 --warmup-requests 0 >/dev/null 2>&1 || true
done
for C in "$@"; do
  N=$(( C * 4 )); [ "$N" -lt 16 ] && N=16
  python -m sglang.benchmark.serving --backend sglang-oai-chat --base-url http://127.0.0.1:30000 \
    --dataset-name random --random-input-len "$IN" --random-output-len "$OUT" --random-range-ratio 1.0 \
    --num-prompts "$N" --max-concurrency "$C" --seed 1234 --warmup-requests 2 \
    --output-file "/workspace/sglang/results/${TAG}.jsonl" 2>&1 \
    | grep -E "Max request concurrency|Output token throughput|Total token throughput|Mean TTFT|Mean ITL|Median ITL|P99 ITL|Benchmark duration|Successful requests" \
    | sed "s/^/[c=${C} in=${IN} out=${OUT}] /"
done
