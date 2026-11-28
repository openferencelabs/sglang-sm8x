#!/usr/bin/env bash
# bench_sharegpt.sh <tag> <concurrency...>  natural-text chat workload (ShareGPT), max 256 new tokens. Warm-up first.
set -uo pipefail
TAG="${1:?tag}"; shift
source /workspace/sglang/env/bin/activate; cd /workspace/sglang; mkdir -p results
run(){ python -m sglang.benchmark.serving --backend sglang-oai-chat --base-url http://127.0.0.1:30000 --dataset-name sharegpt \
  --dataset-path /workspace/sglang/sharegpt.json --sharegpt-output-len 256 --num-prompts "$1" --max-concurrency "$2" --seed "$3" \
  --warmup-requests 0 2>&1; }
[ "${NOWARM:-0}" = 1 ] || for C in 1 4 16 64; do run $((C*2)) "$C" 99 >/dev/null || true; done
for C in "$@"; do
  N=$(( C * 4 )); [ "$N" -lt 16 ] && N=16
  run "$N" "$C" 1234 | grep -E "Output token throughput|Mean TTFT|Mean ITL|P99 ITL|Successful requests" | sed -E "s/  +/ /g; s/^/[sharegpt c=${C}] /"
done
