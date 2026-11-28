#!/usr/bin/env bash
# dp_bench.sh <per_replica_concurrency...>: two single-GPU replicas (ports 30000/30001), one ShareGPT client per replica running at the same time.
# Aggregate = total generated tokens of both clients / wall-clock time. Output appended to results/dp_bench.txt
set -uo pipefail; source /workspace/sglang/env/bin/activate; cd /workspace/sglang
run(){ python -m sglang.benchmark.serving --backend sglang-oai-chat --base-url http://127.0.0.1:$1 --dataset-name sharegpt --dataset-path /workspace/sglang/sharegpt.json \
  --sharegpt-output-len 256 --num-prompts "$2" --max-concurrency "$3" --seed "$4" --warmup-requests 0 2>&1; }
for C in 1 4 16 28; do for P in 30000 30001; do run $P $((C*2)) $C 99 >/dev/null & done; wait; done
for C in "$@"; do N=$((C*4)); [ $N -lt 16 ] && N=16
  S=$(date +%s.%N)
  run 30000 $N $C 1234 > /tmp/dp_a.txt & run 30001 $N $C 4321 > /tmp/dp_b.txt & wait
  E=$(date +%s.%N)
  TOK=$(cat /tmp/dp_a.txt /tmp/dp_b.txt | grep -E "Total generated tokens:" | awk '{s+=$NF} END{print s}')
  TTFT=$(cat /tmp/dp_a.txt /tmp/dp_b.txt | grep "Mean TTFT" | awk '{s+=$NF;n++} END{printf "%.0f", s/n}')
  ITL=$(cat /tmp/dp_a.txt /tmp/dp_b.txt | grep "Mean ITL" | awk '{s+=$NF;n++} END{printf "%.1f", s/n}')
  echo "per-replica c=$C (total $((2*C))): aggregate $(echo "$TOK $S $E" | awk '{printf "%.1f", $1/($3-$2)}') tok/s ($TOK tokens), mean TTFT ${TTFT} ms, mean ITL ${ITL} ms" | tee -a results/dp_bench.txt
done
