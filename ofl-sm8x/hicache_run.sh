#!/usr/bin/env bash
# hicache_run.sh <name> [sglang flags...]: working set (50 groups x 6000-token prefix = ~300k tokens) > the 250k-token device pool, run twice (identical seed).
# Pass 2 can only hit if evicted prefixes survive (host tier). Output: results/hicache_<name>.txt
cd /workspace/sglang; source env/bin/activate; NAME=$1; shift; OUT=results/hicache_$NAME.txt; : > "$OUT"
pkill -f "[s]glang.launch_server"; sleep 4
for i in $(seq 1 60); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -n 1)" -lt 1000 ] && break; sleep 3; done  # wait for the old server to release the GPUs
nohup ./launch.sh "hc-$NAME" --cuda-graph-backend-prefill disabled "$@" >/dev/null 2>&1 </dev/null & disown
for i in $(seq 1 70); do sleep 10; grep -q "fired up" "logs/hc-$NAME.log" && break; grep -q "SIGQUIT" "logs/hc-$NAME.log" && { echo "SERVER FAILED: $*" >> "$OUT"; exit 1; }; done
echo "=== $NAME ($*)" >> "$OUT"
G="--backend sglang --dataset-name generated-shared-prefix --gsp-num-groups ${NG:-50} --gsp-prompts-per-group 2 --gsp-system-prompt-len 6000 --gsp-question-len 200 --gsp-output-len 32 --gsp-ordered --seed 1234 --max-concurrency 16"
python -m sglang.benchmark.serving --backend sglang --dataset-name generated-shared-prefix --gsp-num-groups 2 --gsp-prompts-per-group 4 --gsp-system-prompt-len 6000 --gsp-question-len 200 --gsp-output-len 32 --seed 99 --max-concurrency 8 --num-prompts 8 >/dev/null 2>&1
for P in 1 2; do
  L0=$(wc -l < "logs/hc-$NAME.log")
  echo "--- pass $P" >> "$OUT"
  python -m sglang.benchmark.serving $G --num-prompts $((2*${NG:-50})) 2>&1 | grep -E "Successful|Benchmark duration|Output token throughput|Mean TTFT|Median TTFT" >> "$OUT"
  tail -n +$L0 "logs/hc-$NAME.log" | sed "s/\x1b\[[0-9;]*m//g" | grep "Prefill batch" | python3 -c '
import re,sys
new=cached=0
for l in sys.stdin:
    m=re.search(r"#new-token: (\d+), #cached-token: (\d+)",l)
    if m: new+=int(m[1]); cached+=int(m[2])
print(f"prompt tokens computed={new} reused={cached} hit rate={100*cached/max(1,new+cached):.1f}%")' >> "$OUT"
done
grep -q "SIGQUIT" "logs/hc-$NAME.log" && echo "SERVER CRASHED" >> "$OUT"
echo DONE >> "$OUT"
