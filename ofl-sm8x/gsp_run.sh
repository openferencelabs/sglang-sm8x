#!/usr/bin/env bash
# gsp_run.sh <name> [sglang flags...]: shared-prefix workload (16 groups x 8 prompts, 4000-token shared system prompt, 200-token question, 128 out, c=32).
# Reports throughput/TTFT and the radix hit rate from the server's own prefill log lines. Output: results/gsp_<name>.txt
cd /workspace/sglang; source env/bin/activate; NAME=$1; shift; OUT=results/gsp_$NAME.txt; : > "$OUT"
pkill -f "[s]glang.launch_server"; sleep 4
for i in $(seq 1 60); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -n 1)" -lt 1000 ] && break; sleep 3; done  # wait for the old server to release the GPUs
nohup ./launch.sh "gsp-$NAME" --cuda-graph-backend-prefill disabled "$@" >/dev/null 2>&1 </dev/null & disown
for i in $(seq 1 70); do sleep 10; grep -q "fired up" "logs/gsp-$NAME.log" && break; grep -q "SIGQUIT" "logs/gsp-$NAME.log" && { echo "SERVER FAILED TO START: $*" >> "$OUT"; echo DONE >> "$OUT"; exit 1; }; done
echo "=== $NAME ($*)" >> "$OUT"
G="--backend sglang --dataset-name generated-shared-prefix --gsp-num-groups 16 --gsp-prompts-per-group 8 --gsp-system-prompt-len 4000 --gsp-question-len 200 --gsp-output-len 128"
# warm-up (distinct seed -> different prefixes; compiles kernels without pre-populating this workload's cache)
python -m sglang.benchmark.serving $G --gsp-num-groups 2 --gsp-prompts-per-group 4 --seed 99 --max-concurrency 8 --num-prompts 8 > /dev/null 2>&1
L0=$(wc -l < "logs/gsp-$NAME.log")
python -m sglang.benchmark.serving $G --seed 1234 --max-concurrency 32 --num-prompts 128 2>&1 | grep -E "Successful|Output token throughput|Input token throughput|Mean TTFT|Median TTFT|Mean ITL|Benchmark duration" >> "$OUT"
tail -n +$L0 "logs/gsp-$NAME.log" | sed "s/\x1b\[[0-9;]*m//g" | grep "Prefill batch" | python3 -c '
import re,sys
new=cached=0
for l in sys.stdin:
    m=re.search(r"#new-token: (\d+), #cached-token: (\d+)",l)
    if m: new+=int(m[1]); cached+=int(m[2])
print(f"radix: prompt tokens computed={new} reused={cached} hit rate={100*cached/max(1,new+cached):.1f}%")' >> "$OUT"
grep -q "SIGQUIT" "logs/gsp-$NAME.log" && echo "SERVER CRASHED" >> "$OUT"
echo DONE >> "$OUT"
