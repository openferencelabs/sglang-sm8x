#!/usr/bin/env bash
# soak.sh [minutes=40]: mixed load against the running server, then scan the log for crashes. Output: results/soak.txt
cd /workspace/sglang; source env/bin/activate; MIN=${1:-40}; OUT=results/soak.txt; : > "$OUT"
LOG=$(ls -t logs/*.log | head -1); L0=$(wc -l < "$LOG"); END=$(( $(date +%s) + MIN*60 )); N=0; BAD=0
G="--backend sglang --dataset-name generated-shared-prefix --gsp-num-groups 16 --gsp-prompts-per-group 8 --gsp-system-prompt-len 4000 --gsp-question-len 200 --gsp-output-len 128"
while [ $(date +%s) -lt $END ]; do N=$((N+1))
  NOWARM=1 ./bench_sharegpt.sh "soak-$N" 64 >> "$OUT" 2>&1
  python -m sglang.benchmark.serving $G --seed $N --max-concurrency 32 --num-prompts 64 2>&1 | grep -E "Successful requests" >> "$OUT"
  python -m sglang.benchmark.serving --backend sglang --dataset-name random --random-input-len 6000 --random-output-len 64 --num-prompts 16 --max-concurrency 8 --seed $N 2>&1 | grep -E "Successful requests" >> "$OUT"
  curl -s -m 5 localhost:30000/health -o /dev/null -w "iter $N health %{http_code}\n" >> "$OUT" || BAD=1
done
tail -n +$L0 "$LOG" | sed "s/\x1b\[[0-9;]*m//g" | grep -ciE "SIGQUIT|Traceback|invalid argument|CUDA error|out of memory" | sed 's/^/error lines in log: /' >> "$OUT"
echo "iterations: $N, log: $LOG" >> "$OUT"; echo DONE >> "$OUT"
