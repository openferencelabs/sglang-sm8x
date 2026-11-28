#!/usr/bin/env bash
# A/B: fp32 vs bf16 MoE-combine all-reduce, warm server each time. Output: results/ab_combine.txt
cd /workspace/sglang; OUT=results/ab_combine.txt; : > "$OUT"
wait_up(){ for i in $(seq 1 60); do sleep 10; grep -q "fired up" "logs/$1.log" && return 0; grep -q "SIGQUIT" "logs/$1.log" && return 1; done; return 1; }
for MODE in 0 1; do
  TAG=ab-combine-$MODE
  pkill -f "[s]glang.launch_server"; sleep 4
  OFL_BF16_COMBINE=$MODE nohup ./launch.sh "$TAG" --cuda-graph-backend-prefill disabled >/dev/null 2>&1 </dev/null & disown
  if ! wait_up "$TAG"; then echo "MODE=$MODE SERVER FAILED TO START" >> "$OUT"; continue; fi
  echo "=== OFL_BF16_COMBINE=$MODE" >> "$OUT"
  ./bench.sh "b-ab-$MODE" 512 256 1 4 16 64 2>&1 | sed 's/  */ /g' >> "$OUT"
  grep -q "SIGQUIT" "logs/$TAG.log" && echo "MODE=$MODE SERVER CRASHED DURING BENCH" >> "$OUT"
done
echo DONE >> "$OUT"
