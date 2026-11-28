#!/usr/bin/env bash
# KV pool sizing A/B on ShareGPT (no speculation). Output: results/ab_pool.txt
cd /workspace/sglang; OUT=results/ab_pool.txt; : > "$OUT"
wait_up(){ for i in $(seq 1 60); do sleep 10; grep -q "fired up" "logs/$1.log" && return 0; grep -q "SIGQUIT" "logs/$1.log" && return 1; done; return 1; }
run_cfg(){ NAME=$1; shift
  pkill -f "[s]glang.launch_server"; sleep 4
  nohup ./launch.sh "p-$NAME" --cuda-graph-backend-prefill disabled "$@" >/dev/null 2>&1 </dev/null & disown
  if ! wait_up "p-$NAME"; then echo "=== $NAME: SERVER FAILED TO START ($*)" >> "$OUT"; return; fi
  echo "=== $NAME ($*)" >> "$OUT"
  sed "s/\x1b\[[0-9;]*m//g" "logs/p-$NAME.log" | grep -oE "SWAKVPool mem usage.*|max_running_requests is capped[^)]*" | sort -u | head -3 >> "$OUT"
  ./bench_sharegpt.sh "pool-$NAME" 16 64 >> "$OUT" 2>&1
  grep -q "SIGQUIT" "logs/p-$NAME.log" && echo "$NAME: SERVER CRASHED" >> "$OUT"; }
run_cfg m85 --mem-fraction-static 0.85
run_cfg m85r30 --mem-fraction-static 0.85 --swa-full-tokens-ratio 0.3
run_cfg m85r60 --mem-fraction-static 0.85 --swa-full-tokens-ratio 0.6
echo DONE >> "$OUT"
