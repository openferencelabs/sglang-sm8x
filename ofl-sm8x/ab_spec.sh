#!/usr/bin/env bash
# Compare speculative configs on ShareGPT. Output: results/ab_spec.txt
cd /workspace/sglang; OUT=results/ab_spec.txt; : > "$OUT"
wait_up(){ for i in $(seq 1 60); do sleep 10; grep -q "fired up" "logs/$1.log" && return 0; grep -q "SIGQUIT" "logs/$1.log" && return 1; done; return 1; }
export SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1 SGLANG_OPT_DSV41_DSPARK_MID_FOLD=1 SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE=1 SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS=1
run_cfg(){ NAME=$1; shift
  pkill -f "[s]glang.launch_server"; sleep 4
  nohup ./launch.sh "s-$NAME" --cuda-graph-backend-prefill disabled "$@" >/dev/null 2>&1 </dev/null & disown
  if ! wait_up "s-$NAME"; then echo "=== $NAME: SERVER FAILED TO START" >> "$OUT"; return; fi
  echo "=== $NAME ($*)" >> "$OUT"
  ./bench_sharegpt.sh "sg-$NAME" 1 4 16 64 >> "$OUT" 2>&1
  grep -E "accept len" "logs/s-$NAME.log" | tail -n 200 | sed -E 's/.*accept len: ([0-9.]+).*/\1/' | awk -v n="$NAME" '{a+=$1;c++} END {if(c) print "mean accept len (last " c " decode log lines):", a/c}' >> "$OUT"
  grep -q "SIGQUIT" "logs/s-$NAME.log" && echo "$NAME: SERVER CRASHED" >> "$OUT"; }
run_cfg nospec
run_cfg dspark8 --speculative-algorithm DSPARK --speculative-num-draft-tokens 8 --speculative-draft-attention-backend triton
run_cfg dspark4 --speculative-algorithm DSPARK --speculative-num-draft-tokens 4 --speculative-draft-attention-backend triton
echo DONE >> "$OUT"
