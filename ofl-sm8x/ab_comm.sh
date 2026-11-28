#!/usr/bin/env bash
# ab_comm.sh: communication-volume A/B (int16 logits gather, bf16 combine at decode sizes). Output: results/ab_comm.txt, q_comm_*.json
cd /workspace/sglang; source env/bin/activate; OUT=results/ab_comm.txt; : > "$OUT"
wait_up(){ for i in $(seq 1 70); do sleep 10; grep -q "fired up" "logs/$1.log" && return 0; grep -q "SIGQUIT" "logs/$1.log" && return 1; done; return 1; }
run(){ NAME=$1; I16=$2; MINT=$3; TAG=ab-comm-$NAME
  pkill -f "[s]glang.launch_server"; sleep 4
  OFL_LOGITS_INT16=$I16 OFL_BF16_COMBINE_MIN_TOKENS=$MINT nohup ./launch.sh "$TAG" --cuda-graph-backend-prefill disabled >/dev/null 2>&1 </dev/null & disown
  if ! wait_up "$TAG"; then echo "$NAME SERVER FAILED TO START" >> "$OUT"; return; fi
  echo "=== $NAME (OFL_LOGITS_INT16=$I16 OFL_BF16_COMBINE_MIN_TOKENS=$MINT)" >> "$OUT"
  python logprob_dump.py dump results/q_comm_$NAME.json >> "$OUT" 2>&1
  ./bench_sharegpt.sh "comm-$NAME" 1 16 64 >> "$OUT" 2>&1
  grep -q "SIGQUIT" "logs/$TAG.log" && echo "$NAME SERVER CRASHED" >> "$OUT"; }
run base 0 512
run int16 1 512
run int16_bf16dec 1 0
echo DONE >> "$OUT"
