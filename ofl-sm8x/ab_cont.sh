#!/usr/bin/env bash
# ab_cont.sh: greedy-continuation drift of the bf16 decode combine, judged by top1-top2 margin at first divergence.
cd /workspace/sglang; source env/bin/activate; OUT=results/ab_cont.txt; : > "$OUT"
wait_up(){ for i in $(seq 1 70); do sleep 10; grep -q "fired up" "logs/$1.log" && return 0; grep -q "SIGQUIT" "logs/$1.log" && return 1; done; return 1; }
for MINT in 512 0; do TAG=ab-cont-$MINT
  pkill -f "[s]glang.launch_server"; sleep 4
  OFL_BF16_COMBINE_MIN_TOKENS=$MINT nohup ./launch.sh "$TAG" --cuda-graph-backend-prefill disabled >/dev/null 2>&1 </dev/null & disown
  wait_up "$TAG" || { echo "$MINT FAILED" >> "$OUT"; continue; }
  python cont_dump.py dump results/c_comm_$MINT.json >> "$OUT" 2>&1
done
python cont_dump.py compare results/c_comm_512.json results/c_comm_0.json >> "$OUT" 2>&1
echo DONE >> "$OUT"
