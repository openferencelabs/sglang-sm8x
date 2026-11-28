#!/usr/bin/env bash
# ab_cont.sh: greedy-continuation drift of the int16 logits gather, judged by top1-top2 margin at first divergence.
cd /workspace/sglang; source env/bin/activate; OUT=results/ab_cont_int16.txt; : > "$OUT"
wait_up(){ for i in $(seq 1 70); do sleep 10; grep -q "fired up" "logs/$1.log" && return 0; grep -q "SIGQUIT" "logs/$1.log" && return 1; done; return 1; }
for MINT in 0 1; do TAG=ab-cont16-$MINT
  pkill -f "[s]glang.launch_server"; sleep 4
  OFL_LOGITS_INT16=$MINT nohup ./launch.sh "$TAG" --cuda-graph-backend-prefill disabled >/dev/null 2>&1 </dev/null & disown
  wait_up "$TAG" || { echo "$MINT FAILED" >> "$OUT"; continue; }
  python cont_dump.py dump results/c_i16_$MINT.json >> "$OUT" 2>&1
done
python cont_dump.py compare results/c_i16_0.json results/c_i16_1.json >> "$OUT" 2>&1
echo DONE >> "$OUT"
