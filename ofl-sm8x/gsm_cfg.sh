#!/usr/bin/env bash
# gsm_cfg.sh <name> [sglang flags...]: launch with flags, run the GSM8K subset, append to results/gsm8k_all.txt
cd /workspace/sglang; source env/bin/activate; NAME=$1; shift
pkill -f "[s]glang.launch_server"; sleep 4
nohup ./launch.sh "gsm-$NAME" --cuda-graph-backend-prefill disabled "$@" >/dev/null 2>&1 </dev/null & disown
for i in $(seq 1 70); do sleep 10; grep -q "fired up" "logs/gsm-$NAME.log" && break; grep -q "SIGQUIT" "logs/gsm-$NAME.log" && { echo "$NAME SERVER FAILED: $*" >> results/gsm8k_all.txt; exit 1; }; done
echo "$NAME ($*): $(python gsm8k_eval.py results/gsm8k_$NAME.json 200 32 2>&1 | tail -n 1)" >> results/gsm8k_all.txt
