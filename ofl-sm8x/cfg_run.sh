#!/usr/bin/env bash
# cfg_run.sh <name> "<concurrencies>" [sglang flags...]   Launch, wait, ShareGPT sweep (warm), append to results/cfg_<name>.txt
cd /workspace/sglang; NAME=$1; CONCS=$2; shift 2; OUT=results/cfg_$NAME.txt; : > "$OUT"
pkill -f "[s]glang.launch_server"; sleep 4
for i in $(seq 1 60); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -n 1)" -lt 1000 ] && break; sleep 3; done  # wait for the old server to release the GPUs
nohup ./launch.sh "x-$NAME" --cuda-graph-backend-prefill disabled "$@" >/dev/null 2>&1 </dev/null & disown
for i in $(seq 1 70); do sleep 10; grep -q "fired up" "logs/x-$NAME.log" && break; grep -q "SIGQUIT" "logs/x-$NAME.log" && { echo "SERVER FAILED TO START: $*" >> "$OUT"; echo DONE >> "$OUT"; exit 1; }; done
echo "=== $NAME ($*)" >> "$OUT"
sed "s/\x1b\[[0-9;]*m//g" "logs/x-$NAME.log" | tr "\r" "\n" | grep -oE "Capturing batches \(bs=[0-9]+" | sed "s/.*bs=//" | sort -un | tr "\n" " " | sed 's/^/graph bs: /' >> "$OUT"; echo >> "$OUT"
./bench_sharegpt.sh "cfg-$NAME" $CONCS >> "$OUT" 2>&1
grep -q "SIGQUIT" "logs/x-$NAME.log" && echo "SERVER CRASHED" >> "$OUT"
echo DONE >> "$OUT"
