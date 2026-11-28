#!/usr/bin/env bash
# longctx_run.sh <name> "<lengths>" [flags]: boot with a 1M-token context config and run long_ctx.py. -> results/longctx_<name>.txt
cd /workspace/sglang; NAME=$1; LENS=$2; shift 2; OUT=results/longctx_$NAME.txt; : > "$OUT"
pkill -f "[s]glang.launch_server"; sleep 4
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
nohup ./launch.sh "lc-$NAME" --cuda-graph-backend-prefill disabled "$@" >/dev/null 2>&1 </dev/null & disown
for i in $(seq 1 80); do sleep 8; grep -qE "fired up|SIGQUIT" "logs/lc-$NAME.log" && break; done
grep -q "fired up" "logs/lc-$NAME.log" || { echo "FAILED TO START: $*" >> "$OUT"; sed "s/\x1b\[[0-9;]*m//g" "logs/lc-$NAME.log" | grep -E "Error" | tail -n 3 >> "$OUT"; echo DONE >> "$OUT"; exit 1; }
echo "=== $NAME ($*)" >> "$OUT"
sed "s/\x1b\[[0-9;]*m//g" "logs/lc-$NAME.log" | tr "\r" "\n" | grep -E "Full KV Cache is allocated|SWA KV Cache is allocated" | head -2 | cut -c1-200 >> "$OUT"
source env/bin/activate; python long_ctx.py $LENS >> "$OUT" 2>&1
grep -q "SIGQUIT" "logs/lc-$NAME.log" && echo "SERVER CRASHED" >> "$OUT"
echo DONE >> "$OUT"
