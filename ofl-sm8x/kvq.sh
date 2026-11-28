#!/usr/bin/env bash
# kvq.sh <name> [flags...]  : launch with chunked prefill 256 (later chunks read the *stored* KV), dump prompt logprobs. -> results/kvq_<name>.json
cd /workspace/sglang; NAME=$1; shift
pkill -f "[s]glang.launch_server"; sleep 4
nohup ./launch.sh "kvq-$NAME" --cuda-graph-backend-prefill disabled --chunked-prefill-size 256 "$@" >/dev/null 2>&1 </dev/null & disown
for i in $(seq 1 70); do sleep 8; grep -qE "fired up|SIGQUIT" "logs/kvq-$NAME.log" && break; done
grep -q "fired up" "logs/kvq-$NAME.log" || { echo "$NAME: FAILED TO START"; exit 1; }
source env/bin/activate; python logprob_dump.py dump "results/kvq_$NAME.json" | tail -n 1
