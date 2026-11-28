#!/usr/bin/env bash
# hc_long.sh: 1M-context profile + HiCache (direct IO). Send A=300k, then B=1M (evicts A from the device pool), then A again.
# Without HiCache the last step recomputes A (see E06/E07). Output: results/hc_long.txt
cd /workspace/sglang; source env/bin/activate; OUT=results/hc_long.txt; : > "$OUT"
pkill -f "[s]glang.launch_server"; sleep 4
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
nohup ./launch.sh hc-long --cuda-graph-backend-prefill disabled --context-length 1048576 --kv-cache-dtype fp8_e5m2 --swa-full-tokens-ratio 0.05 \
  --mem-fraction-static 0.865 --chunked-prefill-size 4096 --cuda-graph-max-bs-decode 8 \
  --enable-hierarchical-cache --hicache-size 30 --hicache-write-policy write_through --hicache-io-backend direct --hicache-mem-layout page_first_direct >/dev/null 2>&1 </dev/null & disown
for i in $(seq 1 80); do sleep 8; grep -qE "fired up|SIGQUIT" logs/hc-long.log && break; done
grep -q "fired up" logs/hc-long.log || { echo "FAILED TO START" >> "$OUT"; sed "s/\x1b\[[0-9;]*m//g" logs/hc-long.log | grep -E "Error" | tail -n 3 >> "$OUT"; echo DONE >> "$OUT"; exit 1; }
sed "s/\x1b\[[0-9;]*m//g" logs/hc-long.log | grep -E "Full KV Cache is allocated|SWA KV Cache is allocated|hierarchical KV host pool" | head -4 | cut -c1-200 >> "$OUT"
echo "--- A=300k, then B=1M" >> "$OUT"; python long_ctx.py 300000 1000000 >> "$OUT" 2>&1
echo "--- A again (identical) + different question" >> "$OUT"; python cache_hit.py 300000 >> "$OUT" 2>&1
grep -q "SIGQUIT" logs/hc-long.log && echo "SERVER CRASHED" >> "$OUT"
echo DONE >> "$OUT"
