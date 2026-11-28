#!/usr/bin/env bash
# power_run.sh : default (chat) profile, warm, then sample nvidia-smi at 2 Hz during ShareGPT c=1 and c=64. -> results/power.txt
cd /workspace/sglang; OUT=results/power.txt; : > "$OUT"
pkill -f "[s]glang.launch_server"; sleep 4
nohup ./launch.sh pw-default --cuda-graph-backend-prefill disabled >/dev/null 2>&1 </dev/null & disown
for i in $(seq 1 70); do sleep 8; grep -qE "fired up|SIGQUIT" logs/pw-default.log && break; done
grep -q "fired up" logs/pw-default.log || { echo "FAILED TO START" >> "$OUT"; echo DONE >> "$OUT"; exit 1; }
./bench_sharegpt.sh warm >/dev/null 2>&1   # warm-up only (no concurrencies measured)
for C in 1 64; do
  nvidia-smi --query-gpu=power.draw,utilization.gpu --format=csv,noheader,nounits -lms 500 > "results/pw_c${C}.csv" & SP=$!
  RES=$(NOWARM=1 ./bench_sharegpt.sh "pw$C" $C 2>&1); kill $SP 2>/dev/null; wait $SP 2>/dev/null
  TPS=$(echo "$RES" | grep "Output token throughput" | sed -E 's/.*: *([0-9.]+).*/\1/')
  python3 - "$C" "$TPS" >> "$OUT" <<PY
import sys,csv
c,tps=sys.argv[1],float(sys.argv[2]); rows=[r for r in csv.reader(open(f"results/pw_c{c}.csv")) if len(r)==2]
# rows alternate GPU0,GPU1 per sample; idle tail trimmed by keeping samples with util>20%
busy=[(float(a),float(b)) for a,b in rows if float(b)>20]
n=len(busy)//2; w=sum(p for p,_ in busy)/max(1,n)   # total watts across both GPUs (sum of 2 per sample)
print(f"c={c}: output {tps:.1f} tok/s, mean GPU power (both GPUs, util>20% samples) {w:.0f} W, {tps/w:.3f} tok/s per W = {w/tps:.2f} J/token")
PY
done
echo DONE >> "$OUT"
