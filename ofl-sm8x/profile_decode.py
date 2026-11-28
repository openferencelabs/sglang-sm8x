"""profile_decode.py <tag> <concurrency>: hold <concurrency> ShareGPT-like streams, profile a few steps, print top GPU kernels."""
import glob, gzip, json, os, random, sys, threading, time, collections, urllib.request
tag, conc = sys.argv[1], int(sys.argv[2])
base = "http://127.0.0.1:30000"; key = open("/workspace/sglang/admin.key").read().strip()
out = f"/workspace/sglang/profiles/{tag}"; os.makedirs(out, exist_ok=True)
def post(path, obj, auth=False, timeout=900):
    h = {"Content-Type": "application/json"}
    if auth: h["Authorization"] = "Bearer " + key
    return urllib.request.urlopen(urllib.request.Request(base + path, json.dumps(obj).encode(), h), timeout=timeout).read()
stop = False
def worker(i):
    rnd = random.Random(i)
    while not stop:
        ids = [rnd.randrange(1000, 60000) for _ in range(rnd.randrange(200, 600))]
        try: post("/generate", {"input_ids": ids, "sampling_params": {"max_new_tokens": 400, "temperature": 0, "ignore_eos": True}})
        except Exception: pass
ts = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(conc)]
for t in ts: t.start()
time.sleep(40)  # ramp: all streams in steady decode
post("/start_profile", {"output_dir": out, "num_steps": 6, "activities": ["GPU"]}, auth=True)
time.sleep(20)
stop = True
files = sorted(glob.glob(out + "/*TP-0*.trace.json*")); f = files[-1]
d = json.load(gzip.open(f) if f.endswith(".gz") else open(f))
tot, cnt = collections.Counter(), collections.Counter()
for e in d["traceEvents"]:
    if e.get("ph") == "X" and e.get("cat") == "kernel": tot[e["name"][:100]] += e["dur"]; cnt[e["name"][:100]] += 1
k = sorted([e for e in d["traceEvents"] if e.get("ph") == "X" and e.get("cat") == "kernel"], key=lambda e: e["ts"])
span = (k[-1]["ts"] + k[-1]["dur"] - k[0]["ts"]) / 1e3; busy = sum(tot.values()) / 1e3
print(f"6 steps: span {span:.1f} ms, GPU busy {busy:.1f} ms ({100*busy/span:.0f}%), kernels {len(k)}")
for n, v in tot.most_common(18): print(f"{v/1e3:8.2f} ms {100*v/sum(tot.values()):5.1f}%  x{cnt[n]:<5} {n}")
