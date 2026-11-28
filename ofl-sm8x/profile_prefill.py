"""profile_prefill.py <tag> <input_tokens> <output_tokens>
Captures a torch-profiler trace of one request via the server's /start_profile and prints the top GPU kernels."""
import glob, gzip, json, os, sys, time, urllib.request, collections
tag, n_in, n_out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
base = "http://127.0.0.1:30000"
out = f"/workspace/sglang/profiles/{tag}"; os.makedirs(out, exist_ok=True)
def post(path, obj):
    r = urllib.request.Request(base + path, json.dumps(obj).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + open("/workspace/sglang/admin.key").read().strip()})
    return urllib.request.urlopen(r, timeout=600).read().decode()[:200]
import random
prompt_ids = [random.randrange(1000, 60000) for _ in range(n_in)]  # unique every run: no radix-cache hits
post("/generate", {"text": "warm " * 64, "sampling_params": {"max_new_tokens": 4}})  # warm
print(post("/start_profile", {"output_dir": out, "activities": ["GPU", "CPU"]}))
post("/generate", {"input_ids": prompt_ids, "sampling_params": {"max_new_tokens": n_out, "temperature": 0, "ignore_eos": True}})
print(post("/stop_profile", {}))
time.sleep(25)
files = sorted(glob.glob(out + "/*TP-0*.trace.json*"))
print("trace files:", files)
f = files[-1]
d = json.load(gzip.open(f) if f.endswith(".gz") else open(f))
tot = collections.Counter(); cnt = collections.Counter()
for e in d["traceEvents"]:
    if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"):
        tot[e["name"][:110]] += e["dur"]; cnt[e["name"][:110]] += 1
all_t = sum(tot.values())
print(f"total GPU kernel time {all_t/1e3:.1f} ms")
for k, v in tot.most_common(22):
    print(f"{v/1e3:9.2f} ms {100*v/all_t:5.1f}%  x{cnt[k]:<5} {k}")
