"""ttft_vs_len.py: uncached prefill latency vs prompt length (unique random token ids each call)."""
import json, random, time, urllib.request
def ttft(n):
    ids = [random.randrange(1000, 60000) for _ in range(n)]
    body = json.dumps({"input_ids": ids, "sampling_params": {"max_new_tokens": 1, "temperature": 0}}).encode()
    t = time.time()
    urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:30000/generate", body, {"Content-Type": "application/json"}), timeout=600).read()
    return time.time() - t
ttft(64)
print("tokens  ms   tok/s (uncached)")
for n in (256, 512, 1024, 2048, 4096, 8192, 16384):
    r = [ttft(n) for _ in range(3)]; m = min(r)
    print(f"{n:6d} {m*1e3:6.0f} {n/m:7.0f}")
