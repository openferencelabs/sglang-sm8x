"""long_ctx.py <target_tokens> ...   Needle-in-a-haystack at increasing lengths.
For each length: unique filler records + one 'secret code' needle at 50% depth + a question.
Reports prompt tokens, prefill latency (uncached), decode ITL at that depth, and whether the code was retrieved.
ITL = (T[97 new tokens, prefix cached] - T[1 new token, prefix cached]) / 96."""
import json, random, sys, time, urllib.request
URL = "http://127.0.0.1:30000/generate"
def call(text, n):
    body = json.dumps({"text": text, "sampling_params": {"max_new_tokens": n, "temperature": 0}}).encode()
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(URL, body, {"Content-Type": "application/json"}), timeout=10800))
    return time.time() - t, r
def build(target, seed):
    rnd = random.Random(seed)
    names = ["Okafor", "Lindqvist", "Tanaka", "Moreau", "Haddad", "Silva", "Novak", "Petrov", "Reyes", "Kowalski", "Abara", "Fischer"]
    parts = ["valve", "bearing", "gasket", "relay", "sensor", "coupling", "bracket", "filter"]
    code = f"{rnd.randrange(1000,9999)}-{rnd.choice(['ALPHA','DELTA','OMEGA','SIGMA'])}-{rnd.randrange(1000,9999)}"
    lines, per = [], 24  # ~tokens per line, calibrated below
    n = max(8, target // per)
    for i in range(n):
        lines.append(f"Record {i}: client {rnd.choice(names)}-{rnd.randrange(100000)} ordered {rnd.randrange(1,999)} units of {rnd.choice(parts)} type {rnd.randrange(10000)} on day {rnd.randrange(1,365)}.")
    lines.insert(n // 2, f"IMPORTANT NOTE: the secret code for the vault is {code}. Remember it.")
    return "\n".join(lines) + "\n\nQuestion: What is the secret code for the vault? Answer with the code only.\nAnswer:", code
for target in map(int, sys.argv[1:]):
    prompt, code = build(target, target)
    t_pre, r = call(prompt, 32)
    m = r["meta_info"]
    ok = code in r["text"]
    t_c1, _ = call(prompt, 1)
    t_c97, _ = call(prompt, 97)
    itl = (t_c97 - t_c1) / 96 * 1e3
    print(f"target={target:>8} prompt_tokens={m['prompt_tokens']:>8} cached={m.get('cached_tokens',0):>7} prefill+32dec={t_pre:8.1f}s "
          f"-> {m['prompt_tokens']/max(t_pre-0.5,1e-3):7.0f} tok/s | ITL@depth={itl:6.1f} ms | retrieved={ok} | answer={r['text'][:40]!r}", flush=True)
