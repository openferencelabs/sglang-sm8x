"""cont_dump.py dump <out.json> | compare <a.json> <b.json>
Greedy continuations (256 tokens) with per-token top-2 logprobs for a fixed prompt set.
compare reports, per prompt, the first token where the runs diverge and the top-2 margin there in each run:
a tiny margin means a numerical near-tie (benign); a large margin means a real discrepancy."""
import json, sys, urllib.request
PROMPTS = [
    "Explain how a hash map handles collisions, with a short Python example.",
    "Write a detailed, step by step plan for migrating a monolith to microservices.",
    "Summarise the causes of the First World War in about 200 words.",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "What is the derivative of x^3 * sin(x)? Show your working.",
    "Translate to French: 'The quick brown fox jumps over the lazy dog, and then goes home to sleep.'",
]
URL = "http://127.0.0.1:30000/generate"
def gen(p):
    body = {"text": p, "sampling_params": {"max_new_tokens": 256, "temperature": 0},
            "return_logprob": True, "top_logprobs_num": 2}
    r = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))["meta_info"]
def dump(path):
    out = []
    for p in PROMPTS:
        m = gen(p)
        toks = [t[1] for t in m["output_token_logprobs"]]
        lps = [t[0] for t in m["output_token_logprobs"]]
        top2 = [[x[0] for x in row] for row in m["output_top_logprobs"]]
        out.append({"tok": toks, "lp": lps, "top2": top2})
    json.dump(out, open(path, "w")); print("dumped ->", path)
def compare(a, b):
    A, B = json.load(open(a)), json.load(open(b))
    for i, (x, y) in enumerate(zip(A, B)):
        n = min(len(x["tok"]), len(y["tok"]))
        d = next((k for k in range(n) if x["tok"][k] != y["tok"][k]), None)
        if d is None:
            print(f"prompt{i}: identical over {n} tokens"); continue
        mx = x["top2"][d][0] - x["top2"][d][1] if len(x["top2"][d]) > 1 else float("nan")
        my = y["top2"][d][0] - y["top2"][d][1] if len(y["top2"][d]) > 1 else float("nan")
        print(f"prompt{i}: first divergence at token {d}/{n}; top1-top2 margin there: a={mx:.3f} b={my:.3f} nats")
if sys.argv[1] == "dump": dump(sys.argv[2])
else: compare(sys.argv[2], sys.argv[3])
