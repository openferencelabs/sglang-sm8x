"""logprob_dump.py dump <out.json> | compare <a.json> <b.json>
dump: prompt logprobs of fixed natural-text prompts (long enough to hit the prefill-sized paths) + greedy continuations.
compare: mean/max |dlogprob|, top-1 agreement, and continuation agreement between two dumps."""
import json, sys, urllib.request

TEXTS = [
    open("/workspace/sglang/src/README.md").read()[:6000],
    open("/workspace/sglang/src/python/sglang/srt/utils/auth.py").read()[:6000],
    "The history of the Roman Empire spans centuries. " * 60 + "In summary, the key factors were",
]
URL = "http://127.0.0.1:30000/generate"

def gen(obj):
    r = urllib.request.Request(URL, json.dumps(obj).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))

def dump(path):
    out = []
    for t in TEXTS:
        r = gen({"text": t, "sampling_params": {"max_new_tokens": 48, "temperature": 0},
                 "return_logprob": True, "logprob_start_len": 1, "top_logprobs_num": 1})
        meta = r["meta_info"]
        lp = [x[0] for x in meta["input_token_logprobs"] if x[0] is not None]
        top = [x[0][1] for x in meta["input_top_logprobs"] if x]
        out.append({"lp": lp, "top1_ids": top, "tok": [x[1] for x in meta["input_token_logprobs"]],
                    "text": r["text"], "n": meta["prompt_tokens"]})
    json.dump(out, open(path, "w"))
    print("dumped", [o["n"] for o in out], "prompt tokens ->", path)

def compare(a, b):
    A, B = json.load(open(a)), json.load(open(b))
    for i, (x, y) in enumerate(zip(A, B)):
        d = [abs(p - q) for p, q in zip(x["lp"], y["lp"])]
        agree = sum(p == q for p, q in zip(x["top1_ids"], y["top1_ids"])) / max(1, len(x["top1_ids"]))
        same = x["text"] == y["text"]
        nll_x, nll_y = -sum(x["lp"])/len(x["lp"]), -sum(y["lp"])/len(y["lp"])
        print(f"prompt{i}: NLL a={nll_x:.4f} b={nll_y:.4f} (ppl a={2.718281828**nll_x:.3f} b={2.718281828**nll_y:.3f})")
        print(f"prompt{i}: n={len(d)} mean|dlp|={sum(d)/len(d):.4f} max|dlp|={max(d):.3f} top1-agree={agree:.3f} greedy-continuation-identical={same}")

if sys.argv[1] == "dump": dump(sys.argv[2])
else: compare(sys.argv[2], sys.argv[3])
