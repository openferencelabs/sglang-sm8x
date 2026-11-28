"""gsm8k_eval.py <out.json> [n=200] [conc=32]: GSM8K test subset through the chat API, greedy, exact match on the final number.
Prompts the model to finish with 'Answer: <number>'. Reasoning-parser output is ignored; only message.content is scored."""
import concurrent.futures as cf, json, os, re, sys, time, urllib.request
out, n, conc = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 200, int(sys.argv[3]) if len(sys.argv) > 3 else 32
path = "/workspace/sglang/gsm8k_test.jsonl"
if not os.path.exists(path):
    urllib.request.urlretrieve("https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl", path)
rows = [json.loads(l) for l in open(path)][:n]
num = lambda s: re.sub(r"[,$ ]", "", s).rstrip(".")
def ask(r):
    body = {"model": "default", "temperature": 0, "max_tokens": 3000,
            "messages": [{"role": "user", "content": r["question"] + "\n\nSolve step by step, then end with a final line 'Answer: <number>'."}]}
    q = urllib.request.Request("http://127.0.0.1:30000/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    m = json.load(urllib.request.urlopen(q, timeout=1800))["choices"][0]["message"]
    txt = m.get("content") or ""
    g = re.findall(r"Answer:\s*\**\s*\$?(-?[\d,]*\.?\d+)", txt) or re.findall(r"-?[\d,]*\.?\d+", txt)
    pred = num(g[-1]) if g else None
    gold = num(r["answer"].split("####")[-1].strip())
    try: ok = pred is not None and abs(float(pred) - float(gold)) < 1e-6
    except ValueError: ok = False
    return {"ok": ok, "pred": pred, "gold": gold, "len": len(txt)}
t = time.time()
with cf.ThreadPoolExecutor(conc) as ex: res = list(ex.map(ask, rows))
acc = sum(r["ok"] for r in res) / len(res)
json.dump(res, open(out, "w"))
print(f"gsm8k n={len(res)} acc={100*acc:.1f}% (95% CI +-{196*(acc*(1-acc)/len(res))**0.5:.1f}) no-answer={sum(r['pred'] is None for r in res)} time={time.time()-t:.0f}s")
