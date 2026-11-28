"""cache_hit.py <target_tokens> : re-send the long_ctx prompt (same seed) and report cached_tokens + latency for 1 new token.
Then send the same prompt with a different final question (shared 99.9% prefix) to measure partial-prefix reuse."""
import sys, time, json, urllib.request
sys.argv = [sys.argv[0]]  + sys.argv[1:]
import importlib.util
spec = importlib.util.spec_from_file_location("lc", "/workspace/sglang/long_ctx.py")
src = open("/workspace/sglang/long_ctx.py").read().split("for target in map(int")[0]
ns = {}; exec(src, ns)
target = int(sys.argv[1]); prompt, code = ns["build"](target, target)
for label, p in (("identical prompt", prompt),
                 ("same corpus, different question", prompt.replace("What is the secret code for the vault?", "How many records mention the word IMPORTANT?"))):
    t, r = ns["call"](p, 1); m = r["meta_info"]
    print(f"{label:34s} prompt={m['prompt_tokens']:>8} cached={m['cached_tokens']:>8} ({100*m['cached_tokens']/m['prompt_tokens']:.1f}%) latency={t:7.2f}s", flush=True)
