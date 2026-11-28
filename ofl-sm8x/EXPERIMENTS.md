# Inkling 2 Mini Uncensored on SGLang, 2x RTX 3090 (SM86)

Lab notebook. Every row is something that was actually run; numbers without a harness behind
them are labelled **smoke**, not benchmark. Nothing here is a headline claim yet.

## Setup

| | |
|---|---|
| Host | rented host, 2x RTX 3090 24 GB, NODE topology (PCIe, no NVLink) |
| SGLang | `main` @ `37a52b4427` (contains #51926, Inkling 2) + the commits of branch `ofl-sm8x` |
| Stack | torch 2.14.1+cu132, nvcc 12.9, driver CUDA 13.0, Python 3.12 |
| Model | `OpenUncensored/Inkling-2-Mini-Uncensored` (NVFP4/MXFP8 experts, BF16 rest) |
| Launcher | `launch.sh <tag> [flags]` (writes `<tag>.cmd` + `<tag>.log` on the box) |

Reproduce: clone SGLang at the pinned commit, `python patches/apply_sm8x.py <repo>` (idempotent),
or check out this branch, then `launch.sh a10-contig --cuda-graph-backend-prefill disabled`.

## What upstream assumes (SM90+) and what we did on SM86

| Upstream assumption | SM86 replacement | Patch |
|---|---|---|
| NVFP4 native GEMM / `swizzle_nvfp4_scales` (SM100+) | experts through Marlin weight-only dequant, BF16 activations | 1 |
| HW FP32->E4M3 convert (SM89+) | software round-to-nearest-even in Triton, **bit-exact** vs `torch.float8_e4m3fn` over ~4.8M values (`tests/test_round_e4m3.py`) | 1 |
| Triton `gdc_*` (PDL) | no-op shim | 1 |
| CuTe RMSNorm `griddepcontrol` | gated on `IS_SM8X` | 2 |
| FA4 attention | Triton backend + relative-bias `score_mod` + LSE out; gate/sink epilogue unchanged | 3 |
| Raw `griddepcontrol` asm in 6 JIT `.cuh` files | `#if __CUDA_ARCH__ >= 900` guard (drops overlap only) | 4 |
| CuTe TMA `attn_res` | torch fallback (`patches/attn_res_torch.py`) | 5, 8 |
| `multimem` NVLink all-reduce / all-gather | the SM120 NCCL path | 6 |
| Prefill CUDA graph | disabled (Triton backend capture fails) | launch flag |

## Log

### E01 first boot (smoke)
- Config: TP=2, EP=1, Triton attention, page 128, ctx 32768, no speculative decoding.
- Memory: weights ~9.25 GB/GPU; full KV pool 289,408 tokens BF16, SWA pool 28,928 tokens; ~17.9 GB/GPU in use after boot.
- Three temperature-0 prompts gave correct, coherent answers (17*23=391, `s[::-1]`, Paris).
- Single-stream decode **~71-72 tok/s** (200-token generations, includes prefill and HTTP).
- Power at idle-after-load 253-262 W per GPU reading.
- **Not yet established:** correctness against the reference kernels (the CuTe `attn_res` and FA4 paths cannot run on SM86, so the fallbacks are verified only against my own double-precision loop, which checks formula transcription, not the original kernel); quality (no eval run); aggregate throughput; long-context behaviour.

### B01 baseline sweep (E01 config, `bench.sh b01-base 512 256 ...`) -- SUPERSEDED, see B03/B04
**Correction:** B01 ran immediately after server start without a warm-up; lazily compiled Triton/JIT kernels
inflated its TTFT and depressed c=4/16/64. Do not quote it. The warm numbers are in B03/B04.

`sglang.benchmark.serving`, random prompts 512 in / 256 out (exact lengths), seed 1234, 4 requests per
concurrency slot, 2 warmup requests, greedy. Server: TP=2, no speculative decoding, BF16 KV, Triton attention.

| conc | output tok/s | total tok/s | mean TTFT | mean ITL | P99 ITL |
|---:|---:|---:|---:|---:|---:|
| 1  | 69.9  | 209.8  | 246 ms   | 13.5 ms | 13.8 ms |
| 4  | 171.7 | 515.1  | 1,336 ms | 18.3 ms | 19.0 ms |
| 16 | 338.5 | 1015.5 | 4,798 ms | 28.9 ms | 30.5 ms |
| 64 | 449.6 | 1348.8 | 15,677 ms| 74.7 ms | 796.7 ms |

Original (flawed) reading, kept for the record: decode is healthy (13.5 ms/token single stream, ITL flat to c=16). "Prefill is the bottleneck":
512 tokens take ~245 ms alone (~2.1k tok/s), and TTFT at c=64 is 15.7 s, i.e. the engine spends most of its
time prefilling. The c=64 P99 ITL spike (797 ms) is prefill chunks interleaving with decode. Suspects, not yet
profiled: no prefill CUDA graph, software E4M3 rounding, torch `attn_res` fallback (fp32 stacking), Triton
extend attention, Marlin experts at large M. Aggregate 450 tok/s at c=64 is short of the 500 target but in
range; the other half of the goal (long context, prefix caching, quality) is untouched.

No power or cost number yet (needs a sampled `nvidia-smi` run during load, not an idle reading).

### P01-P02 prefill profile (what is actually slow)
Two mistakes first: P01 reused a prompt that was already in the radix cache (24 ms of GPU time for "2048 tokens"), and
`"hello"*n` repeats hit the prefix cache. Both fixed: `profile_prefill.py` / `ttft_vs_len.py` use unique random token ids.

Uncached prefill, TP=2, `ttft_vs_len.py`: ~3.1-3.2k tok/s flat from 1k to 16k tokens (GPU 97.6% busy, so not launch-bound).
2048-token forward = 638 ms GPU time:

| share | kernel |
|---:|---|
| 27.6% | NCCL all-reduce **fp32** x48 (MoE combine) |
| 14.0% | NCCL all-reduce bf16 x49 (attention out) |
| 17.0% | Marlin MoE |
| ~9%   | `attn_res` torch fallback (cat/pow/reduce) |
| 6.9%  | cuBLAS GEMM, 5.2% Triton attention |

### H01 interconnect (hard limit)
`nvidia-smi topo -p2p r` = `CNS` (chipset does not support P2P), topology `NODE`. NCCL runs over host shared memory:
**~5.1 GB/s** all-reduce algorithm bandwidth (bf16 12.6 MB: 2.45 ms; fp32 25.2 MB: 4.85 ms). `NCCL_P2P_LEVEL=SYS`, `NCCL_SHM_USE_CUDA_MEMCPY`,
`NCCL_PROTO=Simple`, `NCCL_BUFFSIZE`, more channels, `NCCL_ALGO=Tree`: none helped (more channels was 12% worse).
Consequence: cost is proportional to bytes moved, so the lever is fewer bytes, not NCCL tuning.

### E02 bf16 MoE-combine all-reduce (patch 7, `OFL_BF16_COMBINE=1`, default on SM8x)
Per-rank partial sums are cast to bf16 for the all-reduce when tokens > 512 (same threshold the SM90 multicast path uses), then back to fp32.
- Uncached prefill 3.17k -> 3.6k tok/s (+14%).
- Quality gate (`logprob_dump.py`, 3 fixed prompts, 4.4k prompt tokens, deterministic server so differences are real): mean |dlogprob| 0.01-0.06,
  top-1 agreement 96.6-100%, one of three greedy continuations differs. Perplexity is flat: 2.499->2.486, 2.240->2.247, 1.171->1.172 (symmetric, not a degradation).
  **Weak gate** (three short texts, no task eval); needs a real eval before this is called free.
- Clean warm A/B (`ab_combine.sh`, 512 in / 256 out, seed 1234):

| conc | fp32 combine tok/s | bf16 combine tok/s | TTFT fp32 -> bf16 |
|---:|---:|---:|---|
| 1  | 73.0  | 73.2  | 239 -> 220 ms |
| 4  | 214.4 | 213.8 | 325 -> 327 ms |
| 16 | 393.8 | 458.6 (+16%) | 3298 -> 1824 ms |
| 64 | 493.5 | **520.4** (+5.5%) | 13897 -> 12814 ms |

  ITL is unchanged (decode all-reduces are tiny). 500 tok/s aggregate is crossed at c=64 on this workload; the c=64 TTFT is queueing
  behind prefill in a closed-loop burst, not a latency figure for normal load.

### B-note: intermittent crash (open)
Once, during warm-up on a fresh server: `route.cuh:227 CUDA error: invalid argument` at an `enable_pdl(true)` launch (first use of the CUDA route
kernel, 64-512 tokens). Not reproduced standalone (n=520..4096 all fine) nor by replaying the same warm-up. Patch 8 drops the PDL launch attribute below sm_90
(the kernels' `griddepcontrol` is already compiled out). Both A/B runs afterwards completed with no crash; that is absence of evidence, not a fix proof. Needs a soak test.

### E03 DSpark speculative decoding on SM86 (patch 9, experimental)
Boot needs only one change: the MTP worker insists on FA4 for the draft; patch 9 lets it use Triton on SM8x
(`--speculative-algorithm DSPARK --speculative-num-draft-tokens 8 --speculative-draft-attention-backend triton`, plus the four
`SGLANG_OPT_*` env vars from the official recipe). Draft count is pinned by the checkpoint (`gamma+1 = 8`; 4 is rejected at startup).

Correctness (`cont_dump.py`, 6 prompts x 256 greedy tokens, deterministic server): 2/6 continuations identical to non-speculative; the other 4
diverge at tokens whose top-1/top-2 margin is 0.03-0.2 nats in both runs (numerical near-ties between the verify and decode kernels). Prompt-logprob
dumps are bit-identical (prefill path is untouched). Consistent with lossless verification, **not proof**: needs a task-level eval.

ShareGPT workload (`bench_sharegpt.sh`, 256 max new tokens, warm, seed 1234; `ab_spec.sh`):

| conc | no spec tok/s | DSpark-8 tok/s | no spec ITL | DSpark ITL |
|---:|---:|---:|---:|---:|
| 1  | 75.0  | **89.2** (+19%) | 12.7 ms | 10.7 ms |
| 4  | 214.9 | 187.3 | 17.6 | 19.4 |
| 16 | 482.6 | 300.8 | 28.0 | 49.6 |
| 64 | 383.8 | 323.7 | 135.9 | 66.8 (TTFT 29 s) |

Mean accept length 2.41 (vLLM's reference run quoted ~4.5; different prompts/stack). Conclusion so far: on 3090s speculation is a
single-stream latency tool only. At c>=4 verifying 8 tokens per request makes the batch compute-bound and aggregate throughput drops.
Note the random-token workload (B05: 75/177/276/303 tok/s) is meaningless for speculation (nothing to predict); always use natural text.
The Triton path ignores the FA4-only `window_anchor_at_start` option; that only matters past the 1024-token window so it does not explain the low acceptance
on short chats, but it is a known semantic gap for long-context speculation.

### E04 KV pool sizing and the c=64 collapse (resolved): decode CUDA graphs stopped at bs=48
No-spec ShareGPT throughput *fell* from 483 tok/s (c=16) to 384 (c=64), ITL 28 -> 136 ms. Hypothesis "KV pool too small" was **wrong**:
`ab_pool.sh` with `--mem-fraction-static 0.85` (KV pool 6.7 -> 9.6 GB: full 293k -> 417k tokens, SWA 29k -> 42k) and
`--swa-full-tokens-ratio 0.3 / 0.6` (SWA 75k / 94k tokens) all gave 395-404 tok/s at c=64, ITL ~138 ms. The log said `cuda graph: False` for 64-request decode batches:
the default captures batch sizes only up to 48, so larger batches run eager (launch-bound).

Fix: `--cuda-graph-max-bs-decode 104` (also raises `--mem-fraction-static` to 0.85, ratio 0.3). `cfg_run.sh g104`, ShareGPT, warm:

| conc | tok/s before (bs<=48 graphs) | tok/s after | ITL after | mean TTFT after |
|---:|---:|---:|---:|---:|
| 16 | 482.6 | 472.2 | 28.0 ms | 1.6 s |
| 64 | 383.8 | **828.3** (2.2x) | 56.2 ms | 5.6 s |
| 96 | n/a | **863.3** | 74.4 ms | 9.7 s |

Notes: max running requests is capped by the state cache (75 at 0.715, 106 at 0.85: ~5 state slots per request). The log prefix shows `EP0/EP1`: MoE is
expert-parallel 2 regardless of `--ep 1` (the source-partial + all-reduce combine runs on the MoE EP group). Memory 0.85 leaves ~3 GB/GPU for activations; no OOM seen up to c=96.

### E05 FP8 (E5M2) KV cache
`--kv-cache-dtype fp8_e5m2` boots and works on SM86 (E4M3 needs SM89 conversions; not tried). At the same memory budget the full-attention pool doubles
(0.85 / ratio 0.3: 250k bf16 -> 501k tokens).

**Quality-gate correction.** My first fp8 prompt-logprob dump was bit-identical to bf16, because a single-chunk prefill attends to fresh K/V and never reads the
stored cache, so that test cannot see KV quantization. Fixed by scoring with `--chunked-prefill-size 256` (`kvq.sh`), so later chunks attend to stored KV.
(This also means the earlier bf16-combine and DSpark prompt-logprob gates did exercise the combine, but say nothing about KV.)

Cached-KV scoring, 3 prompts (4.4k tokens), bf16 KV vs fp8_e5m2 KV, same chunking:

| prompt | ppl bf16 -> fp8 | mean abs dlogprob | top-1 agreement |
|---|---|---:|---:|
| 0 | 2.493 -> 2.497 (+0.16%) | 0.056 | 98.2% |
| 1 | 2.253 -> 2.252 | 0.055 | 97.3% |
| 2 | 1.173 -> 1.175 (+0.15%) | 0.004 | 99.8% |

Perplexity effectively unchanged; per-token drift is the same size as the bf16-combine change. Greedy continuations (`cont_dump.py`, 6 prompts) all diverge from bf16 within
37 tokens, mostly at near-ties but some at 0.3+ nat margins, so fp8 E5M2 visibly changes argmax decisions. Verdict: acceptable for capacity, **not free**; needs a task eval
(long-context retrieval below is one data point).

### E06 Long context (1M-token pool, `longctx_run.sh`)
Config: `--context-length 1048576 --kv-cache-dtype fp8_e5m2 --swa-full-tokens-ratio 0.05 --mem-fraction-static 0.865 --chunked-prefill-size 4096 --cuda-graph-max-bs-decode 8`
(pool: **1,034,752 full-attention tokens** + 51,712 SWA tokens; K+V 7.9 GB + 2.0 GB per GPU). Two memory lessons:
- `--chunked-prefill-size 8192` with fraction 0.88 OOMs on the first request (activations).
- Decode graphs up to bs=104 cost 1.8 GB/GPU, which leaves 0.8 GB and OOMs; a long-context profile needs small graphs (bs<=8). Chat-throughput and long-context are two different memory profiles on 24 GB cards.

Needle-in-a-haystack (`long_ctx.py`: unique records, secret code at 50% depth; ITL = (T[97 tok] - T[1 tok]) / 96 with the prefix cached):

| prompt tokens | uncached prefill | prefill tok/s | decode ITL at depth | needle |
|---:|---:|---:|---:|---|
| 35,134  | 11.4 s  | 3,225 | 15.1 ms | retrieved |
| 143,615 | 57.1 s  | 2,538 | 22.7 ms | retrieved |
| 288,065 | 150.3 s | 1,923 | 32.8 ms | retrieved |
| 524,257 | 379.9 s | 1,382 | 49.3 ms | retrieved |
| **1,015,172** | **1,163.5 s (19.4 min)** | 873 | 83.1 ms | retrieved |

A ~1M-token prompt is served end to end on 2x RTX 3090, no crash, needle retrieved. Prefill rate falls with depth (3.2k -> 0.87k tok/s) as the four
global-attention layers (run 8x per pass because of the loop) go quadratic in the Triton kernel; decode ITL grows 15 -> 83 ms. Caveats: one synthetic needle per length
is a plumbing/capacity proof, not a long-context quality evaluation; a 19-minute first-token latency is a batch/offline figure, and the prefix cache is what makes repeat
queries over the same corpus usable (measured next).

### E07 Prefix cache (radix) on the 1M profile (`cache_hit.py`)
| scenario | prompt tokens | cached | latency (1 new token) |
|---|---:|---:|---:|
| 1M prompt, identical repeat | 1,015,172 | 1,015,168 (100.0%) | **2.4 s** (vs 1,163 s uncached, ~480x) |
| 1M corpus, different final question | 1,015,171 | 1,011,712 (99.7%) | 9.0 s |
| 524k prompt after the 1M one | 524,257 | 0 (evicted: pool is 1.03M tokens, LRU) | 377.6 s (recomputed) |
| 524k corpus, different question | 524,256 | 524,160 (100%) | 1.2 s |

Radix reuse is exact at page granularity (128). Capacity, not policy, is the limit: one 1M corpus fills the pool. Not yet measured: hit rate under a mixed chat workload,
HiCache host-memory tier (would let the pool spill to the box's RAM), cache-aware scheduling.

### E08 Power and cost (`power_run.sh`, default chat profile, ShareGPT, nvidia-smi 2 Hz, samples with util > 20%)
| load | output tok/s | GPU power (both cards) | tok/s per W | energy |
|---|---:|---:|---:|---:|
| c=1  | 75.0  | 529 W | 0.142 | 7.05 J/token |
| c=64 | 789.1 | 675 W | 1.169 | **0.86 J/token** |

Idle-spin is large: single-stream draws 529 W for 75 tok/s (NCCL/graph spin-waiting over host-memory transport), so batching improves energy per token 8x.
Cost (assumption, **confirm the real price**): the earlier 2x3090 offer was $0.424/hr + ~$0.02/hr disk = $0.444/hr. At that price: c=64 -> 789 tok/s = 2.84M tokens/hr
= **~$0.16 per million output tokens**; c=1 -> ~$1.64 per million. Electricity is not separately billed on Vast; at 675 W it is ~0.675 kWh/hr.

### E09 Communication volume: int16 logits gather (adopted) and bf16 combine at decode sizes (rejected)
Profile of a steady c=64 decode step (`profile_decode.py`, 6 steps, 52 ms/step, GPU 99% busy): Marlin experts 22%, fp32 MoE-combine all-reduce 14%
(48/step), logits all-gather 11.5% (~6 ms/step), bf16 attention all-reduce 8%, attention kernel 8%. About a third of the step is bytes crossing host memory.
- **Int16 logits (patch 10, `OFL_LOGITS_INT16`, default on).** Logits are softcapped to (-30, 30), so each rank sends them as int16 fixed point
  (step 9.2e-4, max error 4.6e-4, `tests/test_logits_int16.py`) instead of fp32-as-two-bf16: half the gather bytes.
  Quality: prompt-logprob mean |d| 1e-4, max 1e-3, top-1 agreement 100%, identical perplexity; 6-prompt x 256-token greedy continuations: **5/6 identical,
  the other diverges at token 77 on an exact tie (margin 0.000 nats)** (`results/ab_cont_int16.txt`).
- **bf16 combine for decode-size batches (`OFL_BF16_COMBINE_MIN_TOKENS=0`): rejected.** +3% more at c=64, but all 6 continuations diverge, three at the first token,
  with top-2 margins 0.1-0.56 nats at the divergence: real drift, not near-ties (`results/ab_cont.txt`). Prefill-size bf16 combine stays (512-token threshold).

| ShareGPT warm (`ab_comm.sh`) | c=1 | c=16 | c=64 | c=64 ITL |
|---|---:|---:|---:|---:|
| base (fp32 logits gather) | 74.8 | 483.2 | 828.4 | 56.2 ms |
| **int16 logits (default)** | 75.2 | 491.9 | **857.2** (+3.5%) | 53.6 ms |
| int16 + bf16 decode combine (rejected) | 74.6 | 508.4 | 883.3 (+6.6%) | 51.4 ms |

### E10 Shared-prefix concurrent workload (`gsp_run.sh`): radix cache on vs off
16 groups x 8 prompts, 4000-token shared system prompt + 200-token question, 128 output tokens, c=32, 128 requests, chat profile (bf16 KV), warm.

| | radix cache | `--disable-radix-cache` |
|---|---:|---:|
| output tok/s | **295.4** | 92.8 |
| input tok/s (incl. reused) | 10,376 | 3,258 |
| mean / median TTFT | **7.0 s / 4.8 s** | 19.2 s / 18.9 s |
| mean ITL | 53.7 ms | 196.6 ms |
| prompt tokens computed / reused | 142,230 / 437,760 | 589,117 / 0 |
| hit rate (server log) | **75.5%** | 0% |

3.2x throughput and 2.7x lower TTFT from prefix reuse. The hit rate is below the ~85% a sequential run would reach because at c=32 the first requests of each group are
in flight together before the prefix is cached (they all compute it). ITL also improves because less prefill competes with decode. Uncached prefill (3.2-3.6k tok/s) is
the cost that dominates this workload, so cache hits are worth more here than any kernel gain.

### E11 Task-level quality: GSM8K (`gsm8k_eval.py`, 200 test questions, chat API, greedy, 3000 max tokens, exact match of the final number)
| config | accuracy | 95% CI | no-answer |
|---|---:|---:|---:|
| default (bf16 KV, no speculation) | **96.0%** | +-2.7 | 5 |
| `--kv-cache-dtype fp8_e5m2` | **96.0%** | +-2.7 | 5 |
| DSpark-8 (Triton draft attention) | 94.5% | +-3.2 | 9 |

FP8 KV shows no accuracy loss on this task (the per-token drift in E05 does not translate into wrong answers here). DSpark is within the interval but has more unanswered items (9 vs 5);
speculative decoding should be output-equivalent in distribution, so this is either noise at n=200 or a verify-path numerical difference: unresolved, would need n>=1000 or paired comparison.
Limits: one benchmark, math only, 200 questions; does not cover long-context, tool calling, or the uncensored-behaviour axis. The no-answer items were not inspected (suspect length truncation).

### E12 Soak (`soak.sh`, 40 min, default config)
13 iterations of: ShareGPT c=64 (256 req) + shared-prefix workload (128 req, c=32) + 16 random 6000-token prompts at c=8, back to back on one server process:
**~5,200 requests, 0 failures, 0 error/Traceback/SIGQUIT/"invalid argument" lines in the server log**, health 200 after every iteration.
This does not prove the one-off `route.cuh:227 invalid argument` crash is fixed (it was seen once, before patch 8, and never reproduced), but 40 min of mixed load after patch 8
did not trigger it. A longer soak (hours) and a run under the 1M-context profile are still open.

### E13 HiCache (host-memory KV tier) on a working set larger than the GPU pool (`hicache_run.sh`)
Workload: 50 groups x 6000-token shared prefix (~300k tokens) vs a 250k-token device pool (chat profile), 100 requests, c=16, run twice with identical prompts.
HiCache: `--enable-hierarchical-cache --hicache-size 30 --hicache-write-policy write_through` (+30 GB pinned host RAM per rank: 665,984 full-attention tokens,
199,808 SWA tokens, 1,423 SSM state slots).

| | pass 1 (cold) | pass 2 (repeat) |
|---|---|---|
| no HiCache | 124.0 s, TTFT 11.5 s, hit 34.5% | 124.1 s, TTFT 11.5 s, hit 34.5% (ordered scan thrashes the LRU: nothing survives) |
| **HiCache, `--hicache-io-backend direct --hicache-mem-layout page_first_direct`** | 124.7 s, TTFT 11.6 s, hit 34.5% | **11.3 s, TTFT 0.91 s, hit 98.2%**: 11x throughput, 12.7x lower TTFT |
| HiCache, default IO backend (JIT copy kernel) | **segfault** in `transfer_hicache_all_layer_staged_lf_pf` on the first prefill | - |

Cost on plain chat traffic (ShareGPT warm, HiCache direct vs none): c=64 851.8 vs 857.2 tok/s (-0.6%), c=16 478.7 vs 491.9 (-2.7%), c=16 mean TTFT 1.64 s vs 1.43 s.
The default-backend segfault turned out NOT to be SM8x-specific: see E17 (CUDA toolchain ABI mismatch, fixed by patch 11). `direct` is only a workaround. "Hit" counts tokens restored from host.
Not measured: HiCache under the 1M profile (where the host tier would keep a 1M prompt resident after eviction), `write_back` policy, storage backends.

### E14 Scheduler tuning (`cfg_run.sh`, ShareGPT warm, chat profile with int16 logits; baseline = E09 row: c=16 491.9 tok/s TTFT 1.43 s; c=64 857.2 tok/s TTFT 5.58 s ITL 53.6 ms)
| config | c=16 tok/s | c=16 TTFT | c=64 tok/s | c=64 TTFT | c=64 ITL |
|---|---:|---:|---:|---:|---:|
| `--chunked-prefill-size 2048` | 472.9 | 1.73 s | 838.6 | 6.02 s | 53.6 ms |
| default (4096) | 491.9 | 1.43 s | 857.2 | 5.58 s | 53.6 ms |
| `--chunked-prefill-size 8192` | 475.2 | 1.66 s | 858.3 | 5.56 s | 53.6 ms |
| `--schedule-policy lpm` | 479.7 | 1.61 s | 856.0 | 5.61 s | 53.6 ms |
| `--enable-mixed-chunk` | 481.0 | 1.54 s | 845.8 | **3.64 s** | 62.1 ms |

Run-to-run noise is about +-2% (the same default config measured 478-492 at c=16), so chunk 8192 and `lpm` are indistinguishable from the default and 2048 is slightly worse:
**the defaults are at the plateau; no scheduler knob gives a throughput gain.** Mixed chunking is a genuine latency trade: -35% TTFT at c=64 for +16% ITL and -1.3% throughput;
useful for interactive traffic, not for throughput. `lpm` should matter only with many interleaved shared prefixes (not tested beyond E10).

### E15 Data parallel instead of tensor parallel: 2 independent single-GPU replicas (rejected)
Idea: weights are 17.9 GB, so each 3090 can hold the whole model and avoid all inter-GPU traffic (the ~1/3 of a decode step spent in host-memory NCCL, E09).
- `--dp 2` is refused by the model (`Inkling2 does not support data parallel inference`). Two separate servers (`CUDA_VISIBLE_DEVICES`, ports 30000/30001, `--tp 1 --kv-cache-dtype fp8_e5m2
  --mem-fraction-static 0.93 --swa-full-tokens-ratio 0.2`) do start: **109,440 full-attention KV tokens, 21,888 SWA tokens, max 28 concurrent requests, 1.3 GB free** per replica.
- One replica alone (ShareGPT warm): c=1 55.4 tok/s, c=16 368.3, **c=28 489.5** (TTFT 3.5 s, ITL 44 ms).
- Both replicas loaded at once (`dp_bench.sh`, aggregate tokens / wall time) vs TP=2 at the same total concurrency:

| total concurrency | 2 x TP1 | TP=2 (default) |
|---|---:|---:|
| 32 | 613.6 tok/s (TTFT 1.35 s, ITL 34.5 ms) | **664.8** (TTFT 2.8 s, ITL 37.8 ms) |
| 56 | 796.5 (TTFT 3.5 s, ITL 44.1 ms) | **914.4** (TTFT 2.9 s, ITL 50.6 ms) |

(A total-concurrency-16 DP row measured 209 tok/s with 5 s TTFT; treated as a not-warm artifact and not used.) Two loaded replicas each reach only ~398 tok/s against 489.5 alone, so the replicas
interfere (shared host/PCIe/power; not diagnosed, host has 48 cores so it is not CPU).
**Verdict: TP=2 is faster at matched load, and DP is worse on every other axis**: single-stream 55 vs 75 tok/s, 109k vs 250k (bf16) / 500k (fp8) KV tokens, no path to 1M context,
28-request cap per replica, no shared prefix cache between replicas. The communication cost is real but it is not the whole story and this is not the way out.

### E16 HiCache with fp8 KV and with the 1M-context profile: works at SWA ratio 0.3, silently does nothing below it
Same oversubscribed workload as E13 (2 prompts per group, 6000-token prefix, c=16, two identical passes), `--hicache-io-backend direct --hicache-mem-layout page_first_direct`:

| config | device pool (full / SWA tokens) | working set | pass 2 hit rate | pass 2 mean TTFT |
|---|---|---:|---:|---:|
| bf16 KV, ratio 0.3 (E13) | 250k / 75k | 300k | **98.2%** | 0.91 s |
| fp8 KV, ratio 0.3 (`hc_fp8`) | 501k / ~150k | 660k | **98.1%** | **0.84 s** (11.8 s cold) |
| fp8 KV, ratio 0.05, `--max-total-tokens 500000` | 500k / 25k | 660k | 34.2% (= no HiCache) | 11.8 s |
| fp8 KV, ratio 0.15, `--max-total-tokens 500000` | 500k / 75k | 660k | 34.2% (= no HiCache) | 11.8 s |
| fp8 KV, ratio 0.05 (1M-profile pool), 190 groups | 1.0M / 50k | 1.14M | 34.1% (= no HiCache) | 12.0 s |

The host tier is allocated and written in every row (host pool 2.66M full tokens), yet below ratio 0.3 nothing is restored and there is no error. The 0.15 row has the same absolute SWA pool as the working bf16 row, so the
trigger is the SWA:full ratio rather than SWA size (cause not found in the code; the `--max-total-tokens` flag is a small confound for the two capped rows, but the uncapped 1M-pool row fails identically).
1M-context profile: a 337k-token prompt A, then a 1.015M-token prompt B, then A again (`hc_long.sh`): B served and retrieved the needle at 59.9 ms ITL, but A came back **0% cached, 192 s** (recomputed), i.e. HiCache gave no benefit under the
1M profile (ratio 0.05). Raising the ratio to 0.3 at a 1M pool would need ~5.8 GB/GPU of SWA KV, which does not fit next to the weights. **Consequence: on 2x3090, 1M context and the host KV tier are mutually exclusive profiles.**
(An earlier version of that run also hit a 400 because a 1M "target" tokenises to 1.13M tokens, above the 1,048,576 window; use 900000 for ~1.015M tokens.)
Side finding: in this container `RLIMIT_MEMLOCK` is 8 MB, so every HiCache host buffer logs `mlock ... failed: errno 12` and the host tier runs on unpinned memory (the restores that work are therefore not at best-case DMA speed; a pinned-memory run was not tried).
The working and failing runs have identical HiCache log lines; the cause needs instrumentation in `UnifiedRadixCache` load-back, not log reading (tracked upstream in #33713).
Harness fix found on the way: the runners now wait for the previous server to release the GPUs before relaunch (a premature relaunch OOMed once).

### E17 Correction: the HiCache segfault is a CUDA toolchain ABI mismatch, not an SM86 problem (patch 11)
Upstream #36302 describes the same crash: `staged_write_back.cuh` resolves `cudaMemcpyBatchAsync` with `dlsym` from the loaded libcudart but picks the function-pointer type from the compile-time
`CUDA_VERSION`; CUDA 13 dropped the trailing `failIdx` argument, so nvcc 12.x + a CUDA 13 runtime calls it with the wrong arity. This box is exactly that: **nvcc 12.9, torch 2.14.1+cu132 (CUDA 13.2 runtime)**.
Test (base checkpoint `thinkingmachines/Inkling-2-Mini`, working set 300k vs 250k pool, default IO backend, no other flags):

| build | result |
|---|---|
| unmodified | SIGSEGV on the first prefill after warm-up (`base_segv`; same stack as on the uncensored model) |
| force the CUDA-13 signature (`#if 1`) | works: pass 2 hit **98.2%**, TTFT **0.86 s**, 10.9 s (`base_abi`) |
| **patch 11: dispatch on `cudaRuntimeGetVersion` resolved through the same `dlsym`** | works: pass 2 hit **98.2%**, TTFT **0.88 s**, 11.0 s (`base_abifix`) |
| (E13) `--hicache-io-backend direct` workaround | pass 2 hit 98.2%, 11.3 s |

So the default kernel IO backend is usable (and marginally faster than `direct`). Not tested: a CUDA 12 runtime (that branch is the unchanged original code).
E13/E16 and the README had called this "SM86-specific"; that was wrong and is corrected. All three issue repros (segfault, ratio 0.3 restores, ratio 0.15 does not) were re-run on the **base** checkpoint, not only the uncensored variant:
ratio 0.3 + `--max-total-tokens 500000` -> pass 2 **98.1%** (0.85 s); ratio 0.15 + the same cap -> **34.2%** (11.8 s). This also removes the `--max-total-tokens` confound noted in E16 (same cap in both arms).
The ratio dependence is still unexplained; upstream #33713 (SSM nodes pruned on device eviction, host tier never consulted) has an independent 2x RTX 3090 reproduction of the symptom and is the likely neighbourhood.

### E18 Other KV cache dtypes on SM86 (all fail to start; fp8 E5M2 is the only compressed option)
Each launched with `kvq.sh` (chunked prefill 256), chat profile, TP=2:

| `--kv-cache-dtype` | result |
|---|---|
| `fp8_e5m2` | works (E05, E10-E13, E16): 2x capacity, GSM8K unchanged (E11) |
| `fp8_e4m3` | cache allocates (500,736 tokens) then the Triton attention kernel fails to compile: `type fp8e4nv not supported in this architecture. The supported fp8 dtypes are ('fp8e4b15', 'fp8e5')` |
| `int8` | refused at startup: "supported on Ascend NPUs only; no other platform has kernels that read an INT8 KV cache" |
| `mxfp8` | refused: requires SM100+ (Blackwell) for the FA4 MXFP8 attention path |
| `nvfp4` | refused: NVFP4 prefill needs an FP8 E4M3 workspace or native NVFP4; the `triton` backend provides neither |
| `fp4_mx_block16` | `NotImplementedError: "fill_cuda" not implemented for 'Float4_e2m1fn_x2'` |

Consequence: on Ampere the KV compression ceiling with the shipped kernels is 2x (E5M2, 2 mantissa bits, quality gates in E05/E11). Anything denser (INT8 or 4-bit KV, or an E4M3-emulating Triton path via `fp8e4b15`)
would need new attention kernels; not attempted. Item 6 (INT8/FP4 KV) is therefore investigated and blocked, not solved.

### E19 Incident: GPU1 wedged during a HiCache run (open; box needs a host-side restart) + next-step plan
2026-11-28 10:18 UTC: `hicache_run.sh m_r15` (fp8 KV, `--swa-full-tokens-ratio 0.15 --max-total-tokens 500000`, `--enable-metrics`, HiCache write_through with the **default kernel IO backend** + patch 11) died with
`torch.AcceleratorError: CUDA error: unspecified launch failure` (asynchronous: the stack points at an unrelated `mamba_allocator.alloc_group_end`). Afterwards `nvidia-smi` reports
`Unable to determine the device handle for GPU1: Unknown Error`, `nvidia-smi -r` finds no devices, and **CUDA cannot initialise at all in the container** (even pinned to GPU0 by UUID).
The same config with ratio 0.3 (`m_r30`) completed normally on the same box minutes earlier (98.1% hit). Cause unknown: a device-level fault (power/PCIe/thermal or driver) is as likely as a software kernel bug; the earlier one-off
`route.cuh invalid argument` crash may or may not be related. Lead worth testing after recovery: ratio 0.15 with the `direct` backend silently restores nothing (E16) while with the kernel backend it faulted, so the two failures may be one bug
(a bad index/length on the load-back path when the SWA pool is small). Rerun with `CUDA_LAUNCH_BLOCKING=1` (or `compute-sanitizer`) on the ratio-0.15 config.
Host: Threadripper PRO 5965WX (24c/48t, 1 NUMA node), 125 GB RAM, Samsung 990 PRO 2 TB NVMe, each GPU PCIe Gen4 x16 (idle reads gen1), no P2P (E02/H01).

Plan to speed up prefill and decode on the 2-GPU TP=2 config (nothing below is measured yet except where stated):
1. **Better GPU<->GPU transport through host RAM.** Communication is ~1/3 of a decode step and ~40% of prefill (E02, E09). NCCL tops out at ~5.1 GB/s through host memory and its env knobs did not help (H01), but each GPU has a Gen4 x16 link (~25 GB/s per direction),
   so ~4-5x of link bandwidth is unused. A custom all-reduce that writes each rank's partial into pinned shared host memory with a GPU kernel, signals a flag, and has the peer read and add it (graph-capturable, no CPU proxy) targets that gap.
   First measure the ceiling: pinned D2H/H2D and zero-copy kernel bandwidth at 0.6 MB (decode) and 12 MB (prefill) sizes, both directions at once.
2. Overlap communication with compute (`--enable-two-batch-overlap` or micro-batching of the prefill chunk), if the Inkling path supports it: tests whether the 5 GB/s link can be hidden rather than shortened.
3. Marlin expert tuning (22% of the decode step) and `attn_res` fusion.
4. NVMe tier: `--hicache-storage-backend file` on the 990 PRO as an L3 prefix cache that survives restarts (capacity/persistence only; not a decode or fresh-prefill speed-up).
5. Not worth trying: CPU offload of weights or live KV. Weights (18 GB) and the KV pool already fit in VRAM, and the host link is ~40x slower than VRAM, so offload can only lose speed for decode and prefill.

### P03 operational hazards found
- Prompt-logprob requests all-gather full-vocab logits per chunk; the default 2048-row chunk OOMs at `--mem-fraction-static >= 0.80` on 24 GB. Launcher sets `SGLANG_LOGPROB_CHUNK_SIZE=512`.
- First-use compilation after boot adds seconds to the first requests of each new shape; benchmarks must warm first (B01 lesson).

## Failed or dead ends (kept so nobody repeats them)
- TP=1: weights ~18 GB leave no room for KV on 24 GB.
- `multimem`/symmetric-memory all-reduce: needs NVLink multicast; fails with `invalid device ordinal`.
- Prefill CUDA graph with Triton attention: capture fails, disabled.

## Next
0. Attack remaining prefill cost: attention all-reduce bytes, `attn_res` fallback fusion, Marlin tuning.
1. Harness: extend `bench.sh` with long-context, shared-prefix cache hit, and sampled power.
2. Quality gate: compare logprobs/outputs against vLLM on the same weights; GSM8K-style sanity; refusal-behaviour sanity.
3. DSpark speculative decoding (needs `inkling2_mtp.py` SM8x gating).
4. KV: FP8 KV (software convert), page size, radix/HiCache; context toward 1M.
5. Profile Marlin experts vs attention vs NCCL over PCIe; torch.compile the fallbacks.
