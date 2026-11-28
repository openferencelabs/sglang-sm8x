# Inkling 2 Mini (Uncensored) on SGLang, 2x RTX 3090

SGLang `main` at `37a52b4427` does not run Inkling 2 on Ampere (it assumes SM90+). the commits on this branch (`ofl-sm8x`, on top of `37a52b4427`)
ports it to SM86. `EXPERIMENTS.md` is the lab notebook: every number below links to a run there, including the mistakes and corrections.

## Verified results (2x RTX 3090 24 GB, PCIe without P2P, TP=2, rented host)

| | result | evidence |
|---|---|---|
| Serves the model | yes, coherent output, tool/reasoning parsers on | E01 |
| Aggregate output throughput, ShareGPT chat, 256 max new tokens | **~860 tok/s at 64 concurrent** (up to 863 at 96), ~490 at 16, 75 single-stream | E04, E09 |
| Aggregate, random 512-in/256-out | 520 tok/s at c=64 | E02 |
| Context | **1,015,172-token prompt served**, needle retrieved, ITL 83 ms at that depth | E06 |
| Prefix cache | 1M prompt repeat: 2.4 s vs 1,163 s uncached (100% hit); new question on same corpus 99.7% hit, 9 s | E07 |
| Shared-prefix agent workload (16 groups x 4k prefix, c=32) | radix cache: **3.2x throughput, 2.7x lower TTFT**, 75.5% hit rate | E10 |
| HiCache host tier (working set 300k > 250k GPU pool, repeat pass) | hit 34.5% -> **98.2%**, TTFT 11.5 s -> **0.9 s**; -0.6% chat throughput | E13 |
| KV compression | FP8 E5M2 KV: 2x capacity, perplexity within +0.16%, **GSM8K 96.0% = bf16 KV 96.0%** (n=200) | E05, E11 |
| Power | 0.86 J/token at c=64 (675 W for both cards), 7.05 J/token single-stream | E08 |
| Speculative decoding | DSpark runs (Triton draft attention): +19% at c=1, **hurts at c>=4** | E03 |

Not claimed: model quality beyond GSM8K (n=200) and perplexity/logprob drift checks (no long-context, coding or tool-use benchmark), cost (depends on the real $/hr; E08 gives the assumption),
multi-host behavior, or anything on other GPUs.

## What the patches do
SM86 has no PDL, TMA, NVLink multicast, FA4, native NVFP4 GEMM or hardware E4M3 conversion. See the table in `EXPERIMENTS.md`
(Marlin experts, bit-exact software E4M3 rounding, Triton attention with relative-bias + LSE, guarded `griddepcontrol`, torch `attn_res`,
NCCL instead of multimem, bf16 MoE combine, no PDL launch attribute). `patches/apply_sm8x.py` applies the same edits idempotently
(`python patches/apply_sm8x.py <sglang checkout>`); the commits on this branch are the same changes.

The interconnect is the main constraint: `nvidia-smi topo -p2p r` reports `CNS`, so NCCL goes through host memory at ~5 GB/s (H01). Communication is
~40% of prefill, so fewer bytes (bf16 combine) is what helped, not NCCL tuning.

## Reproduce
```bash
# 1. host: 2x RTX 3090, CUDA driver >= 13.0, nvcc 12.9, Python 3.12, uv
git clone https://github.com/sgl-project/sglang /workspace/sglang/src && cd /workspace/sglang/src
git checkout 37a52b4427 && git checkout -b ofl-sm8x
git fetch https://github.com/openferencelabs/sglang-sm8x ofl-sm8x && git checkout FETCH_HEAD   # or: python ofl-sm8x/patches/apply_sm8x.py .
uv venv /workspace/sglang/env && ./install.sh                  # torch 2.14.1+cu132, triton 3.8.0 (see install.sh)
# 2. copy ofl-sm8x/{launch.sh,bench*.sh,...} to /workspace/sglang/ ; put a random admin key in /workspace/sglang/admin.key
# 3. serve
/workspace/sglang/launch.sh chat --cuda-graph-backend-prefill disabled                      # chat-throughput profile (defaults)
SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 /workspace/sglang/launch.sh long --cuda-graph-backend-prefill disabled \
  --context-length 1048576 --kv-cache-dtype fp8_e5m2 --swa-full-tokens-ratio 0.05 --mem-fraction-static 0.865 \
  --chunked-prefill-size 4096 --cuda-graph-max-bs-decode 8                                   # 1M-context profile
```
The two profiles are different memory budgets on 24 GB: big decode CUDA graphs (bs up to 104, needed for >48 concurrent requests, E04) cost 1.8 GB/GPU and do not
fit next to a 1M-token pool. `--cuda-graph-backend-prefill disabled` is required (prefill graph capture fails with the Triton backend).

Optional host KV tier (+30 GB RAM per rank): add `--enable-hierarchical-cache --hicache-size 30 --hicache-write-policy write_through`.
With nvcc 12.x and a CUDA 13 torch runtime the default HiCache copy kernel segfaults (a toolchain ABI mismatch, E17); patch 11 fixes it, or add `--hicache-io-backend direct --hicache-mem-layout page_first_direct`. HiCache only restores with the default `--swa-full-tokens-ratio 0.3`; it is silently inert below that, so it cannot be combined with the 1M-context profile (E16).

Benchmarks: `bench_sharegpt.sh <tag> <concs>` (warms first), `bench.sh`, `ab_*.sh` drivers, `long_ctx.py`, `cache_hit.py`, `power_run.sh`.
Quality gates: `logprob_dump.py`, `cont_dump.py`, `kvq.sh` (use `kvq.sh` for anything touching the KV cache; a single-chunk prefill never reads stored KV).
Env switches: `OFL_BF16_COMBINE=0` disables the bf16 MoE combine.

## Known limitations / open
- Triton attention only; the attention, `attn_res` and DSpark-draft paths cannot be validated against the original FA4/CuTe kernels on this hardware, only against self-consistency and drift checks.
- Intermittent `route.cuh: invalid argument` seen once (E-note in `EXPERIMENTS.md`); patch 8 removes the suspected cause, a 40-minute mixed soak (~5,200 requests) ran clean (E12); hours-long and 1M-profile soaks are still open.
- Prefill is ~3.2k tok/s (3.6k with bf16 combine), falling to ~0.9k tok/s at 1M tokens; a 1M first prefill takes ~19 minutes.
- DSpark acceptance length is 2.4 on chat traffic; the draft count is fixed at 8 by the checkpoint.
- Prompt-logprob requests need `SGLANG_LOGPROB_CHUNK_SIZE=512` (set by `launch.sh`) or they OOM at memory fraction >= 0.80.
