#!/bin/bash
# Launch SGLang for OpenUncensored/Inkling-2-Mini-Uncensored on 2x RTX 3090 (SM86).
#
#   launch.sh <tag> [extra sglang flags...]
#
# Every run writes /workspace/sglang/logs/<tag>.log and records its exact command line and
# environment in /workspace/sglang/logs/<tag>.cmd so an experiment can be reproduced.
# The server listens on 127.0.0.1:${PORT:-30000}. Override defaults with env vars.
set -uo pipefail
TAG="${1:?usage: launch.sh <tag> [flags...]}"; shift
ROOT=/workspace/sglang
mkdir -p "${ROOT}/logs"

export HF_HOME="${HF_HOME:-/workspace/.hf_home}"
export PATH="/usr/local/cuda/bin:${PATH}"
export CUDA_HOME=/usr/local/cuda
# Prompt-logprob requests all-gather full-vocab logits per chunk; the 2048-row default OOMs at mem-fraction 0.85.
export SGLANG_LOGPROB_CHUNK_SIZE="${SGLANG_LOGPROB_CHUNK_SIZE:-512}"
source "${ROOT}/env/bin/activate"

PORT="${PORT:-30000}"
TP="${TP:-2}"
EP="${EP:-1}"
CTX="${CTX:-32768}"
MODEL="${MODEL:-OpenUncensored/Inkling-2-Mini-Uncensored}"

CMD=(python -m sglang.launch_server
  --model-path "${MODEL}"
  --tp "${TP}" --ep "${EP}"
  --attention-backend "${ATTN:-triton}"
  --dtype bfloat16
  --page-size "${PAGE:-128}"
  --context-length "${CTX}"
  --grammar-backend xgrammar
  --reasoning-parser inkling
  --tool-call-parser inkling2
  --host 127.0.0.1 --port "${PORT}"
  --mem-fraction-static "${MEM_FRACTION:-0.85}" --swa-full-tokens-ratio "${SWA_RATIO:-0.3}"
  --cuda-graph-max-bs-decode "${GRAPH_MAX_BS:-104}"
  "$@")
# Admin endpoints (/start_profile, ...) need an admin key. The server binds to localhost only;
# the key lives in ${ROOT}/admin.key and is redacted from the .cmd record.
[ -s "${ROOT}/admin.key" ] && CMD+=(--admin-api-key "$(cat "${ROOT}/admin.key")")

{
  echo "# $(date -u +%FT%TZ)  tag=${TAG}"
  env | grep -E '^(SGLANG_|HF_HOME|CUDA_|TP|EP|CTX|ATTN|PAGE)=' | sort
  echo "${CMD[*]}" | sed "s/--admin-api-key [^ ]*/--admin-api-key <redacted>/"
} > "${ROOT}/logs/${TAG}.cmd"

exec "${CMD[@]}" > "${ROOT}/logs/${TAG}.log" 2>&1
