#!/usr/bin/env python3
"""Apply the Ampere (SM80/SM86) patch set to an SGLang checkout.

    apply_sm8x.py /workspace/sglang/src

Pinned against sgl-project/sglang commit 37a52b4427 (main, 2026-11-27, includes #51926).
Each edit asserts that its anchor text occurs exactly once and is skipped when already applied,
so the script is idempotent and fails loudly if upstream moved.
"""

import shutil
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
PY = ROOT / "python" / "sglang"
HERE = Path(__file__).resolve().parent


def edit(rel: str, old: str, new: str, marker: str | None = None) -> None:
    path = PY / rel
    text = path.read_text()
    if (marker or new) in text:
        print(f"skip   {rel}: {(marker or new)[:48]!r}")
        return
    assert text.count(old) == 1, f"{rel}: anchor not unique/found: {old[:60]!r}"
    path.write_text(text.replace(old, new))
    print(f"edited {rel}")


shutil.copy(HERE / "ampere_compat.py", PY / "kernels" / "ampere_compat.py")
print("wrote  kernels/ampere_compat.py")
shutil.copy(HERE / "attn_res_torch.py", PY / "kernels" / "ops" / "attention" / "attn_res_torch.py")
print("wrote  kernels/ops/attention/attn_res_torch.py")

# 1. The shim must be imported before any Inkling-2 kernel compiles.
edit(
    "srt/models/inkling2.py",
    "from sglang.kernels.ops.activation.softcap import (\n",
    "from sglang.kernels import ampere_compat  # noqa: F401  (installs the SM8x shims)\n"
    "from sglang.kernels.ops.activation.softcap import (\n",
    marker="from sglang.kernels import ampere_compat",
)

# 2. Experts: SM8x runs the Marlin path (weights stay NVFP4/MXFP8, BF16 activations).
MOE = "srt/models/inkling_common/inkling2_moe.py"
edit(
    MOE,
    "from sglang.kernels.ops.gemm import inkling2_grouped_sm120 as grouped_sm120\n",
    "from sglang.kernels import ampere_compat\n"
    "from sglang.kernels.ops.gemm import inkling2_grouped_sm120 as grouped_sm120\n",
    marker="from sglang.kernels import ampere_compat",
)
edit(
    MOE,
    "        self.use_marlin = platform.is_sm90 or (\n"
    "            platform.is_sm120 and not self.native_sm120\n"
    "        )\n",
    "        self.use_marlin = (\n"
    "            platform.is_sm90\n"
    "            or ampere_compat.IS_SM8X\n"
    "            or (platform.is_sm120 and not self.native_sm120)\n"
    "        )\n",
)

# 3. The cluster-based Marlin GEMV needs SM90+; SM8x always takes the Marlin MoE GEMM.
MARLIN = "kernels/ops/gemm/inkling2_marlin_sm90.py"
edit(
    MARLIN,
    "from sglang.kernels.jit.utils import load_jit\n",
    "from sglang.kernels import ampere_compat\nfrom sglang.kernels.jit.utils import load_jit\n",
    marker="from sglang.kernels import ampere_compat",
)
edit(
    MARLIN,
    '    nvfp4 = marlin[2] is not None\n    return num_local <= GEMV_MAX_EXPERTS',
    '    if ampere_compat.IS_SM8X:\n        return False\n'
    '    nvfp4 = marlin[2] is not None\n    return num_local <= GEMV_MAX_EXPERTS',
)

# 4. FP8 (E4M3) conversions that need SM89+ become software rounding on SM8x.
edit(
    "kernels/ops/moe/inkling2_moe.py",
    "from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit\n",
    "from sglang.kernels import ampere_compat\n"
    "from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit\n",
    marker="from sglang.kernels import ampere_compat",
)
edit(
    "kernels/ops/moe/inkling2_moe.py",
    "    return values.to(tl.float8e4nv), exponent\n",
    "    return ampere_compat.e4m3(values), exponent\n",
)
EXPERTS = "kernels/ops/moe/inkling2_experts_sm90.py"
edit(
    EXPERTS,
    "    scale6 = scale6.to(tl.float8e4nv).to(tl.float32)\n"
    "    scale4 = scale4.to(tl.float8e4nv).to(tl.float32)\n",
    "    scale6 = ampere_compat.e4m3_f32(scale6)\n"
    "    scale4 = ampere_compat.e4m3_f32(scale4)\n",
)
edit(
    EXPERTS,
    "from sglang.kernels.ops.moe.inkling2_moe import _mxfp8_block\n",
    "from sglang.kernels import ampere_compat\n"
    "from sglang.kernels.ops.moe.inkling2_moe import _mxfp8_block\n",
    marker="from sglang.kernels import ampere_compat",
)

# 5. CuTe RMSNorm: PDL (griddepcontrol) is SM90+; skip it on SM8x (launch flag and in-kernel).
RMS = "kernels/ops/layernorm/inkling2_rms_norm.py"
edit(
    RMS,
    "from sglang.kernels.ops.layernorm.inkling2_cute_utils import (\n",
    "from sglang.kernels import ampere_compat\n"
    "from sglang.kernels.ops.layernorm.inkling2_cute_utils import (\n",
    marker="from sglang.kernels import ampere_compat",
)
edit(RMS, "            use_pdl=True,\n", "            use_pdl=not ampere_compat.IS_SM8X,\n")
edit(
    RMS,
    "        cute.arch.griddepcontrol_wait()\n        cute.arch.griddepcontrol_launch_dependents()\n",
    "        if cutlass.const_expr(not ampere_compat.IS_SM8X):\n"
    "            cute.arch.griddepcontrol_wait()\n"
    "            cute.arch.griddepcontrol_launch_dependents()\n",
)

# 6. Triton attention backend: return the natural-log softmax LSE (extend and decode). The kernels
#    already take lse_extend / lse_out; the backend just never plumbed them through.
TRI = "srt/layers/attention/triton_backend.py"
edit(
    TRI,
    "        save_kv_cache=True,\n        sinks=None,\n        score_mod=None,\n        aux_tensors=None,\n"
    "    ):\n        if (\n            k is not None\n            and v is not None\n            and sinks is None\n            and score_mod is None\n",
    "        save_kv_cache=True,\n        sinks=None,\n        score_mod=None,\n        aux_tensors=None,\n        return_lse=False,\n"
    "    ):\n        if (\n            k is not None\n            and v is not None\n            and sinks is None\n            and score_mod is None\n",
)
edit(
    TRI,
    "        self._forward_extend_kernel(\n            layer,\n            q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),\n"
    "            k.contiguous() if self.dllm_attention is None else k,\n            v.contiguous() if self.dllm_attention is None else v,\n"
    "            o.view(-1, layer.tp_q_head_num, layer.v_head_dim),\n            self.kv_layers.read(layer.layer_id).key(),\n            self.kv_layers.read(layer.layer_id).value(),\n            self.forward_metadata.qo_indptr,\n",
    "        lse = (\n            torch.empty(\n                (q.shape[0], layer.tp_q_head_num), dtype=torch.float32, device=q.device\n            )\n"
    "            if return_lse\n            else None\n        )\n"
    "        self._forward_extend_kernel(\n            layer,\n            q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),\n"
    "            k.contiguous() if self.dllm_attention is None else k,\n            v.contiguous() if self.dllm_attention is None else v,\n"
    "            o.view(-1, layer.tp_q_head_num, layer.v_head_dim),\n            self.kv_layers.read(layer.layer_id).key(),\n            self.kv_layers.read(layer.layer_id).value(),\n            self.forward_metadata.qo_indptr,\n",
)
edit(
    TRI,
    "            extend_seq_lens_cpu=forward_batch.extend_seq_lens_cpu,\n            bf16_dot=self.draft_bf16_dot,\n        )\n        return o\n\n    def _forward_extend_kernel",
    "            extend_seq_lens_cpu=forward_batch.extend_seq_lens_cpu,\n            bf16_dot=self.draft_bf16_dot,\n            lse_extend=lse,\n        )\n        return (o, lse) if return_lse else o\n\n    def _forward_extend_kernel",
)
edit(
    TRI,
    "        save_kv_cache=True,\n        sinks=None,\n        score_mod=None,\n        aux_tensors=None,\n"
    "    ):\n        # During torch.compile, there is a bug in rotary_emb that causes the\n",
    "        save_kv_cache=True,\n        sinks=None,\n        score_mod=None,\n        aux_tensors=None,\n        return_lse=False,\n"
    "    ):\n        # During torch.compile, there is a bug in rotary_emb that causes the\n",
)
edit(
    TRI,
    "        self.decode_attention_fwd(\n            q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),\n",
    "        lse = (\n            torch.empty(\n                (q.numel() // (layer.tp_q_head_num * layer.qk_head_dim), layer.tp_q_head_num),\n"
    "                dtype=torch.float32,\n                device=q.device,\n            )\n            if return_lse\n            else None\n        )\n"
    "        self.decode_attention_fwd(\n            q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),\n",
)
edit(
    TRI,
    "            uneven_batch=self.forward_metadata.uneven_batch,\n            stop_at_request_splits=self.enable_deterministic,\n        )\n        return o\n\n\nclass TritonMultiStepDraftBackend:",
    "            uneven_batch=self.forward_metadata.uneven_batch,\n            stop_at_request_splits=self.enable_deterministic,\n            lse_out=lse,\n        )\n        return (o, lse) if return_lse else o\n\n\nclass TritonMultiStepDraftBackend:",
)

# 7. Inkling-2 attention on the Triton backend: relative bias as a score_mod, unfused prologue.
ATTN = "srt/models/inkling_common/inkling2_attn.py"
edit(
    ATTN,
    '        assert serving_attention_backend(forward_batch) == "fa4", (\n            "Inkling2 requires FA4 attention"\n        )\n',
    '        backend = serving_attention_backend(forward_batch)\n'
    '        assert backend in ("fa4", "triton"), "Inkling2 requires FA4 or Triton attention"\n'
    '        triton_attn = backend == "triton"\n',
)
edit(
    ATTN,
    "        compact = (\n            not fa4_mxfp8\n",
    "        compact = (\n            not fa4_mxfp8\n            and not triton_attn\n",
)
edit(
    ATTN,
    "            attn_padded is not None\n            and not compact\n",
    "            attn_padded is not None\n            and not compact\n            and not triton_attn\n",
)
edit(
    ATTN,
    "        else:\n            attention_kwargs = dict(rel_bias=rel_bias, **bias_kwargs)\n",
    "        elif triton_attn:\n            attention_kwargs = dict(\n                score_mod=triton_relative_bias_score_mod, aux_tensors=[rel_bias]\n            )\n"
    "        else:\n            attention_kwargs = dict(rel_bias=rel_bias, **bias_kwargs)\n",
)
edit(
    ATTN,
    "from sglang.kernels.ops.attention.inkling2_attn_prologue import attention_prologue\n",
    "from sglang.kernels.ops.attention.inkling2_attn_prologue import attention_prologue\n"
    "from sglang.kernels.ops.attention.score_mod import (\n"
    "    relative_bias_score_mod as triton_relative_bias_score_mod,\n"
    ")\n",
    marker="relative_bias_score_mod as triton_relative_bias_score_mod",
)

# 8. JIT CUDA kernels use raw `asm volatile("griddepcontrol.*")` (PDL, SM90+). Guard each statement:
#    the device pass for arch < 900 drops it (always correct, merely un-overlapped); the host
#    pass keeps it exactly as before. Idempotent: already-guarded lines are left alone.
import re

CSRC = PY / "kernels" / "jit" / "csrc"
PDL_ASM = re.compile(r'^(?P<indent>[ \t]*)(?P<stmt>asm volatile\("griddepcontrol\.[a-z_]+;"[^;\n]*;)[ \t]*$', re.M)
GUARD_OPEN = "#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900 // ofl: PDL is SM90+"
for path in sorted((CSRC / "inkling2").glob("*.cuh")):
    text = path.read_text()
    if "griddepcontrol" not in text:
        continue

    def guard(match):
        return f"{GUARD_OPEN}\n{match.group('indent')}{match.group('stmt')}\n#endif"

    # Skip statements that already sit under a guard.
    out, last, count = [], 0, 0
    for m in PDL_ASM.finditer(text):
        before = text[max(0, m.start() - len(GUARD_OPEN) - 2) : m.start()]
        if GUARD_OPEN in before:
            continue
        out.append(text[last : m.start()])
        out.append(guard(m))
        last = m.end()
        count += 1
    out.append(text[last:])
    if count:
        path.write_text("".join(out))
        print(f"guarded {count} PDL statements in {path.relative_to(PY)}")
    else:
        print(f"skip   {path.relative_to(PY)}: PDL already guarded")


# 9. attn_res: the CuTe TMA kernel is SM90+ only. Route SM8x to the torch fallback.
ATTN_RES = PY / "kernels" / "ops" / "attention" / "inkling2_attn_res.py"
text = ATTN_RES.read_text()
if "attn_res_torch" in text:
    print("skip   kernels/ops/attention/inkling2_attn_res.py: fallback already wired")
else:
    anchor = "def attn_res(blocks, partial_addend, queries, *, normalize_values=False):\n"
    assert text.count(anchor) == 1
    text = text.replace(
        anchor,
        anchor
        + "    if ampere_compat.IS_SM8X:\n"
        + "        return attn_res_torch(\n"
        + "            blocks, partial_addend, queries, normalize_values=normalize_values\n"
        + "        )\n",
    )
    first_import = re.search(r"^import torch\n", text, re.M)
    assert first_import
    text = (
        text[: first_import.end()]
        + "from sglang.kernels import ampere_compat\n"
        + "from sglang.kernels.ops.attention.attn_res_torch import attn_res_torch\n"
        + text[first_import.end() :]
    )
    ATTN_RES.write_text(text)
    print("wired  kernels/ops/attention/inkling2_attn_res.py -> torch fallback on SM8x")

# 10. No NVLink multicast on SM8x (PCIe consumer boards): the SM120 code path already does
#     "plain NCCL all-reduce / all-gather, never rendezvous symmetric memory". Reuse it.
edit(
    MOE,
    "        self.multicast_combine = not platform.is_sm120\n",
    "        self.multicast_combine = not (platform.is_sm120 or ampere_compat.IS_SM8X)\n",
)
edit(
    ATTN,
    "        self.group_all_reduce = get_platform().is_sm120\n",
    "        self.group_all_reduce = get_platform().is_sm120 or ampere_compat.IS_SM8X\n",
)
edit(
    ATTN,
    "from sglang.kernels.ops.attention.inkling2_attn_prologue import attention_prologue\n",
    "from sglang.kernels import ampere_compat\n"
    "from sglang.kernels.ops.attention.inkling2_attn_prologue import attention_prologue\n",
    marker="from sglang.kernels import ampere_compat\n",
)
edit(
    "srt/models/inkling2.py",
    "        if get_platform().is_sm120:\n            self._logits_gatherer = MultimemAllGatherer(max_tokens=0, enabled=False)\n",
    "        if get_platform().is_sm120 or ampere_compat.IS_SM8X:\n            self._logits_gatherer = MultimemAllGatherer(max_tokens=0, enabled=False)\n",
)

# 11. bf16 MoE combine all-reduce for prefill-sized batches (halves the dominant PCIe traffic).
edit(
    MOE,
    "        else:\n"
    "            combined = group.all_reduce(\n"
    "                marlin_sm90.source_partial(down, flat, scales, start, num_local, top_k)\n"
    "            )\n",
    "        else:\n"
    "            sums = marlin_sm90.source_partial(down, flat, scales, start, num_local, top_k)\n"
    "            if ampere_compat.BF16_COMBINE and tokens > BF16_COMBINE_MIN_TOKENS:\n"
    "                combined = group.all_reduce(sums.to(torch.bfloat16)).float()\n"
    "            else:\n"
    "                combined = group.all_reduce(sums)\n",
)

# 12. PDL launch attribute is SM90+: the kernels' griddepcontrol instructions are already compiled out
#     below sm_90 (patch 4), so the attribute can only add risk. Seen once: an intermittent
#     "CUDA error: invalid argument" at an enable_pdl(true) launch (route.cuh) on sm_86.
edit(
    "kernels/jit/include/sgl_kernel/utils.cuh",
    "    if (enabled) {\n"
    "      auto& attr = m_attrs[m_config.numAttrs++];\n"
    "      attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;\n",
    "#if defined(SGL_CUDA_ARCH) && SGL_CUDA_ARCH < 900  // ofl: no PDL before Hopper\n"
    "    constexpr bool kPdlOk = false;\n"
    "#else\n"
    "    constexpr bool kPdlOk = true;\n"
    "#endif\n"
    "    if (enabled && kPdlOk) {\n"
    "      auto& attr = m_attrs[m_config.numAttrs++];\n"
    "      attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;\n",
    marker="constexpr bool kPdlOk",
)

# 13. DSpark draft attention: allow the Triton backend on SM8x (experimental; see EXPERIMENTS.md).
edit(
    "srt/speculative/inkling2_mtp_worker.py",
    '        if (\n'
    '            draft_runner.prefill_attention_backend_str != "fa4"\n'
    '            or draft_runner.decode_attention_backend_str != "fa4"\n'
    '        ):\n',
    '        allowed = ("fa4", "triton") if ampere_compat.IS_SM8X else ("fa4",)\n'
    '        if (\n'
    '            draft_runner.prefill_attention_backend_str not in allowed\n'
    '            or draft_runner.decode_attention_backend_str not in allowed\n'
    '        ):\n',
)
edit(
    "srt/speculative/inkling2_mtp_worker.py",
    "class Inkling2MTPWorker(DSparkWorkerV2):\n",
    "from sglang.kernels import ampere_compat  # noqa: E402\n\n\nclass Inkling2MTPWorker(DSparkWorkerV2):\n",
    marker="from sglang.kernels import ampere_compat  # noqa: E402",
)

# 13. DSpark draft attention: allow the Triton backend on SM8x (experimental; see EXPERIMENTS.md).
edit(
    "srt/speculative/inkling2_mtp_worker.py",
    '        if (\n'
    '            draft_runner.prefill_attention_backend_str != "fa4"\n'
    '            or draft_runner.decode_attention_backend_str != "fa4"\n'
    '        ):\n',
    '        allowed = ("fa4", "triton") if ampere_compat.IS_SM8X else ("fa4",)\n'
    '        if (\n'
    '            draft_runner.prefill_attention_backend_str not in allowed\n'
    '            or draft_runner.decode_attention_backend_str not in allowed\n'
    '        ):\n',
)
edit(
    "srt/speculative/inkling2_mtp_worker.py",
    "class Inkling2MTPWorker(DSparkWorkerV2):\n",
    "from sglang.kernels import ampere_compat  # noqa: E402\n\n\nclass Inkling2MTPWorker(DSparkWorkerV2):\n",
    marker="from sglang.kernels import ampere_compat  # noqa: E402",
)

# 14. Combine threshold becomes configurable (OFL_BF16_COMBINE_MIN_TOKENS) so decode batches can use the bf16 combine too.
edit(
    "srt/models/inkling_common/inkling2_moe.py",
    "            if ampere_compat.BF16_COMBINE and tokens > BF16_COMBINE_MIN_TOKENS:\n",
    "            if ampere_compat.BF16_COMBINE and tokens > ampere_compat.BF16_COMBINE_MIN_TOKENS:\n",
)

# 15. Logits all-gather as int16 fixed point (softcap bounds |logit|; error < softcap / 65534).
edit(
    "srt/models/inkling2.py",
    "    def __init__(self, gatherer):\n"
    "        self.gatherer = gatherer\n",
    "    def __init__(self, gatherer, softcap=None):\n"
    "        self.gatherer = gatherer\n"
    "        self.int16_scale = (\n"
    "            32767.0 / softcap if softcap and ampere_compat.LOGITS_INT16 else None\n"
    "        )\n",
)
edit(
    "srt/models/inkling2.py",
    "        return self.gatherer(x.view(torch.bfloat16)).view(torch.float32)\n",
    "        if self.int16_scale is not None:\n"
    "            q = (x * self.int16_scale).round_().clamp_(-32767, 32767).to(torch.int16)\n"
    "            g = self.gatherer(q.view(torch.bfloat16)).view(torch.int16)\n"
    "            return g.float() * (1.0 / self.int16_scale)\n"
    "        return self.gatherer(x.view(torch.bfloat16)).view(torch.float32)\n",
)
edit(
    "srt/models/inkling2.py",
    "            self._logits_gatherer = _Fp32AsBf16Gather(self._logits_gatherer)\n",
    "            self._logits_gatherer = _Fp32AsBf16Gather(\n"
    "                self._logits_gatherer, self.shard_softcap\n"
    "            )\n",
)
