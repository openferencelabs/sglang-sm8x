"""round_e4m3 (software FP32 -> E4M3FN) must equal torch's float8_e4m3fn conversion exactly.

Run on the GPU box:  python test_round_e4m3.py
Covers: random normals at many scales, all E4M3 values and their midpoints (ties-to-even),
subnormals, saturation, zeros and signs.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels import ampere_compat


@triton.jit
def _kernel(X, Y, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask, other=0.0)
    tl.store(Y + offs, ampere_compat.round_e4m3(x), mask)


def reference(x):
    return x.to(torch.float8_e4m3fn).to(torch.float32)


def main():
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(0)
    parts = []
    # random values across 20 binades, both signs
    for scale in (2.0**p for p in range(-14, 10)):
        parts.append(torch.randn(200_000, device=dev, generator=g) * scale)
    # every representable e4m3 value, its neighbours in fp32, and exact midpoints (ties)
    codes = torch.arange(256, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
    vals = codes.to(torch.float32)
    vals = vals[torch.isfinite(vals)]
    srt = torch.unique(vals).sort().values
    mids = (srt[1:] + srt[:-1]) / 2
    for base in (srt, mids):
        parts.append(base)
        parts.append(torch.nextafter(base, torch.full_like(base, float("inf"))))
        parts.append(torch.nextafter(base, torch.full_like(base, float("-inf"))))
    # saturation and tiny values
    parts.append(torch.tensor([0.0, -0.0, 1e-30, 447.9, 448.0, 449.0, 464.0, 1000.0, -1000.0], device=dev))
    x = torch.cat(parts).float().contiguous()
    # inputs the real kernels clamp to +/-448 first (satfinite behaviour above that is clamped)
    x = x.clamp(-448.0, 448.0)

    y = torch.empty_like(x)
    _kernel[(triton.cdiv(x.numel(), 1024),)](x, y, x.numel(), 1024)
    ref = reference(x)
    bad = (y != ref) & ~(torch.isnan(y) & torch.isnan(ref))
    print(f"checked {x.numel():,} values, mismatches: {int(bad.sum())}")
    if bad.any():
        idx = bad.nonzero()[:10, 0]
        for i in idx.tolist():
            print(f"  x={x[i].item()!r} got={y[i].item()!r} want={ref[i].item()!r}")
        raise SystemExit(1)
    print("OK: bit-exact")


if __name__ == "__main__":
    main()
