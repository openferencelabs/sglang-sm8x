"""Self-consistency test for the attn_res torch fallback against a per-token naive loop."""
import torch
from sglang.kernels.ops.attention.attn_res_torch import attn_res_torch

torch.manual_seed(0)
dev = "cuda"
for normalize in (False, True):
    for addend in (False, True):
        N, T, W, Q = 5, 7, 96, 3
        blocks = [torch.randn(T, W, device=dev, dtype=torch.bfloat16) for _ in range(N)]
        add = torch.randn(T, W, device=dev, dtype=torch.bfloat16) if addend else None
        q = torch.randn(Q, W, device=dev, dtype=torch.float32) * W**-0.5
        got = attn_res_torch(blocks, add, q, normalize_values=normalize)
        for t in range(T):
            xs = [b[t].double() for b in blocks]
            if addend:
                xs[-1] = xs[-1] + add[t].double()
            for qi in range(Q):
                rinv = [1 / (x.square().mean() + 1e-6).sqrt() for x in xs]
                logit = torch.stack([(x @ q[qi].double()) * r for x, r in zip(xs, rinv)])
                p = torch.softmax(logit, 0)
                w = [p[n] * (rinv[n] if normalize else 1) for n in range(N)]
                ref = sum(w[n] * xs[n] for n in range(N))
                err = (got[qi][t].double() - ref).abs().max().item()
                assert err < 1e-4, (normalize, addend, t, qi, err)
print("attn_res_torch OK")
