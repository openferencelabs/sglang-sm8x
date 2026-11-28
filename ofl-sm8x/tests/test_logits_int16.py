"""int16 fixed-point logits round trip: error bound for |x| < softcap (CPU)."""
import torch
cap = 30.0; scale = 32767.0 / cap
x = torch.tanh(torch.randn(64, 100000) * 2) * cap
x[0, :4] = torch.tensor([cap, -cap, 0.0, 1e-7])
q = (x * scale).round_().clamp_(-32767, 32767).to(torch.int16)
y = q.float() * (1.0 / scale)
err = (x - y).abs().max().item()
assert err <= 0.5 / scale + 1e-5, err
# the byte trick used for the gather: int16 viewed as bf16 and back is lossless
assert torch.equal(q.view(torch.bfloat16).view(torch.int16), q)
print(f"ok: max abs error {err:.2e} (bound {0.5/scale:.2e}), step {1/scale:.2e}")
