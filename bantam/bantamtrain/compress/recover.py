"""Block-wise distillation of a quantized block against the float block.

After GPTQ has chosen the codes of a block's layers, the codes stay fixed and the
continuous parts of the format are trained for a few steps so that the block, fed the
outputs of the quantized prefix, reproduces what the float block computes from the float
prefix: the per-block scales, the codebook levels and, when present, the low-rank
correction. Nothing is added to the stored size. One block is trained at a time, so the
memory needed is one block plus the calibration activations.

The idea is the block-wise reconstruction of BRECQ (Li et al. 2021,
https://arxiv.org/abs/2102.05426) and EfficientQAT's Block-AP (Chen et al. 2024,
https://arxiv.org/abs/2407.11062), restricted to the parameters this format already has.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..qweights import CB_BITS, FP16_MAX, FP16_MIN, is_conv1d, unpack_codes


class TunedLinear(nn.Module):
    """W = cb[codes] * exp(log_s) (+ A B): codes fixed, the rest trainable."""

    def __init__(self, m, e):
        super().__init__()
        k = CB_BITS[e["bits"]]
        s = e["s"].float()
        R, nb = s.shape
        self.block, self.cols = e["block"], nb * e["block"] - e["pad"]
        self.register_buffer("codes", unpack_codes(e["q"], k, nb * e["block"]).long())
        self.register_buffer("live", s > 0)
        self.log_s = nn.Parameter(s.clamp_min(1e-12).log())
        self.cb = nn.Parameter(e["cb"].float().clone())
        self.A = None if e.get("lr_a") is None else nn.Parameter(e["lr_a"].float().clone())
        self.B = None if e.get("lr_b") is None else nn.Parameter(e["lr_b"].float().clone())
        b = getattr(m, "bias", None)
        self.bias = None if b is None else b.detach()

    def scales(self):
        return self.log_s.exp() * self.live

    def weight(self, s=None):
        s = self.scales() if s is None else s
        R, nb = s.shape
        w = (self.cb[self.codes].view(R, nb, self.block) * s[..., None]).view(R, -1)[:, :self.cols]
        return w if self.A is None else w + self.A @ self.B

    def forward(self, x):
        return F.linear(x, self.weight(), self.bias)


def recover_block(block, layers, calls, fp_out, spec, log=None):
    """layers: {name: (float module holding the fake-quantized weight, state entry)}.
    Trains for spec.recover steps on batches drawn in order from `calls` (the quantized
    prefix's activations) against `fp_out`; writes the tuned scales / codebook / low-rank
    factors back into the entries and the float modules."""
    tuned, parents = {}, {}
    for pname, mod in block.named_modules():
        for cname, child in list(mod.named_children()):
            for name, (m, e) in layers.items():
                if child is m:
                    tuned[name] = TunedLinear(m, e)
                    parents[name] = (mod, cname, m)
                    setattr(mod, cname, tuned[name])
    params = [p for t in tuned.values() for p in t.parameters()]
    opt = torch.optim.Adam(params, lr=spec.recover_lr)
    scale = sum(float((f ** 2).mean()) for f in fp_out) / len(fp_out)
    was_training = block.training
    block.train(False)

    def block_error():                         # relative squared error over every call
        with torch.no_grad():
            num = 0.0
            for (a, kw), f in zip(calls, fp_out):
                o = block(*a, **kw)
                num += float(F.mse_loss(o[0] if isinstance(o, (tuple, list)) else o, f))
            return num / len(calls) / scale

    first = block_error()
    start = {n: {k: v.detach().clone() for k, v in t.state_dict().items()} for n, t in tuned.items()}
    with torch.enable_grad():
        for step in range(spec.recover):
            a, kw = calls[step % len(calls)]
            target = fp_out[step % len(calls)]
            n = min(spec.recover_batch, a[0].shape[0])
            i0 = (step // len(calls) * n) % max(a[0].shape[0] - n + 1, 1)
            sub = tuple(t[i0:i0 + n] if torch.is_tensor(t) and t.shape[:1] == a[0].shape[:1] else t
                        for t in a)
            skw = {k_: (v[i0:i0 + n] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == a[0].shape[0]
                        else v) for k_, v in kw.items()}
            out = block(*sub, **skw)
            out = out[0] if isinstance(out, (tuple, list)) else out
            loss = F.mse_loss(out, target[i0:i0 + n]) / scale
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    last = block_error()
    if not last < first:                       # never keep a result worse than GPTQ's
        for n, t in tuned.items():
            t.load_state_dict(start[n])
        last = first
    with torch.no_grad():
        for name, t in tuned.items():
            mod, cname, m = parents[name]
            e = layers[name][1]
            s = t.scales().detach()
            nz = s[s > 0]
            fp16 = nz.numel() == 0 or (float(nz.min()) >= FP16_MIN and float(nz.max()) <= FP16_MAX)
            s = s.half() if fp16 else s
            e["s"], e["cb"] = s, t.cb.detach().clone()
            if t.A is not None:
                e["lr_a"], e["lr_b"] = t.A.detach().half(), t.B.detach().half()
                t.A.data, t.B.data = e["lr_a"].float(), e["lr_b"].float()
            w = t.weight(s.float())                      # what the packed layer will compute
            (m.weight.data.copy_(w.t()) if is_conv1d(m) else m.weight.data.copy_(w))
            setattr(mod, cname, m)
    block.train(was_training)
    if log:
        log(f"    recover: block loss {first:.5f} -> {last:.5f}")
    return first, last
