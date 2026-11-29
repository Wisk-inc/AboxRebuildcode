"""Block-wise distillation of a quantized block against the float block.

After GPTQ has chosen the codes of a block's layers, the codes stay fixed and the
continuous parts of the format are trained for a few steps so that the block, fed the
outputs of the quantized prefix, reproduces what the float block computes from the float
prefix: the per-block scales, the codebook levels, the low-rank correction when present,
and the block's norm gains and biases (stored in float anyway, at a tenth of the learning
rate). Nothing is added to the stored size. One block is trained at a time, so the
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


def output_error(out, ref, kind="mse", scale=1.0):
    """The distillation loss of one batch of block outputs (.., positions, width).

    "mse": mean squared error over `scale` (the mean square of the float outputs).
    "token": every position counts the same, as its squared error over its own squared
    norm. What reads a block's output reads it through a norm layer, so a position's
    relative error is what the next block sees; and in many models a few positions carry
    a residual a hundred times larger than the rest from some layer on ("massive
    activations", Sun et al. 2024, https://arxiv.org/abs/2402.17762), which then make up
    nearly all of a plain mean squared error."""
    if kind == "token":
        d = (out - ref).float().pow(2).sum(-1)
        return (d / ref.float().pow(2).sum(-1).clamp_min(1e-20)).mean()
    return F.mse_loss(out, ref) / scale


def recover_block(block, layers, calls, fp_out, spec, log=None):
    """layers: {name: (float module holding the fake-quantized weight, state entry)}.
    Trains for spec.recover steps, one calibration batch per step in turn (`calls`: the
    quantized prefix's activations) against `fp_out`; writes the tuned scales / codebook /
    low-rank factors back into the entries and the float modules. Returns the block's
    loss (spec.recover_loss, see output_error) on the whole calibration set (before, after)."""
    # the block's own 1-D float parameters (norm gains, biases) are stored in float anyway:
    # training them too costs nothing in size
    extra = [p for p in block.parameters() if p.dim() <= 1 and p.is_floating_point()]
    extra_start = [p.detach().clone() for p in extra]
    extra_grad = [p.requires_grad for p in extra]
    for p in extra:
        p.requires_grad_(True)
    tuned, parents = {}, {}
    for pname, mod in block.named_modules():
        for cname, child in list(mod.named_children()):
            for name, (m, e) in layers.items():
                if child is m:
                    tuned[name] = TunedLinear(m, e)
                    parents[name] = (mod, cname, m)
                    setattr(mod, cname, tuned[name])
    params = [p for t in tuned.values() for p in t.parameters()]
    opt = torch.optim.Adam([{"params": params}, {"params": extra, "lr": 0.1 * spec.recover_lr}],
                           lr=spec.recover_lr)
    scale = sum(float((f ** 2).mean()) for f in fp_out) / len(fp_out)
    was_training = block.training
    block.train(False)

    kind = getattr(spec, "recover_loss", "mse")

    def block_error():                         # the loss over every call
        with torch.no_grad():
            num = 0.0
            for (a, kw), f in zip(calls, fp_out):
                o = block(*a, **kw)
                num += float(output_error(o[0] if isinstance(o, (tuple, list)) else o, f, kind, scale))
            return num / len(calls)

    first = block_error()
    start = {n: {k: v.detach().clone() for k, v in t.state_dict().items()} for n, t in tuned.items()}
    with torch.enable_grad():
        for step in range(spec.recover):           # the calibration batches, in turn
            a, kw = calls[step % len(calls)]
            out = block(*a, **kw)
            out = out[0] if isinstance(out, (tuple, list)) else out
            loss = output_error(out, fp_out[step % len(calls)], kind, scale)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    last = block_error()
    if not last < first:                       # never keep a result worse than GPTQ's
        for n, t in tuned.items():
            t.load_state_dict(start[n])
        with torch.no_grad():
            for p, p0 in zip(extra, extra_start):
                p.copy_(p0)
        last = first
    for p, g in zip(extra, extra_grad):
        p.requires_grad_(g)
        p.grad = None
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
