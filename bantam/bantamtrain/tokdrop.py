"""Random layerwise token dropping (random-LTD) for ZoomGPT pretraining.

The middle blocks (all but the first and the last) run on a random subset of m
of the n positions of each sequence, drawn independently per block, row and step;
the other positions skip the block (identity on the residual stream). The kept
positions stay in their original order and keep their original RoPE angles, so
causal attention over the subset equals full attention under a mask that hides
the dropped keys: no position sees a later one, and which positions are kept
does not depend on the data. m rises linearly from keep * n at the start of
training to n at `end` (a fraction of the FLOP budget, like the LR schedule), so
the model finishes as a plain transformer; eval and generate never drop.

    td = TokDrop.parse("0.0625:0.7")   # keep 1/16 at the start, all from 70% on
    td.attach(model)                   # model.hidden() calls td for the middle blocks
    td.set_frac(frac)                  # every step; td.flops_per_step charges the kept tokens

Yao et al. 2022, random-LTD (https://arxiv.org/abs/2211.11586): the dropping and
the linear ramp to full length. Hou et al. 2022 (https://aclanthology.org/2022.acl-long.262)
drop by importance in BERT; Raposo et al. 2024, Mixture-of-Depths
(https://arxiv.org/abs/2404.02258) route by a learned top-k, which is not causal.
"""
import torch
from torch.utils.checkpoint import checkpoint


class TokDrop:
    """keep: kept fraction of the positions at the start, in (0, 1]; end: budget fraction
    at which the ramp reaches 1 (0: never drop); grain: kept counts are multiples of it
    (at least min(grain, n)), so a compiled model sees few shapes. layers: block ids that
    drop (default all but the first and the last). generator: a torch.Generator for the
    sampling (default the global RNG, which checkpoints save, so resume is exact)."""

    def __init__(self, keep, end=0.7, grain=16, layers=None, generator=None):
        if not 0 < keep <= 1 or not 0 <= end <= 1 or int(grain) < 1:
            raise ValueError(f"tokdrop: need 0 < keep <= 1, 0 <= end <= 1, grain >= 1; "
                             f"got keep={keep} end={end} grain={grain}")
        self.keep, self.end, self.grain = float(keep), float(end), int(grain)
        self.layers = None if layers is None else sorted({int(i) for i in layers})
        self.generator = generator
        self.frac = 0.0

    @classmethod
    def parse(cls, spec, **kw):
        """'KEEP[:END[:GRAIN]]', e.g. '0.0625:0.7' or '0.25:0.7:8'."""
        parts = str(spec).split(":")
        if not 1 <= len(parts) <= 3:
            raise ValueError(f"tokdrop {spec!r}: expected KEEP[:END[:GRAIN]]")
        try:
            vals = [float(parts[0])] + [float(p) for p in parts[1:2]] + [int(p) for p in parts[2:]]
        except ValueError:
            raise ValueError(f"tokdrop {spec!r}: expected KEEP[:END[:GRAIN]] numbers") from None
        return cls(*vals, **kw)

    def describe(self):
        return {"keep": self.keep, "end": self.end, "grain": self.grain, "layers": self.layers}

    def layer_ids(self, n_layer):
        """Block ids that drop tokens."""
        if self.layers is None:
            return list(range(1, n_layer - 1))
        bad = [i for i in self.layers if not 0 <= i < n_layer]
        if bad:
            raise ValueError(f"tokdrop: layers {bad} outside 0..{n_layer - 1}")
        return self.layers

    def check(self, n_layer):
        """Raise ValueError if an n_layer model has no block to drop in."""
        if not self.layer_ids(n_layer):
            raise ValueError(f"tokdrop: a {n_layer}-layer model has no middle layer "
                             "(needs >= 3 layers, or explicit layers)")

    def attach(self, model):
        """Make model.hidden() drop tokens in training mode (model.tokdrop = self)."""
        self.check(model.n_layer)
        self._ids = frozenset(self.layer_ids(model.n_layer))
        model.tokdrop = self
        return self

    # -- schedule ----------------------------------------------------------------
    def set_frac(self, frac):
        """Budget fraction of the coming step (the ramp position)."""
        self.frac = float(frac)

    def ratio(self, frac=None):
        frac = self.frac if frac is None else frac
        if self.end <= 0 or frac >= self.end:
            return 1.0
        return self.keep + (1.0 - self.keep) * max(frac, 0.0) / self.end

    def count(self, n, frac=None):
        """Kept positions m of n in a dropping block."""
        r = self.ratio(frac)
        if r >= 1.0:
            return n
        g = min(self.grain, n)
        return max(g, min(n, int(round(r * n / g)) * g))

    # -- forward -----------------------------------------------------------------
    def drops(self, i, n):
        return i in self._ids and self.count(n) < n

    def sample(self, B, n, m, device):
        """(B, m) sorted kept positions, uniform without replacement per row."""
        u = torch.rand(B, n, generator=self.generator, device=device)
        return u.topk(m, dim=1).indices.sort(dim=1).values

    def __call__(self, blk, x, cos, sin, ckpt=False):
        """blk on a random subset of x's positions; the others pass through unchanged."""
        B, n, D = x.shape
        idx = self.sample(B, n, self.count(n), x.device)
        gi = idx[..., None].expand(-1, -1, D)
        xs = x.gather(1, gi)
        cs, ss = cos[idx].unsqueeze(1), sin[idx].unsqueeze(1)   # original RoPE angles
        # sorted positions: is_causal over the subset is causal in the original order
        ys = checkpoint(blk, xs, cs, ss, use_reentrant=False) if ckpt else blk(xs, cs, ss)
        return x.scatter(1, gi, ys)

    # -- FLOPs -------------------------------------------------------------------
    def flops_per_step(self, model, batch, seq, k, exact=False):
        """model.flops_per_step with every dropping block charged for its m kept positions
        (attention over m keys) instead of n, in the same convention (exact or not)."""
        full = model.flops_per_step(batch, seq, k, exact)
        n = seq // k
        m = self.count(n)
        if m >= n:
            return full
        d = model.d
        if exact:
            ck = 1 if model.grad_ckpt else 0
            def cost(t):
                return t * ((72 + 16 * ck) * d * d + (3.5 + ck) * 4 * t * d)
        else:
            def cost(t):
                return 3 * t * (24 * d * d + 2 * t * d)
        depth = getattr(model, "depth", model.n_layer)     # bantamtrain.grow: idle blocks cost 0
        running = sum(i < depth for i in self.layer_ids(model.n_layer))
        return full - batch * running * (cost(n) - cost(m))

    def flops_fn(self, model):
        """flops_per_step(batch, seq, k, exact=False) bound to model."""
        return lambda batch, seq, k, exact=False: self.flops_per_step(model, batch, seq, k, exact)
