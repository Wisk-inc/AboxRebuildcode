"""Optimizer step fused into the backward pass: no full gradient buffer.

A normal training step keeps a gradient for every trainable parameter until
optimizer.step() runs, so its peak holds weights + optimizer state + all
gradients. Here every parameter is updated by its own optimizer (AdamW,
AdamWLowMem 8-bit, Muon) inside a post-accumulate-grad hook as soon as autograd
has finished its gradient, and the gradient is freed right after, so at most a
few gradients exist at once. This is LOMO's fused update (Lv et al., 2023,
https://arxiv.org/abs/2306.09782) with the stateful optimizers of
bantamtrain.optim, done the way PyTorch's "optimizer step in backward" tutorial,
torchtune's optimizer_in_bwd and GaLore's per-layer updates do it
(Tensor.register_post_accumulate_grad_hook).

    fs = FusedStep(opt, clip=1.0, clip_mode="param")    # hooks on opt's parameters
    for g in opt.param_groups: g["lr"] = lr * g["lr_scale"]
    fs.backward(loss)                                    # every parameter steps in here
    norm = fs.finish()                                   # instead of clip + opt.step()

What carries over unchanged: the optimizer object, its state_dict (checkpoints
move freely between fused and normal runs), LR schedules and lr_scale groups
(each parameter reads its group's lr when it steps), Muon's per-matrix
Newton-Schulz, 8-bit state and bf16 weights with stochastic rounding (the
rounding noise is seeded by the parameter's index as in a full step, via
step(only=p)). Without clipping the result is bit-identical to backward +
opt.step() (tests/test_u4fusedstep_*.py).

Gradient clipping needs the norm of all gradients, which never exist at once:
  "param"  (default) clip each parameter's gradient to norm `clip` with the
           formula of clip_grad_norm_. It never clips a step that global clipping
           leaves alone (every per-parameter norm <= the global one); when the
           global norm is above `clip` it clips only the parameters whose own norm
           is, and less. finish() returns the global norm, so a run can count the
           steps where the two differ.
  "global" exact global-norm clipping in two backward passes (LOMO's remedy):
           the first (retain_graph) only measures the norms, the second steps with
           the clip coefficient. Same result as clip_grad_norm_ + step, +1 backward
           (~2/3 of a step's model FLOPs).
  "none"   no clipping.

Gradient accumulation: call backward(loss, last=False) on all micro-batches
but the last. Their gradients accumulate in p.grad as usual and the parameters
step during the last backward, so the update equals the normal one; but the
gradient buffers then exist between micro-batches and nothing is saved (with
"global", the last micro-batch takes the normal clip + step path).

Not supported: fp16 with a GradScaler (an overflow is only known after the
whole backward, when some parameters have already stepped), and DDP (its
reducer writes the averaged gradient after the bucket all-reduce, later than
this hook, and its buckets hold a full gradient-sized buffer anyway; FusedStep
raises when a process group with more than one rank is initialized). A
parameter that receives a second gradient after its step in the same backward
(two autograd graphs, e.g. reentrant activation checkpointing that reuses it)
raises instead of being updated twice. An exception inside backward leaves the
step partly applied.
"""
import weakref

import torch

from .optim import _ChunkedOptimizer

CLIP_MODES = ("param", "global", "none")

try:                                          # the kernel choice of clip_grad_norm_
    from torch.utils._foreach_utils import _has_foreach_support
except ImportError:                           # pragma: no cover - older/newer torch
    def _has_foreach_support(tensors, device):
        return False
try:                                          # its (device, dtype) group order
    from torch.utils._foreach_utils import _group_tensors_by_device_and_dtype
except ImportError:                           # pragma: no cover - older/newer torch
    _group_tensors_by_device_and_dtype = None


def _norm(g):
    """2-norm of one gradient, computed as torch.nn.utils.clip_grad_norm_ computes it."""
    if _has_foreach_support([g], g.device):
        return torch._foreach_norm([g], 2.0)[0]
    return torch.linalg.vector_norm(g, 2.0)


def _scale_(g, coef):
    """g *= coef (a 0-dim tensor), with clip_grad_norm_'s kernel."""
    if _has_foreach_support([g], g.device):
        torch._foreach_mul_([g], coef.to(g.device))
    else:
        g.mul_(coef.to(g.device))


def _clip_coef(clip, norm):
    return torch.clamp(clip / (norm + 1e-6), max=1.0)


def total_norm(norms):
    """Global 2-norm from [(device, dtype, per-tensor norm)] in parameter order, grouped by
    (device, dtype) as torch.nn.utils.get_total_norm groups them. torch's group order is not
    the order of first appearance, so with mixed dtypes it is asked for (empty stand-ins)."""
    if not norms:
        return None
    if _group_tensors_by_device_and_dtype is not None:
        keys = [torch.empty(0, device=dev, dtype=dt) for dev, dt, _ in norms]
        groups = _group_tensors_by_device_and_dtype([keys], with_indices=True)
        order = [i for _, idx in groups.values() for i in idx]
    else:                                     # pragma: no cover - first appearance
        groups = {}
        for i, (dev, dt, _) in enumerate(norms):
            groups.setdefault((dev, dt), []).append(i)
        order = [i for idx in groups.values() for i in idx]
    first = norms[0][0]
    return torch.linalg.vector_norm(torch.stack([norms[i][2].to(first) for i in order]), 2.0)


class FusedStep:
    """Run `optimizer`'s step for each parameter inside backward (see the module docstring).

    optimizer: a bantamtrain CombinedOptimizer, Muon, AdamWLowMem or a torch optimizer.
    params: the parameter order of the global norm (default: the optimizer's order);
    pass the list you would give clip_grad_norm_ to get its exact norm.
    clip: max gradient norm (0 or None: no clipping); clip_mode: "param" | "global" | "none".
    """

    def __init__(self, optimizer, params=None, clip=1.0, clip_mode="param"):
        if clip_mode not in CLIP_MODES:
            raise ValueError(f"clip_mode must be one of {CLIP_MODES}, got {clip_mode!r}")
        dist = torch.distributed
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            raise RuntimeError("FusedStep is single-process: under DDP every rank would step with "
                               "its own gradient, before the reducer averages them")
        self.opt = optimizer
        self.clip = float(clip or 0.0)
        self.clip_mode = clip_mode if self.clip > 0 else "none"
        self._subs = getattr(optimizer, "optimizers", [optimizer])
        mine = [p for o in self._subs for g in o.param_groups for p in g["params"]
                if p.requires_grad]
        ids = {id(p) for p in mine}
        order = [p for p in params if id(p) in ids] if params is not None else []
        seen = {id(p) for p in order}
        self.params = order + [p for p in mine if id(p) not in seen]
        for p in self.params:
            other = getattr(p, "_bantam_fused_step", None)
            other = other() if other is not None else None
            if other is not None and other is not self and other.attached:
                raise RuntimeError("a parameter already has an attached FusedStep: call "
                                   "remove() on it first (two hooks would step it twice)")
        self._handles = [p.register_post_accumulate_grad_hook(self._hook) for p in self.params]
        for p in self.params:
            p._bantam_fused_step = weakref.ref(self)   # deepcopy-safe marker
        self._mode = None          # None: hooks are inert (gradients accumulate as usual)
        self._where, self._done, self._norms = {}, set(), {}
        self._coef = self._total = None
        self._pending = self._fallback = False
        self.two_pass = False      # the last step ran a second backward (clip_mode "global")
        self.stats = {"steps": 0, "global_over_clip": 0, "params_clipped": 0,
                      "two_pass_steps": 0, "fallback_steps": 0, "max_norm": 0.0}

    @property
    def attached(self):
        return bool(self._handles)

    def remove(self):
        """Remove the hooks; the optimizer is then used with opt.step() as before."""
        for h in self._handles:
            h.remove()
        self._handles = []

    # -------------------------------------------------------------- the step
    def _locate(self):
        """{id(param): (sub-optimizer, group index)}, rebuilt every step: load_state_dict
        replaces the group dicts, and the hook must read the live lr."""
        self._where = {id(p): (o, gi) for o in self._subs
                       for gi, g in enumerate(o.param_groups) for p in g["params"]}

    @torch.no_grad()
    def _hook(self, p):
        if self._mode is None:
            return
        if id(p) in self._done:
            raise RuntimeError(
                "FusedStep: a parameter received a gradient after its fused step in the same "
                "backward (it is used in two autograd graphs, e.g. reentrant activation "
                "checkpointing); use non-reentrant checkpointing or the normal step")
        self._done.add(id(p))
        if self._mode == "norm":
            self._norms[id(p)] = (p.grad.device, p.grad.dtype, _norm(p.grad))
            p.grad = None
            return
        self._step(p)

    def _step(self, p):
        g = p.grad
        if self.clip_mode == "param":
            n = _norm(g)
            self._norms[id(p)] = (g.device, g.dtype, n)
            _scale_(g, _clip_coef(self.clip, n))
        elif self._coef is not None:
            _scale_(g, self._coef)
        o, gi = self._where[id(p)]
        if isinstance(o, _ChunkedOptimizer):
            o.step(only=p)
        else:                                    # a torch optimizer: one-parameter view
            groups = o.param_groups
            o.param_groups = [{**groups[gi], "params": [p]}]
            try:
                o.step()
            finally:
                o.param_groups = groups
        p.grad = None

    def backward(self, loss, last=True, scaler=None):
        """loss.backward() with the optimizer step fused in (last=False: a micro-batch
        before the last one; its gradients accumulate and nothing steps)."""
        if scaler is not None:
            raise RuntimeError("FusedStep does not support a GradScaler (fp16): an overflow is "
                               "only known after backward, when parameters have stepped")
        if not last:
            self._pending = True
            loss.backward()
            return
        self._locate()
        self._done, self._norms, self._coef, self._total = set(), {}, None, None
        self.two_pass = False
        if self.clip_mode == "global":
            if self._pending or any(p.grad is not None for p in self.params):
                self._fallback = True            # accumulated gradients: clip + step as usual
                loss.backward()
                return
            self._mode = "norm"
            try:
                loss.backward(retain_graph=True)
            finally:
                self._mode = None
            if any(p.grad is not None for p in self.params):
                raise RuntimeError("FusedStep: a gradient appeared outside the hooks in the "
                                   "norm pass")
            self._total = total_norm([self._norms[id(p)] for p in self.params
                                      if id(p) in self._norms])
            if self._total is not None:
                self._coef = _clip_coef(self.clip, self._total)
            self._done, self.two_pass = set(), True
            self.stats["two_pass_steps"] += 1
        self._mode = "step"
        try:
            loss.backward()
        finally:
            self._mode = None

    @torch.no_grad()
    def finish(self):
        """End the optimizer step: step any parameter whose gradient the last backward did
        not reach (a gradient from an earlier micro-batch only) and return the global
        pre-clip gradient norm (a 0-dim tensor; None with clip_mode "none")."""
        per = None
        if self._fallback or (self._pending and self.clip_mode == "global"):
            norm = torch.nn.utils.clip_grad_norm_(self.params, self.clip)
            self.opt.step()
            for p in self.params:
                p.grad = None
            self.stats["fallback_steps"] += 1
        else:
            left = [p for p in self.params if p.grad is not None]
            if left:
                self._locate()
                for p in left:
                    self._step(p)
            norm = self._total
            if self.clip_mode == "param":
                per = [self._norms[id(p)] for p in self.params if id(p) in self._norms]
                norm = total_norm(per)
        self._pending = self._fallback = False
        self._norms, self._coef, self._total = {}, None, None
        self.stats["steps"] += 1
        if norm is not None:
            v = float(norm)
            self.stats["max_norm"] = max(self.stats["max_norm"], v)
            self.stats["global_over_clip"] += int(v + 1e-6 > self.clip)
            if per:
                n = torch.stack([x.float().to(norm.device) for _, _, x in per])
                self.stats["params_clipped"] += int((n + 1e-6 > self.clip).sum())
        return norm
