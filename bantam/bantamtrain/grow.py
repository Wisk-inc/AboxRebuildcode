"""Progressive depth growth (model stacking) for ZoomGPT.

The first part of the FLOP budget trains only the bottom blocks of the model;
then the trained blocks are copied ("stacked") into the deeper ones and
training continues at full depth. A shallow step costs fewer FLOPs, so the run
sees more tokens for the same budget. `--grow 3:0.25,6:0.75` runs blocks 0-2 for
the first 25% of the budget, then block j of the 6-block model starts as a copy
of block j mod 3 (0 1 2 | 0 1 2): G_stack of Du et al. (2024), the progressive
stacking of Gong et al. (2019).

The model always holds all of its blocks. ZoomGPT.depth is how many of them
forward() runs; the idle ones get no gradient, no optimizer state, no weight
decay and no FLOPs. So the optimizer, checkpoints and resume never change
shape: a checkpoint stores the depth in its progress record and the growth
happens at the same step after a resume.

Choices at the growth step (see docs/METHOD.md, "Progressive depth growth"):
  init  copy  new blocks are exact copies (G_stack; not function-preserving)
        zero  copies with the attention and MLP output projections zeroed:
              each new block starts as the identity, so the grown model computes
              exactly what the shallow one did (copying_zeroL in Bu, 2025)
  state keep  the old parameters keep their optimizer state, the new ones start
              empty (MSG, Yao et al. 2023)
        copy  each new parameter gets a copy of its source's state
        reset every parameter's state is cleared (Gong et al. 2019; the G_stack code
              starts a new optimizer)
The learning rate follows the run's schedule, a function of the budget fraction,
so it continues across the growth step unchanged (Gong et al.; Bu, 2025).
"""
import copy
import math
import numbers
from contextlib import contextmanager

import torch

INITS = ("copy", "zero")
STATES = ("keep", "copy", "reset")
TRAIN_BEFORE, TRAIN_AFTER = 25, 50    # train losses logged around a growth step


class GrowSchedule:
    """Piecewise-constant depth as a function of compute spent: [(depth, fraction)],
    depths strictly increasing, fractions >= 0 summing to 1 (like ZoomSchedule)."""

    def __init__(self, stages):
        stages = [tuple(s) for s in stages]
        if not stages:
            raise ValueError("grow schedule has no stages")
        for L, f in stages:
            if not isinstance(L, numbers.Integral) or isinstance(L, bool) or L < 1:
                raise ValueError(f"grow schedule: depth must be an int >= 1, got {L!r}")
            if not (isinstance(f, numbers.Real) and math.isfinite(f) and f >= 0):
                raise ValueError(f"grow schedule: fraction for depth {L} must be >= 0, got {f!r}")
        if any(b <= a for (a, _), (b, _) in zip(stages, stages[1:])):
            raise ValueError(f"grow schedule: depths must increase, got {[L for L, _ in stages]}")
        total = sum(f for _, f in stages)
        if abs(total - 1.0) >= 1e-6:
            raise ValueError(f"grow schedule: stage fractions sum to {total}, not 1")
        if stages[-1][1] <= 0:
            raise ValueError("grow schedule: the last (full) depth needs a fraction > 0")
        self.stages = stages

    @property
    def final(self):
        return self.stages[-1][0]

    def depth_at(self, frac):
        """Depth of the stage holding budget fraction frac (stages of zero share are skipped)."""
        acc = 0.0
        for L, f in self.stages:
            if frac < acc + f - 1e-12:
                return L
            acc += f
        return self.final

    @staticmethod
    def parse(spec):
        """'3:0.25,6:0.75' -> GrowSchedule."""
        stages = []
        for part in str(spec).split(","):
            part = part.strip()
            if not part:
                continue
            L, colon, f = part.partition(":")
            try:
                Lf = float(L)
                if not Lf.is_integer() or not colon:
                    raise ValueError
                stages.append((int(Lf), float(f)))
            except ValueError:
                raise ValueError(f"grow schedule {spec!r}: bad stage {part!r} "
                                 "(expected depth:fraction, e.g. 3:0.25)") from None
        return GrowSchedule(stages)

    def __repr__(self):
        return ",".join(f"{L}:{f:g}" for L, f in self.stages)


def stack_map(src, dst):
    """Source block of each of dst blocks grown from src: the src blocks repeated end to
    end (G_stack), plus the top dst mod src of them once more when dst is not a multiple
    (Du et al. find stacking the top or middle better than the bottom). Blocks < src map
    to themselves."""
    if not 1 <= src <= dst:
        raise ValueError(f"cannot grow {src} blocks into {dst}")
    reps, rest = divmod(dst, src)
    return list(range(src)) * reps + list(range(src - rest, src))


def _sub_optimizers(opt):
    return getattr(opt, "optimizers", [opt])


def _owner(opt):
    """{id(param): the (sub-)optimizer that updates it}."""
    return {id(p): o for o in _sub_optimizers(opt) for g in o.param_groups for p in g["params"]}


@torch.no_grad()
def grow(model, opt=None, depth=None, init="copy", state="keep"):
    """Grow model (a ZoomGPT running model.depth blocks) to `depth` blocks in place
    (default: all of them) and fix up opt's state; returns the stack_map used."""
    if init not in INITS or state not in STATES:
        raise ValueError(f"grow: init must be one of {INITS}, state one of {STATES}")
    src = model.depth
    depth = len(model.blocks) if depth is None else int(depth)
    if not src <= depth <= len(model.blocks):
        raise ValueError(f"grow: cannot go from depth {src} to {depth} "
                         f"(the model has {len(model.blocks)} blocks)")
    smap = stack_map(src, depth)
    owner = _owner(opt) if opt is not None else {}
    for j in range(src, depth):
        a, b = model.blocks[smap[j]], model.blocks[j]
        for (na, pa), (nb, pb) in zip(a.named_parameters(), b.named_parameters()):
            assert na == nb
            pb.copy_(pa)
            o = owner.get(id(pb))
            if o is None:
                continue
            o.state.pop(pb, None)          # idle blocks have none; a stale entry would leak
            if state == "copy" and pa in o.state:
                o.state[pb] = copy.deepcopy(o.state[pa])
        if init == "zero":                 # each new block starts as the identity
            b.proj.weight.zero_()
            b.fc_out.weight.zero_()
    if state == "reset" and opt is not None:
        for o in _sub_optimizers(opt):
            o.state.clear()
    model.depth = depth
    return smap


@contextmanager
def idle_frozen(model):
    """Mark the idle blocks' parameters requires_grad=False for the duration of the `with`
    (e.g. to count one optimizer step at the current depth: optimizer_flops skips frozen
    parameters)."""
    idle = [p for b in model.blocks[model.depth:] for p in b.parameters() if p.requires_grad]
    for p in idle:
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p in idle:
            p.requires_grad_(True)


class Grower:
    """--grow in `bantam pretrain`: sets the depth by budget fraction and logs each growth
    step in log["grow"]: the eval loss right before and right after it (eval_fn, before
    any update) and the train losses of the TRAIN_BEFORE steps before and TRAIN_AFTER
    after it, then the eval loss again. Its state lives in the log (saved in checkpoints)."""

    def __init__(self, spec, model, opt, log, eval_fn, init="copy", state="keep"):
        self.sched = spec if isinstance(spec, GrowSchedule) else GrowSchedule.parse(spec)
        if self.sched.final != len(model.blocks):
            raise ValueError(f"--grow {self.sched}: the last depth must be the model's "
                             f"{len(model.blocks)} layers")
        if init not in INITS or state not in STATES:
            raise ValueError(f"grow: init must be one of {INITS}, state one of {STATES}")
        self.model, self.opt, self.eval_fn = model, opt, eval_fn
        self.init, self.state = init, state
        self.log = log.setdefault("grow", {"schedule": repr(self.sched), "init": init,
                                           "state": state, "events": [], "recent_train": []})

    def start(self, depth=None):
        """Depth at the start of a run, or the checkpoint's (progress["depth"]) on resume."""
        self.model.depth = self.sched.depth_at(0.0) if depth is None else int(depth)

    def opt_flops(self, count):
        """count(opt) (FLOPs of one optimizer step) over the running blocks only."""
        with idle_frozen(self.model):
            return count(self.opt)

    def maybe_grow(self, frac, step, extra=None):
        """Grow if the schedule's depth at frac is deeper than the model's; True if it did."""
        target = self.sched.depth_at(frac)
        if target <= self.model.depth:
            return False
        before = self.eval_fn()
        src = self.model.depth
        smap = grow(self.model, self.opt, target, self.init, self.state)
        ev = {"step": step, "frac": frac, "from": src, "to": target, "map": smap,
              "val_before": before, "val_after": self.eval_fn(),
              "train_before": list(self.log["recent_train"]), "train_after": [],
              **(extra or {})}
        self.log["events"].append(ev)
        if before is not None:                 # eval_fn gives None on non-main DDP ranks
            print(f"  grow {src} -> {target} blocks at step {step} (frac={frac:.3f}): "
                  f"val {before:.4f} -> {ev['val_after']:.4f}", flush=True)
        return True

    def record(self, step, loss):
        """Train loss of the step just taken (after a growth: its first TRAIN_AFTER steps)."""
        g = self.log
        ev = g["events"][-1] if g["events"] else None
        if ev is not None and len(ev["train_after"]) < TRAIN_AFTER:
            ev["train_after"].append(loss)
            if len(ev["train_after"]) == TRAIN_AFTER:
                ev["val_after_window"] = self.eval_fn()
                ev["val_after_window_step"] = step
        if "recent_train" in g:
            g["recent_train"] = (g["recent_train"] + [loss])[-TRAIN_BEFORE:]
            if self.model.depth == self.sched.final:     # no growth left: drop the buffer
                del g["recent_train"]
