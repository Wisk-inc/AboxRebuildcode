"""Block-by-block calibrated quantization of a Hugging Face causal LM.

The decoder blocks are processed in order. For each one, the calibration batches run
through it to collect the input statistics of its linear layers (gptq.Hessian), every
layer is quantized against them (gptq.gptq), and the block's outputs are recomputed with
the quantized weights, so the next block is calibrated on the inputs it will really see.
Only one block has to be in memory at a time: `compress` takes `load_block` /
`drop_block` callbacks for models that do not fit (see store.stream_compress).

    spec = Spec(bits=3, rules=[(r"\\.experts\\.", 2)])     # experts 2-bit, the rest 3-bit
    state = compress(model, batches, spec)                 # float weights replaced in place
    realize(model, state)                                  # swap in the packed QLinear layers

`state` maps each quantized module's full name to its codes, scales, codebook and optional
low-rank correction. Until `realize`, the float modules hold the dequantized weights
("fake quantization"), which is the fast way to evaluate.

The sequential scheme and the block-input capture follow GPTQ (Frantar et al. 2022);
quantizing against the outputs of the already-quantized prefix is its standard practice.
"""
import re
import time
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from ..qweights import CB_BITS, QBase, QLinear, is_conv1d, quantize_codebook, dequantize_rows, _pick_block
from .gptq import Hessian, fit_codebook, gptq, lowrank_correction, out_error
from .moe import QExperts, collect_expert_stats, find_experts, quantize_experts

KNAME = {2: "c2", 3: "c3", 4: "c4"}


@dataclass
class Spec:
    """bits: code width (2, 3 or 4) for the linear layers inside the decoder blocks.
    rules: [(regex on the module's full name, bits or None)], first match wins (None keeps
    the layer in float). method: "gptq", "aware" (error-weighted scales, no feedback) or
    "rtn". rank: low-rank correction rank (0 = off). recover: block distillation steps.
    expert_stats: "full" (a Hessian per expert) or "shared" (one per MoE layer plus
    per-expert diagonals: far less memory for layers with hundreds of experts)."""
    bits: int = 4
    block: int = 128
    method: str = "gptq"
    percdamp: float = 0.01
    fit_cb: bool = True
    rank: int = 0
    order: str = "natural"
    expert_stats: str = "full"
    recover: int = 0
    recover_lr: float = 1e-3
    min_numel: int = 4096
    rules: list = field(default_factory=list)

    def bits_for(self, name):
        for pat, b in self.rules:
            if re.search(pat, name):
                return b
        return self.bits


class _Stop(Exception):
    pass


class _Catcher(nn.Module):
    """Stands in for the first block: records its call and stops the forward."""

    def __init__(self, blk, store):
        super().__init__()
        self.blk, self.store = blk, store

    def forward(self, *args, **kwargs):
        self.store.append((args, kwargs))
        raise _Stop

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("blk"), name)


def find_blocks(model):
    """(name, nn.ModuleList) of the decoder blocks: the list of same-class modules that
    holds the most parameters."""
    best = None
    for name, m in model.named_modules():
        if isinstance(m, nn.ModuleList) and len(m) >= 2 and len({type(c) for c in m}) == 1:
            n = sum(p.numel() for p in m.parameters())
            if best is None or n > best[0]:
                best = (n, name, m)
    if best is None:
        raise ValueError("no list of decoder blocks found in the model")
    return best[1], best[2]


@torch.no_grad()
def capture_inputs(model, batches, blocks):
    """Run the model on each batch of input ids up to its first block; return the list of
    (args, kwargs) the block was called with (hidden states first)."""
    calls = []
    first = blocks[0]
    blocks[0] = _Catcher(first, calls)
    try:
        for ids in batches:
            try:
                model(input_ids=ids, use_cache=False)
            except _Stop:
                pass
    finally:
        blocks[0] = first
    return calls


def _hidden(out):
    return out[0] if isinstance(out, (tuple, list)) else out


@torch.no_grad()
def run_block(block, calls):
    """The block's output hidden states for every recorded call."""
    return [_hidden(block(*a, **kw)) for a, kw in calls]


def with_hidden(calls, hidden):
    return [((h,) + a[1:], kw) for (a, kw), h in zip(calls, hidden)]


def block_targets(block, prefix, spec):
    """{full name: module} of the block's quantizable layers (nn.Linear / Conv1D)."""
    out = {}
    for name, m in block.named_modules():
        if isinstance(m, QBase):
            continue
        if (isinstance(m, nn.Linear) or is_conv1d(m)) and m.weight.numel() >= spec.min_numel:
            full = f"{prefix}.{name}"
            if spec.bits_for(full) is not None:
                out[full] = m
    return out


@torch.no_grad()
def collect_hessians(block, calls, targets):
    """One pass of the calls through the block -> {name: Hessian}. Layers fed the same
    tensor (q/k/v projections, gate/up) share one accumulator."""
    hess, alias, live = {}, {}, {}

    def hook(name):
        def fn(mod, inp, out):
            x = inp[0]
            key = id(x)
            if name in alias:
                return
            if name not in hess:                      # first batch: find shared inputs
                if key in live:
                    alias[name] = live[key][0]
                    return
                hess[name] = Hessian(x.shape[-1])
            if key not in live:
                live[key] = (name, x)                 # holding x keeps its id unique
            hess[name].add(x)
        return fn

    handles = [m.register_forward_hook(hook(n)) for n, m in targets.items()]
    try:
        for a, kw in calls:
            block(*a, **kw)
            live.clear()
    finally:
        for h in handles:
            h.remove()
    return {n: hess[alias.get(n, n)] for n in targets if alias.get(n, n) in hess}


def _weight(m):
    return m.weight.data.t() if is_conv1d(m) else m.weight.data


def _set_weight(m, w):
    m.weight.data.copy_((w.t() if is_conv1d(m) else w).to(m.weight.dtype))


@torch.no_grad()
def quantize_layer(m, H, k, spec):
    """Quantize one layer in place (fake quantization) and return its state entry."""
    W = _weight(m).float()
    block = _pick_block(W.shape[1], spec.block, KNAME[k])
    if spec.method == "rtn" or H is None:
        cb = fit_codebook(W, k, block) if spec.fit_cb else None
        q, s, pad, cb = quantize_codebook(W, k, block, cb=cb)
        wq = dequantize_rows(q, s, pad, KNAME[k], block, cb=cb)
        res = {"q": q, "s": s, "cb": cb, "pad": pad, "wq": wq,
               "err": out_error(W, wq, H) if H is not None else None}
    else:
        hd = torch.diagonal(H).float().clamp_min(0)
        cb = fit_codebook(W, k, block, weight=hd) if spec.fit_cb else None
        res = gptq(W, H, k, block, cb=cb, percdamp=spec.percdamp,
                   compensate=spec.method == "gptq", order=spec.order)
    res.update(bits=KNAME[k], block=block, lr_a=None, lr_b=None)
    wq = res.pop("wq")
    if spec.rank and H is not None:
        A, B = lowrank_correction(W, wq, H, spec.rank, spec.percdamp)
        res["lr_a"], res["lr_b"] = A.half(), B.half()
        wq = wq + res["lr_a"].float() @ res["lr_b"].float()
        res["err"] = out_error(W, wq, H)
    _set_weight(m, wq)
    return res


def say(msg):
    print(msg, flush=True)


def compress(model, batches, spec, log=say, load_block=None, drop_block=None, recover_fn=None,
             after_capture=None):
    """Quantize every decoder block of `model` in place against the calibration batches
    (a list of (B, T) input-id tensors). Returns the state dict described in the module
    docstring. load_block(i, block) / drop_block(i, block, entries) let a caller keep one
    block in memory; after_capture() runs once the first block's inputs are recorded (the
    embeddings are not needed after that); recover_fn(block, entries, q_calls, fp_out,
    spec) is the optional distillation step (bantamtrain.compress.recover.recover_block)."""
    bname, blocks = find_blocks(model)
    was_training = model.training
    model.eval()
    if load_block is not None:
        load_block(0, blocks[0])
    calls = capture_inputs(model, batches, blocks)
    if after_capture is not None:
        after_capture()
    need_fp = bool(spec.recover)
    fp_calls = calls if need_fp else None
    state, t0 = {}, time.time()
    for i, blk in enumerate(blocks):
        if load_block is not None and i > 0:
            load_block(i, blk)
        prefix = f"{bname}.{i}"
        targets = block_targets(blk, prefix, spec)
        fp_out = run_block(blk, fp_calls) if need_fp else None      # the float teacher
        hess = collect_hessians(blk, calls, targets) if spec.method != "rtn" else {}
        entries = {}
        for name, m in targets.items():
            h = hess.get(name)
            entries[name] = quantize_layer(m, h.H if h is not None else None,
                                           spec.bits_for(name), spec)
            entries[name]["conv1d"] = is_conv1d(m)
        del hess
        # routed experts (3-D parameters): statistics per expert, after the block's linear
        # layers are quantized, so the experts see the inputs they will really get
        experts = {n: m for n, m in find_experts(blk, prefix).items() if spec.bits_for(n) is not None}
        if experts:
            stats = collect_expert_stats(blk, calls, experts, spec.expert_stats)
            for name, m in experts.items():
                entries.update(quantize_experts(m, name, stats[name], spec.bits_for(name), spec))
            del stats
        if spec.recover and recover_fn is not None:
            recover_fn(blk, {n: (targets[n], entries[n]) for n in targets}, calls, fp_out, spec)
        out = run_block(blk, calls)
        if need_fp:
            err = sum(float(((o - f) ** 2).sum()) for o, f in zip(out, fp_out)) / max(
                sum(float((f ** 2).sum()) for f in fp_out), 1e-30)
            fp_calls = with_hidden(fp_calls, fp_out)
        else:
            err = None
        calls = with_hidden(calls, out)
        state.update(entries)
        errs = [e["err"] for e in entries.values() if e["err"] is not None]
        if log:
            log(f"  block {i + 1}/{len(blocks)}: {len(entries)} layers, mean layer err "
                f"{sum(errs) / max(len(errs), 1):.4f}"
                + (f", block output err {err:.4f}" if err is not None else "")
                + f"  [{time.time() - t0:.0f}s]")
        if drop_block is not None:
            drop_block(i, blk, entries)
    model.train(was_training)
    return state


def _named(model, name):
    mod = model
    parts = name.split(".")
    for p in parts[:-1]:
        mod = getattr(mod, p)
    return mod, parts[-1]


class _Shell:
    """What QLinear.__init__ needs from a layer, without its float weight."""

    def __init__(self, m):
        w = m.weight
        shape = tuple(w.shape[::-1]) if is_conv1d(m) else tuple(w.shape)
        self.weight = torch.empty(shape, dtype=w.dtype, device="meta")
        self.bias = getattr(m, "bias", None)


@torch.no_grad()
def realize(model, state):
    """Replace every module in `state` by a QLinear holding its packed codes (and every
    quantized Experts module by a moe.QExperts)."""
    groups = {}
    for name in state:
        if ".items." in name:
            groups.setdefault(name.split(".items.")[0], []).append(name)
    for ename, names in groups.items():
        parent, attr = _named(model, ename)
        mod = getattr(parent, attr)
        if isinstance(mod, QExperts):
            continue
        e0 = state[f"{ename}.items.0.gate_up"], state[f"{ename}.items.0.down"]
        qe = QExperts.like(mod, (e0[0]["bits"], e0[1]["bits"]), (e0[0]["block"], e0[1]["block"]))
        for i, ex in enumerate(qe.items):
            for part in ("gate_up", "down"):
                e = state[f"{ename}.items.{i}.{part}"]
                getattr(ex, part).set_codes(e["q"], e["s"], e["cb"])
        setattr(parent, attr, qe)
    for name, e in state.items():
        if ".items." in name:
            continue
        parent, attr = _named(model, name)
        m = getattr(parent, attr)
        if isinstance(m, QBase):
            continue
        q = QLinear(_Shell(m), e["bits"], e["block"])
        q._from_conv1d = bool(e.get("conv1d"))
        q.set_codes(e["q"], e["s"], e["cb"])
        if e.get("lr_a") is not None:
            q.set_lowrank(e["lr_a"], e["lr_b"])
        setattr(parent, attr, q)
    return model


def state_bits(state):
    """(stored bits, weights) over the quantized layers: codes, scales, codebooks and
    low-rank factors."""
    bits = n = 0
    for e in state.values():
        for key in ("q", "s", "cb", "lr_a", "lr_b"):
            t = e.get(key)
            if t is not None:
                bits += t.numel() * t.element_size() * 8
        k = CB_BITS[e["bits"]]
        n += e["s"].shape[0] * (e["s"].shape[1] * e["block"] - e["pad"])
        del k
    return bits, n
