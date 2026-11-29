"""Mixture-of-experts layers: calibrated quantization, expert paging, cache-aware routing.

transformers (5.x) stores the routed experts of every MoE family the same way: an
`...Experts` module with two 3-D parameters, gate_up_proj (E, 2I, H) and down_proj
(E, H, I), called as experts(hidden, top_k_index, top_k_weights), next to a router that
returns (logits, top_k_weights, top_k_index). This module works on that layout (Mixtral,
Qwen-MoE, DeepSeek-V2/V3/V4, GLM-MoE, Granite-MoE, OLMoE, Phi-MoE, MiniMax, Hunyuan, ...)
and on gpt-oss's (transposed matrices, per-expert biases, its own gate); see LAYOUTS.

    QExperts          the quantized replacement: one pair of QLinear layers per expert
    quantize_experts  per-expert GPTQ against the tokens actually routed to each expert
    LazyExperts       the same, one expert in memory at a time: the experts of a block are
                      read from the source checkpoint one by one, quantized and written
                      out, so a block whose experts do not fit in RAM can be compressed
    Pager             LRU cache with a byte budget: experts are read from a compressed
                      directory when a token is routed to them and dropped when memory is
                      needed, so a model whose experts do not fit still runs
    CacheAwareRouter  optional: prefer experts that are already in memory when the router
                      is nearly indifferent (Skliar et al. 2024, "Mixture of Cache-
                      Conditional Experts", https://arxiv.org/abs/2412.00099)

Per token a MoE touches only top_k of its E experts per layer, which is what makes
paging possible; how often the next token's experts are already resident decides the
speed, and that is measured (Pager.stats), not assumed.
"""
import collections

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import qweights as Q
from .gptq import Hessian, fit_codebook, gptq, out_error

KNAME = {2: "c2", 3: "c3", 4: "c4"}


class _Standard:
    """transformers' common layout: gate_up_proj (E, 2I, H) and down_proj (E, H, I) applied
    as F.linear, hidden activation act_fn(gate) * up with gate / up the two halves."""
    biases = {}

    def __init__(self, mod):
        self.mod = mod
        self.E, i2, self.H = mod.gate_up_proj.shape
        self.I = i2 // 2

    @staticmethod
    def matches(m):
        g, d = getattr(m, "gate_up_proj", None), getattr(m, "down_proj", None)
        return (isinstance(g, torch.Tensor) and isinstance(d, torch.Tensor) and g.dim() == 3
                and d.dim() == 3 and hasattr(m, "act_fn") and g.shape[2] == d.shape[1]
                and g.shape[1] == 2 * d.shape[2])

    def orient(self, t):
        """A slice of the 3-D parameter <-> the (out, in) matrix F.linear applies."""
        return t

    def hidden_fn(self):
        return None                                    # QExperts' default: act_fn(gate) * up


class _GptOss:
    """gpt-oss: gate_up_proj (E, H, 2I) and down_proj (E, I, H) applied as x @ W, a bias
    per expert for both, gate / up interleaved and a clamped SwiGLU (the module's own
    _apply_gate)."""
    biases = {"gate_up": "gate_up_proj_bias", "down": "down_proj_bias"}

    def __init__(self, mod):
        self.mod = mod
        self.E, self.H, i2 = mod.gate_up_proj.shape
        self.I = i2 // 2

    @staticmethod
    def matches(m):
        g, d = getattr(m, "gate_up_proj", None), getattr(m, "down_proj", None)
        return (isinstance(g, torch.Tensor) and isinstance(d, torch.Tensor) and g.dim() == 3
                and d.dim() == 3 and hasattr(m, "_apply_gate") and hasattr(m, "gate_up_proj_bias")
                and g.shape[1] == d.shape[2] and g.shape[2] == 2 * d.shape[1])

    def orient(self, t):
        return t.t()

    def hidden_fn(self):
        cls, consts = type(self.mod), _Consts(alpha=self.mod.alpha, limit=self.mod.limit)
        return lambda z: cls._apply_gate(consts, z)    # the library's code, without the module


class _Consts:
    def __init__(self, **kw):
        self.__dict__.update(kw)


LAYOUTS = (_Standard, _GptOss)


def layout(m):
    """The layout adapter of a routed-experts module, or None."""
    for cls in LAYOUTS:
        if cls.matches(m):
            return cls(m)
    return None


def is_experts(m):
    """A transformers `...Experts` module in a layout this module understands."""
    return not isinstance(m, (QExperts, LazyExperts)) and layout(m) is not None


def find_experts(module, prefix=""):
    return {(f"{prefix}.{n}" if prefix and n else n or prefix): m
            for n, m in module.named_modules() if is_experts(m)}


def _hidden(lay):
    fn = lay.hidden_fn()
    if fn is not None:
        return fn
    act = lay.mod.act_fn
    return lambda z: (lambda gate, up: act(gate) * up)(*z.chunk(2, dim=-1))


def _bias(lay, part, e):
    name = lay.biases.get(part)
    return None if name is None else getattr(lay.mod, name).data[e]


def _routed(top_k_index, num_experts):
    """[(expert, token_idx, top_k_pos)] for the experts that received tokens."""
    out = []
    for e in torch.unique(top_k_index).tolist():
        if e >= num_experts:
            continue
        token_idx, pos = torch.where(top_k_index == e)
        out.append((e, token_idx, pos))
    return out


# ------------------------------------------------------------------ calibration
class ExpertStats:
    """Input statistics of every expert of one Experts module over the calibration set:
    a Hessian for gate_up_proj (the tokens routed to the expert) and one for down_proj
    (its hidden activations). mode "shared" keeps a single gate_up Hessian for the layer
    (all tokens) and only the diagonal for down_proj: memory for very large layers."""

    def __init__(self, mod, mode="full"):
        lay = layout(mod)
        self.mode, self.E, self.H, self.I = mode, lay.E, lay.H, lay.I
        self.shared = Hessian(self.H)
        self.count = torch.zeros(self.E, dtype=torch.long)
        self.gu = {} if mode == "full" else None
        self.dn = {}

    def add(self, e, x, h):
        self.count[e] += x.shape[0]
        if self.mode == "full":
            self.gu.setdefault(e, Hessian(self.H)).add(x)
            self.dn.setdefault(e, Hessian(self.I)).add(h)
        else:
            d = self.dn.get(e)
            hh = (h.float() ** 2).sum(0).double()
            self.dn[e] = hh if d is None else d + hh

    def gate_up_hessian(self, e, shrink=None):
        """Per-expert Hessian shrunk toward the layer's shared one: with n routed tokens
        the weight of the expert's own statistics is n / (n + shrink)."""
        own = self.gu[e].H if (self.mode == "full" and e in self.gu) else None
        return shrunk_hessian(own, int(self.count[e]), self.shared.H, self.shared.n, self.H, shrink)

    def down_hessian(self, e):
        d = self.dn.get(e)
        if d is None:
            return None
        if self.mode == "full":
            return d.H / max(d.n, 1)
        return torch.diag(d / max(int(self.count[e]), 1))


def collect_expert_stats(block, calls, experts, mode="full"):
    """Run the calls through the block with every Experts module instrumented."""
    stats = {name: ExpertStats(m, mode) for name, m in experts.items()}
    saved = {}

    def make(name, mod):
        st, lay = stats[name], layout(mod)
        hidden = _hidden(lay)

        def forward(hidden_states, top_k_index, top_k_weights):
            st.shared.add(hidden_states)
            out = torch.zeros_like(hidden_states)
            for e, tok, pos in _routed(top_k_index, lay.E):
                x = hidden_states[tok]
                h = hidden(F.linear(x, lay.orient(mod.gate_up_proj[e]), _bias(lay, "gate_up", e)))
                st.add(e, x, h)
                y = F.linear(h, lay.orient(mod.down_proj[e]), _bias(lay, "down", e)) * top_k_weights[tok, pos, None]
                out.index_add_(0, tok, y.to(out.dtype))
            return out
        return forward

    for name, mod in experts.items():
        saved[name] = mod.forward
        mod.forward = make(name, mod)
    try:
        with torch.no_grad():
            for a, kw in calls:
                block(*a, **kw)
    finally:
        for name, mod in experts.items():
            mod.forward = saved[name]
    return stats


def shrunk_hessian(own, n, shared, n_all, dim, shrink=None):
    """Per-expert Hessian (sum `own` over n routed tokens) shrunk toward the layer's
    shared one (sum `shared` over n_all tokens): the expert's own statistics get the
    weight n / (n + shrink), shrink = the input width by default."""
    if own is None or n <= 0:
        return shared / max(n_all, 1)
    shrink = dim if shrink is None else shrink
    w = n / (n + shrink)
    return w * own / max(n, 1) + (1 - w) * shared / max(n_all, 1)


@torch.no_grad()
def quantize_matrix(W, H, k, spec, tokens=0):
    """One expert matrix (out, in) -> (state entry, dequantized weight). H None: no
    calibration token reached the expert, so it is rounded with fitted scales."""
    W = W.float()
    block = Q._pick_block(W.shape[1], spec.block, KNAME[k])
    if H is None or spec.method == "rtn":
        cb = fit_codebook(W, k, block) if spec.fit_cb else None
        q, s, pad, cb = Q.quantize_codebook(W, k, block, cb=cb)
        wq = Q.dequantize_rows(q, s, pad, KNAME[k], block, cb=cb)
        res = {"q": q, "s": s, "cb": cb, "pad": pad, "err": None if H is None else out_error(W, wq, H)}
    else:
        hd = torch.diagonal(H).float().clamp_min(0)
        cb = fit_codebook(W, k, block, weight=hd) if spec.fit_cb else None
        res = gptq(W, H, k, block, cb=cb, percdamp=spec.percdamp,
                   compensate=spec.method == "gptq", order=spec.order)
        wq = res.pop("wq")
    res.update(bits=KNAME[k], block=block, lr_a=None, lr_b=None, tokens=int(tokens))
    return res, wq


@torch.no_grad()
def quantize_experts(mod, name, stats, k, spec):
    """GPTQ every expert of `mod` in place (fake quantization of the 3-D parameters);
    returns state entries named '<name>.items.<e>.gate_up' / '.down'."""
    entries, lay = {}, layout(mod)
    for e in range(lay.E):
        for part, W3, H in (("gate_up", mod.gate_up_proj, stats.gate_up_hessian(e)),
                            ("down", mod.down_proj, stats.down_hessian(e))):
            res, wq = quantize_matrix(lay.orient(W3.data[e]), H, k, spec, tokens=int(stats.count[e]))
            W3.data[e].copy_(lay.orient(wq).to(W3.dtype))
            entries[f"{name}.items.{e}.{part}"] = res
    return entries


# ------------------------------------------------------------------ one expert at a time
class LazyExperts(nn.Module):
    """Stands in for an `...Experts` module while its block is compressed, when the
    experts of one block are too large to hold: fetch(e) reads the float weights of one
    expert (gate_up (2I, H), down (H, I)) from the source checkpoint.

    mode "zero":   returns zeros (the block's other layers are calibrated: no layer of a
                   block reads the routed experts' output, it goes to the residual stream)
    mode "record": also keeps every call's (hidden states, expert indices, weights)
    mode "replay": returns the outputs quantize_lazy_experts computed for those calls"""

    def __init__(self, mod, fetch):
        super().__init__()
        lay = layout(mod)
        self.num_experts, self.hidden_dim, self.intermediate_dim = lay.E, lay.H, lay.I
        object.__setattr__(self, "lay", lay)           # not a submodule: its big tensors are meta
        object.__setattr__(self, "fetch", fetch)
        for name in lay.biases.values():               # per-expert biases are small: kept
            self.register_parameter(name, getattr(mod, name))
        self.mode, self.records, self.outputs, self._at = "zero", [], [], 0

    def record(self):
        self.mode, self.records, self.outputs, self._at = "record", [], [], 0

    def clear(self):
        self.mode, self.records, self.outputs, self._at = "zero", [], [], 0

    def forward(self, hidden_states, top_k_index, top_k_weights):
        if self.mode == "replay":
            out = self.outputs[self._at % len(self.outputs)]
            self._at += 1
            return out.to(hidden_states.dtype)
        if self.mode == "record":
            self.records.append((hidden_states.detach(), top_k_index.detach(), top_k_weights.detach()))
        return torch.zeros_like(hidden_states)


@torch.no_grad()
def quantize_lazy_experts(lazy, name, k, spec, sink=None):
    """Quantize the experts behind `lazy` one at a time against its recorded calls: the
    same statistics as ExpertStats "full" (a Hessian per expert from the tokens routed to
    it, shrunk toward the layer's), with one expert's weights and Hessians in memory.
    Afterwards `lazy` replays the quantized experts' outputs for those calls.

    sink(entries): called per expert with its two state entries (codes, scales,
    codebook), which are then dropped; without it the entries are returned whole."""
    recs, lay = lazy.records, lazy.lay
    E, H, I = lazy.num_experts, lazy.hidden_dim, lazy.intermediate_dim
    hidden = _hidden(lay)
    shared = Hessian(H)
    for x, _, _ in recs:
        shared.add(x)
    routed = [{e: (tok, pos) for e, tok, pos in _routed(idx, E)} for _, idx, _ in recs]
    outs = [torch.zeros_like(x) for x, _, _ in recs]
    entries = {}
    for e in range(E):
        gate_up, down = (lay.orient(w).float() for w in lazy.fetch(e))
        bg, bd = _bias(lay, "gate_up", e), _bias(lay, "down", e)
        hg, hd, n = Hessian(H), Hessian(I), 0
        for (x, _, _), r in zip(recs, routed):
            if e in r:
                xe = x[r[e][0]]
                hg.add(xe)
                hd.add(hidden(F.linear(xe.float(), gate_up, bg)))
                n += xe.shape[0]
        res_g, wq_g = quantize_matrix(gate_up, shrunk_hessian(hg.H if n else None, n, shared.H, shared.n, H),
                                      k, spec, tokens=n)
        res_d, wq_d = quantize_matrix(down, hd.H / n if n else None, k, spec, tokens=n)
        del gate_up, down, hg, hd
        for c, ((x, _, w), r) in enumerate(zip(recs, routed)):
            if e in r:
                tok, pos = r[e]
                y = F.linear(hidden(F.linear(x[tok].float(), wq_g, bg)), wq_d, bd) * w[tok, pos, None]
                outs[c].index_add_(0, tok, y.to(outs[c].dtype))
        ent = {f"{name}.items.{e}.gate_up": res_g, f"{name}.items.{e}.down": res_d}
        if sink is not None:
            ent = sink(ent) or {}
        entries.update(ent)
    lazy.outputs, lazy.mode, lazy._at, lazy.records = outs, "replay", 0, []
    return entries


# ------------------------------------------------------------------ quantized experts
class _Shell:
    def __init__(self, out_f, in_f, dtype):
        self.weight = torch.empty(out_f, in_f, dtype=dtype, device="meta")
        self.bias = None


class QExpert(nn.Module):
    """One expert: gate_up (H -> 2I) and down (I -> H) as quantized linears."""

    def __init__(self, H, I, bits, blocks, dtype):
        super().__init__()
        self.gate_up = Q.QLinear(_Shell(2 * I, H, dtype), bits[0], blocks[0])
        self.down = Q.QLinear(_Shell(H, I, dtype), bits[1], blocks[1])
        # "all-linear" LoRA leaves routed experts alone, as it does on the float model (whose
        # experts are 3-D parameters, not linear modules); name them in the targets to adapt them
        self.gate_up.routed_expert = self.down.routed_expert = True

    def nbytes(self):
        return self.gate_up.nbytes() + self.down.nbytes()


class QExperts(nn.Module):
    """Quantized stand-in for a transformers `...Experts` module. With a Pager attached,
    an expert's codes are loaded when a token is routed to it and may be evicted later.
    hidden: the family's map from the gate_up output to the expert's hidden activation
    (default act_fn(gate) * up); biases: per-expert bias parameters under the original
    module's names, for the layouts that have them."""

    def __init__(self, num_experts, H, I, act_fn, bits, blocks, dtype=torch.float32, hidden=None, biases=None):
        super().__init__()
        self.num_experts, self.hidden_dim, self.intermediate_dim = num_experts, H, I
        self.act_fn = act_fn
        object.__setattr__(self, "hidden", hidden or (lambda z: (lambda g, u: self.act_fn(g) * u)(*z.chunk(2, dim=-1))))
        self.items = nn.ModuleList(QExpert(H, I, bits, blocks, dtype) for _ in range(num_experts))
        self.bias_names = dict(biases or {})
        for part, name in self.bias_names.items():
            self.register_parameter(name, nn.Parameter(
                torch.empty(num_experts, 2 * I if part == "gate_up" else H, dtype=dtype, device="meta"),
                requires_grad=False))
        self.pager, self.layer = None, None

    @classmethod
    def like(cls, mod, bits, blocks):
        lay = layout(mod)
        qe = cls(lay.E, lay.H, lay.I, getattr(mod, "act_fn", None), bits, blocks, mod.gate_up_proj.dtype,
                 hidden=lay.hidden_fn(), biases=lay.biases)
        for name in lay.biases.values():               # float biases move over as they are
            p = getattr(mod, name)
            if not p.is_meta:
                qe._parameters[name] = nn.Parameter(p.data, requires_grad=False)
        return qe

    def resident(self):
        """Bool (E,) mask of the experts whose codes are in memory."""
        if self.pager is None:
            return torch.ones(self.num_experts, dtype=torch.bool)
        return self.pager.resident_mask(self.layer, self.num_experts)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        routed = _routed(top_k_index, self.num_experts)
        if self.pager is not None:                    # resident experts first: no thrashing
            res = self.resident()
            routed.sort(key=lambda t: not bool(res[t[0]]))
        bg = getattr(self, self.bias_names["gate_up"]) if "gate_up" in self.bias_names else None
        bd = getattr(self, self.bias_names["down"]) if "down" in self.bias_names else None
        for e, tok, pos in routed:
            if self.pager is not None:
                self.pager.touch((self.layer, e), tokens=tok.numel())
            ex = self.items[e]
            z = ex.gate_up(hidden_states[tok])
            if bg is not None:
                z = z + bg[e]
            y = ex.down(self.hidden(z))
            if bd is not None:
                y = y + bd[e]
            out.index_add_(0, tok, (y * top_k_weights[tok, pos, None]).to(out.dtype))
        return out


# ------------------------------------------------------------------ paging
class Pager:
    """LRU cache of expert codes under a byte budget.

    register(uid, modules, load): uid = (layer, expert); modules are the QLinear layers of
    one expert, load() returns {buffer name: tensor} for them (read from disk). touch(uid)
    makes the expert resident and evicts the least recently used experts OF THE SAME LAYER
    beyond that layer's share of the budget (budget / number of layers). A layer's experts
    are used once per forward pass, one layer after the other, so a queue shared by all
    layers would let the last layers push out everything the first layers need next.
    Counters in .stats: touches, hits, misses, bytes_read, evictions, tokens."""

    def __init__(self, budget_bytes, device="cpu"):
        self.budget, self.device = int(budget_bytes), device
        self.units = {}                       # uid -> (modules, nbytes, load)
        self.lru = collections.defaultdict(collections.OrderedDict)   # layer -> resident uids
        self.used = collections.Counter()     # layer -> resident bytes
        self.stats = collections.Counter()
        self.dense = set()
        self.trace = None                     # optional list of touched uids (experiments)

    def register(self, uid, modules, nbytes, load, dense=False):
        """dense: keep a dequantized copy of the unit's weights while it is resident."""
        self.units[uid] = (modules, int(nbytes), load)
        self.lru[uid[0]]                       # the layer exists (for the per-layer share)
        if dense:
            self.dense.add(uid)

    @property
    def layer_budget(self):
        return self.budget / max(len(self.lru), 1)

    @property
    def resident_bytes(self):
        return sum(self.used.values())

    def is_resident(self, uid):
        return uid in self.lru[uid[0]]

    def resident_mask(self, layer, n):
        m = torch.zeros(n, dtype=torch.bool)
        ids = [u[1] for u in self.lru.get(layer, ())]
        if ids:
            m[ids] = True
        return m

    def _evict(self, layer, keep):
        q = self.lru[layer]
        while self.used[layer] > self.layer_budget and len(q) > 1:
            uid = next(iter(q))
            if uid == keep:
                q.move_to_end(uid)
                continue
            q.pop(uid)
            modules, nbytes, _ = self.units[uid]
            for m in modules.values():
                m._dense = None
                for name in ("q", "s", "lr_a", "lr_b"):
                    t = m._buffers.get(name)
                    if t is not None and not t.is_meta:
                        m._buffers[name] = torch.empty(t.shape, dtype=t.dtype, device="meta")
            self.used[layer] -= nbytes
            self.stats["evictions"] += 1

    def touch(self, uid, tokens=0):
        self.stats["touches"] += 1
        self.stats["tokens"] += tokens
        if self.trace is not None:
            self.trace.append(uid)
        q = self.lru[uid[0]]
        if uid in q:
            q.move_to_end(uid)
            self.stats["hits"] += 1
            return True
        modules, nbytes, load = self.units[uid]
        tensors = load()
        for key, t in tensors.items():
            mname, bname = key.rsplit(".", 1)
            modules[mname]._buffers[bname] = t.to(self.device)
        if uid in self.dense:
            for m in modules.values():
                m.set_dense(True)
        q[uid] = True
        self.used[uid[0]] += nbytes
        self.stats["misses"] += 1
        self.stats["bytes_read"] += nbytes
        self._evict(uid[0], uid)
        return False

    def summary(self):
        s = {k: self.stats.get(k, 0) for k in ("touches", "hits", "misses", "bytes_read", "evictions", "tokens")}
        s.update(hit_rate=s["hits"] / max(s["touches"], 1), resident_bytes=self.resident_bytes,
                 budget_bytes=self.budget, resident_experts=sum(len(q) for q in self.lru.values()),
                 experts=len(self.units), layers=len(self.lru))
        return s


# ------------------------------------------------------------------ cache-aware routing
def _weights_for(router, logits, idx):
    """The family's mixing weights for a given choice of experts."""
    name = type(router).__name__.lower()
    if hasattr(router, "e_score_correction_bias") or "topkrouter" in name and "deepseek" in name:
        w = logits.sigmoid().gather(1, idx)
        if getattr(router, "norm_topk_prob", False):
            w = w / (w.sum(-1, keepdim=True) + 1e-20)
        return w * getattr(router, "routed_scaling_factor", 1.0)
    if "granite" in name:                     # softmax over the chosen logits
        return torch.softmax(logits.gather(1, idx), dim=-1)
    p = torch.softmax(logits.float(), dim=-1).gather(1, idx)   # Mixtral / Qwen / OLMoE
    return p / p.sum(-1, keepdim=True)


def router_attr(parent):
    """Name of the router child of an MoE block (`gate`, `router`, ...), or None."""
    for name, child in parent.named_children():
        cls = type(child).__name__.lower()
        if "router" in cls or "gating" in cls:
            return name
    return None


class CacheAwareRouter(nn.Module):
    """Wraps a router: experts already in memory get `bias` added to their selection
    score (the logit; for sigmoid routers the sigmoid score plus the router's correction
    bias) for the top-k choice only; the mixing weights of the chosen experts follow the
    router's own rule on the unbiased logits. bias 0 is exactly the original router.
    Expert groups (DeepSeek's n_group > 1) are not enforced on the biased choice."""

    def __init__(self, router, experts, bias=0.0):
        super().__init__()
        self.router, self.bias = router, float(bias)
        object.__setattr__(self, "experts", experts)

    def forward(self, hidden_states):
        logits, weights, idx = self.router(hidden_states)
        if self.bias <= 0 or self.experts.pager is None:
            return logits, weights, idx
        res = self.experts.resident().to(logits.device)
        base = logits.float()
        corr = getattr(self.router, "e_score_correction_bias", None)
        if corr is not None:                      # DeepSeek-V3 style: sigmoid scores + correction
            base = base.sigmoid() + corr
        choice = (base + self.bias * res).topk(idx.shape[-1], dim=-1).indices
        return logits, _weights_for(self.router, logits, choice).type_as(weights), choice
