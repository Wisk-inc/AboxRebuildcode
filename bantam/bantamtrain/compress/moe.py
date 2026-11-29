"""Mixture-of-experts layers: calibrated quantization, expert paging, cache-aware routing.

transformers (5.x) stores the routed experts of every MoE family the same way: an
`...Experts` module with two 3-D parameters, gate_up_proj (E, 2I, H) and down_proj
(E, H, I), called as experts(hidden, top_k_index, top_k_weights), next to a router that
returns (logits, top_k_weights, top_k_index). This module works on that layout (Mixtral,
Qwen-MoE, DeepSeek-V2/V3/V4, GLM-MoE, Granite-MoE, OLMoE, Phi-MoE, MiniMax, Hunyuan, ...)
and on its variants (matrices stored transposed, per-expert biases, a gate function of
the module's own, experts without a gate, the dense calling convention): see Layout.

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
import inspect

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import qweights as Q
from .gptq import Hessian, fit_codebook, gptq, out_error

KNAME = {2: "c2", 3: "c3", 4: "c4"}


class Layout:
    """How a family stores and applies its routed experts, read off the module:

    first, second  names of its two 3-D parameters: gate_up_proj / down_proj, or
                   up_proj / down_proj for experts without a gate (Nemotron-H)
    transposed     applied as x @ W, stored (E, in, out), instead of F.linear's (E, out, in)
                   (gpt-oss, Aria, Llama 4)
    gated          the first matrix produces gate and up (2 I outputs); the hidden
                   activation is act_fn(gate) * up, or the module's own _apply_gate
                   (gpt-oss, MiniMax-M3: clamped SwiGLU), or act_fn(up) without a gate
    biases         {"gate_up": name, "down": name}: per-expert bias parameters (gpt-oss)
    dense          called as experts(x) with x (E * N, H): every expert gets its own copy
                   of the tokens, scaled by its routing score, zero where it was not
                   chosen (Llama 4), instead of experts(hidden, top_k_index, top_k_weights)
    E, H, I, M     experts, input width, expert width, outputs of the first matrix"""

    def __init__(self, mod, first, transposed, gated):
        self.mod, self.first, self.second = mod, first, "down_proj"
        self.transposed, self.gated = transposed, gated
        f = getattr(mod, first)
        self.E = f.shape[0]
        self.H, self.M = (f.shape[1], f.shape[2]) if transposed else (f.shape[2], f.shape[1])
        self.I = self.M // 2 if gated else self.M
        self.biases = {part: name for part, name in (("gate_up", first + "_bias"), ("down", "down_proj_bias"))
                       if isinstance(getattr(mod, name, None), torch.Tensor)}
        self.dense = _positional(mod) == 1             # forward(self, hidden_states)

    @classmethod
    def of(cls, m):
        """The layout of a routed-experts module, or None when `m` is not one."""
        if not (hasattr(m, "act_fn") or hasattr(m, "_apply_gate")):
            return None
        if _positional(m) not in (1, 3):               # experts(x) or experts(x, indices, weights)
            return None
        s = getattr(m, "down_proj", None)
        for first in ("gate_up_proj", "up_proj"):
            f = getattr(m, first, None)
            if not (isinstance(f, torch.Tensor) and isinstance(s, torch.Tensor) and f.dim() == 3
                    and s.dim() == 3 and f.shape[0] == s.shape[0]):
                continue
            if first == "up_proj" and hasattr(m, "gate_proj"):
                continue                               # a gate of its own: not the ungated layout
            k = 2 if first == "gate_up_proj" else 1
            if f.shape[2] == s.shape[1] and f.shape[1] == k * s.shape[2]:
                return cls(m, first, False, k == 2)
            if k == 2 and f.shape[1] == s.shape[2] and f.shape[2] == k * s.shape[1]:
                return cls(m, first, True, True)       # (without a gate the shapes cannot tell)
        return None

    def orient(self, t):
        """A slice of a 3-D parameter <-> the (out, in) matrix F.linear applies."""
        return t.t() if self.transposed else t

    def hidden_fn(self):
        """z (the first matrix's output) -> the expert's hidden activation."""
        m = self.mod
        if not self.gated:                             # (a module may inherit an _apply_gate it never calls)
            return m.act_fn
        if hasattr(m, "_apply_gate"):                  # the library's code, without the module
            cls = type(m)
            consts = _Consts(**{k: v for k, v in vars(m).items() if isinstance(v, (int, float, bool, type(None)))})
            if hasattr(m, "act_fn"):                   # an activation, not a weight
                consts.act_fn = m.act_fn
            return lambda z: cls._apply_gate(consts, z)
        act = m.act_fn
        return lambda z: (lambda gate, up: act(gate) * up)(*z.chunk(2, dim=-1))

    def routes(self, *args):
        return expert_routes(self.E, self.dense, args)


def _positional(m):
    """Number of positional arguments of the module's forward, not counting self."""
    return sum(1 for q in inspect.signature(type(m).forward).parameters.values()
               if q.kind in (q.POSITIONAL_ONLY, q.POSITIONAL_OR_KEYWORD)) - 1


class _Consts:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def layout(m):
    """The Layout of a routed-experts module, or None."""
    return None if isinstance(m, (QExperts, LazyExperts)) else Layout.of(m)


def is_experts(m):
    """A transformers `...Experts` module in a layout this module understands."""
    return layout(m) is not None


def find_experts(module, prefix=""):
    return {(f"{prefix}.{n}" if prefix and n else n or prefix): m
            for n, m in module.named_modules() if is_experts(m)}


def expert_routes(E, dense, args):
    """One call to an experts module -> (hidden (N, H), [(expert, token rows, weights)]).
    weights: (n, 1) mixing weights of those tokens, or None when the inputs arrive
    already scaled (the dense convention)."""
    if dense:
        x = args[0]
        n = x.shape[0] // E
        live = (x.reshape(E, n, -1) != 0).any(-1)
        return x, [(e, e * n + torch.where(live[e])[0], None) for e in range(E) if bool(live[e].any())]
    x, idx, w = args[:3]
    return x, [(e, tok, w[tok, pos, None]) for e, tok, pos in _routed(idx, E)]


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
        hidden = lay.hidden_fn()
        first, second = getattr(mod, lay.first), getattr(mod, lay.second)

        def forward(*args):
            x, routes = lay.routes(*args)
            st.shared.add(x[torch.cat([tok for _, tok, _ in routes])] if lay.dense and routes else x)
            out = torch.zeros_like(x)
            for e, tok, wt in routes:
                xe = x[tok]
                h = hidden(F.linear(xe, lay.orient(first[e]), _bias(lay, "gate_up", e)))
                st.add(e, xe, h)
                y = F.linear(h, lay.orient(second[e]), _bias(lay, "down", e))
                out.index_add_(0, tok, (y if wt is None else y * wt).to(out.dtype))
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
    res.update(bits=KNAME[k], block=block, lr_a=None, lr_b=None, tokens=int(tokens), shape=list(W.shape))
    return res, wq


@torch.no_grad()
def quantize_experts(mod, name, stats, k, spec):
    """GPTQ every expert of `mod` in place (fake quantization of the 3-D parameters);
    returns state entries named '<name>.items.<e>.gate_up' / '.down'."""
    entries, lay = {}, layout(mod)
    for e in range(lay.E):
        for part, W3, H in (("gate_up", getattr(mod, lay.first), stats.gate_up_hessian(e)),
                            ("down", getattr(mod, lay.second), stats.down_hessian(e))):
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

    def forward(self, *args):
        hidden_states = args[0]
        if self.mode == "replay":
            out = self.outputs[self._at % len(self.outputs)]
            self._at += 1
            return out.to(hidden_states.dtype)
        if self.mode == "record":
            self.records.append(tuple(a.detach() for a in args[:3]))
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
    hidden = lay.hidden_fn()
    shared = Hessian(H)
    calls = []                                         # per call: (hidden, {expert: (rows, weights)})
    for rec in recs:
        x, routes = lay.routes(*rec)
        shared.add(x[torch.cat([tok for _, tok, _ in routes])] if lay.dense and routes else x)
        calls.append((x, {e: (tok, wt) for e, tok, wt in routes}))
    outs = [torch.zeros_like(x) for x, _ in calls]
    entries = {}
    for e in range(E):
        gate_up, down = (lay.orient(w).float().to(shared.H.device) for w in lazy.fetch(e))
        bg, bd = _bias(lay, "gate_up", e), _bias(lay, "down", e)
        hg, hd, n = Hessian(H), Hessian(I), 0
        for x, r in calls:
            if e in r:
                xe = x[r[e][0]]
                hg.add(xe)
                hd.add(hidden(F.linear(xe.float(), gate_up, bg)))
                n += xe.shape[0]
        res_g, wq_g = quantize_matrix(gate_up, shrunk_hessian(hg.H if n else None, n, shared.H, shared.n, H),
                                      k, spec, tokens=n)
        res_d, wq_d = quantize_matrix(down, hd.H / n if n else None, k, spec, tokens=n)
        del gate_up, down, hg, hd
        for c, (x, r) in enumerate(calls):
            if e in r:
                tok, wt = r[e]
                y = F.linear(hidden(F.linear(x[tok].float(), wq_g, bg)), wq_d, bd)
                outs[c].index_add_(0, tok, (y if wt is None else y * wt).to(outs[c].dtype))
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
    """One expert: its first matrix (H -> M: gate and up, or up alone) and down (I -> H)
    as quantized linears, under the names gate_up and down."""

    def __init__(self, H, I, bits, blocks, dtype, mid=None):
        super().__init__()
        self.gate_up = Q.QLinear(_Shell(2 * I if mid is None else mid, H, dtype), bits[0], blocks[0])
        self.down = Q.QLinear(_Shell(H, I, dtype), bits[1], blocks[1])
        # "all-linear" LoRA leaves routed experts alone, as it does on the float model (whose
        # experts are 3-D parameters, not linear modules); name them in the targets to adapt them
        self.gate_up.routed_expert = self.down.routed_expert = True

    def nbytes(self):
        return self.gate_up.nbytes() + self.down.nbytes()


class QExperts(nn.Module):
    """Quantized stand-in for a transformers `...Experts` module. With a Pager attached,
    an expert's codes are loaded when a token is routed to it and may be evicted later.
    hidden: the family's map from the first matrix's output to the expert's hidden
    activation (default act_fn(gate) * up); biases: per-expert bias parameters under the
    original module's names; mid: outputs of the first matrix (2 I with a gate); dense:
    the calling convention (see Layout)."""

    def __init__(self, num_experts, H, I, act_fn, bits, blocks, dtype=torch.float32, hidden=None, biases=None,
                 mid=None, dense=False):
        super().__init__()
        self.num_experts, self.hidden_dim, self.intermediate_dim = num_experts, H, I
        self.act_fn, self.dense = act_fn, dense
        mid = 2 * I if mid is None else mid
        object.__setattr__(self, "hidden", hidden or (lambda z: (lambda g, u: self.act_fn(g) * u)(*z.chunk(2, dim=-1))))
        self.items = nn.ModuleList(QExpert(H, I, bits, blocks, dtype, mid) for _ in range(num_experts))
        self.bias_names = dict(biases or {})
        for part, name in self.bias_names.items():
            self.register_parameter(name, nn.Parameter(
                torch.empty(num_experts, mid if part == "gate_up" else H, dtype=dtype, device="meta"),
                requires_grad=False))
        self.pager, self.layer = None, None

    @classmethod
    def like(cls, mod, bits, blocks):
        lay = layout(mod)
        qe = cls(lay.E, lay.H, lay.I, getattr(mod, "act_fn", None), bits, blocks, getattr(mod, lay.first).dtype,
                 hidden=lay.hidden_fn(), biases=lay.biases, mid=lay.M, dense=lay.dense)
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

    def forward(self, *args):
        hidden_states, routes = expert_routes(self.num_experts, self.dense, args)
        out = torch.zeros_like(hidden_states)
        if self.pager is not None:                    # resident experts first: no thrashing
            res = self.resident()
            routes.sort(key=lambda t: not bool(res[t[0]]))
        bg = getattr(self, self.bias_names["gate_up"]) if "gate_up" in self.bias_names else None
        bd = getattr(self, self.bias_names["down"]) if "down" in self.bias_names else None
        for e, tok, wt in routes:
            if self.pager is not None:
                self.pager.touch((self.layer, e), tokens=tok.numel())
            ex = self.items[e]
            z = ex.gate_up(hidden_states[tok])
            if bg is not None:
                z = z + bg[e]
            y = ex.down(self.hidden(z))
            if bd is not None:
                y = y + bd[e]
            out.index_add_(0, tok, (y if wt is None else y * wt).to(out.dtype))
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
