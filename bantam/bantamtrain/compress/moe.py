"""Mixture-of-experts layers: calibrated quantization, expert paging, cache-aware routing.

transformers (5.x) stores the routed experts of every MoE family the same way: an
`...Experts` module with two 3-D parameters, gate_up_proj (E, 2I, H) and down_proj
(E, H, I), called as experts(hidden, top_k_index, top_k_weights), next to a router that
returns (logits, top_k_weights, top_k_index). This module works on that layout (Mixtral,
Qwen-MoE, DeepSeek-V2/V3, GLM-MoE, Granite-MoE, OLMoE, LFM2-MoE, Phi-MoE).

    QExperts          the quantized replacement: one pair of QLinear layers per expert
    calibrate_experts per-expert GPTQ against the tokens actually routed to each expert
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


def is_experts(m):
    """A transformers `...Experts` module in the common 3-D layout."""
    g, d = getattr(m, "gate_up_proj", None), getattr(m, "down_proj", None)
    return (isinstance(g, torch.Tensor) and isinstance(d, torch.Tensor) and g.dim() == 3
            and d.dim() == 3 and hasattr(m, "act_fn"))


def find_experts(module, prefix=""):
    return {(f"{prefix}.{n}" if prefix and n else n or prefix): m
            for n, m in module.named_modules() if is_experts(m)}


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
        E, I2, H = mod.gate_up_proj.shape
        self.mode, self.E, self.H, self.I = mode, E, H, I2 // 2
        self.shared = Hessian(H)
        self.count = torch.zeros(E, dtype=torch.long)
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
        n_all = max(self.shared.n, 1)
        if self.mode != "full" or e not in self.gu:
            return self.shared.H / n_all
        n = int(self.count[e])
        shrink = self.H if shrink is None else shrink
        w = n / (n + shrink)
        return w * self.gu[e].H / max(n, 1) + (1 - w) * self.shared.H / n_all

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
        st = stats[name]

        def forward(hidden_states, top_k_index, top_k_weights):
            st.shared.add(hidden_states)
            out = torch.zeros_like(hidden_states)
            for e, tok, pos in _routed(top_k_index, mod.num_experts):
                x = hidden_states[tok]
                gate, up = F.linear(x, mod.gate_up_proj[e]).chunk(2, dim=-1)
                h = mod.act_fn(gate) * up
                st.add(e, x, h)
                y = F.linear(h, mod.down_proj[e]) * top_k_weights[tok, pos, None]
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


@torch.no_grad()
def quantize_experts(mod, name, stats, k, spec):
    """GPTQ every expert of `mod` in place (fake quantization of the 3-D parameters);
    returns state entries named '<name>.items.<e>.gate_up' / '.down'."""
    entries = {}
    for e in range(mod.num_experts):
        for part, W3, H in (("gate_up", mod.gate_up_proj, stats.gate_up_hessian(e)),
                            ("down", mod.down_proj, stats.down_hessian(e))):
            W = W3.data[e].float()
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
            res.update(bits=KNAME[k], block=block, lr_a=None, lr_b=None, tokens=int(stats.count[e]))
            W3.data[e].copy_(wq.to(W3.dtype))
            entries[f"{name}.items.{e}.{part}"] = res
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

    def nbytes(self):
        return self.gate_up.nbytes() + self.down.nbytes()


class QExperts(nn.Module):
    """Quantized stand-in for a transformers `...Experts` module. With a Pager attached,
    an expert's codes are loaded when a token is routed to it and may be evicted later."""

    def __init__(self, num_experts, H, I, act_fn, bits, blocks, dtype=torch.float32):
        super().__init__()
        self.num_experts, self.hidden_dim, self.intermediate_dim = num_experts, H, I
        self.act_fn = act_fn
        self.items = nn.ModuleList(QExpert(H, I, bits, blocks, dtype) for _ in range(num_experts))
        self.pager, self.layer = None, None

    @classmethod
    def like(cls, mod, bits, blocks):
        E, I2, H = mod.gate_up_proj.shape
        return cls(E, H, I2 // 2, mod.act_fn, bits, blocks, mod.gate_up_proj.dtype)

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
        for e, tok, pos in routed:
            if self.pager is not None:
                self.pager.touch((self.layer, e), tokens=tok.numel())
            ex = self.items[e]
            x = hidden_states[tok]
            gate, up = ex.gate_up(x).chunk(2, dim=-1)
            y = ex.down(self.act_fn(gate) * up) * top_k_weights[tok, pos, None]
            out.index_add_(0, tok, y.to(out.dtype))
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
