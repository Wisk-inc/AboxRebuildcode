"""Compressed saved activations: keep what autograd saves for backward in 8 or 4 bits.

    from bantamtrain.actmem import enable
    am = enable(model, bits=8)      # ZoomGPT or a Hugging Face causal LM (LoRA / QLoRA or not)
    ...train as usual...
    am.describe()                   # settings + bytes packed so far

At long sequences training memory is dominated by the tensors autograd keeps for
backward (the input of every matmul, the MLP pre-activation, ...). Through
torch.autograd.graph.saved_tensors_hooks each of them is replaced by a compressed
copy when it is saved and decompressed when backward reads it (ActNN, Chen et al.
2021; GACT, Liu et al. 2022). The forward pass and the loss are exact; backward sees
rounded activations, so the gradient is approximate.

Regions (scope "mlp_attn", the default): the MLP of every block (its input, the hidden
pre-activation and the activation output) and the inputs of the attention projections
(ZoomGPT qkv/proj; HF q/k/v/o or c_attn/c_proj, LoRA-wrapped or not). Norms, rotary
embedding, the attention kernel's own saved q/k/v/output/logsumexp, the residual
stream, embeddings and the output head / loss stay exact: errors there feed the
activation gradient of every earlier layer, or the softmax of the loss. Inside a region
only token-major floating tensors are packed (leading dims those of the region's input,
or (tokens, features) when flattened) with >= min_numel elements; parameter and buffer
storages, weight casts (autocast, LoRA A/B), per-token scalars (last dim 1, e.g. the
norms' rstd), masks and indices are kept as they are. Scope "block" (experimental) makes
each whole transformer block one region, so the norms' saved inputs (the residual stream,
an fp32 copy of it in HF Llama-style norms) are packed as well; the attention kernel's
tensors are head-major (B, H, T, .) and still fail the token-major test.

Format: blocks of `block` consecutive elements (along the last dim when it is a multiple
of block), each with a bf16 minimum and step; the minimum is rounded down and the step
up, so no value clips. codes = round((x - min) / step) in [0, 2^bits - 1], 4-bit codes
two per byte. block 64: 8-bit = 1.0625 B/element (3.8x below fp32, 1.9x below bf16),
4-bit = 0.5625 B/element (7.1x / 3.6x). stochastic=True rounds a code up with
probability equal to its fractional part (unbiased, as in ActNN), drawing from a private
generator so the global RNG stream (dropout, sampling) is unchanged; default on for
bits < 8. A tensor saved twice (the shared input of q/k/v) is packed once: packs are
cached by (storage, view, version) while that storage is alive. A packed tensor whose
storage is still alive when the model's forward returns is held exactly elsewhere (the
attention output: SDPA saves it and the output projection reads a view of it); its pack
is then dropped for a view of that storage (stats["shared"]). "The model's forward" is
also its decoder's (model.model), which finetune's chunked loss calls on its own.

offload=True moves what the regions save (packed, or raw with bits=0) of a CUDA model to
pinned CPU memory and back in backward, like torch.autograd.graph.save_on_cpu limited to
the regions; for a CPU model it does nothing.

Not combined with activation checkpointing or torch.compile (the CLIs refuse both).
"""
import inspect
import math
import weakref

import torch
import torch.nn as nn
from torch.autograd.graph import saved_tensors_hooks

BITS = (0, 4, 8)
BLOCK = 64
MIN_NUMEL = 1024
MLP_NAMES = ("mlp", "feed_forward", "ffn")
ATTN_KEYS = ("attn", "attention")
_ALWAYS = "always_call" in inspect.signature(nn.Module.register_forward_hook).parameters


# ----------------------------------------------------------------------------- codes
class Packed:
    """A compressed tensor: uint8 codes (n_blocks, block or block/2), bf16 min and step.
    raw: the exact tensor instead, once ActMem found its storage held by someone else."""
    __slots__ = ("q", "lo", "step", "shape", "dtype", "bits", "device", "raw", "__weakref__")

    def __init__(self, q, lo, step, shape, dtype, bits, device):
        self.q, self.lo, self.step = q, lo, step
        self.shape, self.dtype, self.bits, self.device = shape, dtype, bits, device
        self.raw = None

    def nbytes(self):
        """Bytes this pack holds (0 once it refers to a storage held elsewhere)."""
        if self.raw is not None:
            return 0
        return sum(t.numel() * t.element_size() for t in (self.q, self.lo, self.step))

    def use_raw(self, t):
        self.raw, self.q, self.lo, self.step = t, None, None, None

    def to(self, device, pin=False, non_blocking=False):
        """Codes and scales moved to `device` (pinned when pin), in place; returns self."""
        for k in ("q", "lo", "step"):
            t = getattr(self, k)
            if pin:
                c = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
                c.copy_(t)
            else:
                c = t.to(device, non_blocking=non_blocking)
            setattr(self, k, c)
        return self


def _bf16_round(x, up):
    """The nearest bf16 >= x (up) or <= x, elementwise (x fp32)."""
    y = x.to(torch.bfloat16)
    bad = y.float() < x if up else y.float() > x
    return torch.where(bad, torch.nextafter(y, torch.full_like(y, math.inf if up else -math.inf)), y)


def quantize(x, bits=8, block=BLOCK, stochastic=False, generator=None):
    """Float tensor -> Packed (min/step per block of `block` elements, codes in `bits`)."""
    if bits not in (4, 8) or block < 2 or block % 2:
        raise ValueError(f"quantize: bits must be 4 or 8 and block even, got {bits}, {block}")
    flat = x.detach().reshape(-1).float()
    pad = (-flat.numel()) % block
    if pad:                                   # zeros only widen the last block's range
        flat = torch.cat([flat, flat.new_zeros(pad)])
    b = flat.view(-1, block)
    qmax = (1 << bits) - 1
    lo = _bf16_round(b.amin(1), up=False)
    lof = lo.float()
    step = _bf16_round((b.amax(1) - lof) / qmax, up=True)
    t = (b - lof[:, None]).div_(step.float().clamp_min(1e-30)[:, None])
    if stochastic:
        t.add_(torch.rand(t.shape, generator=generator, device=t.device)).floor_()
    else:
        t.round_()
    q = t.clamp_(0, qmax).to(torch.uint8)
    if bits == 4:
        q = q[:, 0::2] | (q[:, 1::2] << 4)
    return Packed(q, lo, step, tuple(x.shape), x.dtype, bits, x.device)


def dequantize(p):
    """Packed -> tensor of the original shape, dtype and device."""
    if p.raw is not None:
        return p.raw
    q, lo, step = (t.to(p.device, non_blocking=True) for t in (p.q, p.lo, p.step))
    if p.bits == 4:
        q = torch.stack([q & 15, q >> 4], -1).view(q.shape[0], -1)
    x = torch.addcmul(lo.float()[:, None], q.float(), step.float()[:, None])
    return x.view(-1)[:math.prod(p.shape)].view(p.shape).to(p.dtype)


def bytes_per_element(bits, block=BLOCK):
    """Packed bytes per activation element (codes + bf16 min and step per block)."""
    return bits / 8 + 4 / block


class _Raw:
    """An uncompressed saved tensor offloaded to (pinned) CPU memory."""
    __slots__ = ("t", "device", "shared", "__weakref__")

    def __init__(self, t, device):
        self.t, self.device, self.shared = t, device, False

    def nbytes(self):
        return 0 if self.shared else self.t.numel() * self.t.element_size()

    def use_raw(self, t):
        self.t, self.shared = t, True


# ----------------------------------------------------------------------------- hooks
class _Span:
    """Saved-tensor hooks active from `first`'s forward pre-hook to `last`'s forward hook."""

    def __init__(self, am, wshapes=frozenset()):
        self.am, self.ctx, self.wshapes = am, None, wshapes

    def enter(self, mod, args, kwargs):
        if self.ctx is None and torch.is_grad_enabled():
            x = next((a for a in list(args) + list(kwargs.values()) if torch.is_tensor(a)), None)
            self.ctx = self.am.hooks(None if x is None else tuple(x.shape[:-1]), self.wshapes)
            self.ctx.__enter__()
            self.am._open.append(self)

    def exit(self, *_):
        if self.ctx is not None:
            self.ctx.__exit__(None, None, None)
            self.ctx = None
            if self in self.am._open:
                self.am._open.remove(self)


class ActMem:
    """Packs the tensors saved for backward inside the regions of one model (see the module
    docstring). bits: 8, 4, or 0 (no compression: offload only). stats counts per save."""

    def __init__(self, bits=8, block=BLOCK, offload=False, stochastic=None, min_numel=MIN_NUMEL,
                 seed=0):
        if bits not in BITS:
            raise ValueError(f"act bits must be one of {BITS}, got {bits}")
        if block < 2 or block % 2:
            raise ValueError(f"act block must be even and >= 2, got {block}")
        self.bits, self.block, self.offload = int(bits), int(block), bool(offload)
        self.stochastic = (self.bits < 8) if stochastic is None else bool(stochastic)
        self.min_numel, self.seed, self.scope = int(min_numel), int(seed), "mlp_attn"
        self.on_save = None          # optional callback(t, packed or None) for measurements
        self.handles, self.n_regions = [], 0
        self._skip, self._kept, self._cache, self._gens, self._open = set(), {}, {}, {}, []
        self._live, self._owner = [], None
        self.stats = dict(forwards=0, packed=0, dedup=0, raw_bytes=0, packed_bytes=0, kept=0,
                          kept_bytes=0, shared=0)

    def __deepcopy__(self, memo):
        # copy.deepcopy(model) (the bf16 eval copy) shares the hooks' state: it only runs
        # under no_grad, where nothing is saved
        return self

    # -- packing
    def hooks(self, lead, wshapes=frozenset()):
        """saved_tensors_hooks for a region whose input has leading dims `lead`; wshapes: the
        shapes (and transposes) of the region's weight matrices."""
        n = math.prod(lead) if lead else None
        return saved_tensors_hooks(lambda t: self.pack(t, lead, n, wshapes), self.unpack)

    def _wanted(self, t, lead, n, wshapes=frozenset()):
        if lead is None or not t.is_floating_point() or t.numel() < max(self.min_numel, 1):
            return False
        if t.untyped_storage().data_ptr() in self._skip:      # parameters / buffers
            return False
        if t.shape[-1] < 2:                                    # per-token scalars (rstd)
            return False
        k = len(lead)
        if not ((t.dim() > k and tuple(t.shape[:k]) == lead) or (t.dim() == 2 and t.shape[0] == n)):
            return False
        if t.dim() == 2 and tuple(t.shape) in wshapes:
            # a weight cast (autocast: W^T in bf16, a view of a 2-D cast) whose input dim
            # equals the token count; a (B*T, d) view of a (B, T, d) activation is still packed
            b = t._base
            return k > 1 and b is not None and b.dim() > 2
        return True

    def _gen(self, dev):
        g = self._gens.get(dev)
        if g is None:
            g = self._gens[dev] = torch.Generator(device=dev)
            g.manual_seed(self.seed)
        return g

    def pack(self, t, lead=None, n=None, wshapes=frozenset()):
        if t.layout != torch.strided:                         # sparse / nested: as they are
            return t
        if not self._wanted(t, lead, n, wshapes):
            st = t.untyped_storage()
            if st.data_ptr() not in self._skip and st.data_ptr() not in self._kept:
                self._kept[st.data_ptr()] = st.nbytes()
                self.stats["kept"] += 1
                self.stats["kept_bytes"] += st.nbytes()
            if self.on_save is not None:
                self.on_save(t, None)
            return t
        st = t.untyped_storage()
        key = (st.data_ptr(), t.storage_offset(), tuple(t.shape), t.stride(), t.dtype, t._version)
        hit = self._cache.get(key)
        if hit is not None and hit[0]() is not None and hit[1]() is not None:
            self.stats["dedup"] += 1   # same view of a storage still alive, unmodified: same data
            return hit[1]()
        cuda = self.offload and t.device.type == "cuda"
        if self.bits:
            p = quantize(t, self.bits, self.block, self.stochastic,
                         self._gen(t.device) if self.stochastic else None)
            if cuda:
                p.to("cpu", pin=True)
        elif cuda:
            c = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
            c.copy_(t)
            p = _Raw(c, t.device)
        else:
            p = _Raw(t, t.device)
        if self.bits or cuda:          # a copy: checked at the end of the forward (_end)
            if len(self._live) > 4096:  # regions called without a root forward: stay bounded
                self._live = [e for e in self._live if e[0]() is not None and e[1]() is not None]
            self._live.append((weakref.ref(st), weakref.ref(p), t.storage_offset(),
                               tuple(t.shape), t.stride(), t.dtype))
        if len(self._cache) > 4096:
            self._cache = {k: v for k, v in self._cache.items() if v[0]() is not None
                           and v[1]() is not None}
        self._cache[key] = (weakref.ref(st), weakref.ref(p))   # storage objects are preserved
        self.stats["packed"] += 1
        self.stats["raw_bytes"] += t.numel() * t.element_size()
        self.stats["packed_bytes"] += p.nbytes()
        if self.on_save is not None:
            self.on_save(t, p)
        return p

    @staticmethod
    def unpack(p):
        if torch.is_tensor(p):
            return p
        if isinstance(p, _Raw):
            return p.t.to(p.device, non_blocking=True)
        return dequantize(p)

    # -- model hooks
    def _begin(self, mod, *_):
        """Root forward pre-hook: close regions a raised exception left open, refresh the
        parameter storages to skip, start a new dedup cache. Roots nest (a CausalLM and its
        decoder): only the outermost one that runs counts the forward."""
        self._close()
        if self._owner is not None and self._owner is not mod:
            return
        self._owner = mod
        self._skip = {t.untyped_storage().data_ptr()
                      for t in list(mod.parameters()) + list(mod.buffers())}
        self._kept, self._cache, self._live = {}, {}, []
        if torch.is_grad_enabled():
            self.stats["forwards"] += 1

    def _close(self, *_):
        for span in list(reversed(self._open)):
            span.exit()

    def _end(self, mod, *_):
        """Root forward hook: a packed tensor whose storage is still alive once the forward
        has returned is held exactly by someone else (e.g. the attention output, which SDPA
        saves and the output projection reads as a view): the pack then refers to that
        storage instead of keeping a second, rounded copy."""
        self._close()
        if mod is not self._owner:
            return
        self._owner = None
        for sref, pref, off, shape, stride, dtype in self._live:
            st, p = sref(), pref()
            if st is None or p is None:
                continue
            before = p.nbytes()
            p.use_raw(torch.empty(0, dtype=dtype, device=st.device).set_(st, off, shape, stride))
            self.stats["shared"] += 1
            self.stats["packed_bytes"] -= before
        self._live = []

    def attach(self, model, spans):
        """Install the hooks: `spans` = [(first module, last module)] per region."""
        kw = {"always_call": True} if _ALWAYS else {}
        for first, last in spans:
            s = _Span(self, frozenset(sh for mod in (first, last) for p in mod.parameters()
                                      if p.dim() == 2 for sh in (tuple(p.shape), tuple(p.shape)[::-1])))
            self.handles.append(first.register_forward_pre_hook(s.enter, with_kwargs=True))
            self.handles.append(last.register_forward_hook(s.exit, **kw))
        for root in _roots(model, spans):
            self.handles.append(root.register_forward_pre_hook(self._begin))
            self.handles.append(root.register_forward_hook(self._end, **kw))
        self.n_regions = len(spans)
        model._actmem = self
        return self

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def describe(self):
        f = max(self.stats["forwards"], 1)
        return {"bits": self.bits, "block": self.block, "offload": self.offload,
                "scope": self.scope,
                "stochastic": self.stochastic, "min_numel": self.min_numel,
                "regions": self.n_regions, "stats": dict(self.stats),
                "packed_bytes_per_forward": self.stats["packed_bytes"] / f,
                "raw_bytes_per_forward": self.stats["raw_bytes"] / f}


# ----------------------------------------------------------------------------- regions
SCOPES = ("mlp_attn", "block")


def _layer_lists(model):
    """The nn.ModuleLists of transformer layers (each child holding an MLP-named module)."""
    return [m for m in model.modules() if isinstance(m, nn.ModuleList) and len(m) and all(
        any(n.split(".")[-1] in MLP_NAMES for n, _ in c.named_modules()) for c in m)]


def regions(model, scope="mlp_attn"):
    """[(first, last)] modules spanning each region. scope "mlp_attn": ZoomGPT qkv, proj and
    fc..fc_out per block, or a Hugging Face model's MLP modules and attention projection
    linears. "block" (experimental): every transformer block / decoder layer, so the norms'
    saved inputs are packed too (attention internals are head-major and stay exact)."""
    if scope not in SCOPES:
        raise ValueError(f"act scope must be one of {SCOPES}, got {scope!r}")
    blocks = getattr(model, "blocks", None)
    zoom = blocks is not None and all(hasattr(b, n) for b in blocks
                                      for n in ("qkv", "proj", "fc", "fc_out"))
    if scope == "block":
        layers = list(blocks) if zoom else [c for lst in _layer_lists(model) for c in lst]
        return [(b, b) for b in layers]
    if zoom:
        return [s for b in blocks for s in ((b.qkv, b.qkv), (b.proj, b.proj), (b.fc, b.fc_out))]
    from .lora import LoRALinear, _linear_like
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    out, taken = [], []
    for name, m in model.named_modules():
        if any(name.startswith(t + ".") for t in taken) or m is head:
            continue
        parts = name.split(".")
        mlp = parts[-1] in MLP_NAMES and any(_linear_like(c) or isinstance(c, LoRALinear)
                                            for c in m.modules())
        attn = ((_linear_like(m) or isinstance(m, LoRALinear))
                and any(k in p for p in parts[:-1] for k in ATTN_KEYS))
        if mlp or attn:
            out.append((m, m))
            taken.append(name)
    return out


def _roots(model, spans):
    """model and the modules on the way down to the deepest one whose forward runs every
    region, e.g. a Hugging Face CausalLM and its decoder (model.model), which finetune's
    chunked loss calls on its own. Stops at a layer list or a region."""
    names = {id(m): n for n, m in model.named_modules()}
    inner = {id(m) for s in spans for m in s}
    paths = [names[id(a)].split(".") for a, _ in spans if id(a) in names]
    common = paths[0] if paths else []
    for p in paths[1:]:
        n = 0
        while n < min(len(common), len(p)) and common[n] == p[n]:
            n += 1
        common = common[:n]
    out, mod = [model], model
    for part in common:
        mod = mod._modules.get(part)
        if mod is None or isinstance(mod, (nn.ModuleList, nn.ModuleDict)) or id(mod) in inner:
            break
        out.append(mod)
    return out


def enable(model, bits=8, offload=False, block=BLOCK, stochastic=None, min_numel=MIN_NUMEL,
           seed=0, scope="mlp_attn"):
    """Compress the saved activations of `model`'s regions; returns the ActMem
    (.remove() uninstalls it). Call after the model is on its device and wrapped with LoRA."""
    if getattr(model, "_actmem", None) is not None and model._actmem.handles:
        raise RuntimeError("enable: this model already has compressed activations")
    ckpt = getattr(model, "grad_ckpt", False)
    for name in ("is_activation_checkpointing", "is_gradient_checkpointing"):   # HF, newest first
        if hasattr(type(model), name):
            ckpt = ckpt or bool(getattr(model, name))
            break
    if ckpt:
        raise RuntimeError("enable: compressed activations do not combine with activation "
                           "checkpointing (its saved-tensor hooks would be overridden)")
    spans = regions(model, scope)
    if not spans:
        raise ValueError(f"enable: no MLP or attention projection found in {type(model).__name__}")
    am = ActMem(bits, block, offload, stochastic, min_numel, seed)
    am.scope = scope
    return am.attach(model, spans)


def disable(model):
    am = getattr(model, "_actmem", None)
    if am is not None:
        am.remove()
        model._actmem = None


def from_args(model, args):
    """The CLIs' --act_bits / --act_offload: an ActMem on model, or None when both are off."""
    bits, off = int(getattr(args, "act_bits", 0) or 0), int(getattr(args, "act_offload", 0) or 0)
    if not (bits or off):
        return None
    return enable(model, bits=bits, offload=bool(off), seed=int(getattr(args, "seed", 0)),
                  scope=getattr(args, "act_scope", "mlp_attn") or "mlp_attn")
