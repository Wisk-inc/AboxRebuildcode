"""Low-memory training primitives: 8-bit / 4-bit optimizer state and bf16 weights.

Memory per parameter during training (bytes):

    config                              weights  grads  AdamW state   Muon state
    fp32 everything                        4       4        8             4
    bf16 weights + 8-bit state (here)      2       2        2             1
    bf16 weights + 4-bit state (here)      2       2        ~1.06         ~0.53

The optimizers (bantamtrain.optim) update the state in chunks of a few million
elements, so the fp32 working copies of a step are O(chunk), not a multiple of
the largest parameter (Muon still needs fp32 copies of each matrix for
Newton-Schulz).

8-bit state uses blockwise quantization (Dettmers et al., 2021): each block of
`block` consecutive values has its own fp32 scale, so one outlier cannot wipe
out the precision of its neighbours. Two value maps are provided:

  * "sqrt" (default, signed): q = sign(x) * round(sqrt(|x| / absmax) * 127).
    The square-root companding gives small values finer steps than a linear
    int8 map, which matters because most momentum entries are far below the
    block maximum.
  * "log" (non-negative, for Adam's second moment): code 0 is exact zero and
    codes 1..255 cover [min log v, max log v] over the block's positive
    entries, so a block spanning many orders of magnitude keeps ~2 % relative
    precision everywhere (0.45 % for a block spanning one decade). Optional
    stochastic rounding of the codes keeps the stored EMA unbiased when its
    per-step change is far below one code step (Adam with beta2 > 0.95).

4-bit state (QState4, opt-in state_bits=4) follows Li et al. (2023, "Memory
Efficient Optimizers with 4-bit States"): two codes per byte; signed values
(momentum, Adam's m) on the dynamic-exponent map with an absmax per block of
128; non-negative values (Adam's v) on a linear map without zero, (i + 1) / 16,
scaled per element by min(row max, column max) of the matrix view (rank-1), so
a positive v never decodes to 0 (1/sqrt(v) would explode). Tensors under
MIN_4BIT elements keep the 8-bit format (negligible bytes).

bf16 weights without an fp32 master copy lose small updates to rounding
(lr * update is often below bf16's 8-bit mantissa step). Stochastic rounding
(Zamirai et al., 2020) makes the rounding unbiased: the expected weight after
many steps equals the fp32 trajectory. `to_bf16_stochastic` implements it on
the raw bit pattern. The optimizers pass a generator seeded from
(seed, step, parameter), so every DDP rank rounds identically and a resumed
run draws the same noise as an uninterrupted one.
"""
import contextlib
import math
import os

import torch

QBLOCK = 256
LOG_LEVELS = 254            # log map: codes 1..255 = 254 steps over [lo, hi]; 0 = exact zero


def _blocks(x, block):
    flat = x.reshape(-1)
    pad = (-flat.numel()) % block
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    return flat.view(-1, block), pad


def quantize_signed(x, block=QBLOCK, vmap="sqrt"):
    """float tensor -> (int8 codes (n_blocks, block), fp32 absmax (n_blocks,))."""
    b, _ = _blocks(x.float(), block)
    absmax = b.abs().amax(dim=1).clamp_min(1e-30)
    n = b / absmax[:, None]
    if vmap == "sqrt":
        n = n.sign() * n.abs().sqrt()
    q = torch.round(n * 127).to(torch.int8)
    return q, absmax


def dequantize_signed(q, absmax, shape, vmap="sqrt"):
    n = q.float() / 127
    if vmap == "sqrt":
        n = n.sign() * n * n
    return (n * absmax[:, None]).reshape(-1)[:math.prod(shape)].view(shape)


def quantize_log(v, block=QBLOCK, eps=1e-30, stochastic=False, generator=None):
    """non-negative tensor -> (uint8 codes, fp32 lo, fp32 hi) in log space.

    Code 0 is exact zero (also the zero padding of a partial last block), so
    zeros never stretch [lo, hi]. stochastic=True rounds a code up with the
    probability that makes the dequantized value unbiased in linear space,
    drawing from `generator`. (eps is unused, kept for compatibility.)
    """
    b, _ = _blocks(v.float(), block)
    zero = b <= 0
    lv = b.masked_fill(zero, math.inf).log_()                  # zeros -> +inf, masked below
    hi = b.amax(dim=1).log_()
    lo = lv.amin(dim=1)
    empty = ~torch.isfinite(lo)                                 # all-zero block
    lo, hi = lo.masked_fill(empty, 0.0), hi.masked_fill(empty, 0.0)
    span = (hi - lo).clamp_min(1e-12)
    t = lv.sub_(lo[:, None]).mul_((LOG_LEVELS / span)[:, None]).clamp_(0, LOG_LEVELS)
    if stochastic:
        k = t.floor()
        d = (span / LOG_LEVELS)[:, None]
        p_up = torch.expm1((t - k) * d) / torch.expm1(d)       # (v - L) / (U - L)
        t = k.add_(torch.rand(t.shape, generator=generator, device=t.device) < p_up)
    q = t.round_().add_(1).masked_fill_(zero, 0.0).to(torch.uint8)
    return q, lo, hi


def dequantize_log(q, lo, hi, shape, eps=1e-30):
    span = (hi - lo).clamp_min(1e-12)
    v = q.float().sub_(1).mul_((span / LOG_LEVELS)[:, None]).add_(lo[:, None]).exp_()
    return v.masked_fill_(q == 0, 0.0).reshape(-1)[:math.prod(shape)].view(shape)


def _dequantize_log_v1(q, lo, hi, shape, eps=1e-30):
    """The log map of bantamtrain <= 0.2 (codes 0..255, zero padding inside [lo, hi])."""
    span = (hi - lo).clamp_min(1e-12)
    lv = lo[:, None] + q.float() / 255 * span[:, None]
    return (lv.exp() - eps).clamp_min(0).reshape(-1)[:math.prod(shape)].view(shape)


class QState:
    """A quantized optimizer buffer with get()/set() in fp32.

    get/set take an optional element range starting on a block boundary, so an
    optimizer can update a large buffer chunk by chunk.
    """

    _fmt = 1    # QStates pickled by bantamtrain <= 0.2 (old log map) lack the attribute

    def __init__(self, like, kind="signed", block=QBLOCK, vmap="sqrt"):
        self.shape, self.kind, self.block, self.vmap = tuple(like.shape), kind, block, vmap
        self._fmt = 2
        nb, dev = -(-like.numel() // block), like.device
        self.q = torch.zeros(nb, block, device=dev,
                             dtype=torch.int8 if kind == "signed" else torch.uint8)
        if kind == "signed":                    # == quantize_signed(zeros)
            self.s = torch.full((nb,), 1e-30, device=dev)
        else:
            self.lo, self.hi = torch.zeros(nb, device=dev), torch.zeros(nb, device=dev)

    @property
    def numel(self):
        return math.prod(self.shape)

    def _blocks_of(self, start, n):
        assert start % self.block == 0, "QState ranges must start on a block boundary"
        return start // self.block, start // self.block + -(-n // self.block)

    def set(self, x, start=0, stochastic=False, generator=None):
        """Quantize x into elements [start, start + x.numel()).

        stochastic: round log-map codes stochastically (unbiased); signed codes
        are rounded to nearest.
        """
        b0, b1 = self._blocks_of(start, x.numel())
        if self.kind == "signed":
            self.q[b0:b1], self.s[b0:b1] = quantize_signed(x, self.block, self.vmap)
        else:
            if self._fmt != 2 and x.numel() != self.numel:
                self.set(self.get())            # upgrade an old buffer before a partial write
            self.q[b0:b1], self.lo[b0:b1], self.hi[b0:b1] = quantize_log(
                x, self.block, stochastic=stochastic, generator=generator)
            self._fmt = 2

    def get(self, start=0, end=None):
        """fp32 copy of elements [start, end) (default: the whole buffer, shaped)."""
        whole = start == 0 and end is None
        end = self.numel if end is None else end
        b0, b1 = self._blocks_of(start, end - start)
        shape = self.shape if whole else (end - start,)
        if self.kind == "signed":
            return dequantize_signed(self.q[b0:b1], self.s[b0:b1], shape, self.vmap)
        deq = dequantize_log if self._fmt == 2 else _dequantize_log_v1
        return deq(self.q[b0:b1], self.lo[b0:b1], self.hi[b0:b1], shape)

    def nbytes(self):
        n = self.q.numel()
        return n + (self.s.numel() * 4 if self.kind == "signed" else self.lo.numel() * 8)

    def to(self, device):
        """Move codes and (fp32) scales to `device` in place; returns self."""
        self.q = self.q.to(device)
        for k in ("s", "lo", "hi"):
            if hasattr(self, k):
                setattr(self, k, getattr(self, k).to(device, torch.float32))
        return self

    def tensors(self):
        """The buffer as a dict of plain tensors (loadable with weights_only=True)."""
        if self.kind != "signed" and self._fmt != 2:
            self.set(self.get())                # re-encode an old log-map buffer
        d = {"q": self.q}
        if self.kind == "signed":
            d["s"] = self.s
            if self.vmap != "sqrt":
                d["linear"] = torch.ones((), dtype=torch.uint8)
        else:
            d["lo"], d["hi"] = self.lo, self.hi
        return d

    @classmethod
    def from_tensors(cls, shape, d, device=None):
        """Inverse of tensors(): a QState for a buffer of `shape`, moved to `device`."""
        if "q4" in d:
            return QState4.from_tensors(shape, d, device)
        st = cls.__new__(cls)
        st.shape, st.block, st._fmt = tuple(shape), d["q"].shape[1], 2
        st.kind = "signed" if "s" in d else "log"
        st.vmap = "linear" if "linear" in d else "sqrt"
        for k in ("q", "s", "lo", "hi"):
            if k in d:
                setattr(st, k, d[k])
        return st.to(d["q"].device if device is None else device)


# ------------------------------------------------------------------ 4-bit state
QBLOCK4 = 128               # Li et al. (2023): B128 for the first moment (bitsandbytes 8-bit: 2048)
MIN_4BIT = 4096             # smaller tensors keep 8-bit state (bitsandbytes / torchao: < 4096)


def dynamic_map4():
    """Signed 4-bit dynamic-exponent map, sorted: bitsandbytes' create_dynamic_map(True, 3, 4)
    as torchao's AdamW4bit uses it: 0, +1 and +-{0.0055, 0.0325, 0.0775, 0.2125, 0.4375,
    0.6625, 0.8875} (exponents 1e-2, 1e-1, 1 with 1, 2 and 4 linear fractions)."""
    vals = [0.0, 1.0]
    for i in range(3):
        b = torch.linspace(0.1, 1, 2 ** i + 1, dtype=torch.float64)
        mid = ((b[:-1] + b[1:]) / 2 * 10.0 ** (i - 2)).tolist()
        vals += mid + [-x for x in mid]
    return torch.tensor(sorted(vals), dtype=torch.float32)


DE4 = dynamic_map4()
LINEAR4 = torch.arange(1, 17, dtype=torch.float32) / 16     # no zero: (i + 1) / 16


def quantize_to_map(n, qmap, stochastic=False, generator=None):
    """Codes (uint8) of the values of `qmap` (sorted) nearest to n (ties to the lower one),
    or, stochastic=True, of the two neighbours with the probabilities that make the decoded
    value unbiased."""
    if not stochastic:              # = bucketize(n, midpoints), ~2x faster for 16 codes on CPU
        mids = ((qmap[1:] + qmap[:-1]) / 2).tolist()
        c = (n > mids[0]).to(torch.uint8)
        for m in mids[1:]:
            c += n > m
        return c
    qmap = qmap.to(n.device)
    k = (torch.bucketize(n, qmap, right=True) - 1).clamp_(0, qmap.numel() - 2)
    lo, hi = qmap[k], qmap[k + 1]
    p_up = ((n - lo) / (hi - lo)).clamp_(0, 1)
    return k.add_(torch.rand(n.shape, generator=generator, device=n.device) < p_up).to(torch.uint8)


def linear4_codes(t, stochastic=False, generator=None):
    """quantize_to_map(t, LINEAR4, ...) for t in [0, 1] by arithmetic (same codes)."""
    u = t.mul(16).sub_(1)
    if not stochastic:
        return u.sub_(0.5).ceil_().clamp_(0, 15).to(torch.uint8)
    u.clamp_(0, 15)
    k = u.floor()
    up = torch.rand(t.shape, generator=generator, device=t.device) < u.sub_(k)
    return k.add_(up).to(torch.uint8)


def pack4(codes):
    """(..., 2k) codes in 0..15 -> (..., k) uint8, the first of each pair in the high nibble."""
    return (codes[..., 0::2] << 4) | codes[..., 1::2]


def unpack4(packed):
    return torch.stack([packed >> 4, packed & 15], dim=-1).view(*packed.shape[:-1], -1)


def byte_table(qmap):
    """(256, 2) table: the two values of every packed byte (decodes without unpacking)."""
    i = torch.arange(256)
    return torch.stack([qmap[i >> 4], qmap[i & 15]], dim=1)


_TABLES = {"de": byte_table(DE4), "linear": byte_table(LINEAR4)}


def _table(vmap, device):
    """Decode table of `vmap` on `device`, cached (else every GPU get() copies it from the
    host and waits for the copy)."""
    t = _TABLES.get((vmap, device))
    if t is None:
        t = _TABLES[(vmap, device)] = _TABLES[vmap].to(device)
    return t


class QState4(QState):
    """A 4-bit buffer (two codes per byte) with QState's get()/set() over element ranges.

    kind "signed": dynamic-exponent map (DE4), fp32 absmax per block of 128.
    kind "unsigned" (Adam's v): linear map without zero (LINEAR4). The scale of
    element (i, j) of the (shape[0], -1) matrix view is min(row max i, column max
    j) (rank-1 normalization) when those statistics take no more bytes than block
    scales would, else the block max (1-D and small matrices). Rank-1 statistics
    depend on the whole new tensor, so a chunked writer observes every chunk
    first, then sets every chunk (get() still decodes with the old statistics)
    and commits; set() of the whole tensor does all three.
    """

    _fmt = 4

    def __init__(self, like, kind="signed", block=QBLOCK4):
        assert kind in ("signed", "unsigned") and block % 2 == 0
        self.shape, self.kind, self.block = tuple(like.shape), kind, block
        self.vmap = "de" if kind == "signed" else "linear"
        n, dev = like.numel(), like.device
        rows = self.shape[0] if len(self.shape) >= 2 else 1
        cols = n // max(rows, 1)
        nb = -(-n // block)
        self.rank1 = kind == "unsigned" and len(self.shape) >= 2 and rows + cols <= nb
        self.rows, self.cols = rows, cols
        self.q = torch.zeros(nb, block // 2, dtype=torch.uint8, device=dev)
        if self.rank1:                          # zero statistics: everything decodes to 0
            self.r, self.c = torch.zeros(rows, device=dev), torch.zeros(cols, device=dev)
        else:
            self.s = torch.zeros(nb, device=dev)
        self._new = None                        # rank-1 statistics being observed

    # rank-1 helpers: a range of the flat buffer as whole rows of the matrix view
    def _as_rows(self, x, start):
        r0, off = divmod(start, self.cols)
        n = x.numel()
        rows = -(-(off + n) // self.cols)
        buf = x.new_zeros(rows * self.cols)
        buf[off:off + n] = x.reshape(-1)
        return r0, buf.view(rows, self.cols), off

    def _scale(self, r, c, start, n):
        r0, off = divmod(start, self.cols)
        rows = -(-(off + n) // self.cols)
        return torch.minimum(r[r0:r0 + rows, None], c[None, :]).reshape(-1)[off:off + n]

    def observe(self, x, start=0):
        """Rank-1: fold the row / column maxima of x (elements [start, ...)) into the new stats."""
        if self._new is None:
            self._new = (torch.zeros_like(self.r), torch.zeros_like(self.c))
        r, c = self._new
        r0, m, _ = self._as_rows(x.float(), start)
        r[r0:r0 + m.shape[0]] = torch.maximum(r[r0:r0 + m.shape[0]], m.amax(dim=1))
        torch.maximum(c, m.amax(dim=0), out=c)

    def commit(self):
        self.r, self.c = self._new
        self._new = None

    def set(self, x, start=0, stochastic=False, generator=None):
        """Quantize x into elements [start, start + x.numel()) (round to nearest unless
        stochastic). Rank-1 buffers need observe() of every chunk first, unless x is the
        whole tensor."""
        b0, b1 = self._blocks_of(start, x.numel())
        x = x.float().reshape(-1)
        whole = self.rank1 and start == 0 and x.numel() == self.numel and self._new is None
        if self.rank1:
            if whole:
                self.observe(x)
            t = (x / self._scale(*self._new, start, x.numel()).clamp_min(1e-30)).clamp_(0, 1)
            t = torch.cat([t, t.new_zeros((b1 - b0) * self.block - t.numel())])
        else:
            b, _ = _blocks(x, self.block)
            scale = b.abs().amax(dim=1) if self.kind == "signed" else b.amax(dim=1)
            self.s[b0:b1] = scale
            t = b / scale.clamp_min(1e-30)[:, None]
        t = t.view(b1 - b0, self.block)
        codes = (quantize_to_map(t, DE4, stochastic, generator) if self.kind == "signed"
                 else linear4_codes(t, stochastic, generator))
        self.q[b0:b1] = pack4(codes)
        if whole:
            self.commit()

    def get(self, start=0, end=None):
        """fp32 copy of elements [start, end) (default: the whole buffer, shaped)."""
        whole = start == 0 and end is None
        end = self.numel if end is None else end
        n = end - start
        b0, b1 = self._blocks_of(start, n)
        table = _table(self.vmap, self.q.device)
        v = table[self.q[b0:b1].long()].view(b1 - b0, self.block)
        if self.rank1:
            v = v.view(-1)[:n].mul_(self._scale(self.r, self.c, start, n))
        else:
            v = v.mul_(self.s[b0:b1, None]).view(-1)[:n]
        return v.view(self.shape) if whole else v

    def nbytes(self):
        stats = self.r.numel() + self.c.numel() if self.rank1 else self.s.numel()
        return self.q.numel() + 4 * stats

    def to(self, device):
        self.q = self.q.to(device)
        for k in ("s", "r", "c"):
            if hasattr(self, k):
                setattr(self, k, getattr(self, k).to(device, torch.float32))
        return self

    def tensors(self):
        """{"q4", "s"} (signed), {"q4", "u"} (unsigned, block scales) or {"q4", "r", "c"}."""
        if self.rank1:
            return {"q4": self.q, "r": self.r, "c": self.c}
        return {"q4": self.q, "s" if self.kind == "signed" else "u": self.s}

    @classmethod
    def from_tensors(cls, shape, d, device=None):
        st = cls.__new__(cls)
        st.shape, st.block, st._new = tuple(shape), d["q4"].shape[1] * 2, None
        st.kind = "signed" if "s" in d else "unsigned"
        st.vmap = "de" if st.kind == "signed" else "linear"
        st.rank1 = "r" in d
        n = math.prod(st.shape)
        st.rows = d["r"].numel() if st.rank1 else (st.shape[0] if len(st.shape) >= 2 else 1)
        st.cols = n // max(st.rows, 1)
        st.q = d["q4"]
        if st.rank1:
            st.r, st.c = d["r"], d["c"]
        else:
            st.s = d["s"] if "s" in d else d["u"]
        return st.to(d["q4"].device if device is None else device)


def new_state(like, bits, kind):
    """Optimizer state buffer for `like`: fp32 zeros (bits 32), QState (8) or QState4 (4;
    tensors under MIN_4BIT elements get 8-bit state). kind: "signed" or "log" (Adam's v)."""
    if bits == 4 and like.numel() >= MIN_4BIT:
        return QState4(like, "signed" if kind == "signed" else "unsigned")
    if bits in (4, 8):
        return QState(like, kind)
    return torch.zeros(like.shape, dtype=torch.float32, device=like.device)


def to_bf16_stochastic(x, generator=None):
    """fp32 -> bf16 with stochastic rounding (unbiased), via the bit pattern.

    generator: torch.Generator for the rounding noise (default: global RNG).
    """
    assert x.dtype == torch.float32
    bits = x.contiguous().view(torch.int32)
    noise = torch.randint(0, 1 << 16, bits.shape, dtype=torch.int32, device=x.device,
                          generator=generator)
    rounded = (bits + noise) & -65536          # keep the top 16 bits
    return rounded.view(torch.float32).to(torch.bfloat16)


def write_param(p, new_fp32, stochastic=True, generator=None):
    """Store an fp32 result into parameter p in p's dtype (bf16 -> stochastic rounding)."""
    if p.dtype == torch.bfloat16 and stochastic:
        p.copy_(to_bf16_stochastic(new_fp32, generator))
    else:
        p.copy_(new_fp32.to(p.dtype))


CKPT_CODECS = ("torch", "floatzip", "floatzip-huff")


def save_checkpoint(obj, path, codec="torch", ref=None):
    """Write a checkpoint atomically (a temporary file, then a rename). codec: 'torch'
    (torch.save), or 'floatzip' / 'floatzip-huff' (bantamtrain.floatzip: lossless, smaller,
    plain tensors and containers only; ref: a floatzip file or floatzip.SafetensorsRef to
    store tensors as deltas against). Returns the file size."""
    if codec not in CKPT_CODECS:
        raise ValueError(f"checkpoint codec must be one of {CKPT_CODECS}, got {codec!r}")
    tmp = f"{path}.tmp"
    if codec == "torch":
        torch.save(obj, tmp)
    else:
        from . import floatzip
        if ref is not None and floatzip.needs(ref, path):     # the rename would destroy it
            raise ValueError(f"{path}: a delta cannot replace its own reference (or a file it needs)")
        floatzip.save(tmp, obj, ref=ref, coder="huff" if codec == "floatzip-huff" else "zstd")
    os.replace(tmp, path)
    return os.path.getsize(path)


def load_checkpoint(path, map_location="cpu"):
    """(checkpoint, legacy): a floatzip checkpoint (save_checkpoint) is decoded on the CPU;
    anything else goes through torch.load(weights_only=True). Checkpoints written by
    bantamtrain <= 0.2 pickle QState objects (before the rename as zoomtrain.lowmem.QState);
    those load with QState allow-listed (legacy=True), so no arbitrary code runs either way.
    The allow-list needs torch >= 2.4 (safe_globals, or add_safe_globals on 2.4); without
    it such a checkpoint raises a RuntimeError naming the torch version."""
    from . import floatzip
    if floatzip.is_floatzip(path):
        return floatzip.load(path), False
    try:
        return torch.load(path, map_location=map_location, weights_only=True), False
    except OSError:                            # missing or unreadable: no allow-list helps
        raise
    except Exception as e:  # noqa: BLE001 - UnpicklingError or RuntimeError, by torch version
        err = e
    ser = torch.serialization
    allow = [QState]
    if torch.__version__ >= (2, 6):            # (class, "old.module.Name") entries
        allow.append((QState, "zoomtrain.lowmem.QState"))
    if hasattr(ser, "safe_globals"):           # torch >= 2.5
        allow_ctx = ser.safe_globals(allow)
    elif hasattr(ser, "add_safe_globals"):     # torch 2.4: process-wide (QState is plain data)
        ser.add_safe_globals(allow)
        allow_ctx = contextlib.nullcontext()
    else:
        raise RuntimeError(f"{path}: torch.load(weights_only=True) refused it (the error above). "
                           "A checkpoint of bantamtrain <= 0.2 (pickled 8-bit optimizer state) "
                           "needs torch >= 2.4 (torch.serialization.add_safe_globals) to load; "
                           f"this is torch {torch.__version__}") from err
    try:
        with allow_ctx:
            return torch.load(path, map_location=map_location, weights_only=True), True
    except Exception:  # noqa: BLE001
        raise err from None


def state_bytes(optimizer):
    """Bytes held by optimizer state (fp32 tensors and QState buffers)."""
    total = 0
    for o in getattr(optimizer, "optimizers", [optimizer]):
        for st in o.state.values():
            for v in st.values():
                if isinstance(v, torch.Tensor):
                    total += v.numel() * v.element_size()
                elif isinstance(v, QState):
                    total += v.nbytes()
    return total
