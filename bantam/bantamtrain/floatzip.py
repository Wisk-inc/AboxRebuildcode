"""floatzip: lossless compression of float tensors, weight files and checkpoints.

    nbytes = save(path, obj)               # a checkpoint tree: dicts, lists, tuples, tensors, scalars
    obj = load(path)                       # bit-exact: same tensors (dtype, shape, bits), same tree
    nbytes = save(path, obj, ref=prev)     # delta: tensors stored as XOR against the file `prev`

How a tensor is stored (after ZipNN, Hershcovitch et al. 2024, and DFloat11, Zhang et al.
2025): each float is split into bit planes, the exponent (8 bits for bf16/fp32, 5 for fp16)
and the sign with the mantissa (8 bits for bf16, 24 for fp32, as byte planes). Trained
weights use few exponents (order-0 entropy ~2.7 of 8 bits) while the mantissa is close to
random, so the exponent plane shrinks and the mantissa planes are usually kept raw.
Integer tensors (8-bit optimizer codes, counters) are split into byte planes the same way.
Each plane is stored raw, zstd-compressed or Huffman-coded, whichever is smallest for that
plane; a plane that a sample shows to be incompressible is not compressed at all. coder="zstd"
(default) uses zstd level 1; coder="huff" also tries this module's canonical Huffman code
(length-limited to 12 bits, decoded in up to 4096-symbol lanes in lockstep with numpy), which
gets within 1-2 % of the order-0 entropy where zstd -1's match finder costs ~10 % on exponent
bytes, but runs at 50-130 MB/s instead of a few hundred.

Delta: with ref=, a tensor whose tree path and shape match one in the reference is XORed
with it bit for bit before the planes are split (ZipNN's delta), when a sample says that is
smaller; unchanged high bits (sign, exponent, leading mantissa bits) become zeros. The
reference is an earlier floatzip file (found next to the file, checked by its id) or, with
SafetensorsRef, a base model's .safetensors files (e.g. for a full fine-tune); a reference
float tensor of another dtype is first rounded to the tensor's dtype. Every delta tensor
also stores the CRC32 of its decoded bits, so a changed reference raises instead of
decoding wrong values.

File: magic "BTFZ1\\0", the plane streams, a JSON header (tree, tensor table, plane sizes and
CRC32s, reference), then <u64 header offset, <u32 header length, <u32 header CRC32 and the
magic again. Loading parses no pickle and checks every size and checksum.
"""
import base64
import collections
import heapq
import json
import math
import os
import struct
import sys
import uuid
import zlib

import numpy as np
import torch
import zstandard as zstd

MAGIC = b"BTFZ1\0"
VERSION = 1
TRAILER = struct.Struct("<QII")
SEG = 1 << 22          # elements per segment: bounds the temporary planes of a large tensor
LMAX = 12              # longest Huffman code (bits)
LANE = 4096            # most symbols per Huffman lane (LANE * LMAX < 2**16)
SAMPLE = 1 << 18       # bytes of a plane test-compressed before all of it is
CODERS = ("zstd", "huff")
_HUFF = struct.Struct("<QI")
_FLOAT = {torch.bfloat16: (8, 7), torch.float16: (5, 10), torch.float32: (8, 23),
          torch.float64: (11, 52)}
_INT = {1: (torch.int8, np.uint8, np.int8), 2: (torch.int16, np.uint16, np.int16),
        4: (torch.int32, np.uint32, np.int32), 8: (torch.int64, np.uint64, np.int64)}
_DTYPES = {n: getattr(torch, n) for n in (      # uint16/32/64 need torch >= 2.3
    "float64", "float32", "float16", "bfloat16", "complex64", "complex128", "int64", "int32",
    "int16", "int8", "uint8", "bool", "uint16", "uint32", "uint64", "float8_e4m3fn",
    "float8_e5m2") if hasattr(torch, n)}
_T, _TUP, _DICT, _ODICT, _META, _BYTES, _DTYPE, _DEVICE = (
    "\0t", "\0u", "\0d", "\0o", "\0m", "\0b", "\0y", "\0v")


def _check(cond, msg):
    if not cond:
        raise ValueError(f"corrupt floatzip data: {msg}")


# ------------------------------------------------------------------ bit planes
def _layout(dtype):
    """(dtype whose bits are split, values per element, (exponent, mantissa) bits or None)."""
    if dtype.is_complex:
        base = torch.float32 if dtype == torch.complex64 else torch.float64
        return base, 2, _FLOAT[base]
    return dtype, 1, _FLOAT.get(dtype)


def _bits(t):
    """Tensor -> its bit patterns as a flat unsigned numpy array (no copy when contiguous)."""
    t = t.detach().cpu()
    if t.is_complex():
        t = torch.view_as_real(t)
    t = t.contiguous().reshape(-1)
    if t.dtype == torch.bool:
        t = t.view(torch.uint8)
    ti, nu, _ = _INT[t.element_size()]
    return t.view(ti).numpy().view(nu)


def _n_planes(fmt, itemsize):
    return itemsize if fmt is None else -(-fmt[0] // 8) + -(-(fmt[1] + 1) // 8)


def _byteplanes(v, k):
    """The low k bytes of each element of v, as k contiguous uint8 planes (LSB first)."""
    if v.dtype.itemsize == 1:
        return [np.ascontiguousarray(v.view(np.uint8))]
    b = v.view(np.uint8).reshape(-1, v.dtype.itemsize)
    cols = range(k) if sys.byteorder == "little" else range(v.dtype.itemsize - 1, -1, -1)
    return [np.ascontiguousarray(b[:, i]) for i in list(cols)[:k]]


def _split(u, fmt):
    """Bit patterns -> uint8 planes: byte planes for integers; for floats the exponent
    plane(s), then the sign (above the mantissa) and the mantissa as byte planes."""
    if fmt is None:
        return _byteplanes(u, u.dtype.itemsize)
    e, m = fmt
    exp = (u >> m) & ((1 << e) - 1)
    sm = ((u >> (e + m)) << m) | (u & ((1 << m) - 1))
    return _byteplanes(exp, -(-e // 8)) + _byteplanes(sm, -(-(m + 1) // 8))


def _from_byteplanes(planes, nu):
    if len(planes) == 1 and nu == np.uint8:
        return planes[0]
    out = planes[0].astype(nu)
    for i, p in enumerate(planes[1:], 1):
        out |= p.astype(nu) << (8 * i)
    return out


def _join(planes, fmt, nu):
    if fmt is None:
        return _from_byteplanes(planes, nu)
    e, m = fmt
    ke = -(-e // 8)
    exp, sm = _from_byteplanes(planes[:ke], nu), _from_byteplanes(planes[ke:], nu)
    return ((sm >> m) << (e + m)) | (exp << m) | (sm & ((1 << m) - 1))


# ------------------------------------------------------------------ Huffman (numpy)
def _huff_lengths(freq):
    """Code lengths (<= LMAX) of a Huffman code for 256-symbol frequencies."""
    syms = np.flatnonzero(freq)
    lens = np.zeros(256, np.int64)
    if len(syms) <= 1:
        lens[syms] = 1
        return lens
    heap = [(int(freq[s]), i, [int(s)]) for i, s in enumerate(syms)]
    heapq.heapify(heap)
    tie = len(heap)
    while len(heap) > 1:
        a, b = heapq.heappop(heap), heapq.heappop(heap)
        for s in a[2] + b[2]:
            lens[s] += 1
        heapq.heappush(heap, (a[0] + b[0], tie, a[2] + b[2]))
        tie += 1
    lens = np.minimum(lens, LMAX)
    kraft = int((1 << (LMAX - lens[syms])).sum())
    rare = syms[np.argsort(freq[syms], kind="stable")]       # least frequent first
    while kraft > 1 << LMAX:                                  # lengthen rare codes until valid
        s = next(s for s in rare if lens[s] < LMAX)
        kraft -= 1 << (LMAX - lens[s] - 1)
        lens[s] += 1
    return lens


def _canonical(lens):
    """Canonical codes (MSB first) for code lengths."""
    code, c, prev = np.zeros(256, np.int64), -1, 0
    for s in np.lexsort((np.arange(256), lens)):
        if lens[s]:
            c = (c + 1) << (int(lens[s]) - prev)
            prev = int(lens[s])
            code[s] = c
    return code


def _lane(n):
    """Symbols per lane: ~2 sqrt(n) (a power of 2 in [256, LANE]), so decoding a small plane
    is not dominated by the per-step cost and a large one keeps the lane table small."""
    return min(LANE, max(256, 1 << math.ceil(math.log2(max(2.0, 2 * math.sqrt(n))))))


def _huff_size(freq, lens):
    n = int(freq.sum())
    lane = _lane(n)
    return _HUFF.size + 256 + 2 * -(-n // lane) + (int((freq * lens).sum()) + lane * 8 + 7) // 8


def huff_encode(x, freq=None):
    """uint8 array -> self-describing Huffman blob (n, lane, lengths, lane bit counts, stream)."""
    n = len(x)
    if freq is None:
        freq = torch.bincount(torch.from_numpy(x), minlength=256).numpy()
    lens = _huff_lengths(freq)
    code = _canonical(lens)
    lane = _lane(n)
    lanes = -(-n // lane)
    pad = lanes * lane - n
    if pad:
        x = np.concatenate([x, np.full(pad, int(np.argmax(lens == lens[lens > 0].min())), np.uint8)])
    # one lookup per symbol pair: (code << 5 | length), codes of 2 symbols <= 24 bits
    i = np.arange(65536)
    s0, s1 = (i & 255, i >> 8) if sys.byteorder == "little" else (i >> 8, i & 255)
    pair = ((code[s0] << lens[s1]) | code[s1]) << 5 | (lens[s0] + lens[s1])
    v = pair.astype(np.uint32)[x.view(np.uint16)]
    c, ln = (v >> 5).astype(np.uint64), (v & 31).astype(np.uint8)
    c = (c[0::2] << ln[1::2].astype(np.uint64)) | c[1::2]     # 4 symbols, <= 48 bits
    ln = (ln[0::2] + ln[1::2]).astype(np.int64)
    end = np.cumsum(ln)
    start = end - ln
    total = int(end[-1]) if len(end) else 0
    lane_bits = np.diff(np.append(start[::lane // 4], total)).astype(np.uint16)
    w = start >> 6
    sh = 64 - (start & 63) - ln                               # < 0: the code spills into w + 1
    spill = np.flatnonzero(sh < 0)
    a = c << np.maximum(sh, 0).astype(np.uint64)
    a[spill] = c[spill] >> (-sh[spill]).astype(np.uint64)
    words = np.zeros(total // 64 + 2, np.uint64)
    if len(w):
        first = np.flatnonzero(np.r_[True, w[1:] != w[:-1]])
        words[w[first]] = np.add.reduceat(a, first)           # codes never overlap: sum == or
        words[w[spill] + 1] += c[spill] << (64 + sh[spill]).astype(np.uint64)
    stream = words.astype(">u8").view(np.uint8)[:(total + 7) // 8]
    return b"".join((_HUFF.pack(n, lane), lens.astype(np.uint8).tobytes(),
                     lane_bits.astype("<u2").tobytes(),
                     stream.tobytes()))


def huff_decode(buf):
    """Inverse of huff_encode."""
    buf = memoryview(buf)
    _check(len(buf) >= _HUFF.size + 256, "Huffman header")
    n, lane = _HUFF.unpack_from(buf)
    lens = np.frombuffer(buf, np.uint8, 256, _HUFF.size).astype(np.int64)
    used = lens > 0
    _check(0 < lane <= LANE and lane % 4 == 0 and lens.max() <= LMAX and (n == 0 or used.any())
           and int((1 << (LMAX - lens[used])).sum()) <= 1 << LMAX, "Huffman table")
    if n == 0:
        return np.empty(0, np.uint8)
    lanes = -(-n // lane)
    p = _HUFF.size + 256
    _check(len(buf) >= p + 2 * lanes, "Huffman lanes")
    lane_bits = np.frombuffer(buf, "<u2", lanes, p).astype(np.int64)
    stream = np.frombuffer(buf, np.uint8, offset=p + 2 * lanes)
    _check(int(lane_bits.sum()) <= 8 * len(stream), "Huffman stream length")
    code = _canonical(lens)
    lut = np.zeros(1 << LMAX, np.uint16)                       # symbol | length << 8
    for s in np.flatnonzero(used):
        lo = int(code[s]) << (LMAX - int(lens[s]))
        lut[lo:lo + (1 << (LMAX - int(lens[s])))] = s | int(lens[s]) << 8
    b = np.concatenate([stream, np.zeros(4, np.uint8)]).astype(np.uint32)
    win = (b[:-3] << 24) | (b[1:-2] << 16) | (b[2:-1] << 8) | b[3:]   # 32 bits at every byte
    pos = np.concatenate([[0], np.cumsum(lane_bits)[:-1]]).astype(np.int64)
    out = np.empty((lane, lanes), np.uint8)
    mask, top = (1 << LMAX) - 1, 32 - LMAX
    try:
        for j in range(lane):
            v = lut[(win[pos >> 3] >> (top - (pos & 7)).astype(np.uint32)) & mask]
            out[j] = v
            pos += v >> 8
    except IndexError:
        _check(False, "Huffman stream overrun")
    _check(bool((pos <= 8 * len(stream)).all()), "Huffman stream overrun")
    return np.ascontiguousarray(out.T).reshape(-1)[:n]


# ------------------------------------------------------------------ planes -> streams
def _sample(p):
    if len(p) <= 4 * SAMPLE:
        return None
    q = SAMPLE // 4
    return np.concatenate([p[o:o + q] for o in np.linspace(0, len(p) - q, 4).astype(np.int64)])


def _code_plane(p, level, coder, threads=0, dry=False):
    """uint8 plane -> (method, stored bytes) with the smallest stored size; dry=True returns
    (method, estimated size) instead."""
    n = len(p)
    best = ("raw", n)
    if n < 64:
        return best if dry else ("raw", memoryview(p))
    cz = zstd.ZstdCompressor(level=level, threads=threads)
    s = _sample(p)
    est = None if s is None else len(cz.compress(s)) * n / len(s)
    freq = None
    if coder == "huff":
        freq = torch.bincount(torch.from_numpy(p), minlength=256).numpy()
        hs = _huff_size(freq, _huff_lengths(freq))
        if hs < best[1]:
            best = ("huff", hs)
    z = None
    if est is None or est < 0.98 * best[1]:
        if dry and est is not None:
            z_size = est
        else:
            z = cz.compress(p)
            z_size = len(z)
        if z_size < best[1]:
            best = ("zstd", z_size)
    if dry:
        return best
    if best[0] == "huff":
        return "huff", huff_encode(p, freq)
    return best[0], (z if best[0] == "zstd" else memoryview(p))


def _decode_plane(m, blob, n):
    if m == "raw":
        out = np.frombuffer(blob, np.uint8)
    elif m == "zstd":
        try:
            out = np.frombuffer(zstd.ZstdDecompressor().decompress(blob, max_output_size=n),
                                np.uint8)
        except zstd.ZstdError as e:
            raise ValueError(f"corrupt floatzip data: {e}") from e
    elif m == "huff":
        out = huff_decode(blob)
    else:
        raise ValueError(f"corrupt floatzip data: plane method {m!r}")
    _check(len(out) == n, "plane length")
    return out


def _delta_pays(u, r, fmt, level, coder):
    k = min(len(u), 1 << 20)
    size = lambda x: sum(_code_plane(p, level, coder, dry=True)[1] for p in _split(x, fmt))  # noqa: E731
    return size(u[:k] ^ r[:k]) < 0.97 * size(u[:k])


def _le_crc(u):
    return zlib.crc32(u if sys.byteorder == "little" or u.dtype.itemsize == 1 else u.byteswap())


def _ref_as(ref, dtype):
    """The reference tensor in the dtype it is XORed in (floats of another dtype rounded)."""
    if ref.dtype != dtype and ref.is_floating_point() and dtype.is_floating_point:
        return ref.to(dtype)
    return ref


def encode(t, write, ref=None, level=1, coder="zstd", threads=0):
    """Write tensor t's plane streams with write(bytes) -> offset; returns its descriptor.
    ref: a tensor of the same shape (and dtype, or another float dtype) to XOR against when
    that is smaller."""
    if coder not in CODERS:
        raise ValueError(f"coder must be one of {CODERS}, got {coder!r}")
    dt = str(t.dtype).split(".")[-1]
    if dt not in _DTYPES or t.layout != torch.strided or t.is_quantized:
        raise TypeError(f"floatzip cannot store a {t.dtype} / {t.layout} tensor")
    fmt = _layout(t.dtype)[2]
    u = _bits(t)
    r, ref_dtype = None, None
    if ref is not None and tuple(ref.shape) == tuple(t.shape) and _ref_as(ref, t.dtype).dtype == t.dtype:
        ref_dtype = str(ref.dtype).split(".")[-1]
        r = _bits(_ref_as(ref, t.dtype))
        if not len(u) or not _delta_pays(u, r, fmt, level, coder):
            r = None
    segs = []
    for s0 in range(0, max(len(u), 1), SEG):
        x = u[s0:s0 + SEG] if r is None else u[s0:s0 + SEG] ^ r[s0:s0 + SEG]
        planes = []
        for p in _split(x, fmt):
            m, blob = _code_plane(p, level, coder, threads)
            planes.append({"m": m, "n": len(p), "c": len(blob), "off": write(blob),
                           "crc": zlib.crc32(p)})
        segs.append(planes)
    d = {"dtype": dt, "shape": list(t.shape), "delta": r is not None, "segs": segs}
    if r is not None:
        d.update(ref_dtype=ref_dtype, tcrc=_le_crc(u))
    return d


def decode(d, read, ref=None):
    """Descriptor (from encode) -> tensor; read(offset, size) -> bytes; ref as at encode."""
    _check(isinstance(d, dict) and d.get("dtype") in _DTYPES, "dtype")
    dtype = _DTYPES[d["dtype"]]
    shape = d.get("shape")
    _check(isinstance(shape, list) and all(isinstance(s, int) and s >= 0 for s in shape), "shape")
    base, mult, fmt = _layout(dtype)
    size = torch.empty((), dtype=base).element_size()
    ti, nu, ns = _INT[size]
    n = math.prod(shape) * mult
    out = np.empty(n, nu)
    rb = None
    if d.get("delta"):
        _check(ref is not None and list(ref.shape) == shape
               and str(ref.dtype).split(".")[-1] == d.get("ref_dtype", d["dtype"])
               and _ref_as(ref, dtype).dtype == dtype, "delta without a matching reference tensor")
        rb = _bits(_ref_as(ref, dtype))
    pos, segs = 0, d.get("segs")
    _check(isinstance(segs, list) and segs, "segments")
    for planes in segs:
        _check(isinstance(planes, list) and len(planes) == _n_planes(fmt, size), "planes")
        ps = []
        for pl in planes:
            _check(isinstance(pl, dict) and all(isinstance(pl.get(k), int) and pl[k] >= 0
                                                for k in ("n", "c", "off", "crc")), "plane entry")
            blob = read(pl["off"], pl["c"])
            _check(len(blob) == pl["c"], "plane runs past the data")
            p = _decode_plane(pl.get("m"), blob, pl["n"])
            _check(zlib.crc32(p) == pl["crc"], "plane checksum")
            ps.append(p)
        k = len(ps[0])
        _check(all(len(p) == k for p in ps) and pos + k <= n, "segment length")
        x = _join(ps, fmt, nu)
        if rb is not None:
            x = x ^ rb[pos:pos + k]
        out[pos:pos + k] = x
        pos += k
    _check(pos == n, "tensor length")
    if "tcrc" in d and _le_crc(out) != d["tcrc"]:
        raise ValueError("floatzip: a delta tensor does not match its reference (checksum of the "
                         "decoded values); the reference changed since the file was written")
    t = torch.from_numpy(out.view(ns)).view(base)
    if dtype.is_complex:
        return torch.view_as_complex(t.reshape(*shape, 2))
    return t.view(dtype).reshape(shape)


# ------------------------------------------------------------------ checkpoint trees
def _pack(o, tensors, path):
    """Object tree -> JSON-able tree; tensors are appended to `tensors` as (path, tensor)."""
    if isinstance(o, torch.Tensor):
        tensors.append((path, o))
        return {_T: len(tensors) - 1}
    if o is None or isinstance(o, (bool, str)):
        return o
    if isinstance(o, int):
        return int(o)
    if isinstance(o, float):
        return float(o)
    if isinstance(o, (list, tuple)):
        v = [_pack(x, tensors, f"{path}/{i}") for i, x in enumerate(o)]
        return {_TUP: v} if isinstance(o, tuple) else v
    if isinstance(o, dict):
        items = [[_pack(k, tensors, f"{path}/{k}"), _pack(v, tensors, f"{path}/{k}")]
                 for k, v in o.items()]
        if isinstance(o, collections.OrderedDict):
            d = {_ODICT: items}
            if isinstance(getattr(o, "_metadata", None), dict):   # module versions of state_dict()
                d[_META] = _pack(o._metadata, [], path)
            return d
        if all(isinstance(k, str) and not k.startswith("\0") for k in o):
            return {k: v for (k, _), (_, v) in zip(o.items(), items)}
        return {_DICT: items}
    if isinstance(o, (bytes, bytearray)):
        return {_BYTES: base64.b64encode(bytes(o)).decode()}
    if isinstance(o, torch.dtype):
        return {_DTYPE: str(o).split(".")[-1]}
    if isinstance(o, torch.device):
        return {_DEVICE: str(o)}
    raise TypeError(f"floatzip cannot store a {type(o).__name__} (at {path or '/'})")


def _unpack(o, tensors):
    if isinstance(o, list):
        return [_unpack(x, tensors) for x in o]
    if not isinstance(o, dict):
        return o
    if not any(isinstance(k, str) and k.startswith("\0") for k in o):
        return {k: _unpack(v, tensors) for k, v in o.items()}
    if _T in o:
        _check(isinstance(o[_T], int) and 0 <= o[_T] < len(tensors), "tensor reference")
        return tensors[o[_T]]
    if _TUP in o:
        return tuple(_unpack(o[_TUP], tensors))
    if _DICT in o or _ODICT in o:
        items = o.get(_DICT, o.get(_ODICT))
        _check(isinstance(items, list) and all(isinstance(i, list) and len(i) == 2 for i in items),
               "dict items")
        d = (dict if _DICT in o else collections.OrderedDict)(
            (_unpack(k, tensors), _unpack(v, tensors)) for k, v in items)
        if _META in o:
            d._metadata = _unpack(o[_META], [])
        return d
    if _BYTES in o:
        return base64.b64decode(o[_BYTES])
    if _DTYPE in o:
        dt = getattr(torch, str(o[_DTYPE]), None)
        _check(isinstance(dt, torch.dtype), "dtype value")
        return dt
    if _DEVICE in o:
        try:
            return torch.device(str(o[_DEVICE]))
        except RuntimeError as e:
            raise ValueError(f"corrupt floatzip data: device {o[_DEVICE]!r}") from e
    _check(False, f"tag {sorted(o)}")


def _storage_key(t):
    if t.numel() == 0 or t.device.type == "meta":
        return None
    return (t.untyped_storage().data_ptr(), t.storage_offset(), tuple(t.shape), tuple(t.stride()),
            t.dtype, t.device.type)


def is_floatzip(path):
    try:
        with open(path, "rb") as f:
            return f.read(len(MAGIC)) == MAGIC
    except (OSError, TypeError):
        return False


class Reader:
    """A floatzip file opened for reading: header, tensor table, tensors by path."""

    def __init__(self, path):
        self.path = os.fspath(path)
        with open(self.path, "rb") as f:
            _check(f.read(len(MAGIC)) == MAGIC, f"{self.path} is not a floatzip file")
            f.seek(0, os.SEEK_END)
            size = f.tell()
            _check(size >= 2 * len(MAGIC) + TRAILER.size, "file too short")
            f.seek(size - len(MAGIC) - TRAILER.size)
            hoff, hlen, crc = TRAILER.unpack(f.read(TRAILER.size))
            _check(f.read() == MAGIC and len(MAGIC) <= hoff and
                   hoff + hlen == size - len(MAGIC) - TRAILER.size, "trailer")
            f.seek(hoff)
            h = f.read(hlen)
        _check(zlib.crc32(h) == crc, "header checksum")
        self.header = json.loads(h)
        self.data_end = hoff
        _check(self.header.get("version") == VERSION and isinstance(self.header.get("tensors"), list),
               "version")
        self.paths = {e.get("path"): i for i, e in enumerate(self.header["tensors"])}
        self._ref = None
        self._cache = {}

    @property
    def id(self):
        return self.header.get("id")

    def _read(self, f):
        def read(off, n):
            _check(len(MAGIC) <= off and off + n <= self.data_end, "stream offset")
            f.seek(off)
            return f.read(n)
        return read

    # the delta-reference interface (shared with SafetensorsRef)
    def ref_key(self, path):
        return path if path in self.paths else None

    def ref_has(self, key):
        return key in self.paths

    def ref_get(self, key):
        return self.tensor(self.paths[key], cache=False)

    def ref_info(self, dst):
        return {"file": os.path.relpath(os.path.abspath(self.path), os.path.dirname(os.path.abspath(dst))),
                "id": self.id}

    def ref_reader(self, ref=None):
        """This file's delta reference, a Reader or SafetensorsRef (None if it has none)."""
        info = self.header.get("ref")
        if not info:
            return None
        if isinstance(ref, (Reader, SafetensorsRef)):
            r = ref
        elif self._ref is not None and ref is None:
            return self._ref
        elif info.get("kind") == "safetensors":
            r = SafetensorsRef(info.get("files", []) if ref is None else ref, info.get("prefix", "/"))
        elif ref is not None:
            r = Reader(ref)
        else:
            p = os.path.join(os.path.dirname(os.path.abspath(self.path)), info["file"])
            if not os.path.exists(p):
                raise FileNotFoundError(f"{self.path} is a delta against {info['file']}, which "
                                        f"is not next to it (pass ref=)")
            r = Reader(p)
        if r.id != info.get("id"):
            raise ValueError(f"{self.path}: reference {r.path} is not the file it was written "
                             f"against (id {r.id} != {info.get('id')})")
        self._ref = r
        return r

    def tensor(self, i, f=None, ref=None, cache=True):
        """Tensor number i of the table (aliases resolved)."""
        if i in self._cache:
            return self._cache[i]
        e = self.header["tensors"][i]
        if "alias" in e:
            _check(isinstance(e["alias"], int) and 0 <= e["alias"] < i, "alias")
            t = self.tensor(e["alias"], f, ref, cache)
        else:
            rt = None
            if e.get("delta"):
                rr = self.ref_reader(ref)
                key = e.get("ref_key", e.get("path"))
                _check(rr is not None and rr.ref_has(key), f"delta of {e.get('path')} "
                       "without its reference tensor")
                rt = rr.ref_get(key)
            if f is None:
                with open(self.path, "rb") as fh:
                    t = decode(e, self._read(fh), rt)
            else:
                t = decode(e, self._read(f), rt)
        if cache:
            self._cache[i] = t
        return t

    def get(self, path):
        """The tensor stored at a tree path (e.g. '/model/head.weight'), or None."""
        i = self.paths.get(path)
        return None if i is None else self.tensor(i, cache=False)

    def load(self, ref=None):
        """The saved object tree (aliased tensors come back shared)."""
        with open(self.path, "rb") as f:
            tensors = [self.tensor(i, f, ref) for i in range(len(self.header["tensors"]))]
        self._cache = {}
        return _unpack(self.header["tree"], tensors)


class SafetensorsRef:
    """.safetensors files (e.g. a fine-tune's base model) as a delta reference. Tree path
    `prefix + name` refers to the tensor `name`, or to `name` without its first component
    (`transformer.h.0.attn.c_attn.weight` -> `h.0.attn.c_attn.weight`). Its id hashes each
    file's size and header (names, dtypes, shapes, offsets); the values are checked by the
    per-tensor checksums of the delta file."""

    def __init__(self, files, prefix="/"):
        import hashlib
        from safetensors import safe_open
        self.files = [os.path.abspath(f) for f in ([files] if isinstance(files, (str, os.PathLike))
                                                   else files)]
        self.prefix, self._open, self.where = prefix, safe_open, {}
        self.path = ", ".join(self.files)
        h = hashlib.sha256()
        for f in self.files:
            if not os.path.exists(f):
                raise FileNotFoundError(f"delta reference {f} is missing (pass ref=)")
            with open(f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                h.update(struct.pack("<QQ", os.path.getsize(f), n) + fh.read(n))
            with safe_open(f, "pt") as st:
                self.where.update({k: f for k in st.keys()})
        self.id = "safetensors:" + h.hexdigest()[:32]

    def ref_key(self, path):
        if not path.startswith(self.prefix):
            return None
        name = path[len(self.prefix):]
        for k in (name, name.split(".", 1)[-1]):
            if k in self.where:
                return k
        return None

    def ref_has(self, key):
        return key in self.where

    def ref_get(self, key):
        with self._open(self.where[key], "pt") as st:
            return st.get_tensor(key)

    def ref_info(self, dst):
        return {"kind": "safetensors", "files": self.files, "prefix": self.prefix, "id": self.id}


def needs(ref, path):
    """True if decoding a delta against `ref` (a floatzip path or Reader) needs the file
    `path`: it is `ref` or a file `ref` is itself a delta against (followed next to it)."""
    if not isinstance(ref, Reader):
        if isinstance(ref, SafetensorsRef) or not is_floatzip(ref):
            return False
        ref = Reader(ref)
    dst, seen = os.path.realpath(path), set()
    while ref is not None and os.path.realpath(ref.path) not in seen:
        if os.path.realpath(ref.path) == dst:
            return True
        seen.add(os.path.realpath(ref.path))
        info = ref.header.get("ref") or {}
        nxt = os.path.join(os.path.dirname(os.path.abspath(ref.path)), str(info.get("file") or ""))
        try:                                    # found where Reader.ref_reader looks for it
            ref = Reader(nxt) if (info.get("kind") != "safetensors" and info.get("file")
                                  and is_floatzip(nxt)) else None
        except ValueError:                      # a damaged file ends the chain
            ref = None
    return False


def save(path, obj, ref=None, level=1, coder="zstd", threads=0):
    """Write obj (nested dict / list / tuple of tensors, numbers, strings, None, bytes) to
    `path`; returns the file size. ref: a floatzip file (path or Reader) or a SafetensorsRef
    to store tensors as XOR deltas against; level / threads: zstd's; coder: 'zstd' or 'huff'."""
    if coder not in CODERS:
        raise ValueError(f"coder must be one of {CODERS}, got {coder!r}")
    tensors = []
    tree = _pack(obj, tensors, "")
    rr = None if ref is None else (ref if isinstance(ref, (Reader, SafetensorsRef)) else Reader(ref))
    if isinstance(rr, Reader) and needs(rr, path):
        raise ValueError(f"{path}: a delta cannot overwrite its own reference (or a file it needs)")
    entries, first = [], {}
    with open(path, "wb") as f:
        f.write(MAGIC)
        pos = [len(MAGIC)]

        def write(b):
            off = pos[0]
            f.write(b)
            pos[0] += len(b)
            return off

        for i, (p, t) in enumerate(tensors):
            key = _storage_key(t)
            if key is not None and key in first:          # tied / shared tensor: store once
                entries.append({"path": p, "alias": first[key]})
                continue
            if key is not None:
                first[key] = i
            rk = rr.ref_key(p) if rr is not None else None
            d = encode(t, write, None if rk is None else rr.ref_get(rk), level, coder, threads)
            if d["delta"]:
                d["ref_key"] = rk
            entries.append({"path": p, **d})
        header = json.dumps({
            "format": "floatzip", "version": VERSION, "id": uuid.uuid4().hex, "coder": coder,
            "level": level, "byteorder": "little", "tree": tree, "tensors": entries,
            "ref": None if rr is None else rr.ref_info(path)}).encode()
        hoff = pos[0]
        f.write(header)
        f.write(TRAILER.pack(hoff, len(header), zlib.crc32(header)))
        f.write(MAGIC)
    return hoff + len(header) + TRAILER.size + len(MAGIC)


def load(path, ref=None):
    """floatzip file -> the saved object tree (tensors on the CPU). ref: the delta reference
    (a path or Reader; safetensors file paths or a SafetensorsRef) when it is not where it was
    when the file was written."""
    return Reader(path).load(ref)


def stats(path):
    """{'bytes', 'raw_bytes', 'tensors', 'delta_tensors', 'planes': {method: [raw, stored]}}."""
    h = Reader(path).header
    out = {"bytes": os.path.getsize(path), "raw_bytes": 0, "tensors": 0, "delta_tensors": 0,
           "planes": {}}
    for e in h["tensors"]:
        if "alias" in e:
            continue
        out["tensors"] += 1
        out["delta_tensors"] += bool(e.get("delta"))
        for planes in e["segs"]:
            for pl in planes:
                out["raw_bytes"] += pl["n"]
                acc = out["planes"].setdefault(pl["m"], [0, 0])
                acc[0] += pl["n"]
                acc[1] += pl["c"]
    return out
