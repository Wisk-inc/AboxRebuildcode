"""GridPack v2 chunk coding: predicted integer residuals in context-split zstd streams.

v2 keeps GridPack v1's quantizer, so the same err_frac gives the same integers q and
bit-identical reconstructions; only the lossless coding of q changes. Everything below
works on the integers, so the error bound stays the quantizer's and does not accumulate.

1. Prediction. The first step of a chunk uses the 2-D Lorenzo predictor,
   e = q - q[y, x-1] - q[y-1, x] + q[y-1, x-1]. Later steps, predictor "lpc":
   p = q[t-1] + round(sum_k w[c, y, k] f_k), 11 features of the five previous steps (the
   last change and its four neighbours, centred gradients and Laplacians of q[t-1], the
   changes one and three steps before that; lags before the chunk start repeat its first
   step). The weights are least-squares fits per channel and latitude row, stored in 2.14
   fixed point, so encoder and decoder compute p in exact int64 arithmetic. The residual
   is then differenced along x (e[x] - e[x-1]); the weights are fitted for that target.
   Predictor "delta" is v1's p = q[t-1], with no spatial difference.
2. Zigzag (sign in the low bit), so small residuals of either sign have zero high bytes.
3. Context split: each residual goes to one of 15 streams per channel, chosen from data the
   decoder already has: the chunk's first step, its second step, or one of 13 classes of
   the 3x3 sum of |e| at the same place one step earlier (local volatility). Each stream is
   byte-shuffled and zstd-compressed alone (min_match 7: short matches in near-random
   residual bytes cost more than literals), so its Huffman stage fits one distribution.

Chunk payload: u32[C * 15] frame lengths (0 = empty stream) | zstd frames, each holding
[width byte][byte-shuffled uint{8,16,32} zigzag residuals in (t, y, x) order].
"""
import numpy as np
import zstandard as zstd

QMAX = 2 ** 24 - 1          # |q| bound: float32 represents every integer up to 2^24
WSHIFT = 14                 # weights are int(round(w * 2^WSHIFT))
WCLIP = 8.0                 # |w| <= 8 keeps every product and sum far inside int64
N_VOL = 13                  # volatility classes
N_STREAMS = 2 + N_VOL       # per channel: step 0, step 1, then by volatility class
N_FEAT = 11
PREDICTORS = ("lpc", "delta")
# class j holds 3x3 sums S with 2*log2(1 + S/9) in [j, j+1); integer thresholds
THRESHOLDS = [int(np.ceil(9 * (2 ** (j / 2) - 1))) for j in range(1, N_VOL)]
_CLASS = np.searchsorted(THRESHOLDS, np.arange(THRESHOLDS[-1] + 1), side="right").astype(np.int16)


def _sx(a, k):
    """Value at x - k for k = +-1 (periodic in longitude)."""
    if k > 0:
        return np.concatenate([a[..., -1:], a[..., :-1]], axis=-1)
    return np.concatenate([a[..., 1:], a[..., :1]], axis=-1)


def _sy(a, k):
    """Value at y - k for k = +-1 (edge rows repeat)."""
    if k > 0:
        return np.concatenate([a[..., :1, :], a[..., :-1, :]], axis=-2)
    return np.concatenate([a[..., 1:, :], a[..., -1:, :]], axis=-2)


def _dx(a):
    """a[x] - a[x-1], first column kept (inverse: cumsum along x)."""
    b = a.copy()
    b[..., 1:] -= a[..., :-1]
    return b


def _lorenzo2(a):
    b = _dx(a)
    b[..., 1:, :] -= b[..., :-1, :].copy()
    return b


def _unlorenzo2(e):
    return np.cumsum(np.cumsum(e, axis=-1), axis=-2)


def features(q1, q2, q3, q4, q5):
    """The 11 lpc features (int64) from q[t-1] ... q[t-5], each (..., C, H, W)."""
    d1 = q1 - q2
    return [d1, _sy(d1, 1) - d1, _sy(d1, -1) - d1, _sx(d1, 1) - d1, _sx(d1, -1) - d1,
            _sx(q1, 1) - _sx(q1, -1), _sy(q1, 1) - _sy(q1, -1),
            _sx(q1, 1) + _sx(q1, -1) - 2 * q1, _sy(q1, 1) + _sy(q1, -1) - 2 * q1,
            q4 - q5, q2 - q3]


def stencil(wint):
    """Feature weights (C, H, 11) -> weights (C, H, 12, 1) of the taps _predict sums: the same
    integer sum_k w_k f_k, written per shifted input (fewer array operations)."""
    w = [wint[:, :, k] for k in range(N_FEAT)]
    s = [w[0] - w[1] - w[2] - w[3] - w[4], w[1], w[2], w[3], w[4], -2 * w[7] - 2 * w[8],
         w[5] + w[7], w[7] - w[5], w[6] + w[8], w[8] - w[6], w[9], w[10]]
    return np.stack(s, 2)[..., None]


def _predict(lags, sw):
    """lpc prediction of q[t] from lags = (q[t-1], ..., q[t-5]); sw = stencil(weights)."""
    q1, q2, q3, q4, q5 = lags
    d1 = q1 - q2
    acc = d1 * sw[:, :, 0]
    tmp = np.empty_like(acc)
    for j, f in enumerate((_sy(d1, 1), _sy(d1, -1), _sx(d1, 1), _sx(d1, -1), q1,
                           _sx(q1, 1), _sx(q1, -1), _sy(q1, 1), _sy(q1, -1), q4 - q5, q2 - q3), 1):
        acc += np.multiply(f, sw[:, :, j], out=tmp)
    acc += 1 << (WSHIFT - 1)
    acc >>= WSHIFT
    acc += q1
    return np.clip(acc, -QMAX, QMAX, out=acc)


def _lags(q, t):
    """(q[t-1], ..., q[t-5]) for index array t; lags before the chunk start repeat step 0."""
    return tuple(q[np.maximum(t - j, 0)] for j in range(1, 6))


def _residual(q, lags, predictor, sw):
    if predictor == "delta":
        return q - lags[0]
    return _dx(q - _predict(lags, sw))


def _volatility(e_prev):
    """Context class 0..N_VOL-1 from |e| summed over the 3x3 neighbourhood one step back."""
    a = np.abs(e_prev)
    s = a + _sx(a, 1) + _sx(a, -1)
    s = s + _sy(s, 1) + _sy(s, -1)
    return _CLASS[np.minimum(s, THRESHOLDS[-1])]     # = searchsorted(THRESHOLDS, s, "right")


def _zigzag(e):
    return ((e << 1) ^ (e >> 63)).astype(np.uint64)


def _unzigzag(z):
    z = z.astype(np.int64)
    return (z >> 1) ^ -(z & 1)


def _shuffle(u, w):
    b = u.astype(f"<u{w}").view(np.uint8).reshape(-1, w)
    return np.ascontiguousarray(b.T).tobytes()


def _unshuffle(raw, w):
    b = np.frombuffer(raw, dtype=np.uint8).reshape(w, -1)
    return np.ascontiguousarray(b.T).view(f"<u{w}").reshape(-1)


def compressor(level):
    """zstd at `level` with min_match 7 (see module docstring)."""
    p = zstd.ZstdCompressionParameters.from_level(level, min_match=7)
    return zstd.ZstdCompressor(compression_params=p)


def fit_weights(chunks, H):
    """Least-squares lpc weights (C, H, 11) int64 from an iterable of int64 chunks (t, C, H, W)."""
    ata = atb = None
    for q in chunks:
        if len(q) < 2:
            continue
        t = np.arange(1, len(q))
        lags = _lags(q, t)
        A = np.stack([_dx(f) for f in features(*lags)], -1).astype(np.float64)  # t C H W K
        b = _dx(q[1:] - lags[0]).astype(np.float64)
        C, W = A.shape[1], A.shape[3]
        A = A.transpose(1, 2, 0, 3, 4).reshape(C, H, -1, N_FEAT)
        b = b.transpose(1, 2, 0, 3).reshape(C, H, -1, 1)
        g, r = A.transpose(0, 1, 3, 2) @ A, A.transpose(0, 1, 3, 2) @ b
        ata, atb = (g, r) if ata is None else (ata + g, atb + r)
    if ata is None:
        return None
    w = np.zeros(ata.shape[:3])
    for c in range(ata.shape[0]):
        for y in range(H):
            g = ata[c, y] + np.eye(N_FEAT) * (1e-9 * np.trace(ata[c, y]) / N_FEAT + 1e-9)
            w[c, y] = np.linalg.lstsq(g, atb[c, y, :, 0], rcond=None)[0]
    w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
    return np.round(np.clip(w, -WCLIP, WCLIP) * (1 << WSHIFT)).astype(np.int64)


def _contexts(e):
    """Stream index within the channel for every residual of a chunk (t, C, H, W)."""
    k = np.empty(e.shape, np.int64)
    k[0] = 0
    if len(e) > 1:
        k[1] = 1
    if len(e) > 2:
        k[2:] = _volatility(e[1:-1]) + 2
    return k


def encode_chunk(q, predictor, sw, cctx):
    """int64 q (t, C, H, W) -> payload bytes; sw = stencil(weights) for "lpc"."""
    n, C = q.shape[:2]
    e = np.empty_like(q)
    e[0] = _lorenzo2(q[0])
    if n > 1:
        t = np.arange(1, n)
        e[1:] = _residual(q[1:], _lags(q, t), predictor, sw)
    key = (np.arange(C).reshape(1, C, 1, 1) * N_STREAMS + _contexts(e)).ravel().astype(np.int16)
    order = np.argsort(key, kind="stable")      # by stream, then (t, y, x) as decoded
    z = _zigzag(e.ravel()[order])
    cnt = np.bincount(key, minlength=C * N_STREAMS)
    lens, frames, pos = [], [], 0
    for m in cnt:
        if m == 0:
            lens.append(0)
            continue
        v = z[pos:pos + m]
        pos += m
        top = int(v.max())
        w = 1 if top < 1 << 8 else 2 if top < 1 << 16 else 4
        f = cctx.compress(bytes([w]) + _shuffle(v, w))
        lens.append(len(f))
        frames.append(f)
    return np.asarray(lens, "<u4").tobytes() + b"".join(frames)


def stream_sizes(payload, C):
    """Compressed bytes per channel of one chunk payload."""
    lens = np.frombuffer(payload[:4 * C * N_STREAMS], "<u4").astype(np.int64)
    return lens.reshape(C, N_STREAMS).sum(1) + 4 * N_STREAMS


def decode_chunk(payload, n, shape, predictor, sw, dctx):
    """Inverse of encode_chunk: int64 q (n, C, H, W)."""
    C, H, W = shape
    ns = C * N_STREAMS
    lens = np.frombuffer(payload[:4 * ns], "<u4").astype(np.int64)
    pos, vals, base = 4 * ns, [], np.zeros(ns, np.int64)
    total = 0
    for j, m in enumerate(lens):
        base[j] = total
        if m:
            raw = dctx.decompress(payload[pos:pos + m])
            pos += m
            v = _unzigzag(_unshuffle(raw[1:], raw[0]))
            vals.append(v)
            total += len(v)
    if total != n * C * H * W or pos != len(payload):
        raise ValueError("corrupt GridPack v2 chunk")
    allv = np.concatenate(vals) if vals else np.zeros(0, np.int64)
    ptr = np.zeros(ns, np.int64)
    npt = C * H * W
    ar = np.arange(npt)
    chan = np.repeat(np.arange(C, dtype=np.int16) * N_STREAMS, H * W)
    q = np.empty((n, C, H, W), np.int64)
    e = None
    for t in range(n):
        k = 0 if t == 0 else 1 if t == 1 else _volatility(e).ravel() + np.int16(2)
        key = chan + k      # int16: numpy's stable argsort is then a radix sort
        order = np.argsort(key, kind="stable")
        cnt = np.bincount(key, minlength=ns)
        off = base + ptr - (np.cumsum(cnt) - cnt)    # stream start of this step, minus rank base
        ef = np.empty(npt, np.int64)
        ef[order] = allv[off[key[order]] + ar]
        ptr += cnt
        e = ef.reshape(C, H, W)
        if t == 0:
            q[0] = _unlorenzo2(e)
        else:
            lags = tuple(q[max(t - j, 0)] for j in range(1, 6))
            if predictor == "delta":
                q[t] = lags[0] + e
            else:
                q[t] = _predict(lags, sw) + np.cumsum(e, axis=-1)
    return q
