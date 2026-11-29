"""Reference numbers for TokPack v3: empirical order-0..3 entropies of a token stream (in-sample,
model cost free, computed out of core), and optionally whole-stream compressors without random
access (xz -9e, zstd -19 --long) on its global-rank LEB128 bytes.

    python3 experiments/tokpack3_refs.py --src TRAIN.npy --out refs.json [--n N] [--whole]
"""
import argparse
import json
import lzma
import os
import resource
import sys
import time

import numpy as np
import zstandard as zstd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bantamtrain.data.tokpack import leb128_encode  # noqa: E402

BLOCK = 1 << 22


def cond_entropy(t, V, k, parts=8):
    """H(X_i | X_{i-k..i-1}) in bits, -sum n(c,x) log2(n(c,x)/n(c)) / N, contexts partitioned
    by their first token so each part is complete."""
    n = len(t) - k
    if k == 0:
        c = np.zeros(V, np.int64)
        for s in range(0, len(t), BLOCK):
            c += np.bincount(np.asarray(t[s:s + BLOCK], np.int64), minlength=V)
        c = c[c > 0].astype(np.float64)
        return float(-(c * np.log2(c / c.sum())).sum() / c.sum()), int(len(c))
    edges = np.linspace(0, V, parts + 1).astype(np.int64)
    tot, distinct = 0.0, 0
    for p in range(parts):
        keys = []
        for s in range(0, n, BLOCK):
            e = min(s + BLOCK, n)
            first = np.asarray(t[s:e], np.int64)
            sel = np.flatnonzero((first >= edges[p]) & (first < edges[p + 1]))
            key = first[sel]
            for i in range(1, k + 1):
                key = key * V + np.asarray(t[s + i:e + i], np.int64)[sel]
            keys.append(key)
        u, cnt = np.unique(np.concatenate(keys), return_counts=True)
        del keys
        cx = u // V
        st = np.flatnonzero(np.concatenate([[True], cx[1:] != cx[:-1]])) if len(u) else st
        nc = np.repeat(np.add.reduceat(cnt, st), np.diff(np.append(st, len(cnt))))
        c = cnt.astype(np.float64)
        tot += float(-(c * np.log2(c / nc)).sum())
        distinct += len(u)
    return tot / n, distinct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--n", type=int, default=0, help="first N tokens only (0: all)")
    ap.add_argument("--max_order", type=int, default=3)
    ap.add_argument("--whole", action="store_true", help="also xz / zstd-long whole stream")
    args = ap.parse_args()
    t = np.load(args.src, mmap_mode="r")
    if args.n:
        t = t[:args.n]
    V, N = args.vocab, len(t)
    res = {"command": " ".join([sys.executable] + sys.argv), "tokens": int(N),
           "note": "H_k = empirical conditional entropy given the k previous tokens, counted on "
                   "the stream itself: no model cost, so a lower bound only for a coder whose "
                   "order-k statistics are free"}
    for k in range(args.max_order + 1):
        t0 = time.time()
        h, d = cond_entropy(t, V, k)
        res[f"H{k}"] = h
        res[f"distinct_{k + 1}grams"] = d
        res[f"H{k}_seconds"] = time.time() - t0
        print(k, h, d, flush=True)
    if args.whole:
        counts = np.bincount(np.asarray(t, np.int64), minlength=V)
        r2t = np.argsort(-counts, kind="stable")
        t2r = np.empty(V, np.uint32)
        t2r[r2t] = np.arange(V)
        raw = b"".join(leb128_encode(t2r[np.asarray(t[s:s + BLOCK])]).tobytes()
                       for s in range(0, N, BLOCK))
        t0 = time.time()
        xz = len(lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME))
        res["whole_xz9e_rank_leb128"] = {"bytes": xz, "bits_per_token": 8 * xz / N,
                                         "seconds": time.time() - t0}
        t0 = time.time()
        p = zstd.ZstdCompressionParameters.from_level(19, window_log=27, enable_ldm=True)
        zl = len(zstd.ZstdCompressor(compression_params=p).compress(raw))
        res["whole_zstd19_long27_rank_leb128"] = {"bytes": zl, "bits_per_token": 8 * zl / N,
                                                  "seconds": time.time() - t0}
        print(res["whole_xz9e_rank_leb128"], res["whole_zstd19_long27_rank_leb128"], flush=True)
    res["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
