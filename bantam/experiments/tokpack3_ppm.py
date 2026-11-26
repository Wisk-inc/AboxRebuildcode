"""Adaptive (one-pass) PPM-C code length without exclusions, orders 0..K: an honest reference
for context modelling that pays for learning its own statistics (no random access).

    python3 experiments/tokpack3_ppm.py TRAIN.npy VOCAB N_TOKENS MAX_ORDER
"""
import sys, json, time
import numpy as np

def occ_before(key):
    """For each position: number of earlier positions with the same key."""
    o = np.argsort(key, kind="stable")
    ks = key[o]
    start = np.concatenate([[True], ks[1:] != ks[:-1]])
    gidx = np.cumsum(start) - 1
    first = np.flatnonzero(start)
    occ = np.empty(len(key), np.int64)
    occ[o] = np.arange(len(key)) - first[gidx]
    return occ, o, gidx, first

def ppm_bits(t, V, K):
    t = t.astype(np.int64)
    N = len(t)
    # order 0 base: adaptive with escape to uniform
    n_cx, _, _, _ = occ_before(t)
    pos = np.arange(N)
    d0 = np.cumsum(np.concatenate([[0], (n_cx == 0)[:-1].astype(np.int64)]))  # distinct before t
    p = np.where(n_cx > 0, n_cx / np.maximum(pos + d0, 1), np.where(pos > 0, d0 / np.maximum(pos + d0, 1), 1.0) / V)
    res = {"order0": float(-np.log2(p).sum() / N)}
    P = p
    for k in range(1, K + 1):
        ctx = np.zeros(N, np.int64)
        for i in range(1, k + 1):
            prev = np.concatenate([np.full(i, V), t[:-i]])   # V = "before start"
            ctx = ctx * (V + 1) + prev
        n_c, o, gidx, first = occ_before(ctx)
        n_cx, _, _, _ = occ_before(ctx * (V + 1) + t)
        isfirst = (n_cx == 0).astype(np.int64)
        # distinct symbols seen in this context before t: exclusive cumsum of isfirst within ctx group (time order)
        f_sorted = isfirst[o]
        cs = np.cumsum(f_sorted) - f_sorted
        base = cs[first][gidx]
        d_c = np.empty(N, np.int64); d_c[o] = cs - base
        denom = np.maximum(n_c + d_c, 1)
        Pk = np.where(n_cx > 0, n_cx / denom, np.where(n_c > 0, d_c / denom, 1.0) * P)
        res[f"order{k}"] = float(-np.log2(Pk).sum() / N)
        P = Pk
    return res

if __name__ == "__main__":
    path, V, n, K = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    t = np.asarray(np.load(path, mmap_mode="r")[:n])
    t0 = time.time()
    r = ppm_bits(t, V, K)
    r.update(tokens=n, seconds=time.time() - t0)
    print(json.dumps(r))
