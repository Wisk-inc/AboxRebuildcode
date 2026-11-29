"""TokPack v3 vs v2 on a token stream: size, exact round trip, decode speed.

    python3 experiments/tokpack3_eval.py --src TRAIN.npy --v2 train.tokpack --out results.json
        [--segment 128] [--model_tokens 33554432] [--vocab 4096]

--src is a .npy (or raw uint16 .bin) copy of the stream (e.g. the decoded v2 pack); the v3
pack is written next to --work. Timings are wall clock on one thread, repeated --reps times.
"""
import argparse
import json
import os
import platform
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bantamtrain.data import tokpack  # noqa: E402


def timed(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        r = fn()
        ts.append(time.perf_counter() - t0)
    return r, ts


def speeds(tp, rng_seed, reps):
    """Decode speeds of an open TokPack (fresh cache for every measurement)."""
    n, C = len(tp), tp.chunk
    rng = np.random.default_rng(rng_seed)
    nc = tp.h["n_chunks"]
    out = {}
    ids = rng.choice(nc - 1, size=64, replace=False)

    def one_chunk():                       # 64 random chunks, one at a time, cold cache
        tp.cache.clear()
        for i in ids:
            tp._chunk(int(i))
    _, ts = timed(one_chunk, reps)
    out["single_chunk_Mtok_s"] = [64 * C / t / 1e6 for t in ts]

    L = min(1 << 24, n - 1)

    def seq():                             # up to 16M tokens as one long read (v3: batched)
        tp.cache.clear()
        s = int(rng.integers(0, n - L))
        return tp.read(s, L)
    _, ts = timed(seq, reps)
    out["long_read_Mtok_s"] = [L / t / 1e6 for t in ts]

    starts = [rng.integers(0, n - 300, size=16) for _ in range(32)]

    def windows():                         # pretrain-style: 16 random windows of 260, read()
        tp.cache.clear()
        for st in starts:
            np.stack([tp.read(int(s), 260) for s in st])
    _, ts = timed(windows, reps)
    out["batch16x260_read_ms"] = [t / 32 * 1e3 for t in ts]

    def windows_many():                    # the same batches through read_many
        tp.cache.clear()
        for st in starts:
            tp.read_many(st, 260)
    _, ts = timed(windows_many, reps)
    out["batch16x260_read_many_ms"] = [t / 32 * 1e3 for t in ts]

    def stream():                          # TokPack.stream(256) as pack-text measures it
        tp.cache.clear()
        k = 0
        for w in tp.stream(256, seed=0):
            k += len(w)
            if k >= min(20_000_000, n // 2):
                break
        return k
    k, ts = timed(stream, reps)
    out["stream256_Mtok_s"] = [k / t / 1e6 for t in ts]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--v2", default=None, help="existing v2 pack of the same stream (read only)")
    ap.add_argument("--work", required=True, help="where to write the v3 pack")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--segment", type=int, default=128)
    ap.add_argument("--model_tokens", type=int, default=1 << 25)
    ap.add_argument("--min_ctx", type=int, default=8)
    ap.add_argument("--min_count2", type=int, default=2)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--no_speed", action="store_true")
    args = ap.parse_args()
    src = np.load(args.src, mmap_mode="r") if args.src.endswith(".npy") else \
        np.memmap(args.src, dtype=np.uint16, mode="r")
    n = len(src)
    res = {"command": " ".join([sys.executable] + sys.argv), "tokens": int(n),
           "versions": {"python": platform.python_version(), "numpy": np.__version__,
                        "zstandard": tokpack.zstd.__version__,
                        "libzstd": ".".join(map(str, tokpack.zstd.ZSTD_VERSION))},
           "conditions": "4-core shared CPU sandbox, OMP_NUM_THREADS=1, single process; "
                         "timings are wall clock, list = repeats"}
    path = os.path.join(args.work, "v3.tokpack")
    t0 = time.time()
    nb = tokpack.write(path, src, args.vocab, version=3, segment=args.segment,
                       model_tokens=args.model_tokens,
                       model_opts={"min_ctx": args.min_ctx, "min_count2": args.min_count2})
    wt = time.time() - t0
    rss_write = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    tp = tokpack.TokPack(path, verify=False)
    t0 = time.time()
    exact = True
    for s in range(0, n, 1 << 24):                 # full round trip, batched long reads
        exact &= bool(np.array_equal(tp.read(s, min(1 << 24, n - s)), src[s:s + (1 << 24)]))
    rng = np.random.default_rng(1)
    st = rng.integers(0, n - 300, size=256)
    exact &= bool(np.array_equal(tp.read_many(st, 300), np.stack([src[s:s + 300] for s in st])))
    res["v3"] = {"segment": args.segment, "model_tokens": args.model_tokens,
                 "model_opts": {"min_ctx": args.min_ctx, "min_count2": args.min_count2},
                 "payload_bytes": int(nb), "file_bytes": os.path.getsize(path),
                 "model_bytes": tp.h["model_bytes"], "dict_bytes": tp.h["dict_bytes"],
                 "model": tp.h["model"], "bits_per_token": 8 * nb / n,
                 "file_bits_per_token": 8 * os.path.getsize(path) / n,
                 "ratio_vs_uint16": 2 * n / nb, "exact_round_trip": exact,
                 "write_seconds": wt, "verify_seconds": time.time() - t0,
                 "peak_rss_mb_after_write": rss_write}
    if not args.no_speed:
        res["v3"]["speed"] = speeds(tp, 0, args.reps)
    if args.v2:
        t2 = tokpack.TokPack(args.v2, verify=False)
        assert len(t2) == n
        res["v2"] = {"file": os.path.abspath(args.v2), "payload_bytes": t2.compressed_bytes,
                     "file_bytes": os.path.getsize(args.v2),
                     "bits_per_token": 8 * t2.compressed_bytes / n,
                     "file_bits_per_token": 8 * os.path.getsize(args.v2) / n}
        if not args.no_speed:
            res["v2"]["speed"] = speeds(t2, 0, args.reps)
        res["v3_vs_v2_size"] = res["v3"]["payload_bytes"] / res["v2"]["payload_bytes"]
    res["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
