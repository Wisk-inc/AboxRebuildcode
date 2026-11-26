"""Segment length and zstd chunk size trade-off for TokPack v3 (vs v2) on one piece of a stream.

The context model is built from the first --model_tokens tokens, the zstd dictionary from the
codes of the first 2M; bits are measured on --piece tokens starting at --at (outside the model
sample), so they are stream bits only (model and dictionary are reported separately).
    python3 experiments/tokpack3_tradeoff.py --src TRAIN.npy --out tradeoff.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import zstandard as zstd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bantamtrain.data.ctx_codec import ContextModel  # noqa: E402
from bantamtrain.data.tokpack import leb128_encode  # noqa: E402


def zbits(stream_fn, piece, chunk, dsrc, level=19):
    ds = np.concatenate([stream_fn(dsrc[s:s + chunk]) for s in range(0, len(dsrc), chunk)])
    d = zstd.train_dictionary(1 << 20, [leb128_encode(ds[s:s + 4096]).tobytes()
                                        for s in range(0, len(ds), 4096)], level=level,
                              threads=1).as_bytes()
    c = zstd.ZstdCompressor(level=level, dict_data=zstd.ZstdCompressionDict(d))
    b = sum(len(c.compress(leb128_encode(stream_fn(piece[s:s + chunk])).tobytes()))
            for s in range(0, len(piece), chunk))
    return 8 * b / len(piece), len(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--model_tokens", type=int, default=1 << 25)
    ap.add_argument("--at", type=int, default=40 << 20)
    ap.add_argument("--piece", type=int, default=1 << 23)
    args = ap.parse_args()
    T = np.load(args.src, mmap_mode="r")
    V = args.vocab
    counts = np.zeros(V, np.int64)
    for s in range(0, len(T), 1 << 24):
        counts += np.bincount(np.asarray(T[s:s + (1 << 24)]), minlength=V)
    r2t = np.argsort(-counts, kind="stable")
    t2r = np.empty(V, np.int64)
    t2r[r2t] = np.arange(V)
    base = ContextModel.build(np.asarray(T[:args.model_tokens]), r2t, segment=128)
    piece = np.asarray(T[args.at:args.at + args.piece])
    dsrc = np.asarray(T[:2_000_000])
    res = {"command": " ".join([sys.executable] + sys.argv), "piece_tokens": len(piece),
           "model_bytes": len(base.to_bytes()), "rows": []}
    runs = [("v2", 16384, None), ("v2", 65536, None)] + \
           [("v3", 16384, m) for m in (64, 128, 256, 1024)] + [("v3", 65536, 128)]
    for fmt, chunk, seg in runs:
        t0 = time.time()
        if fmt == "v2":
            fn = lambda a: t2r[a]                                      # noqa: E731
        else:
            m = ContextModel(r2t, base.len1, base.succ1, base.ctx_a, base.ctx_b, base.len2,
                             base.succ2, seg)
            fn = m.encode
        bpt, db = zbits(fn, piece, chunk, dsrc)
        row = {"format": fmt, "chunk": chunk, "segment": seg, "stream_bits_per_token": bpt,
               "dict_bytes": db, "seconds": time.time() - t0}
        res["rows"].append(row)
        print(json.dumps(row), flush=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
