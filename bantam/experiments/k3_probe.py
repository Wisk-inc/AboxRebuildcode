"""Probe real Kimi K3 expert weights over HTTP range requests (no shard download).

For a few routed experts of a few layers: check the MXFP4 reader on real data, measure how
compressible the released codes are without loss, and how much weight error re-encoding
to 3 and 2 bits adds.

    python experiments/k3_probe.py --layers 2,46,90 --experts 0,1 --out results/compress/k3_probe.json

Everything here is measured on the released weights themselves. What it cannot measure
is the effect on the model's outputs: that needs activations, i.e. running the model.
"""
import argparse
import collections
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bantamtrain import qweights as Q  # noqa: E402
from bantamtrain.compress import mxfp4  # noqa: E402
from bantamtrain.compress.gptq import fit_codebook  # noqa: E402
from bantamtrain.compress.remote import RemoteCheckpoint  # noqa: E402


def entropy(counts):
    n = counts.sum()
    p = counts[counts > 0].double() / n
    return float(-(p * p.log2()).sum())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="moonshotai/Kimi-K3")
    ap.add_argument("--layers", default="2,46,90")
    ap.add_argument("--experts", default="0,1")
    ap.add_argument("--prefix", default="language_model.model.layers.{L}.block_sparse_moe.experts.{E}.{W}")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    import zstandard
    from huggingface_hub import hf_hub_download
    wm = json.load(open(hf_hub_download(args.repo, "model.safetensors.index.json")))["weight_map"]
    ck = RemoteCheckpoint(args.repo)
    rows, t0 = [], time.time()
    tot = collections.Counter()
    for L in [int(x) for x in args.layers.split(",")]:
        for E in [int(x) for x in args.experts.split(",")]:
            for Wn in ("w1", "w2", "w3"):
                base = args.prefix.format(L=L, E=E, W=Wn)
                shard = f"{ck.root}/{wm[base + '.weight_packed']}"
                idx = ck.index([shard])
                packed = ck.tensor(base + ".weight_packed", idx)
                scale = ck.tensor(base + ".weight_scale", idx)
                w = mxfp4.decode(packed, scale)
                R, C = w.shape
                p2, s2 = mxfp4.encode(w)
                codes = mxfp4.codes_of(packed)
                hist = torch.bincount(codes.reshape(-1), minlength=16)
                ehist = torch.bincount(scale.reshape(-1).long(), minlength=256)
                # order-1 context: the previous code in the row
                joint = torch.bincount((codes[:, :-1] * 16 + codes[:, 1:]).reshape(-1), minlength=256).view(16, 16)
                h1 = sum(float(joint[a].sum()) / float(joint.sum()) * entropy(joint[a]) for a in range(16)
                         if joint[a].sum() > 0)
                zc = zstandard.ZstdCompressor(level=19)
                raw_codes = packed.numpy().tobytes()
                nib = codes.to(torch.uint8).numpy().tobytes()         # one code per byte
                z_packed = len(zc.compress(raw_codes))
                z_nib = len(zc.compress(nib))
                z_scale = len(zc.compress(scale.numpy().tobytes()))
                row = {"layer": L, "expert": E, "w": Wn, "shape": [R, C], "std": float(w.std()),
                       "absmax": float(w.abs().max()), "zero_frac": float((w == 0).float().mean()),
                       "reencode_exact": bool(torch.equal(mxfp4.decode(p2, s2), w)),
                       "code_entropy_bits": entropy(hist), "code_entropy_order1_bits": h1,
                       "minus_zero_codes": int(hist[8]),
                       "scale_entropy_bits": entropy(ehist), "scale_exponents": [
                           int(scale.min()) - 127, int(scale.max()) - 127],
                       "zstd19_packed_bits_per_code": 8 * z_packed / codes.numel(),
                       "zstd19_one_code_per_byte_bits_per_code": 8 * z_nib / codes.numel(),
                       "zstd19_scale_bits_per_scale": 8 * z_scale / scale.numel(),
                       "kurtosis": float(((w - w.mean()) ** 4).mean() / w.var() ** 2)}
                # re-encoding the MXFP4 weights (the reference here) into fewer bits, data-free
                for k in (4, 3, 2):
                    for blk in (128,):
                        cb = fit_codebook(w, k, blk)
                        q, s, pad, cb = Q.quantize_codebook(w, k, blk, cb=cb)
                        wq = Q.dequantize_rows(q, s, pad, f"c{k}", blk, cb=cb)
                        row[f"c{k}_b{blk}_rel_err"] = float((wq - w).norm() / w.norm())
                        row[f"c{k}_b{blk}_bits"] = 8 * (q.numel() + 2 * s.numel()) / w.numel()
                rows.append(row)
                tot["bytes"] += packed.numel() + scale.numel()
                print(f"L{L} E{E} {Wn} {R}x{C}: std {row['std']:.4f} entropy {row['code_entropy_bits']:.3f} "
                      f"(order-1 {h1:.3f}) zstd {row['zstd19_packed_bits_per_code']:.3f} b/code; "
                      f"c3 err {row['c3_b128_rel_err']:.3f} c2 err {row['c2_b128_rel_err']:.3f}  "
                      f"[{time.time() - t0:.0f}s]", flush=True)
    mean = lambda key: sum(r[key] for r in rows) / len(rows)   # noqa: E731
    summ = {k: mean(k) for k in rows[0] if isinstance(rows[0][k], float)}
    summ["all_reencode_exact"] = all(r["reencode_exact"] for r in rows)
    summ["lossless_bits_per_weight_order0"] = summ["code_entropy_bits"] + summ["scale_entropy_bits"] / 32
    summ["lossless_bits_per_weight_order1"] = summ["code_entropy_order1_bits"] + summ["scale_entropy_bits"] / 32
    out = {"repo": args.repo, "tensors": len(rows), "bytes_fetched": tot["bytes"],
           "released_bits_per_weight": mxfp4.bits_per_weight(), "summary": summ, "rows": rows,
           "command": " ".join(sys.argv), "seconds": time.time() - t0}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
