"""Pack ERA5 fields.npy into an error-bounded GridPack and report compression.

    bantam pack-era5 --data DIR [--err_frac 0.05] [--format 2]

Also reports, per channel, the quantization error next to the one-step
change std and the float16 error, so the bound can be judged against what a
6 h forecast model can resolve. The pack records the prep_id of DIR/meta.json,
so a later prepare-era5 into DIR invalidates it. --format 2 writes GridPack v2: the
same quantization (bit-identical values) in about 2/3 of the bytes, slower to decode.
"""
import argparse
import json
import os
import time

import numpy as np

from ..data import gridpack  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bantam pack-era5", description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--err_frac", type=float, default=0.05)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--level", type=int, default=None,
                    help="zstd level (default 10 for --format 1, 19 for --format 2)")
    ap.add_argument("--format", type=int, default=1, choices=(1, 2),
                    help="GridPack format: 1 (default) or 2 (predictive coding, smaller)")
    ap.add_argument("--predictor", default=None, choices=gridpack.gridpack2.PREDICTORS,
                    help="format 2 only: lpc (default; fitted linear predictor) or delta (v1's)")
    args = ap.parse_args(argv)
    if args.predictor is not None and args.format != 2:
        ap.error("--predictor needs --format 2")
    args.predictor = args.predictor or "lpc"
    if args.level is None:
        args.level = 10 if args.format == 1 else 19
    meta = json.load(open(os.path.join(args.data, "meta.json")))
    x = np.load(os.path.join(args.data, "fields.npy"), mmap_mode="r")
    if "n_total" in meta and x.shape[0] != meta["n_total"]:
        raise SystemExit(f"fields.npy has {x.shape[0]} steps but meta.json says n_total="
                         f"{meta['n_total']}: re-run prepare-era5")
    x = np.ascontiguousarray(x, dtype=np.float32)
    dstd = np.asarray(meta["diff_std"], dtype=np.float32)
    path = os.path.join(args.data, "fields.gridpack")
    t0 = time.time()
    nbytes, max_err = gridpack.write(path, x, dstd, args.err_frac, args.chunk, args.level,
                                     extra={"source": {"prep_id": meta.get("prep_id")}},
                                     version=args.format, predictor=args.predictor)
    wdt = time.time() - t0
    t0 = time.time()
    gp = gridpack.GridPack(path)
    y = np.empty_like(x)                  # chunk by chunk: no second copy from concatenate
    for i in range(gp.h["n_chunks"]):
        y[i * gp.chunk:(i + 1) * gp.chunk] = gp.read_chunk(i)
    rdt = time.time() - t0
    per = {}
    for i, c in enumerate(meta["channels"]):
        with np.errstate(over="ignore"):      # float16 overflow is what is being measured
            f16 = x[:, i].astype(np.float16).astype(np.float32)
        per[c] = {"diff_std": float(dstd[i]),
                  "max_abs_err": float(np.abs(y[:, i].astype(np.float64) - x[:, i]).max()),
                  "rms_err": float(np.sqrt(((y[:, i] - x[:, i]) ** 2).mean())),
                  "bound": float(args.err_frac * np.float64(dstd[i])),
                  "float16_max_abs_err": float(np.nan_to_num(np.abs(f16 - x[:, i]),
                                                             posinf=1e30).max()),
                  "float16_overflow": bool(np.isinf(f16).any())}
    stats = {"float32_bytes": int(x.nbytes), "float16_bytes": int(x.nbytes // 2),
             "gridpack_bytes": int(nbytes), "ratio_vs_float32": x.nbytes / nbytes,
             "bits_per_value": 8 * nbytes / x.size, "err_frac": args.err_frac,
             "write_seconds": wdt, "read_all_seconds": rdt,
             "read_MB_per_s": x.nbytes / 1e6 / max(rdt, 1e-9), "per_channel": per,
             "prep_id": meta.get("prep_id")}
    if args.format == 2:
        stats.update({"format": 2, "predictor": args.predictor, "zstd_level": args.level})
    with open(os.path.join(args.data, "pack_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
