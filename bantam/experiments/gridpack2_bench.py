"""GridPack v1 vs v2 on prepared ERA5 fields: size, error, encode and decode time.

    python3 experiments/gridpack2_bench.py --data /home/user/data/era5_64x32 \\
        --out results/upgrades04/gridpack2_bench.json

Reads DIR/fields.npy and DIR/meta.json only; packs go to a temporary directory. For every
err_frac it writes v1 and v2 (and the extra configs), checks the per-channel error bound in
float64 on every value, and checks that v2 decodes to exactly the floats v1 decodes to.
Decode time is the chunk-by-chunk loop `bantam weather` runs (read_chunk on every chunk),
repeated; peak RSS of that loop is measured in a fresh subprocess.
"""
import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np
import zstandard

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bantamtrain.data import gridpack, gridpack2  # noqa: E402

# VmHWM (peak RSS of this process image; ru_maxrss would carry the parent's over exec)
RSS_CODE = """import sys, numpy as np
sys.path.insert(0, {root!r})
from bantamtrain.data.gridpack import GridPack
hwm = lambda: [int(l.split()[1]) for l in open("/proc/self/status") if l.startswith("VmHWM")][0]
gp = GridPack({path!r}, verify=False)
r0 = hwm()
out = np.empty((gp.T, gp.C, gp.H, gp.W), np.float32)
for i in range(gp.h["n_chunks"]):
    out[i * gp.chunk:(i + 1) * gp.chunk] = gp.read_chunk(i)
print(r0, hwm())
"""


def bench(x, dstd, names, path, err_frac, version, predictor, level, chunk, reps, ref=None):
    t0 = time.perf_counter()
    nbytes, _ = gridpack.write(path, x, dstd, err_frac, chunk, level, version=version,
                               predictor=predictor)
    wsec = time.perf_counter() - t0
    gp = gridpack.GridPack(path, verify=False)
    C = gp.C
    mx, ss = np.zeros(C), np.zeros(C)
    same = True
    for i in range(gp.h["n_chunks"]):
        y = gp.read_chunk(i)
        blk = x[i * chunk:(i + 1) * chunk]
        d = np.abs(y.astype(np.float64) - blk.astype(np.float64))
        mx = np.maximum(mx, d.max(axis=(0, 2, 3)))
        ss += (d * d).sum(axis=(0, 2, 3))
        if ref is not None:
            same &= bool(np.array_equal(y, ref.read_chunk(i)))
    rms = np.sqrt(ss / (x.size / C))
    bound = np.asarray(gp.h["bounds"])
    rsec = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for i in range(gp.h["n_chunks"]):
            gp.read_chunk(i)
        rsec.append(time.perf_counter() - t0)
    per = {}
    if version == 2:
        sizes = np.zeros(C)
        for i in range(gp.h["n_chunks"]):
            a, b = gp.data_start + int(gp.offsets[i]), gp.data_start + int(gp.offsets[i + 1])
            sizes += gridpack2.stream_sizes(gp.mm[a:b].tobytes(), C)
    for c, nm in enumerate(names):
        per[nm] = {"bound": float(bound[c]), "max_abs_err": float(mx[c]), "rms_err": float(rms[c]),
                   "max_err_over_bound": float(mx[c] / bound[c]) if bound[c] > 0 else None}
        if version == 2:
            per[nm]["bits_per_value"] = float(8 * sizes[c] / (x.size / C))
    out = {"format": version, "predictor": predictor if version == 2 else "temporal-delta",
           "zstd_level": level, "chunk": chunk, "err_frac": err_frac, "bytes": int(nbytes),
           "file_bytes": os.path.getsize(path), "ratio_vs_float32": x.nbytes / nbytes,
           "bits_per_value": 8 * nbytes / x.size, "bound_holds": bool((mx <= bound).all()),
           "write_seconds": wsec, "decode_seconds": rsec,
           "decode_MB_per_s_float32_median": x.nbytes / 1e6 / float(np.median(rsec)),
           "per_channel": per}
    if ref is not None:
        out["decodes_bit_identical_to_v1"] = same
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--err_fracs", default="0.05,0.01,0.02,0.1,0.2")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--steps", type=int, default=0, help="first N time steps only (0 = all)")
    ap.add_argument("--chunks", default="64", help="time steps per chunk, comma-separated")
    ap.add_argument("--extra", type=int, default=1,
                    help="also v2 delta, v2 lpc at zstd 3 and decode RSS (err_frac 0.05, chunk 64)")
    args = ap.parse_args(argv)
    meta = json.load(open(os.path.join(args.data, "meta.json")))
    x = np.load(os.path.join(args.data, "fields.npy"), mmap_mode="r")
    x = np.ascontiguousarray(x[:args.steps or None], dtype=np.float32)
    dstd = np.asarray(meta["diff_std"], np.float32)
    names = meta["channels"]
    tmp = tempfile.mkdtemp(prefix="gp2bench_")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    runs = []
    grid = [(int(c), float(v)) for c in args.chunks.split(",") for v in args.err_fracs.split(",")]
    for chunk, ef in grid:
        p1, p2 = os.path.join(tmp, "v1.gp"), os.path.join(tmp, "v2.gp")
        configs = [(1, None, 10), (2, "lpc", 19)]
        extra = args.extra and ef == 0.05 and chunk == 64
        if extra:
            configs += [(2, "delta", 19), (2, "lpc", 3)]
        for version, pred, level in configs:
            path = p1 if version == 1 else p2
            ref = (gridpack.GridPack(p1, verify=False) if version == 2 and os.path.exists(p1)
                   else None)
            try:
                r = bench(x, dstd, names, path, ef, version, pred or "lpc", level, chunk,
                          args.reps, ref)
            except ValueError as e:       # v1's int16 range: err_frac too small
                runs.append({"format": version, "err_frac": ef, "chunk": chunk, "error": str(e)})
                print(json.dumps(runs[-1]), flush=True)
                continue
            if extra and level != 3:
                rss = subprocess.run([sys.executable, "-c", RSS_CODE.format(root=root, path=path)],
                                     capture_output=True, text=True, check=True).stdout.split()
                r["decode_peak_rss_MiB"] = {"after_open": int(rss[0]) / 1024,
                                           "after_decoding_all": int(rss[1]) / 1024,
                                           "output_array_MiB": x.nbytes / 2 ** 20}
            runs.append(r)
            print(json.dumps({k: v for k, v in r.items() if k != "per_channel"}), flush=True)
        for p in (p1, p2):
            if os.path.exists(p):
                os.remove(p)
    os.rmdir(tmp)
    res = {"command": " ".join([os.path.basename(sys.executable)] + sys.argv),
           "data": args.data, "shape": list(x.shape), "float32_bytes": int(x.nbytes),
           "channels": names, "versions": {"python": platform.python_version(),
                                           "numpy": np.__version__,
                                           "zstandard": zstandard.__version__},
           "conditions": {"OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                          "cpu_count": os.cpu_count(), "machine": "shared 4-core CPU sandbox",
                          "peak_rss_MiB_bench_process": resource.getrusage(
                              resource.RUSAGE_SELF).ru_maxrss / 1024},
           "runs": runs}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
