"""Measure floatzip (lossless bit-plane compression) on real weights and checkpoints.

    python experiments/floatzip_eval.py weights --src zoomgpt=PATH.pt --src smollm2=model.safetensors \
        --out results/upgrades04/floatzip_weights.json
    python experiments/floatzip_eval.py ckpt --src s8=run.ckpt --out results/upgrades04/floatzip_ckpt.json
    python experiments/floatzip_eval.py delta --snaps DIR --out results/upgrades04/floatzip_delta.json
    python experiments/floatzip_eval.py ftdelta --base model.safetensors --ckpt OUT/checkpoint --out J
    python experiments/floatzip_eval.py table results/upgrades04/floatzip_weights.json

Every (source, method) runs in its own subprocess (1 thread), so its peak RSS (ru_maxrss of
that process, which includes loading the source) is reported next to its size and times.
Times are wall-clock seconds of `--rep` repeats (min / median / max); MB/s = raw tensor
bytes / median time. Lossless methods are checked bit for bit after decoding.
"""
import argparse
import glob
import io
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
import zstandard as zstd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bantamtrain import floatzip, weightpack  # noqa: E402
from bantamtrain.lowmem import load_checkpoint  # noqa: E402

Z19_PREFIX = 64 << 20          # zstd -19 runs at ~1-2 MB/s: measured on the first 64 MiB


def versions():
    return {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
            "zstandard": zstd.__version__, "zstd_lib": ".".join(map(str, zstd.ZSTD_VERSION)),
            "machine": platform.machine(), "cpus": os.cpu_count(),
            "threads": torch.get_num_threads()}


def load_src(path, drop=""):
    """A state dict / checkpoint; drop: leave out the keys that end with this suffix."""
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        obj = load_file(path)
    else:
        obj = load_checkpoint(path)[0]
    if drop:
        obj = {k: v for k, v in obj.items() if not k.endswith(drop)}
    return obj


def tensors_of(obj, out=None):
    out = [] if out is None else out
    if torch.is_tensor(obj):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            tensors_of(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            tensors_of(v, out)
    return out


def raw_bytes(obj):
    seen, n = set(), 0
    for t in tensors_of(obj):
        k = (t.untyped_storage().data_ptr(), t.storage_offset(), t.shape, t.dtype)
        if k not in seen:
            seen.add(k)
            n += t.numel() * t.element_size()
    return n


def same(a, b):
    """Bit-exact equality of two object trees."""
    if torch.is_tensor(a):
        return (torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape
                and np.array_equal(floatzip._bits(a), floatzip._bits(b)))
    if isinstance(a, dict):
        return isinstance(b, dict) and list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b or (a != a and b != b)


def exponent_entropy(obj):
    """Order-0 entropy (bits) of the exponent plane over all float tensors, and the size of
    the split with exponents at that entropy and everything else raw (bytes; tensors other
    than floats, e.g. 8-bit optimizer codes, count as raw)."""
    hist, rest_bits, n, other = {}, 0, 0, 0
    for t in tensors_of(obj):
        fmt = floatzip._layout(t.dtype)[2]
        if fmt is None or t.numel() == 0:
            other += t.numel() * t.element_size()
            continue
        e, m = fmt
        u = floatzip._bits(t)
        ex = (u >> m) & ((1 << e) - 1)
        h = hist.setdefault(e, np.zeros(1 << e, np.int64))
        h += np.bincount(ex.astype(np.int64), minlength=1 << e)
        rest_bits += (m + 1) * len(u)
        n += len(u)
    if not n:
        return None
    hbits = 0.0
    for h in hist.values():
        p = h[h > 0] / h.sum()
        hbits += -(h[h > 0] * np.log2(p)).sum()
    return {"values": n, "exp_entropy_bits": hbits / n, "other_bytes": other,
            "bound_bytes": (hbits + rest_bits) / 8 + other}


def timed(fn, rep):
    ts, out = [], None
    for _ in range(rep):
        out = None                              # the previous result is freed before the next
        t0 = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t0)
    return out, ts


def _codec(m):
    """(save(path, obj), load(path)) of a wp* / fz* / torch method."""
    if m.startswith("wp"):
        parts = m.split("-")
        bits = int(parts[1])
        codec = "zstd" if parts[0] == "wp2" else ("floatzip" if parts[2] == "zstd" else "floatzip-huff")
        return (lambda p, o: weightpack.save(p, o, bits, codec=codec)), weightpack.load
    if m.startswith("fz-"):
        return (lambda p, o: floatzip.save(p, o, coder=m[3:])), floatzip.load
    if m == "torch":
        return (lambda p, o: (torch.save(o, p), os.path.getsize(p))[1]), \
            (lambda p: torch.load(p, weights_only=True))
    return None


def _rss_now():
    with open("/proc/self/status") as f:
        return next(int(x.split()[1]) for x in f if x.startswith("VmRSS")) / 1024


def tstats(ts, nbytes):
    med = statistics.median(ts)
    return {"s": [round(t, 4) for t in ts], "min": min(ts), "median": med, "max": max(ts),
            "MBps": nbytes / med / 1e6}


class _Count(io.RawIOBase):
    def __init__(self):
        self.n = 0

    def writable(self):
        return True

    def write(self, b):
        self.n += len(b)
        return len(b)


# ------------------------------------------------------------------ worker (one method)
def worker(a):
    torch.set_num_threads(1)
    res = {"method": a.method, "src": a.src}
    if a.phase != "time":                     # one save or one load: its peak RSS only
        save, load = _codec(a.method) or (None, load_src)
        if a.phase == "save":
            obj = load_src(a.src, a.drop)
            res["source_rss_MB"] = _rss_now()
            save(a.file, obj)
        else:
            if save:
                load(a.file)
            else:
                load_src(a.src, a.drop)
        res["peak_rss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        print(json.dumps(res))
        return
    tmpd = tempfile.mkdtemp(dir=a.tmp)
    path = os.path.join(tmpd, "out")
    m = a.method
    try:
        if m.startswith("zstd-") and a.drop:            # zstd of the kept tensors' bytes
            lvl = int(m[5:])
            buf = b"".join(floatzip._bits(t).tobytes() for t in tensors_of(load_src(a.src, a.drop)))
            data = buf[:Z19_PREFIX] if lvl >= 19 else buf
            z, ts = timed(lambda: zstd.ZstdCompressor(level=lvl).compress(data), a.rep)
            res.update(input_bytes=len(data), bytes=len(z), ratio=len(z) / len(data),
                       encode=tstats(ts, len(data)), of="tensor bytes")
            if lvl < 19:
                back, ts = timed(lambda: zstd.ZstdDecompressor().decompress(z), a.rep)
                assert back == data
                res["decode"] = tstats(ts, len(data))
        elif m.startswith("zstd-"):                     # plain zstd of the source file's bytes
            lvl = int(m[5:])
            size = os.path.getsize(a.src)
            limit = min(size, Z19_PREFIX) if lvl >= 19 else size

            def enc():
                c = _Count()
                with open(a.src, "rb") as f:
                    zstd.ZstdCompressor(level=lvl).copy_stream(f, c, size=limit, read_size=1 << 20)
                return c.n
            if limit < size:
                with open(a.src, "rb") as f:
                    head = f.read(limit)
                z, ts = timed(lambda: zstd.ZstdCompressor(level=lvl).compress(head), a.rep)
                zb = len(z)
                res.update(prefix_bytes=limit)
            else:
                zb, ts = timed(enc, a.rep)
                with open(a.src, "rb") as f, open(path, "wb") as g:
                    zstd.ZstdCompressor(level=lvl).copy_stream(f, g, size=size)
            res.update(input_bytes=limit, bytes=zb, ratio=zb / limit, encode=tstats(ts, limit))
            if limit == size:
                def dec():
                    c = _Count()
                    with open(path, "rb") as f:
                        zstd.ZstdDecompressor().copy_stream(f, c)
                    return c.n
                n, ts = timed(dec, a.rep)
                assert n == size
                res["decode"] = tstats(ts, size)
        else:
            obj = load_src(a.src, a.drop)
            nraw = raw_bytes(obj)
            res["raw_bytes"] = nraw
            if _codec(m):
                save, load = _codec(m)
                nb, ts = timed(lambda: save(path, obj), a.rep)
                back, td = timed(lambda: load(path), a.rep)
                res.update(bytes=nb, ratio=nb / nraw, encode=tstats(ts, nraw), decode=tstats(td, nraw))
                lossy = m.startswith("wp") and (m.split("-")[1] in ("4", "8") or m.split("-")[1] == "16"
                                               and any(t.dtype in (torch.float32, torch.float64)
                                                       for t in tensors_of(obj)))
                if not lossy:
                    res["exact"] = same(obj, back)
                if m.startswith("fz-"):
                    res.update(planes=floatzip.stats(path)["planes"], parts=subtree_bytes(path))
            elif m == "entropy":
                res.update(exponent_entropy(obj) or {})
            elif m == "source":
                pass
            else:
                raise SystemExit(f"unknown method {m}")
    finally:
        for f in glob.glob(os.path.join(tmpd, "*")):
            os.remove(f)
        os.rmdir(tmpd)
    res["peak_rss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(json.dumps(res))


def subtree_bytes(path):
    """Stored bytes per top-level key of the tree (e.g. model / opt) and per dtype."""
    h = floatzip.Reader(path).header
    by_key, by_dtype = {}, {}
    for e in h["tensors"]:
        if "alias" in e:
            continue
        c = sum(p["c"] for s in e["segs"] for p in s)
        n = sum(p["n"] for s in e["segs"] for p in s)
        top = e["path"].split("/")[1] if e["path"].count("/") > 1 else "(root)"
        for d, k in ((by_key, top), (by_dtype, e["dtype"])):
            acc = d.setdefault(k, [0, 0])
            acc[0] += n
            acc[1] += c
    return {"by_key": by_key, "by_dtype": by_dtype}


def _sub(src, method, extra, tmp):
    cmd = [sys.executable, os.path.abspath(__file__), "worker", "--src", src, "--method", method,
           "--tmp", tmp or tempfile.gettempdir()] + extra
    r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "1"})
    if r.returncode:
        print(r.stderr[-3000:], file=sys.stderr)
        return {"method": method, "error": r.stderr[-500:]}
    return json.loads(r.stdout.strip().splitlines()[-1])


def run_worker(src, method, rep, tmp, drop=""):
    dx = ["--drop", drop] if drop else []
    out = _sub(src, method, ["--rep", str(rep)] + dx, tmp)
    if "error" in out:
        return out
    if _codec(method) or method == "source":   # clean peak RSS: one save, then one load, alone
        f = os.path.join(tmp or tempfile.gettempdir(), f"rss_{os.getpid()}.bin")
        try:
            sv = _sub(src, method, ["--phase", "save", "--file", f] + dx, tmp) if _codec(method) else {}
            ld = _sub(src, method, ["--phase", "load", "--file", f] + dx, tmp)
        finally:
            if os.path.exists(f):
                os.remove(f)
        out["rss"] = {"source_loaded_MB": sv.get("source_rss_MB"), "save_peak_MB": sv.get("peak_rss_MB"),
                      "load_peak_MB": ld.get("peak_rss_MB")}
    print(f"  {method:18s} " + " ".join(f"{k}={out[k]:.4g}" for k in ("ratio", "exp_entropy_bits")
                                        if isinstance(out.get(k), float)) +
          (f" enc {out['encode']['MBps']:.0f} MB/s" if "encode" in out else "") +
          (f" dec {out['decode']['MBps']:.0f} MB/s" if "decode" in out else "") +
          (f" rss save {out['rss']['save_peak_MB']} load {out['rss']['load_peak_MB']:.0f} MB"
           if "rss" in out else ""), flush=True)
    return out


WEIGHT_METHODS = [("source", 1), ("entropy", 1), ("zstd-1", 3), ("zstd-3", 3), ("zstd-9", 1), ("zstd-19", 1),
                  ("wp2-32", 3), ("wp2-16", 1), ("wp2-8", 1), ("wp2-4", 1),
                  ("wp3-32-zstd", 3), ("wp3-32-huff", 3), ("wp3-16-zstd", 1), ("wp3-16-huff", 1),
                  ("wp3-8-zstd", 1), ("fz-zstd", 3), ("fz-huff", 3)]
CKPT_METHODS = [("source", 1), ("entropy", 1), ("torch", 3), ("zstd-1", 3), ("zstd-3", 3), ("zstd-9", 1),
                ("zstd-19", 1), ("fz-zstd", 3), ("fz-huff", 3)]


def survey(a, methods):
    out = {"command": " ".join([os.path.basename(sys.executable)] + sys.argv),
           "versions": versions(), "conditions": "1 thread per process (OMP_NUM_THREADS=1), "
           "shared 4-core machine, one method per subprocess", "sources": {}}
    for spec in a.src:
        name, path = spec.split("=", 1)
        print(f"{name}: {path}", flush=True)
        rec = {"path": path, "file_bytes": os.path.getsize(path), "methods": {}}
        if a.drop:
            rec["dropped_keys_ending_with"] = a.drop
        only = set(a.methods.split(",")) if a.methods else None
        for m, rep in methods:
            if only and m not in only:
                continue
            if f"{name}:{m}" in a.skip:
                rec["methods"][m] = {"skipped": a.skip_reason}
                continue
            rec["methods"][m] = run_worker(path, m, rep if a.rep is None else min(rep, a.rep), a.tmp,
                                           a.drop)
        out["sources"][name] = rec
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)


# ------------------------------------------------------------------ delta between snapshots
def delta(a):
    torch.set_num_threads(1)
    snaps = sorted(glob.glob(os.path.join(a.snaps, "*.ckpt")))
    tmpd = tempfile.mkdtemp(dir=a.tmp)
    fz, steps = [], []
    for i, s in enumerate(snaps):              # every snapshot as a full floatzip file
        ck = load_checkpoint(s)[0]
        steps.append(ck["progress"]["step"])
        p = os.path.join(tmpd, f"full_{i:03d}.fz")
        floatzip.save(p, ck)
        fz.append(p)
    out = {"command": " ".join([os.path.basename(sys.executable)] + sys.argv),
           "versions": versions(), "snapshots": len(snaps), "steps": steps,
           "conditions": "XOR delta of each checkpoint against the one `gap` steps earlier "
                         "(coder zstd); sizes in bytes", "gaps": {}}
    full = {i: subtree_bytes(p) for i, p in enumerate(fz)}
    every = steps[1] - steps[0] if len(steps) > 1 else 0
    for k in a.gaps:
        rows = []
        for j in range(k, len(fz)):
            p = os.path.join(tmpd, "delta.fz")
            t0 = time.perf_counter()
            nb = floatzip.save(p, load_checkpoint(snaps[j])[0], ref=fz[j - k])
            te = time.perf_counter() - t0
            t0 = time.perf_counter()
            back = floatzip.load(p)
            td = time.perf_counter() - t0
            assert same(back, load_checkpoint(snaps[j])[0])
            st, d = floatzip.stats(p), subtree_bytes(p)
            rows.append({"step": steps[j], "ref_step": steps[j - k], "bytes": nb,
                         "full_bytes": os.path.getsize(fz[j]), "delta_tensors": st["delta_tensors"],
                         "tensors": st["tensors"], "encode_s": te, "decode_s": td,
                         "by_key": d["by_key"], "full_by_key": full[j]["by_key"]})
            os.remove(p)
        if not rows:
            continue
        r = np.array([x["bytes"] / x["full_bytes"] for x in rows])
        model = np.array([x["by_key"]["model"][1] / x["full_by_key"]["model"][1] for x in rows])
        out["gaps"][str(k * every)] = {"pairs": len(rows), "ratio_vs_full_mean": float(r.mean()),
                                       "ratio_vs_full_min": float(r.min()),
                                       "ratio_vs_full_max": float(r.max()),
                                       "model_ratio_vs_full_mean": float(model.mean()), "rows": rows}
        print(f"gap {k * every} steps: delta/full {r.mean():.3f} (min {r.min():.3f}, max "
              f"{r.max():.3f}); model part {model.mean():.3f}", flush=True)
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
    for p in fz:
        os.remove(p)
    os.rmdir(tmpd)


LABELS = {
    "zstd-1": "zstd -1 of the file", "zstd-3": "zstd -3 of the file", "zstd-9": "zstd -9 of the file",
    "zstd-19": "zstd -19 of the file (first 64 MiB)", "torch": "torch.save",
    "wp2-32": "WeightPack v2 bits=32 (shuffle + zstd -10)", "wp2-16": "WeightPack v2 bits=16 (bf16)",
    "wp2-8": "WeightPack v2 bits=8 (int8)", "wp2-4": "WeightPack v2 bits=4 (int4)",
    "wp3-32-zstd": "WeightPack v3 bits=32, floatzip",
    "wp3-32-huff": "WeightPack v3 bits=32, floatzip-huff",
    "wp3-16-zstd": "WeightPack v3 bits=16, floatzip",
    "wp3-16-huff": "WeightPack v3 bits=16, floatzip-huff",
    "wp3-8-zstd": "WeightPack v3 bits=8, floatzip", "fz-zstd": "floatzip file (coder zstd)",
    "fz-huff": "floatzip file (coder huff)"}
LOSSY = {"wp2-16", "wp2-8", "wp2-4", "wp3-16-zstd", "wp3-16-huff", "wp3-8-zstd"}


def _rate(r, k):
    """median MB/s (slowest-fastest repeat)."""
    if k not in r:
        return "-"
    n, ts = r.get("raw_bytes", r.get("input_bytes")), r[k]["s"]
    if len(ts) == 1:
        return f"{n / ts[0] / 1e6:.0f}"
    return f"{n / statistics.median(ts) / 1e6:.0f} ({n / max(ts) / 1e6:.0f}-{n / min(ts) / 1e6:.0f})"


def table(a):
    """Markdown tables (size / raw tensor bytes, MB/s, peak RSS) from survey JSONs."""
    for path in a.json:
        d = json.load(open(path))
        for name, rec in d.get("sources", {}).items():
            ms = rec["methods"]
            ent = ms.get("entropy", {})
            raw = next((m["raw_bytes"] for m in ms.values() if "raw_bytes" in m), rec["file_bytes"])
            print(f"\n**{name}** ({raw / 1e6:.1f} MB of tensors"
                  + (f"; exponent entropy {ent['exp_entropy_bits']:.3f} bits, split bound "
                     f"{ent['bound_bytes'] / raw:.3f}" if "exp_entropy_bits" in ent else "") + ")\n")
            src_rss = ms.get("source", {}).get("rss", {}).get("load_peak_MB")
            print(f"| method | lossless | size / raw | encode MB/s | decode MB/s | peak RSS MB: save "
                  f"/ load (source alone: {src_rss:.0f}) |" if src_rss else
                  "| method | lossless | size / raw | encode MB/s | decode MB/s | peak RSS MB |")
            print("|---|---|---|---|---|---|")
            for m, r in ms.items():
                if m in ("entropy", "source") or "error" in r or "skipped" in r:
                    continue
                ratio = r["bytes"] / raw if "raw_bytes" in r else r["ratio"]
                if "exact" in r:
                    exact = "yes" if r["exact"] else "no (FAILED)"
                else:
                    exact = "no" if m in LOSSY else "yes"
                rss = r.get("rss")
                mem = f"{rss['save_peak_MB']:.0f} / {rss['load_peak_MB']:.0f}" if rss else "-"
                label = LABELS.get(m, m).replace("of the file", "of the tensor bytes") \
                    if r.get("of") == "tensor bytes" else LABELS.get(m, m)
                print(f"| {label} | {exact} | {ratio:.3f} | {_rate(r, 'encode')} | "
                      f"{_rate(r, 'decode')} | {mem} |")


def expplane(a):
    """Bits per exponent of one model's exponent plane under each coder."""
    torch.set_num_threads(1)
    obj = load_src(a.src, a.drop)
    planes = []
    for t in tensors_of(obj):
        fmt = floatzip._layout(t.dtype)[2]
        if fmt is not None and fmt[0] == 8 and t.numel():
            planes.append(((floatzip._bits(t) >> fmt[1]) & 255).astype(np.uint8))
    x = np.concatenate(planes)
    n = len(x)
    h = np.bincount(x, minlength=256)
    p = h[h > 0] / n
    pair = np.zeros(65536, np.int64)
    for i in range(0, n - 1, 1 << 24):                    # (previous, current) counts, in chunks
        j = min(n - 1, i + (1 << 24))
        pair += np.bincount(x[i:j].astype(np.int64) * 256 + x[i + 1:j + 1], minlength=65536)
    pair = pair.reshape(256, 256)
    row = pair.sum(1, keepdims=True)
    cond = pair[pair > 0] / np.broadcast_to(row, pair.shape)[pair > 0]
    out = {"command": " ".join([os.path.basename(sys.executable)] + sys.argv), "versions": versions(),
           "src": a.src, "exponents": n, "order0_entropy_bits": float(-(p * np.log2(p)).sum()),
           "order1_entropy_bits": float(-(pair[pair > 0] * np.log2(cond)).sum() / pair.sum()),
           "coders": {}}
    buf = x.tobytes()
    for lvl in (1, 3, 9, 19):
        data = buf[:Z19_PREFIX // 4] if lvl == 19 else buf
        z, ts = timed(lambda: zstd.ZstdCompressor(level=lvl).compress(data), 1)
        out["coders"][f"zstd-{lvl}"] = {"bits": 8 * len(z) / len(data), "symbols": len(data),
                                        "encode_MBps": len(data) / ts[0] / 1e6}
    seg = floatzip.SEG                                    # as the codec: one table per segment
    hb, ts = timed(lambda: [floatzip.huff_encode(x[i:i + seg]) for i in range(0, n, seg)], 1)
    back, td = timed(lambda: np.concatenate([floatzip.huff_decode(b) for b in hb]), 1)
    assert np.array_equal(back, x)
    nb = sum(len(b) for b in hb)
    out["coders"]["huff"] = {"bits": 8 * nb / n, "symbols": n, "encode_MBps": n / ts[0] / 1e6,
                             "decode_MBps": n / td[0] / 1e6,
                             "note": f"segments of {seg} symbols, one code table each"}
    print(json.dumps({k: out[k] for k in ("exponents", "order0_entropy_bits", "order1_entropy_bits",
                                          "coders")}, indent=1))
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


def ftdelta(a):
    """A full fine-tuning checkpoint stored as an XOR delta against its base model."""
    torch.set_num_threads(1)
    from safetensors.torch import load_file
    from bantamtrain.finetune import load_state
    ck = load_state(a.ckpt)
    base = load_file(a.base)
    tr = ck["trainable"]
    missing = [k for k in tr if k not in base]
    tmpd = tempfile.mkdtemp(dir=a.tmp)
    p = {k: os.path.join(tmpd, k) for k in ("base", "full", "delta", "ck_full", "ck_delta", "torch")}
    floatzip.save(p["base"], {"trainable": {k: base[k] for k in tr if k in base}})
    changed = {}
    for k, t in tr.items():
        if k in base and base[k].dtype == t.dtype and base[k].shape == t.shape:
            x = floatzip._bits(t) ^ floatzip._bits(base[k])
            fmt = floatzip._layout(t.dtype)[2]
            changed[k] = (int((x != 0).sum()), int(((x >> fmt[1]) != 0).sum()) if fmt else 0, len(x))
    n = sum(c[2] for c in changed.values())
    out = {"command": " ".join([os.path.basename(sys.executable)] + sys.argv), "versions": versions(),
           "base": a.base, "ckpt": a.ckpt, "step": ck.get("step"), "args": {
               k: ck["args"].get(k) for k in ("model", "lora", "lr", "optim", "state_bits", "param_dtype",
                                              "seq", "batch", "max_steps", "ckpt_codec")},
           "trainable_tensors": len(tr), "not_in_base": missing,
           "trainable_dtypes": sorted({str(t.dtype) for t in tr.values()}),
           "values_changed_frac": sum(c[0] for c in changed.values()) / n,
           "sign_or_exponent_changed_frac": sum(c[1] for c in changed.values()) / n}
    torch.save(ck, p["torch"])
    t0 = time.perf_counter()
    sizes = {"trainable_raw": raw_bytes(tr), "base_file": os.path.getsize(a.base),
             "trainable_full": floatzip.save(p["full"], {"trainable": tr})}
    sizes["trainable_delta"] = floatzip.save(p["delta"], {"trainable": tr}, ref=p["base"])
    te = time.perf_counter() - t0
    sizes.update(ck_torch=os.path.getsize(p["torch"]), ck_raw=raw_bytes(ck),
                 ck_full=floatzip.save(p["ck_full"], ck))
    sizes["ck_delta"] = floatzip.save(p["ck_delta"], ck, ref=p["base"])
    assert same(floatzip.load(p["delta"])["trainable"], tr)
    back = floatzip.load(p["ck_delta"])
    assert same(back["trainable"], tr) and same(back["opt"], ck["opt"])
    out.update(sizes=sizes, encode_full_plus_delta_s=te,
               ratios={"trainable_delta_vs_full": sizes["trainable_delta"] / sizes["trainable_full"],
                       "trainable_delta_vs_raw": sizes["trainable_delta"] / sizes["trainable_raw"],
                       "trainable_full_vs_raw": sizes["trainable_full"] / sizes["trainable_raw"],
                       "ck_delta_vs_torch": sizes["ck_delta"] / sizes["ck_torch"],
                       "ck_full_vs_torch": sizes["ck_full"] / sizes["ck_torch"]},
               delta_parts=subtree_bytes(p["ck_delta"]), full_parts=subtree_bytes(p["ck_full"]))
    for f in p.values():
        os.remove(f)
    os.rmdir(tmpd)
    print(json.dumps({k: out[k] for k in ("values_changed_frac", "sign_or_exponent_changed_frac",
                                          "sizes", "ratios")}, indent=1))
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worker")
    w.add_argument("--src", required=True)
    w.add_argument("--method", required=True)
    w.add_argument("--rep", type=int, default=1)
    w.add_argument("--tmp", default=None)
    w.add_argument("--phase", default="time", choices=["time", "save", "load"])
    w.add_argument("--file", default="")
    w.add_argument("--drop", default="")
    for name in ("weights", "ckpt"):
        p = sub.add_parser(name)
        p.add_argument("--src", action="append", required=True, help="name=path")
        p.add_argument("--out", required=True)
        p.add_argument("--methods", default="", help="comma-separated subset")
        p.add_argument("--rep", type=int, default=None, help="cap on repeats")
        p.add_argument("--tmp", default=None)
        p.add_argument("--skip", nargs="*", default=[], help="name:method pairs not to run")
        p.add_argument("--skip_reason", default="")
        p.add_argument("--drop", default="", help="leave out keys ending with this (e.g. attn.bias)")
    e = sub.add_parser("expplane")
    e.add_argument("--src", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--drop", default="")
    f = sub.add_parser("ftdelta")
    f.add_argument("--base", required=True, help="the base model's model.safetensors")
    f.add_argument("--ckpt", required=True, help="a finetune checkpoint dir or state.pt")
    f.add_argument("--out", required=True)
    f.add_argument("--tmp", default=None)
    t = sub.add_parser("table")
    t.add_argument("json", nargs="+")
    d = sub.add_parser("delta")
    d.add_argument("--snaps", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--gaps", type=int, nargs="+", default=[1, 2, 4, 8], help="in snapshots")
    d.add_argument("--tmp", default=None)
    a = ap.parse_args()
    if a.cmd == "worker":
        worker(a)
    elif a.cmd == "delta":
        delta(a)
    elif a.cmd == "table":
        table(a)
    elif a.cmd == "ftdelta":
        ftdelta(a)
    elif a.cmd == "expplane":
        expplane(a)
    else:
        survey(a, WEIGHT_METHODS if a.cmd == "weights" else CKPT_METHODS)


if __name__ == "__main__":
    main()
