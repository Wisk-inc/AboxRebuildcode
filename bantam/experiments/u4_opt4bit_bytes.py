"""Exact optimizer-state bytes of the protocol ZoomGPT (d=256, 6 layers, vocab 4096) for
--optim {muon, adamw} x --state_bits {32, 8, 4} (upgrade opt4bit), counted by
lowmem.state_bytes after one step, plus the closed form per tensor kind. --time also
times opt.step() alone (fixed random gradients; --repeats x 5 steps after one warm-up).
--rss runs each configuration in a fresh subprocess (model, optimizer, random gradients,
3 steps, no data) and reports its peak RSS (ru_maxrss), so differences are what the
optimizer allocates.

    python3 experiments/u4_opt4bit_bytes.py --out results/upgrades04/opt4bit_bytes.json
    python3 experiments/u4_opt4bit_bytes.py --time --out results/upgrades04/opt4bit_step_time.json
    python3 experiments/u4_opt4bit_bytes.py --rss --out results/upgrades04/opt4bit_rss.json
    python3 experiments/u4_opt4bit_bytes.py --rss --d 768 --out results/upgrades04/opt4bit_rss_d768.json
"""
import argparse
import json
import os
import resource
import statistics
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bantamtrain import lowmem  # noqa: E402
from bantamtrain.cli.pretrain import build_model  # noqa: E402
from bantamtrain.optim import build_optimizer  # noqa: E402


def child(optim, bits, d, layers):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    m = build_model({"d": d, "layers": layers, "heads": 4, "seq": 256, "zoom": "1"}, 4096)
    g = torch.Generator().manual_seed(0)
    for p in m.parameters():
        p.grad = torch.randn(p.shape, generator=g) * 1e-3
    base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    opt = build_optimizer(m, optim, 1e-3, 0.1, state_bits=bits, fused=False)
    for _ in range(3):
        opt.step()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps({"peak_rss_kb": peak, "rss_before_optimizer_kb": base,
                      "state_bytes": lowmem.state_bytes(opt),
                      "params": sum(p.numel() for p in m.parameters())}))


def rss(a):
    rows = []
    env = dict(os.environ, OMP_NUM_THREADS="1")
    for optim in ("muon", "adamw"):
        for bits in (32, 8, 4):
            r = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", optim,
                                str(bits), "--d", str(a.d), "--layers", str(a.layers),
                                "--out", "-"], capture_output=True, text=True,
                               env=env, check=True)
            d = json.loads(r.stdout.strip().splitlines()[-1])
            d.update(optim=optim, state_bits=bits, d=a.d, layers=a.layers,
                     optimizer_growth_mb=(d["peak_rss_kb"] - d["rss_before_optimizer_kb"]) / 1024)
            rows.append(d)
            print(f"{optim:5s} {bits:2d}-bit peak RSS {d['peak_rss_kb'] / 1024:7.1f} MB, "
                  f"+{d['optimizer_growth_mb']:.1f} MB over model + grads "
                  f"(state {d['state_bytes'] / 2 ** 20:.1f} MiB)")
    json.dump({"what": "peak RSS (ru_maxrss) of a fresh process: protocol model + random "
                       "grads, then build_optimizer and 3 steps; growth = peak - RSS before "
                       "the optimizer (state + step temporaries + allocator slack)",
               "command": "python3 " + " ".join(sys.argv), "torch": torch.__version__,
               "rows": rows}, open(a.out, "w"), indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rss", action="store_true")
    ap.add_argument("--child", nargs=2, default=None)
    ap.add_argument("--d", type=int, default=256, help="--rss: model width")
    ap.add_argument("--layers", type=int, default=6, help="--rss: model depth")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args(argv)
    if a.child:
        return child(a.child[0], int(a.child[1]), a.d, a.layers)
    if a.rss:
        return rss(a)
    torch.set_num_threads(1)
    rows = []
    for optim in ("muon", "adamw"):
        for bits in (32, 8, 4):
            torch.manual_seed(0)
            m = build_model({"d": 256, "layers": 6, "heads": 4, "seq": 256, "zoom": "1"}, 4096)
            opt = build_optimizer(m, optim, 1e-3, 0.1, state_bits=bits, fused=False)
            x = torch.randint(0, 4096, (1, 9))
            m(x[:, :8], x[:, 1:], k=1).backward()
            opt.step()
            n = sum(p.numel() for p in m.parameters())
            kinds = {}
            for o in opt.optimizers:
                for st in o.state.values():
                    for v in st.values():
                        if isinstance(v, lowmem.QState):
                            k = type(v).__name__ + ("/rank1" if getattr(v, "rank1", False) else "")
                            kinds[k] = kinds.get(k, 0) + v.numel
            b = lowmem.state_bytes(opt)
            row = {"optim": optim, "state_bits": bits, "params": n, "state_bytes": b,
                   "bytes_per_param": b / n, "quantized_elements_by_kind": kinds}
            if a.time:
                g = torch.Generator().manual_seed(0)
                for p in m.parameters():
                    p.grad = torch.randn(p.shape, generator=g) * 1e-3
                per = []
                for _ in range(a.repeats):
                    t0 = time.perf_counter()
                    for _ in range(5):
                        opt.step()
                    per.append((time.perf_counter() - t0) / 5)
                row["step_seconds"] = {"median": statistics.median(per), "min": min(per),
                                       "max": max(per), "all": per}
            rows.append(row)
            print(f"{optim:5s} {bits:2d}-bit  {b:>10,d} B  {b / n:.4f} B/param  {kinds}"
                  + (f"  step {row['step_seconds']['median'] * 1e3:.0f} ms "
                     f"[{row['step_seconds']['min'] * 1e3:.0f}, {row['step_seconds']['max'] * 1e3:.0f}]"
                     if a.time else ""))
    out = {"what": "lowmem.state_bytes after one step, protocol model",
           "command": "python3 " + " ".join(sys.argv), "torch": torch.__version__,
           "closed_form_bytes_per_element": {
               "QState4 signed (n multiple of 128)": (64 + 4) / 128,
               "QState4 unsigned block": (64 + 4) / 128,
               "QState4 unsigned rank-1 (R x C)": "ceil(RC/128)*64/(RC) + 4(R+C)/(RC)",
               "QState 8-bit signed (block 256)": (256 + 4) / 256,
               "QState 8-bit log (block 256)": (256 + 8) / 256},
           "rows": rows}
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
