"""--tokdrop cost per step on this CPU: charged FLOPs, saved-activation bytes and wall time.

One fwd+bwd step of the protocol ZoomGPT (d=256, 6 layers, 4 heads, V=4096, batch 16,
seq 256, fp32) at several kept fractions of the 4 middle blocks. Saved bytes: the unique
non-parameter storages autograd saves for backward (saved_tensors_hooks), i.e. the
activation memory a step holds at its peak. Wall time: rounds x steps per kept fraction,
interleaved, median and min/max of the per-round mean step time; and one Muon optimizer
step, which token dropping does not make cheaper.

    OMP_NUM_THREADS=1 python3 experiments/tokdrop_bench.py \
        --out results/upgrades04/tokdrop_bench.json
"""
import argparse
import json
import os
import platform
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bantamtrain.models import ZoomGPT  # noqa: E402
from bantamtrain.tokdrop import TokDrop  # noqa: E402


def saved_bytes(m, x, y):
    params = {p.untyped_storage().data_ptr() for p in m.parameters()}
    seen = {}

    def pack(t):
        s = t.untyped_storage()
        if s.data_ptr() not in params:
            seen[s.data_ptr()] = s.nbytes()
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = m(x, y)
    loss.backward()
    m.zero_grad(set_to_none=True)
    return sum(seen.values())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--keeps", default="1,0.5,0.25,0.0625")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    B, T, V = 16, 256, 4096
    m = ZoomGPT(V, 256, 6, 4)
    x = torch.randint(0, V, (B, T + 1))
    xi, yi = x[:, :T], x[:, 1:]
    keeps = [float(k) for k in a.keeps.split(",")]
    tds = {k: TokDrop(k, end=1.0) for k in keeps}
    for t in tds.values():
        t.attach(m)
        t.set_frac(0.0)
    rows = {}
    for k, t in tds.items():
        m.tokdrop = t
        rows[k] = {"keep": k, "kept_positions": t.count(T),
                   "charged_flops": t.flops_per_step(m, B, T, 1),
                   "exact_flops": t.flops_per_step(m, B, T, 1, exact=True),
                   "saved_activation_bytes": saved_bytes(m, xi, yi), "round_s_per_step": []}
    for _ in range(a.rounds):
        for k, t in tds.items():
            m.tokdrop = t
            m(xi, yi).backward()                     # warm-up step
            m.zero_grad(set_to_none=True)
            t0 = time.perf_counter()
            for _ in range(a.steps):
                m(xi, yi).backward()
                m.zero_grad(set_to_none=True)
            rows[k]["round_s_per_step"].append((time.perf_counter() - t0) / a.steps)
    # one Muon step (the part of a step token dropping does not shrink; more steps per budget)
    from bantamtrain.optim import build_optimizer
    opt = build_optimizer(m, "muon", 1.6e-2, 0.1)
    m(xi, yi).backward()
    opt_times = []
    for _ in range(a.rounds * 2):
        t0 = time.perf_counter()
        opt.step()
        opt_times.append(time.perf_counter() - t0)
    full = rows[1.0] if 1.0 in rows else None
    for r in rows.values():
        ts = r["round_s_per_step"]
        r.update(s_per_step_median=statistics.median(ts), s_per_step_min=min(ts),
                 s_per_step_max=max(ts))
        if full:
            r["flops_vs_full"] = r["charged_flops"] / full["charged_flops"]
            r["saved_bytes_vs_full"] = r["saved_activation_bytes"] / full["saved_activation_bytes"]
            r["time_vs_full"] = r["s_per_step_median"] / full["s_per_step_median"]
            r["time_per_charged_flop_vs_full"] = r["time_vs_full"] / r["flops_vs_full"]
    out = {"what": "fwd+bwd of one protocol step (no optimizer), middle blocks 1-4 drop",
           "command": "OMP_NUM_THREADS=1 python3 " + " ".join(sys.argv),
           "config": {"d": 256, "layers": 6, "heads": 4, "vocab": V, "batch": B, "seq": T,
                      "dtype": "fp32", "threads": 1, "rounds": a.rounds, "steps": a.steps},
           "versions": {"torch": torch.__version__, "python": platform.python_version()},
           "load_average_at_end": os.getloadavg(), "rows": list(rows.values()),
           "muon_step_s": {"median": statistics.median(opt_times), "min": min(opt_times),
                           "max": max(opt_times), "all": opt_times}}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    for r in rows.values():
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
               if k != "round_s_per_step"})


if __name__ == "__main__":
    main()
