"""Cost of one training step at each --seq_warmup length, at constant tokens per step.

    OMP_NUM_THREADS=1 python experiments/seqwarm_bench.py --out results/upgrades04/seqwarm_bench.json

Main config (ZoomGPT d=256, 6 layers, 4 heads, vocab 4096, Muon), batch 16 x seq 256 = 4,096
tokens per step, split into 4096/s rows of s tokens. For each length: charged model FLOPs per
token (flops_per_step, the budget convention) and the exact matmul count, bytes of tensors
saved for backward in one forward (saved_tensors_hooks; storage counted once), and wall-clock
per fwd+bwd+Muon step (median of --repeats rounds of --steps steps, lengths interleaved so a
change in machine load hits every length alike; min/max of the per-round medians reported).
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
from bantamtrain.optim import build_optimizer  # noqa: E402


def saved_bytes(m, x, y):
    seen, total = set(), [0]

    def pack(t):
        key = (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
        if key not in seen:
            seen.add(key)
            total[0] += key[1]
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = m(x, y, k=1)
    loss.backward()
    m.zero_grad(set_to_none=True)
    return total[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", default="64,128,256")
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    lengths = [int(s) for s in a.lengths.split(",")]
    m = ZoomGPT(4096, 256, 6, 4)
    opt = build_optimizer(m, "muon", 1.6e-2, 0.1)
    data = {L: torch.randint(0, 4096, (a.tokens // L, L + 1)) for L in lengths}
    rows = {}
    full = m.flops_per_step(a.tokens // max(lengths), max(lengths), 1)
    for L in lengths:
        x, y = data[L][:, :-1], data[L][:, 1:]
        f, fx = m.flops_per_step(x.shape[0], L, 1), m.flops_per_step(x.shape[0], L, 1, exact=True)
        rows[L] = {"rows": x.shape[0], "flops_per_token": f / a.tokens,
                   "flops_vs_full": f / full, "exact_flops_per_token": fx / a.tokens,
                   "saved_bytes": saved_bytes(m, x, y), "round_medians_s": []}

    def step(L):
        x, y = data[L][:, :-1], data[L][:, 1:]
        opt.zero_grad(set_to_none=True)
        m(x, y, k=1).backward()
        opt.step()
    for L in lengths:                       # warm-up (allocator, rope tables)
        step(L)
    for _ in range(a.repeats):
        for L in lengths:
            ts = []
            for _ in range(a.steps):
                t0 = time.perf_counter()
                step(L)
                ts.append(time.perf_counter() - t0)
            rows[L]["round_medians_s"].append(statistics.median(ts))
    for L in lengths:
        r = rows[L]["round_medians_s"]
        rows[L].update(median_s=statistics.median(r), min_s=min(r), max_s=max(r))
    ref = rows[max(lengths)]["median_s"]
    for L in lengths:
        rows[L]["time_vs_full"] = rows[L]["median_s"] / ref
    out = {"command": "OMP_NUM_THREADS=%s python3 %s" % (os.environ.get("OMP_NUM_THREADS", "?"),
                                                         " ".join(sys.argv)),
           "torch": torch.__version__, "python": platform.python_version(),
           "conditions": f"CPU, {a.threads} thread(s), shared 4-core machine (other jobs "
                         f"running); {a.tokens} tokens per step; Muon fp32; random tokens",
           "lengths": {str(L): rows[L] for L in lengths}}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    for L in lengths:
        r = rows[L]
        print(f"s={L:4d} rows={r['rows']:3d} flops/tok x{r['flops_vs_full']:.3f} "
              f"saved={r['saved_bytes']/2**20:.1f} MiB time={r['median_s']:.3f}s "
              f"[{r['min_s']:.3f}, {r['max_s']:.3f}] x{r['time_vs_full']:.3f}")


if __name__ == "__main__":
    main()
