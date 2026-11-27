"""Compute-to-target of the --tokdrop protocol runs against the plain Muon baseline curve.

Reads the completed runs in results/llm (the baselines at 1x-2x) and results/upgrades04
(tokdrop_*), scores each tokdrop run and seed group with experiments/summarize.py
(compute_to_target: seed-mean baseline finals, linear in log-FLOPs) and writes one JSON.

    python3 experiments/tokdrop_report.py --out results/upgrades04/tokdrop_protocol.json
"""
import argparse
import json
import os
import platform
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize  # noqa: E402

BASE = ["main_muon_base_s0", "main_muon_base_s1", "main_muon_base_s2", "up_base_s0", "up_base_s1",
        "long_muon_base_1.25x_s0", "long_muon_base_1.5x_s0", "long_muon_base_2x_s0"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    llm = summarize.load("llm")
    runs = {n: llm[n] for n in BASE}
    mine = {n: r for n, r in summarize.load("upgrades04").items() if n.startswith("tokdrop_")}
    runs.update(mine)
    rows = [r for r in summarize.compute_to_target(runs) if r["run"].startswith("tokdrop_")]
    detail = {}
    for n, r in sorted(mine.items()):
        detail[n] = {"command": "python3 -m bantamtrain pretrain " + " ".join(
                         f"--{k} {v}" for k, v in r["args"].items()
                         if k in ("data", "budget", "zoom", "optim", "lr", "threads", "tokdrop",
                                  "seed", "qk_norm", "batch_scale", "recipe", "name", "out")
                         and v not in ("", None, 0, 0.0, "none")),
                     "tokdrop": r.get("tokdrop"), "final_val_loss": r["final_val_loss"],
                     "steps": r["steps"], "tokens": r["tokens"], "model_flops": r["model_flops"],
                     "model_flops_exact": r["model_flops_exact"], "opt_flops": r["opt_flops"],
                     "total_flops": r["total_flops"], "train_time_s": r["train_time"],
                     "data_epochs": r["data_epochs"],
                     "evals": [(e["frac"], e["step"], e["val_loss"]) for e in r["evals"]]}
    base1 = [llm[n]["final_val_loss"] for n in BASE[:5]]
    out = {"what": "--tokdrop protocol runs: TinyStories tok4k, ZoomGPT d=256 L=6 H=4, seq 256, "
                   "batch 16, Muon lr 1.6e-2, 6.8e13 model FLOPs, 1 thread",
           "method": summarize.CTT_METHOD,
           "command": "python3 " + " ".join(sys.argv),
           "versions": {"torch": torch.__version__, "python": platform.python_version()},
           "baseline_1x_runs": dict(zip(BASE[:5], base1)),
           "baseline_1x_mean_sd": [float(np.mean(base1)), float(np.std(base1, ddof=1))],
           "baseline_1x_steps": llm[BASE[0]]["steps"], "baseline_1x_tokens": llm[BASE[0]]["tokens"],
           "compute_to_target": rows, "runs": detail}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    for r in rows:
        print(f"{r['run']:40s} loss={r['val_loss']:.4f} baseline_flops={r['baseline_flops']} "
              f"speedup={r['speedup']} {r['status']}")


if __name__ == "__main__":
    main()
