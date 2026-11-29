"""--seq_warmup runs against the Muon baseline: final loss, tokens, steps, compute-to-match.

    python experiments/seqwarm_report.py [--runs results/upgrades04] [--out .../seqwarm_summary.json]

Reads the finished seqwarm*.json run logs in --runs and the reference runs in results/llm.
Compute-to-match uses experiments/summarize.py: the baseline curve is the completed runs
of the run's own recipe with every Zoom/upgrade option (and --seq_warmup) at its default,
seeds averaged at each budget, interpolated linearly in log-FLOPs.
"""
import argparse
import glob
import json
import os
import platform
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(S.RES, "upgrades04"))
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    ref = S.load("llm")
    base_keys = {}
    rows = []
    for p in sorted(glob.glob(os.path.join(a.runs, "seqwarm*.json"))):
        r = json.load(open(p))
        if "args" not in r or r.get("status") != "finished":
            continue
        key = S.recipe(r, budget=False, reset=True)
        curve = S.baseline_curve(ref, key)
        flops, status = S.flops_to_reach(curve, r["final_val_loss"])
        same = [n for n, x in ref.items() if S.recipe(x) == S.recipe(r, reset=False)]
        args = r["args"]
        base_keys[key] = curve
        rows.append({
            "name": os.path.basename(p)[:-5], "seq_warmup": args.get("seq_warmup", ""),
            "recipe": args.get("recipe", "none"), "seed": args["seed"],
            "final_val_loss": r["final_val_loss"], "steps": r["steps"], "tokens": r["tokens"],
            "model_flops": r["model_flops"], "model_flops_exact": r.get("model_flops_exact"),
            "opt_flops": r.get("opt_flops"), "train_time_s": r["train_time"],
            "baseline_1x_mean": curve[0][1] if curve else None,
            "compute_to_match": (flops / args["budget"]) if flops else None,
            "compute_to_match_status": status, "by_length": r.get("seq_warmup_by_length"),
            "evals": [[e["step"], e["frac"], e["val_loss"]] for e in r["evals"]],
            "same_recipe_reference_runs": same,
            "runtime": r.get("runtime"),
            "command": "OMP_NUM_THREADS=1 python3 -m bantamtrain pretrain " + " ".join(
                f"--{k} {v}" for k, v in args.items()
                if k in ("data", "budget", "zoom", "optim", "lr", "threads", "name", "out",
                         "seq_warmup", "recipe", "seed")
                and k not in args.get("recipe_applied", []) and v not in ("", None, "none"))})
    out = {"method": S.CTT_METHOD, "torch": torch.__version__, "python": platform.python_version(),
           "conditions": "CPU-only sandbox, 4 cores shared by 10 engineers, 16 GB RAM; every run "
                         "OMP_NUM_THREADS=1 --threads 1, one at a time; TinyStories tok4k TokPack, "
                         "ZoomGPT d=256 L=6 H=4 seq 256 batch 16, Muon lr 1.6e-2, 6.8e13 model "
                         "FLOPs; final loss on the first 2,048 val windows",
           "rows": rows,
           "baseline_curves": [[list(map(float, pt)) for pt in c] for c in base_keys.values()],
           "reference": {
               "muon_baseline_1x_seed_losses": S.per_seed(
                   [x for x in ref.values() if S.recipe(x) == S.recipe(
                       ref["main_muon_base_s0"])], lambda x: x["final_val_loss"]),
               "recipe_best_seed_losses": [ref[n]["final_val_loss"] for n in
                                           ("up_qknorm_zoom_s0", "up_qknorm_zoom_s1")]}}
    groups = {}
    for r in rows:
        groups.setdefault((r["recipe"], r["seq_warmup"]), []).append(r)
    out["seed_groups"] = []
    for (rec, spec), g in sorted(groups.items()):
        v = [r["final_val_loss"] for r in g]
        r0 = json.load(open(os.path.join(a.runs, g[0]["name"] + ".json")))
        curve = S.baseline_curve(ref, S.recipe(r0, budget=False, reset=True))
        f, _ = S.flops_to_reach(curve, float(np.mean(v)))
        out["seed_groups"].append({
            "recipe": rec, "seq_warmup": spec, "runs": [r["name"] for r in g], "n": len(v),
            "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None,
            "compute_to_match_of_mean": f / r0["args"]["budget"] if f else None})
    b = out["reference"]["muon_baseline_1x_seed_losses"]
    out["reference"]["muon_baseline_1x_mean_sd"] = [float(np.mean(b)), float(np.std(b, ddof=1))]
    for r in rows:
        ctt = r["compute_to_match"]
        print(f"{r['name']:32s} {r['seq_warmup'] or '-':14s} final={r['final_val_loss']:.4f} "
              f"steps={r['steps']} tokens={r['tokens']/1e6:.3f}M "
              f"ctt={'%.3fx' % ctt if ctt else r['compute_to_match_status']}")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
