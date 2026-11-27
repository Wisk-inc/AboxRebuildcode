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
import sys

import numpy as np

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
            "command": "python3 -m bantamtrain pretrain " + " ".join(
                f"--{k} {v}" for k, v in args.items()
                if k in ("data", "budget", "zoom", "optim", "lr", "threads", "name", "out",
                         "seq_warmup", "recipe", "seed") and v not in ("", None))})
    out = {"method": S.CTT_METHOD, "rows": rows,
           "baseline_curves": [[list(map(float, pt)) for pt in c] for c in base_keys.values()],
           "reference": {
               "muon_baseline_1x_seed_losses": S.per_seed(
                   [x for x in ref.values() if S.recipe(x) == S.recipe(
                       ref["main_muon_base_s0"])], lambda x: x["final_val_loss"]),
               "recipe_best_seed_losses": [ref[n]["final_val_loss"] for n in
                                           ("up_qknorm_zoom_s0", "up_qknorm_zoom_s1")]}}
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
