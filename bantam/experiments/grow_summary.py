"""Summarize the --grow (progressive depth growth) runs of results/upgrades04.

    python experiments/grow_summary.py [--runs grow_3-25_s0 ...]

Writes results/upgrades04/grow.json and grow.md: final loss against the plain Muon
baseline (results/llm), compute-to-target on the baseline compute curve (as
experiments/summarize.py computes it), the loss right before and after each growth step,
and seconds per step at each depth from the run's own train_time log (wall time on a
shared machine: indicative only).
"""
import argparse
import glob
import json
import os
import platform
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize  # noqa: E402

ROOT = summarize.ROOT
OUT = os.path.join(ROOT, "results", "upgrades04")


def sec_per_step(log, grow_steps):
    """{depth: (mean, sd, n)} of seconds per step over the 25-step windows of log["train"]
    that lie wholly inside one depth stage (windows spanning a growth step or an eval
    are skipped: evals are not in train_time, but a window holding a growth is mixed)."""
    pts = [(0, 0.0)] + [(t["step"], t["train_time"]) for t in log["train"]]
    bounds = [0] + list(grow_steps) + [log["steps"]]
    depths = [e["from"] for e in log.get("grow", {}).get("events", [])] + [log["args"]["layers"]]
    out = {}
    for (s0, t0), (s1, t1) in zip(pts, pts[1:]):
        for i, (a, b) in enumerate(zip(bounds, bounds[1:])):
            if a <= s0 and s1 <= b:
                out.setdefault(depths[i], []).append((t1 - t0) / (s1 - s0))
    return {str(L): {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1
                     else None, "windows": len(v)} for L, v in out.items()}


def command(a):
    flags = ["--data", a["data"], "--budget", f"{a['budget']:g}", "--zoom", a["zoom"],
             "--optim", a["optim"], "--lr", f"{a['lr']:g}", "--threads", str(a["threads"])]
    for k in ("grow", "grow_init", "grow_state", "qk_norm", "batch_scale", "seed"):
        if a.get(k) not in (None, "", 0, 0.0) and not (k == "grow_init" and a[k] == "copy") \
                and not (k == "grow_state" and a[k] == "keep"):
            flags += [f"--{k}", str(a[k])]
    return "python3 -m bantamtrain pretrain " + " ".join(flags) + f" --name {a['name']} --out {a['out']}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None, help="run names (default: grow_*.json)")
    args = ap.parse_args(argv)
    names = args.runs or sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(OUT, "grow_*.json"))
                                if not p.endswith(("grow_summary.json",)))
    llm, _, _ = summarize.scan("llm")
    mine = {}
    for n in names:
        r = json.load(open(os.path.join(OUT, f"{n}.json")))
        if r.get("status") == "finished":
            mine[n] = r
    runs = {**llm, **mine}
    ctt = {row["run"]: row for row in summarize.compute_to_target(runs)}
    base_key = summarize.recipe(llm["main_muon_base_s0"])
    base = [r for r in llm.values() if summarize.recipe(r) == base_key]
    bvals = summarize.per_seed(base, lambda r: r["final_val_loss"])
    base_sps = [r["train_time"] / r["steps"] for r in base]
    rows, out = [], {"baseline": {"runs": sorted(n for n, r in llm.items() if r in base),
                                  "final_val_loss_mean": float(np.mean(bvals)),
                                  "final_val_loss_sd": float(np.std(bvals, ddof=1)),
                                  "n_seeds": len(bvals),
                                  "sec_per_step_mean": float(np.mean(base_sps)),
                                  "sec_per_step_sd": float(np.std(base_sps, ddof=1)),
                                  "curve": ctt[next(iter(mine))]["baseline_points"] if mine else []},
                     "runs": {}}
    for n, r in mine.items():
        evs = r["grow"]["events"]
        c = ctt[n]
        rec = {"command": command(r["args"]), "final_val_loss": r["final_val_loss"],
               "delta_vs_baseline": r["final_val_loss"] - out["baseline"]["final_val_loss_mean"],
               "steps": r["steps"], "tokens": r["tokens"], "model_flops": r["model_flops"],
               "opt_flops": r["opt_flops"], "train_time_s": r["train_time"],
               "baseline_flops_to_match": c["baseline_flops"], "compute_speedup": c["speedup"],
               "ctt_status": c["status"],
               "growth": [{k: e.get(k) for k in ("step", "frac", "from", "to", "map", "val_before",
                                                 "val_after", "val_after_window",
                                                 "val_after_window_step", "tokens")}
                          | {"train_last10_before_mean": float(np.mean(e["train_before"][-10:])),
                             "train_first10_after_mean": float(np.mean(e["train_after"][:10])),
                             "train_first_after": e["train_after"][0],
                             "train_last_before": e["train_before"][-1]} for e in evs],
               "sec_per_step_by_depth": sec_per_step(r, [e["step"] for e in evs]),
               "evals": [{k: e[k] for k in ("frac", "step", "depth", "val_loss")} for e in r["evals"]],
               "grow": {k: r["grow"][k] for k in ("schedule", "init", "state")},
               "runtime": r.get("runtime")}
        out["runs"][n] = rec
        g = rec["growth"][0] if rec["growth"] else {}
        sps = rec["sec_per_step_by_depth"]
        rows.append({"run": n, "grow": rec["grow"]["schedule"], "init/state":
                     f"{rec['grow']['init']}/{rec['grow']['state']}",
                     "final val": f"{r['final_val_loss']:.4f}",
                     "vs base": f"{rec['delta_vs_baseline']:+.3f}",
                     "steps": r["steps"], "tokens": f"{r['tokens']/1e6:.2f}M",
                     "compute to match": "" if c["speedup"] is None
                     else f"{c['speedup']:.2f}x ({c['status']})",
                     "val before/after growth": f"{g.get('val_before', 0):.4f} / {g.get('val_after', 0):.4f}"
                     if g else "",
                     "val 50 steps after": f"{g['val_after_window']:.4f}" if g.get("val_after_window")
                     else "",
                     "s/step by depth": ", ".join(f"{L}: {v['mean']:.2f}" for L, v in sorted(sps.items()))})
    try:
        commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = None
    import torch
    out["conditions"] = {
        "machine": "shared 4-core CPU sandbox, 16 GB RAM (other engineers' runs in parallel)",
        "threads": 1, "torch": torch.__version__, "python": platform.python_version(),
        "commit_at_summary": commit,
        "protocol": "TinyStories tok4k, ZoomGPT d=256 L=6 H=4, seq 256, batch 16, Muon lr 1.6e-2, "
                    "6.8e13 model FLOPs; final_val_loss on the first 2048 val windows",
        "compute_to_target": summarize.CTT_METHOD,
        "val_before/after": "eval_seqs (first 256 val windows) loss right before the growth step "
                            "and right after it, before any update; not comparable with "
                            "final_val_loss (2048 windows)",
        "sec_per_step": "train_time / steps over 25-step windows of log['train'] (wall time, noisy)"}
    json.dump(out, open(os.path.join(OUT, "grow.json"), "w"), indent=1)
    b = out["baseline"]
    md = ["# Progressive depth growth (`--grow`)", "",
          f"Baseline (plain Muon, n={b['n_seeds']} seeds): final val "
          f"{b['final_val_loss_mean']:.4f} ± {b['final_val_loss_sd']:.4f}, "
          f"{b['sec_per_step_mean']:.2f} ± {b['sec_per_step_sd']:.2f} s/step (6 layers, "
          f"{len(base)} runs). Conditions and commands: grow.json.", "",
          summarize.md_table(rows, list(rows[0]) if rows else ["run"])]
    open(os.path.join(OUT, "grow.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
