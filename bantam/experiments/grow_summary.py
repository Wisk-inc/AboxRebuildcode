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
# results/llm recipes the grown runs are compared with (summarize.py seed-group labels)
REFERENCES = {"up_qknorm_zoom": ["up_qknorm_zoom_s0", "up_qknorm_zoom_s1"],      # --recipe best
              "up_qknorm": ["up_qknorm_s0", "up_qknorm_s1"],
              "up_zoom_2-33_bs2": ["up_zoom_2-33_bs2_s0", "up_zoom_2-33_bs2_s1"]}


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
    """The run's command line, rebuilt from its logged args (--recipe kept as given)."""
    rec = a.get("recipe", "none") != "none"
    flags = ["--data", a["data"], "--budget", f"{a['budget']:g}"]
    flags += ["--recipe", a["recipe"]] if rec else []
    applied = set(a.get("recipe_applied") or [])
    for k in ("zoom", "optim", "lr", "threads", "grow", "grow_init", "grow_state", "qk_norm",
              "batch_scale", "seed"):
        v = a.get(k)
        if k in applied or v in (None, "", 0.0) or (k, v) in (("grow_init", "copy"),
                                                             ("grow_state", "keep")):
            continue
        if k not in ("zoom", "optim", "lr", "threads") and v == 0:
            continue
        flags += [f"--{k}", f"{v:g}" if isinstance(v, float) else str(v)]
    flags += ["--name", a["name"], "--out", a["out"]]
    return "python3 -m bantamtrain pretrain " + " ".join(flags)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None, help="run names (default: grow_*.json)")
    args = ap.parse_args(argv)
    names = args.runs or sorted(os.path.basename(p)[:-5]
                                for p in glob.glob(os.path.join(OUT, "grow_*.json")))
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
                                  "curve": ctt[next(iter(mine))]["baseline_points"]
                                  if mine else []},
                     "runs": {}}
    for n, r in mine.items():
        evs = r["grow"]["events"]
        c = ctt[n]
        plain = {**r, "args": {**r["args"], "grow": "", "grow_init": "copy", "grow_state": "keep"}}
        same = [x for x in llm.values() if summarize.recipe(x) == summarize.recipe(plain)]
        sv = summarize.per_seed(same, lambda x: x["final_val_loss"])
        rec = {"command": command(r["args"]), "final_val_loss": r["final_val_loss"],
               "delta_vs_baseline": r["final_val_loss"] - out["baseline"]["final_val_loss_mean"],
               "without_grow": {"runs": sorted(k for k, x in llm.items() if x in same),
                                "mean": float(np.mean(sv)) if sv else None, "n_seeds": len(sv)},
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
               "evals": [{k: e[k] for k in ("frac", "step", "depth", "val_loss")}
                         for e in r["evals"]],
               "grow": {k: r["grow"][k] for k in ("schedule", "init", "state")},
               "runtime": r.get("runtime")}
        out["runs"][n] = rec
        g = rec["growth"][0] if rec["growth"] else {}
        sps = rec["sec_per_step_by_depth"]
        rows.append({"run": n, "grow": rec["grow"]["schedule"], "init/state":
                     f"{rec['grow']['init']}/{rec['grow']['state']}",
                     "final val": f"{r['final_val_loss']:.4f}",
                     "vs base": f"{rec['delta_vs_baseline']:+.3f}",
                     "vs same recipe without --grow": f"{r['final_val_loss'] - np.mean(sv):+.3f} "
                     f"(n={len(sv)})" if sv else "",
                     "steps": r["steps"], "tokens": f"{r['tokens']/1e6:.2f}M",
                     "compute to match": "" if c["speedup"] is None
                     else f"{c['speedup']:.2f}x ({c['status']})",
                     "val before/after growth":
                         f"{g['val_before']:.4f} / {g['val_after']:.4f}" if g else "",
                     "val 50 steps after":
                         f"{g['val_after_window']:.4f}" if g.get("val_after_window") else "",
                     "s/step by depth":
                         ", ".join(f"{L}: {v['mean']:.2f}" for L, v in sorted(sps.items()))})
    # seed means (compute-to-target of the mean, as summarize.py does) and reference recipes
    out["seed_groups"], out["references"] = {}, {}
    for g in summarize.seed_groups(mine, lambda r: r["final_val_loss"]):
        c = ctt[f"{g['label']} (mean of {g['n']})"]
        out["seed_groups"][g["label"]] = {**g, "baseline_flops_to_match": c["baseline_flops"],
                                          "compute_speedup": c["speedup"],
                                          "ctt_status": c["status"]}
        rows.append({"run": f"**{g['label']} (mean of {g['n']})**",
                     "final val": f"**{g['mean']:.4f} ± {g['sd']:.4f}**",
                     "vs base": f"{g['mean'] - out['baseline']['final_val_loss_mean']:+.3f}",
                     "compute to match":
                         f"{c['speedup']:.2f}x ({c['status']})" if c["speedup"] else ""})
    for label, names in REFERENCES.items():
        rs = [llm[n] for n in names if n in llm]
        v = summarize.per_seed(rs, lambda r: r["final_val_loss"])
        key = f"{label} (mean of {len(v)})" if len(v) > 1 else names[0]
        c = ctt.get(key, {})
        out["references"][label] = {"runs": names, "mean": float(np.mean(v)),
                                    "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None,
                                    "compute_speedup": c.get("speedup")}
    try:
        commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = None
    import torch
    out["conditions"] = {
        "machine": "shared 4-core CPU sandbox, 16 GB RAM (other engineers' runs in parallel)",
        "threads": 1, "env": "OMP_NUM_THREADS=1", "torch": torch.__version__,
        "python": platform.python_version(), "commit_at_summary": commit,
        "code_of_runs": "u4-grow 3c2b2c4 (the runs used the tree committed there)",
        "protocol": "TinyStories tok4k, ZoomGPT d=256 L=6 H=4, seq 256, batch 16, Muon lr 1.6e-2, "
                    "6.8e13 model FLOPs; final_val_loss on the first 2048 val windows",
        "compute_to_target": summarize.CTT_METHOD,
        "val_before/after": "eval_seqs (first 256 val windows) loss right before the growth step "
                            "and right after it, before any update; not comparable with "
                            "final_val_loss (2048 windows)",
        "sec_per_step": "train_time / steps over 25-step windows of log['train'] "
                        "(wall time, noisy)"}
    json.dump(out, open(os.path.join(OUT, "grow.json"), "w"), indent=1)
    b = out["baseline"]
    md = ["# Progressive depth growth (`--grow`)", "",
          f"Baseline (plain Muon, n={b['n_seeds']} seeds): final val "
          f"{b['final_val_loss_mean']:.4f} ± {b['final_val_loss_sd']:.4f}, "
          f"{b['sec_per_step_mean']:.2f} ± {b['sec_per_step_sd']:.2f} s/step (6 layers, "
          f"{len(base)} runs). Conditions and commands: grow.json.", "",
          summarize.md_table(rows, list(rows[0]) if rows else ["run"]), "",
          "References (results/llm, same protocol): " + "; ".join(
              f"{k} {v['mean']:.4f}" + (f" ± {v['sd']:.4f}" if v["sd"] else "")
              + (f" ({v['compute_speedup']:.2f}x)" if v["compute_speedup"] else "")
              for k, v in out["references"].items()) + ". up_qknorm_zoom is --recipe best.", "",
          "final val: the first 2048 val windows. val before/after growth and 50 steps after: the "
          "periodic eval subset (first 256 windows; reads lower). s/step: wall time, 1 thread, "
          "shared machine."]
    open(os.path.join(OUT, "grow.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
