"""Peak memory and step time of --fused_step vs the normal step (CPU).

    python experiments/fused_step_bench.py memory   # ~100M-param ZoomGPT, one subprocess per config
    python experiments/fused_step_bench.py time     # protocol model, interleaved paired steps
    python experiments/fused_step_bench.py exact <dir>  # compare the 40-step CLI checkpoints
    python experiments/fused_step_bench.py protocol     # the LM protocol runs vs the baseline

Memory is measured two ways in a fresh process per config: peak RSS (VmHWM from
/proc/self/status, minus the RSS before the model is built) with MALLOC_MMAP_THRESHOLD_=65536,
so every tensor of 64 KiB or more is mmapped and returned to the OS when freed (RSS then
tracks live tensor bytes rather than allocator caching), and the peak of live tensor bytes by
category from torch.distributed._tools.mem_tracker.MemTracker over one tracked step.
"""
import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bantamtrain.fused_step import FusedStep  # noqa: E402
from bantamtrain.lowmem import state_bytes  # noqa: E402
from bantamtrain.models import ZoomGPT  # noqa: E402
from bantamtrain.optim import build_optimizer  # noqa: E402

OUT = os.path.join(ROOT, "results", "upgrades04")
BIG = dict(vocab=4096, d=768, layers=14, heads=12, seq=256)          # 102M parameters
PROTOCOL = dict(vocab=4096, d=256, layers=6, heads=4, seq=256)       # 5.8M, the LM protocol


def _status(key):
    for line in open("/proc/self/status"):
        if line.startswith(key):
            return int(line.split()[1]) * 1024
    return None


def versions():
    return {"torch": torch.__version__, "python": platform.python_version(),
            "machine": platform.machine(), "cpu_count": os.cpu_count(),
            "omp_threads": torch.get_num_threads()}


def build(cfg, optim, bits, dtype, ckpt, seed=0):
    torch.manual_seed(seed)
    m = ZoomGPT(cfg["vocab"], cfg["d"], cfg["layers"], cfg["heads"], grad_ckpt=bool(ckpt),
                block_size=cfg["seq"])
    if dtype == "bf16":
        m = m.to(torch.bfloat16)
    opt = build_optimizer(m, optim, 1e-3 if optim == "adamw" else 1.6e-2, 0.1, state_bits=bits)
    return m, opt


def make_step(m, opt, fused, batch, seq, vocab, seed=1):
    params = list(m.parameters())
    fs = FusedStep(opt, params, clip=1.0, clip_mode="param") if fused else None
    g = torch.Generator().manual_seed(seed)

    def step():
        x = torch.randint(0, vocab, (batch, seq + 1), generator=g)
        opt.zero_grad(set_to_none=True)
        loss = m(x[:, :seq], x[:, 1:])
        if fs is not None:
            fs.backward(loss)
            fs.finish()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        return loss.item()
    return step


def memory_one(a):
    """One config in this process -> JSON on stdout."""
    torch.set_num_threads(1)
    cfg = PROTOCOL if a.cfg == "protocol" else BIG
    rss0 = _status("VmRSS:")
    m, opt = build(cfg, a.optim, a.bits, a.dtype, a.ckpt)
    step = make_step(m, opt, a.fused, a.batch, cfg["seq"], cfg["vocab"])
    times = []
    for i in range(a.steps):
        t0 = time.perf_counter()
        step()
        times.append(time.perf_counter() - t0)
    hwm = _status("VmHWM:")
    rec = {"cfg": a.cfg, "optim": a.optim, "state_bits": a.bits, "param_dtype": a.dtype, "grad_ckpt": a.ckpt,
           "batch": a.batch, "fused": a.fused, **cfg,
           "params": sum(p.numel() for p in m.parameters()),
           "param_bytes": sum(p.numel() * p.element_size() for p in m.parameters()),
           "grad_bytes_if_all_alive": sum(p.numel() * p.element_size() for p in m.parameters()),
           "largest_grad_bytes": max(p.numel() * p.element_size() for p in m.parameters()),
           "optimizer_state_bytes": state_bytes(opt), "rss_before_model": rss0,
           "peak_rss": hwm, "peak_rss_minus_start": hwm - rss0, "step_seconds": times,
           "malloc_mmap_threshold": os.environ.get("MALLOC_MMAP_THRESHOLD_")}
    if a.tracker:
        from torch.distributed._tools.mem_tracker import MemTracker
        mt = MemTracker()
        mt.track_external(m, *getattr(opt, "optimizers", [opt]))
        with mt:
            step()
        snap = mt.get_tracker_snapshot("peak")[torch.device("cpu")]
        rec["tracker_peak"] = {str(k).split(".")[-1].lower(): int(v) for k, v in snap.items()}
    print("RESULT " + json.dumps(rec), flush=True)


MATRIX = [  # (model, optim, state bits, param dtype, grad_ckpt, batch)
    ("big", "adamw", 8, "fp32", 1, 1), ("big", "adamw", 8, "fp32", 0, 1),
    ("big", "adamw", 8, "fp32", 0, 4), ("big", "adamw", 8, "bf16", 1, 1),
    ("big", "muon", 8, "fp32", 1, 1), ("big", "muon", 32, "bf16", 1, 1),
    ("protocol", "muon", 32, "fp32", 0, 16), ("protocol", "adamw", 32, "fp32", 1, 1)]


def memory(a):
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MALLOC_MMAP_THRESHOLD_": "65536"}
    rows = []
    for cfg, optim, bits, dtype, ckpt, batch in MATRIX:
        for fused in (0, 1):
            cmd = [sys.executable, os.path.abspath(__file__), "memory_one", "--cfg", cfg,
                   "--optim", optim,
                   "--bits", str(bits), "--dtype", dtype, "--ckpt", str(ckpt), "--batch", str(batch),
                   "--fused", str(fused), "--steps", str(a.steps), "--tracker", "1"]
            r = subprocess.run(cmd, env=env, capture_output=True, text=True)
            line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
            if r.returncode or not line:
                print(r.stderr[-2000:], file=sys.stderr)
                raise SystemExit(f"failed: {cmd}")
            rec = json.loads(line[0][7:])
            rows.append(rec)
            print(f"{cfg} {optim}{bits} {dtype} ckpt={ckpt} b={batch} fused={fused}: "
                  f"peak RSS {rec['peak_rss_minus_start'] / 2**20:.0f} MiB, tracker "
                  f"{rec['tracker_peak']['total'] / 2**20:.0f} MiB (grad "
                  f"{rec['tracker_peak']['grad'] / 2**20:.0f}), step {rec['step_seconds']}",
                  flush=True)
    out = {"what": "peak memory of one training step, normal vs --fused_step (clip_mode param)",
           "command": "OMP_NUM_THREADS=1 python experiments/fused_step_bench.py memory",
           "conditions": "CPU, 1 thread, one fresh subprocess per row, "
                         f"MALLOC_MMAP_THRESHOLD_=65536, {a.steps} steps then one MemTracker step; "
                         f"cfg big = ZoomGPT {BIG} (102M params, tied head); cfg protocol = {PROTOCOL}",
           "versions": versions(), "rows": rows}
    with open(os.path.join(OUT, "fusedstep_memory.json"), "w") as f:
        json.dump(out, f, indent=1)


def timing(a):
    """Protocol model (d=256, 6 layers, batch 16, Muon): a normal and a fused copy step in
    alternation, so both see the same machine load; per-step wall times."""
    torch.set_num_threads(1)
    cfg = dict(vocab=4096, d=256, layers=6, heads=4, seq=256)
    res = {}
    for name, optim, bits, dtype, batch, ckpt in (
            ("protocol_muon_b16", "muon", 32, "fp32", 16, 0),
            ("protocol_muon_b16_bf16_8bit", "muon", 8, "bf16", 16, 0),
            ("protocol_adamw_b16", "adamw", 32, "fp32", 16, 0)):
        ma, oa = build(cfg, optim, bits, dtype, ckpt)
        mb, ob = build(cfg, optim, bits, dtype, ckpt)
        sa = make_step(ma, oa, 0, batch, cfg["seq"], cfg["vocab"])
        sb = make_step(mb, ob, 1, batch, cfg["seq"], cfg["vocab"])
        ta, tb = [], []
        for i in range(a.warmup + a.steps):
            for s, t in ((sa, ta), (sb, tb)) if i % 2 else ((sb, tb), (sa, ta)):
                t0 = time.perf_counter()
                s()
                if i >= a.warmup:
                    t.append(time.perf_counter() - t0)
        q = lambda xs: {"median": statistics.median(xs), "min": min(xs), "max": max(xs),  # noqa: E731
                        "q1": statistics.quantiles(xs, n=4)[0], "q3": statistics.quantiles(xs, n=4)[2]}
        ratios = [b / x for b, x in zip(tb, ta)]
        res[name] = {"normal_s": q(ta), "fused_s": q(tb), "fused_over_normal_paired": q(ratios),
                     "steps": a.steps, "warmup": a.warmup, "batch": batch, "optim": optim,
                     "state_bits": bits, "param_dtype": dtype}
        print(name, json.dumps(res[name]), flush=True)
    out = {"what": "wall time per training step, normal vs --fused_step (param clip)",
           "command": "OMP_NUM_THREADS=1 python experiments/fused_step_bench.py time",
           "conditions": "CPU, 1 thread, shared 4-core machine (other jobs running); the two "
                         "models alternate step by step (order swapped every step)",
           "versions": versions(), **res}
    with open(os.path.join(OUT, "fusedstep_time.json"), "w") as f:
        json.dump(out, f, indent=1)


def exact(a):
    """Compare the 40-step checkpoints of the real-data CLI runs (constant LR)."""
    from bantamtrain.lowmem import load_checkpoint
    ck = {n: load_checkpoint(os.path.join(a.dir, f"{n}.ckpt"))[0]
          for n in ("normal", "fused_global", "fused_param", "fused_none")}
    ref = ck["normal"]["model"]
    rows = {}
    for n, c in ck.items():
        diff = max((c["model"][k].float() - ref[k].float()).abs().max().item() for k in ref)
        rows[n] = {"bit_identical_to_normal": all(torch.equal(c["model"][k], ref[k]) for k in ref),
                   "max_abs_weight_diff": diff, "loss_at_step_40": c["log"]["train"][-1]["loss"],
                   "model_flops": c["progress"]["model_flops"], "train_time_s": c["progress"]["train_time"],
                   "fused_step_stats": c["log"].get("fused_step_stats")}
        print(n, rows[n], flush=True)
    common = ("--data /home/user/data/tinystories/tok4k --budget 1e16 --zoom 1 --optim muon "
              "--lr 1.6e-2 --threads 1 --sched wsd --warmup 0 --stop_step 40 --ckpt_every 40 "
              "--evals 1 --eval_seqs 16")
    out = {"what": "40 steps of the protocol model on TinyStories: default step vs --fused_step",
           "commands": {n: f"OMP_NUM_THREADS=1 python3 -m bantamtrain pretrain {common} --name {n}"
                           + ("" if n == "normal" else f" --fused_step 1 --fused_clip {n.split('_')[1]}")
                        for n in ck},
           "conditions": "constant LR (wsd, no warmup, budget 1e16) so that the FLOPs --fused_clip "
                         "global charges for its second backward do not change the LR; CPU 1 thread",
           "versions": versions(), "runs": rows}
    with open(os.path.join(OUT, "fusedstep_exact.json"), "w") as f:
        json.dump(out, f, indent=1)


def protocol(a):
    """The LM protocol runs with --fused_step 1 (param clip) against the Muon baseline."""
    import numpy as np
    sys.path.insert(0, os.path.join(ROOT, "experiments"))
    from summarize import flops_to_reach
    llm = os.path.join(ROOT, "results", "llm")
    rd = lambda d, n: json.load(open(os.path.join(d, f"{n}.json")))  # noqa: E731
    base = {n: rd(llm, n)["final_val_loss"] for n in
            ("main_muon_base_s0", "main_muon_base_s1", "main_muon_base_s2", "up_base_s0", "up_base_s1")}
    curve = [(6.8e13, float(np.mean([base[f"main_muon_base_s{i}"] for i in range(3)])))]
    curve += [(rd(llm, n)["args"]["budget"], rd(llm, n)["final_val_loss"])
              for n in ("long_muon_base_1.25x_s0", "long_muon_base_1.5x_s0", "long_muon_base_2x_s0")]
    runs = {}
    for seed in (0, 1):
        n = f"fusedstep_param_s{seed}"
        if not os.path.exists(os.path.join(OUT, f"{n}.json")):
            continue
        r = rd(OUT, n)
        ref = rd(llm, f"up_base_s{seed}")
        need, status = flops_to_reach(curve, r["final_val_loss"])
        runs[n] = {"final_val_loss": r["final_val_loss"], "same_seed_baseline": f"up_base_s{seed}",
                   "baseline_final_val_loss": ref["final_val_loss"],
                   "diff_vs_same_seed": r["final_val_loss"] - ref["final_val_loss"],
                   "evals_fused": [(e["step"], e["val_loss"]) for e in r["evals"]],
                   "evals_baseline": [(e["step"], e["val_loss"]) for e in ref["evals"]],
                   "steps": r["steps"], "train_time_s": r["train_time"],
                   "baseline_train_time_s": ref["train_time"],
                   "fused_step_stats": r["fused_step_stats"],
                   "baseline_flops_to_match": need, "compute_to_target_status": status,
                   "compute_ratio": need / r["args"]["budget"] if need else None,
                   "command": "OMP_NUM_THREADS=1 python3 -m bantamtrain pretrain --data "
                              "/home/user/data/tinystories/tok4k --budget 6.8e13 --zoom 1 --optim muon "
                              f"--lr 1.6e-2 --threads 1 --name {n} --seed {seed} --out "
                              "results/upgrades04 --fused_step 1"}
    fl = [v["final_val_loss"] for v in runs.values()]
    out = {"what": "LM protocol (TinyStories tok4k, ZoomGPT d=256 L=6, Muon 1.6e-2, 6.8e13 FLOPs) "
                   "with --fused_step 1 --fused_clip param, against the default (global clip) step",
           "conditions": "CPU, 1 thread, shared 4-core machine; baseline runs from results/llm",
           "versions": versions(), "baseline": base,
           "baseline_mean_sd_3_seeds": [curve[0][1], float(np.std([base[f"main_muon_base_s{i}"]
                                                                   for i in range(3)], ddof=1))],
           "baseline_compute_curve": curve, "runs": runs,
           "fused_mean": float(np.mean(fl)) if fl else None}
    with open(os.path.join(OUT, "fusedstep_protocol.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "runs"}, indent=1))
    for n, v in runs.items():
        print(n, {k: v[k] for k in ("final_val_loss", "baseline_final_val_loss", "diff_vs_same_seed",
                                    "compute_ratio", "fused_step_stats", "train_time_s",
                                    "baseline_train_time_s")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["memory", "memory_one", "time", "exact", "protocol"])
    ap.add_argument("dir", nargs="?")
    ap.add_argument("--cfg", default="big", choices=["big", "protocol"])
    ap.add_argument("--optim", default="adamw")
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--dtype", default="fp32")
    ap.add_argument("--ckpt", type=int, default=1)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--fused", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--tracker", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    {"memory": memory, "memory_one": memory_one, "time": timing, "exact": exact,
     "protocol": protocol}[a.cmd](a)


if __name__ == "__main__":
    main()
