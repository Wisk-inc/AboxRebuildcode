"""Collect the opt4bit runs into results/upgrades04/opt4bit_summary.json (commands,
versions, losses, state bytes, train time) for results/upgrades04/opt4bit.md.

    python3 experiments/u4_opt4bit_summary.py
"""
import json
import os
import platform

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "upgrades04")
DATA = "/home/user/data/tinystories/tok4k"
SHORT = (f"python3 -m bantamtrain pretrain --data {DATA} --budget 1.5e13 --zoom 1 --threads 1 "
         "--evals 2 --final_eval_seqs 1024 --out results/upgrades04")
FULL = (f"python3 -m bantamtrain pretrain --data {DATA} --budget 6.8e13 --zoom 1 --optim muon "
        "--lr 1.6e-2 --threads 1 --out results/upgrades04")
RUNS = {
    "opt4bit_s_muon32": SHORT + " --optim muon --lr 1.6e-2 --state_bits 32",
    "opt4bit_s_muon8": SHORT + " --optim muon --lr 1.6e-2 --state_bits 8",
    "opt4bit_s_muon4": SHORT + " --optim muon --lr 1.6e-2 --state_bits 4",
    "opt4bit_s_muon4sr": SHORT.replace("python3 -m bantamtrain pretrain",
                                       "python3 experiments/u4_opt4bit_run.py stochastic")
    + " --optim muon --lr 1.6e-2 --state_bits 4",
    "opt4bit_s_adamw8": SHORT + " --optim adamw --lr 1e-3 --state_bits 8",
    "opt4bit_s_adamw4": SHORT + " --optim adamw --lr 1e-3 --state_bits 4",
    "opt4bit_s_adamw8_s1": SHORT + " --optim adamw --lr 1e-3 --state_bits 8 --seed 1",
    "opt4bit_s_adamw4_s1": SHORT + " --optim adamw --lr 1e-3 --state_bits 4 --seed 1",
    "opt4bit_full_muon4": FULL + " --state_bits 4",
}


def main():
    out = {"what": "upgrade opt4bit: 4-bit optimizer state, pretraining protocol runs (CPU, "
                   "1 thread, OMP_NUM_THREADS=1, shared 4-core machine; train_time is noisy)",
           "torch": torch.__version__, "python": platform.python_version(),
           "conditions": "ZoomGPT d=256, 6 layers, 4 heads, seq 256, batch 16, fp32 weights, "
                         "TinyStories tok4k, seed 0 unless _s1",
           "runs": {}}
    for name, cmd in RUNS.items():
        p = os.path.join(RES, f"{name}.json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        out["runs"][name] = {
            "command": f"OMP_NUM_THREADS=1 {cmd} --name {name}",
            "final_val_loss": d["final_val_loss"],
            "final_val_loss_eval_seqs": d.get("final_val_loss_eval_seqs"),
            "evals": [round(e["val_loss"], 4) for e in d["evals"]],
            "optimizer_state_bytes": d["optimizer_state_bytes"], "steps": d["steps"],
            "train_time_s": round(d["train_time"], 1), "state_bits": d["args"]["state_bits"],
            "budget": d["args"]["budget"], "seed": d["args"]["seed"]}
    json.dump(out, open(os.path.join(RES, "opt4bit_summary.json"), "w"), indent=1)
    for n, r in out["runs"].items():
        print(f"{n:24s} {r['final_val_loss']:.4f} {r['optimizer_state_bytes']:>10,d} B "
              f"{r['train_time_s']:7.1f} s")


if __name__ == "__main__":
    main()
