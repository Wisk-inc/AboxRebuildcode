# seqwarm: sequence-length warm-up (`bantam pretrain --seq_warmup`)

Conditions: this CPU sandbox (4 cores, shared by 10 engineers), PyTorch 2.15.0+cpu,
Python 3.13, `OMP_NUM_THREADS=1 --threads 1`, one run at a time. Protocol: TinyStories
tok4k (TokPack v2), ZoomGPT d=256, 6 layers, 4 heads, seq 256, batch 16, Muon LR 1.6e-2,
budget 6.8e13 model FLOPs; final loss = first 2,048 validation windows (nats/token).
Baselines and compute-to-match from `results/llm` via `experiments/summarize.py`
(`python3 experiments/seqwarm_report.py --out results/upgrades04/seqwarm_summary.json`).

Commands (from `bantam/`):

```
python3 -m bantamtrain pretrain --data /home/user/data/tinystories/tok4k --budget 6.8e13 --zoom 1 \
    --optim muon --lr 1.6e-2 --threads 1 --name seqwarm_lin64-30_s0 --out results/upgrades04 \
    --seq_warmup 64:0.3                                   # + --seed 1 for _s1
python3 -m bantamtrain pretrain ... --name seqwarm_split_lin64-30_s0 --seq_warmup split:64:0.3
python3 -m bantamtrain pretrain --data /home/user/data/tinystories/tok4k --budget 6.8e13 \
    --recipe best --threads 1 --name seqwarm_best_lin64-30_s0 --out results/upgrades04 \
    --seq_warmup 64:0.3                                   # + --seed 1 for _s1
OMP_NUM_THREADS=1 python3 experiments/seqwarm_bench.py --out results/upgrades04/seqwarm_bench.json
```

The schedule `64:0.3` (linear 64 -> 256 tokens over the first 30% of the budget, multiples
of 8, batch x 256/len rows per step) was fixed from the literature before any run (Composer's
30% duration, Li et al.'s 64-token start for GPT-2 1.5B). No other schedule was tried.

## Full-budget runs (6.8e13 FLOPs)

| run | spec | seed | final val loss | same-seed baseline | delta | steps | tokens | baseline compute to match |
|---|---|---|---|---|---|---|---|---|
| Muon baseline (3 seeds) | off | 0,1,2 | 2.737 +- 0.012 | | | 450 | 1.843M | 1.00x |
| seqwarm_lin64-30_s0 | `64:0.3` | 0 | 2.7052 | 2.7353 | -0.030 | 453 | 1.855M | 1.073x |
| seqwarm_lin64-30_s1 | `64:0.3` | 1 | 2.7115 | 2.7261 | -0.015 | 453 | 1.855M | 1.058x |
| seqwarm_lin64-30_s2 (review) | `64:0.3` | 2 | 2.7036 | 2.7495 | -0.046 | 453 | 1.855M | 1.077x |
| mean of 3 | `64:0.3` | | **2.707 +- 0.004** | | -0.030 | | | **1.069x** |
| seqwarm_split_lin64-30_s0 | `split:64:0.3` | 0 | 2.7057 | 2.7353 | -0.030 | 455 | 1.864M | 1.072x |
| `--recipe best` (2 seeds) | off | 0,1 | 2.589 +- 0.006 (2.5853, 2.5934) | | | 432 | 2.306M | 1.41x |
| seqwarm_best_lin64-30_s0 | `--recipe best` + `64:0.3` | 0 | 2.5733 | 2.5853 | -0.012 | 433 | 2.315M | 1.463x |
| seqwarm_best_lin64-30_s1 | `--recipe best` + `64:0.3` | 1 | 2.5716 | 2.5934 | -0.022 | 433 | 2.315M | 1.470x |
| mean of 2 | `--recipe best` + `64:0.3` | | **2.572 +- 0.001** | | -0.017 | | | **1.467x** |

Same-seed baseline = mean of the committed runs of that seed (seed 0: main_muon_base_s0,
up_base_s0; seed 1: main_muon_base_s1, up_base_s1; seed 2: main_muon_base_s2). Single-seed
differences under ~0.015 are noise. The seed-2 run was added by the adversarial review
(`seqwarm_review.md`), with the same command plus `--seed 2`, after the first two seeds.

Periodic eval (first 256 windows, not comparable with the finals) at 10 / 30 / 50 / 100%
of the budget:

| run | 0.1 | 0.3 | 0.5 | 1.0 |
|---|---|---|---|---|
| baseline s0 / s1 / s2 | 4.024 / 3.985 / 4.006 | 3.209 / 3.208 / 3.211 | 2.907 / 2.891 / 2.920 | 2.448 / 2.450 / 2.473 |
| `64:0.3` s0 / s1 / s2 | 3.851 / 3.832 / 3.835 | 3.142 / 3.134 / 3.148 | 2.843 / 2.858 / 2.863 | 2.421 / 2.434 / 2.428 |
| `split:64:0.3` s0 | 3.925 | 3.142 | 2.874 | 2.429 |
| recipe best s0 / s1 | 4.624 / 4.633 | 3.985 / 4.027 | 2.780 / 2.810 | 2.301 / 2.315 |
| recipe best + `64:0.3` s0 / s1 | 4.450 / 4.479 | 3.952 / 3.966 | 2.774 / 2.776 | 2.297 / 2.299 |

Reading: the gain is largest early and shrinks after the ramp ends; split mode (exactly the
baseline's tokens and order, only attention cut into rows) matches truncate on seed 0, so it
is the short context early, not more distinct windows per step. The extra tokens bought by
cheaper short steps (0.7%, split 1.1%) explain only about 0.003-0.005 of the gain.
Stacked on `--recipe best` (QK-norm + Zoom k=2 for the first third, batch x2; the two
warm-ups overlap) the gain is -0.017 (2 seeds each, -0.012 / -0.022 by seed): smaller than
alone, but both seeds are outside the recipe's seed spread. Alone, all three warm-up seeds
(2.7036-2.7115) are below all five baseline runs (2.7250-2.7495); the mean gain (0.030) is
about 2.5x the baseline seed sd (0.012), Welch t = 4.2 on 3 vs 3 seeds. The stacked arm has
two seeds and a gain (0.017) close to the seed sd.

## Cost per step (`seqwarm_bench.json`)

Main config, 4,096 tokens per step, Muon fp32, 1 thread, 5 interleaved rounds of 4 steps on
the shared machine; wall-clock = median of round medians [min, max].

| length | rows | charged FLOPs/token | exact FLOPs/token | wall-clock/step | bytes saved for backward |
|---|---|---|---|---|---|
| 64 | 64 | 0.952x | 0.897x | 2.087 s [1.995, 2.118] (0.94x) | 578.7 MiB |
| 128 | 32 | 0.968x | 0.931x | 2.128 s [2.037, 2.196] (0.96x) | 578.7 MiB |
| 256 | 16 | 1.000x | 1.000x | 2.217 s [2.158, 2.282] | 578.7 MiB |

No memory saving at constant tokens per step (saved-tensor bytes via `saved_tensors_hooks`,
storage counted once; CPU SDPA saves O(n) per row). The full runs' training times (944-977 s)
are not comparable with the baselines' (790-1111 s, other times on the shared machine).
