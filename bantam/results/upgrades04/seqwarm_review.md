# seqwarm review (adversarial)

Conditions: this CPU sandbox (4 cores shared by 10 engineers), PyTorch 2.15.0+cpu, Python
3.13, `OMP_NUM_THREADS=1 --threads 1`, one run at a time. Details and commands are in
`seqwarm_review.json`.

| check | engineer | review |
|---|---|---|
| `64:0.3` seed-0 run is genuine | 2.7052 (committed log) | HEAD reproduces it bit-for-bit through step 47 (train loss at step 25, eval at step 47, FLOPs, tokens) |
| reference baselines match the current default path | assumed | train loss at step 25 bit-identical to `main_muon_base_s0` / `up_base_s0`; eval at step 45 differs only by fp32 rounding (~6e-8) |
| golden default-path values in the tests | from 93e1fcd | reproduced exactly from a pristine `git archive 93e1fcd` |
| compute to match | 1.073x / 1.058x, recipe best + SLW 1.463x / 1.470x | recomputed by hand: same |
| charged FLOPs per token at s = 64 / 128 | 0.952x / 0.968x | 0.9521x / 0.9681x; exact 0.897x; nothing that runs goes uncharged except 3 extra Muon steps (outside the budget for every run) |
| **seed 2** (new full protocol run) | - | **2.7036** vs 2.7495 for the seed-2 baseline (-0.046), 1.077x |
| `64:0.3`, plain Muon | 2.708 +- 0.004 (2 seeds) | **2.707 +- 0.004 (3 seeds)**, paired -0.030 / -0.015 / -0.046, Welch t = 4.2 against 2.737 +- 0.012, 1.069x |
| memory at constant tokens per step | 578.7 MiB saved tensors at every length | peak RSS of a fresh process: 1019-1033 MiB at 64 / 128 / 256 (no saving) |
| wall-clock per step at s = 64 / 128 | 0.94x / 0.96x | 0.91x / 0.97x (3 rounds, shared machine): within noise |
| tests fail on broken code | - | 3 mutations (FLOPs charged at full seq, truncate targets ignoring k, no resume refusal), each caught |
| future-token leak | - | none: perturbing token t of a warm-up row changes no earlier logit and no other row |

Bugs fixed (tests in `tests/test_u4seqwarm_review.py`):

- `--seq_warmup off` / `none` / `0` was logged verbatim. A `--resume` of a run made
  without the flag was then refused (`"" != "off"`), and `experiments/summarize.py` keyed
  the run as a variant rather than the baseline. It is now logged as `""`.
- `linear:64:0.1,128:0.2` was silently read as a staircase. It is now a spec error.

Verdict: **small-win stands, with stronger evidence.** The third seed also beats the baseline,
and all three warm-up seeds are below all five baseline runs. The stacked result
(`--recipe best` + `64:0.3`, 2 seeds) and the split ablation (1 seed) are unchanged and
still close to the noise.
