# tokdrop: random layerwise token dropping (`--tokdrop`)

Protocol: TinyStories tok4k, ZoomGPT d=256, 6 layers, 4 heads, seq 256, batch 16, Muon
lr 1.6e-2, 6.8e13 model FLOPs, 1 thread, CPU (torch 2.15.0+cpu), shared 4-core machine.
Setting: `--tokdrop 0.0625:0.7`, random-LTD's GPT schedule. Blocks 1-4 of 6 keep 16 of
256 positions at the start, rising linearly to all 256 at 70% of the budget, in steps of
16. Final loss is on the first 2,048 val windows. Compute-to-target follows
`experiments/summarize.py` (baseline seed means at 1x/1.25x/1.5x/2x, linear in
log-FLOPs). Details are in `tokdrop_protocol.json`, made by
`python3 experiments/tokdrop_report.py --out results/upgrades04/tokdrop_protocol.json`.

| run | n | final val loss | baseline model FLOPs to match | + optimizer FLOPs | baseline tokens to match / tokens used | steps | train time |
|---|---|---|---|---|---|---|---|
| Muon baseline (0.3) | 3 | 2.737 ± 0.012 | 1.00x | 1.00x | 1.00 | 450 | 790-1,067 s |
| `--tokdrop 0.0625:0.7` | 2 | **2.665 ± 0.006** (2.6604, 2.6690) | **1.17x** (1.186, 1.163) | 1.12x | 0.90 | 584 | 1,017 / 1,016 s |
| `--qk_norm 1` (0.3) | 2 | 2.639 ± 0.003 | 1.24x | 1.24x | 1.24 | 450 | |
| `--qk_norm 1 --tokdrop 0.0625:0.7` | 1 | 2.5933 | 1.39x | 1.33x | 1.07 | 584 | 1,054 s |
| `--recipe best` (0.3) | 2 | 2.589 ± 0.006 | 1.41x | 1.42x | 1.12 | 432 | |
| `--recipe best --tokdrop 0.0625:0.7` | 1 | 2.5867 | 1.42x | 1.38x | 0.88 | 529 | 1,037 s |

Verdict: alone, `--tokdrop` is a clear win: 0.072 below the baseline on both seeds,
which is about 6 baseline sd. It gets there by running more, cheaper steps (1.30x the
tokens). Per token it is worse (0.90). On top of `--recipe best` (Zoom k=2 + QK-norm) it
adds nothing measurable. With QK-norm alone it adds about as much as Zoom does (2.593
vs 2.639 for QK-norm alone, 1 seed). It is an alternative to Zoom, not an addition.
With optimizer FLOPs counted, the recipe stays ahead (1.42x vs 1.33x).

Per-step cost (`tokdrop_bench.json`, fwd+bwd of one protocol step, 1 thread; wall time
is the median of 3 interleaved rounds, from two invocations):

| kept of 256 (blocks 1-4) | charged FLOPs | saved activation bytes | wall time |
|---|---|---|---|
| 256 | 1.00 | 1.00 (557 MiB) | 1.00 (1.94 s) |
| 128 | 0.713 | 0.745 | 0.72 / 0.70 |
| 64 | 0.577 | 0.599 | 0.57 / 0.53 |
| 16 | 0.479 | 0.490 | 0.46 / 0.44 |

A Muon step takes 0.25 s (0.249-0.255 s), the same at every kept fraction. Saved
activation bytes count the unique non-parameter storages that autograd keeps for
backward (saved_tensors_hooks). That is activation memory early in training only: from
70% on the step is a full step.

Correctness (`tests/test_u4tokdrop_*.py`):

- A dropping block equals the full block under a kept-key causal mask, outputs and
  gradients to 1e-6.
- Perturbing token t changes no output before t (k=1 and k=2), and the test fails on
  unsorted positions.
- Charged `exact=True` FLOPs equal `torch.utils.flop_counter`.
- Resume is exact.
- `--tokdrop 1` is bit-identical to no flag.
- The default path is bit-identical to 93e1fcd (`tokdrop_default_identity.json`).
