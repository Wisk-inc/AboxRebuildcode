# fusedstep: optimizer step inside backward (`--fused_step 1`)

Each parameter is updated by its optimizer in a post-accumulate-grad hook as soon as its
gradient is complete, and the gradient is freed (LOMO / torchtune `optimizer_in_bwd`).
Method: [docs/METHOD.md §16](../../docs/METHOD.md#16-optimizer-step-inside-backward---fused_step).
Code: `bantamtrain/fused_step.py`; measurements: `experiments/fused_step_bench.py`.
CPU only (4-core shared sandbox, PyTorch 2.15, 1 thread per process); nothing ran on a GPU.

## Exactness

| check | result |
|---|---|
| unit tests, 4 steps, tiny ZoomGPT: AdamW (torch), 8-bit AdamW, Muon 32/8-bit, bf16 weights + stochastic rounding, lr_scale groups, changing LR, accum 1 and 3, no clipping | bit-identical parameters and optimizer state (`tests/test_u4fusedstep_exact.py`) |
| same, `--fused_clip global` vs `clip_grad_norm_` + step (a clip that acts every step), accum 1 (two passes) and 2 | bit-identical |
| HF Llama full fine-tune (bf16, 8-bit AdamW), with and without HF gradient checkpointing, `--fused_clip global` vs default | identical losses and eval loss (`tests/test_u4fusedstep_cli.py`) |
| 40 steps of the protocol model (5.8M, Muon) on TinyStories, constant LR: `--fused_clip global` vs default | bit-identical weights after 40 steps (17 of them clipped; global norm up to 21) |
| same, `--fused_clip param` / `none` | differ (max abs weight difference 0.45 / 0.54; loss at step 40 4.565 / 4.578 vs 4.580): the default clipped 17 of the 40 steps |

`fusedstep_exact.json` has the commands and numbers.

## Peak memory of one training step

ZoomGPT d=768, 14 layers, 12 heads, vocab 4096, seq 256 (102M parameters, tied head) and
the protocol model (5.8M). One fresh subprocess per row, 3 steps then one step under
`torch.distributed._tools.mem_tracker.MemTracker`. **Peak RSS** = VmHWM minus the RSS before
the model is built, with `MALLOC_MMAP_THRESHOLD_=65536` (every tensor >= 64 KiB is mmapped
and given back to the OS when freed). **Tracker** = peak of live tensor bytes over the
tracked step; it does not see 8-bit optimizer state allocated before that step (QState
buffers), so its totals are low for the 8-bit rows; its gradient column is exact. Normal =
backward, `clip_grad_norm_(1.0)`, `opt.step()`; fused = `--fused_clip param`. MiB.

| model | optimizer | weights | grad_ckpt | batch | peak RSS normal | peak RSS fused | change | tracker normal | tracker fused | gradients at the peak, normal | fused | all gradients | s/step normal | fused |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 102M | AdamW 8-bit | fp32 | 1 | 1 | 1155 | 793 | -361 (-31 %) | 1043 | 674 | 390 | 12.0 | 390 | 6.58 | 6.87 |
| 102M | AdamW 8-bit | fp32 | 0 | 1 | 1151 | 976 | -176 (-15 %) | 1043 | 681 | 390 | 9.0 | 390 | 6.26 | 6.38 |
| 102M | AdamW 8-bit | fp32 | 0 | 4 | 1599 | 1620 | +21 (+1 %) | 1288 | 1314 | 0 | 9.0 | 390 | 10.94 | 10.98 |
| 102M | AdamW 8-bit | bf16 | 1 | 1 | 801 | 612 | -189 (-24 %) | 662 | 497 | 195 | 6.0 | 195 | 7.01 | 7.07 |
| 102M | Muon 8-bit | fp32 | 1 | 1 | 1062 | 692 | -371 (-35 %) | 936 | 576 | 390 | 12.0 | 390 | 19.51 | 19.51 |
| 102M | Muon 32-bit | bf16 | 1 | 1 | 986 | 805 | -181 (-18 %) | 864 | 684 | 195 | 4.5 | 195 | 17.58 | 17.55 |
| 5.8M (protocol) | Muon 32-bit | fp32 | 0 | 16 | 836 | 834 | -2 (-0 %) | 733 | 733 | 0 | 0.0 | 22 | 2.70 | 2.72 |
| 5.8M (protocol) | AdamW 32-bit | fp32 | 1 | 1 | 194 | 178 | -16 (-8 %) | 96 | 80 | 18 | 0.0 | 22 | 0.25 | 0.26 |

One run per row. Repeating the two AdamW fp32 batch-1 pairs gave the same peak RSS within
0.15 MiB (`fusedstep_memory_repeat.json`). The step times are 2 samples each on a shared
machine and only show that nothing got much slower.

What the table shows: the gradients alive at the peak drop from all of them (390 MiB in fp32,
195 MiB in bf16) to one tensor (4.5-12 MiB). The total drops by that amount only when the
peak was at the optimizer step, i.e. when gradients outweigh the activations: with
activation checkpointing and a micro-batch of 1, peak RSS falls 18-35 %. Without
checkpointing at batch 1 it falls 15 %, because the fused peak moves to the start of backward,
where the activations (~210 MiB) are alive. At batch 4, and at the protocol settings (5.8M
params, batch 16: 557 MiB of activations against 22 MiB of gradients), the activations
dominate and nothing is saved (+1 % at batch 4: one gradient and a step's temporaries on
top of the activations).

## Step time

Protocol model (5.8M, batch 16, seq 256), 1 thread. A normal and a fused copy of the model
step in alternation (order swapped every step), 3 warm-up + 12 timed steps each, so both see
the same machine load. `fusedstep_time.json`.

| optimizer | weights | normal s/step, median (IQR) | fused s/step, median (IQR) | fused / normal, paired per step: median (IQR) |
|---|---|---|---|---|
| Muon 32-bit | fp32 | 2.132 (2.105-2.204) | 2.153 (2.121-2.210) | 0.997 (0.970-1.043) |
| Muon 8-bit | bf16 | 1.197 (1.168-1.226) | 1.213 (1.195-1.236) | 1.024 (0.998-1.041) |
| AdamW (torch) | fp32 | 1.939 (1.915-1.969) | 1.903 (1.896-1.934) | 0.983 (0.964-1.005) |

No measurable change (paired medians 0.98-1.02, interquartile ranges within 0.96-1.05). The 102M rows of the memory
table agree (2 samples each). `--fused_clip global` runs a second backward: in the 40-step
real-data runs it took 136 s and 133 s against 83 s for the default step (+60-64 %, two runs; it is charged as
+2/3 of the step's model FLOPs in the budget).

## Language-model protocol (`--fused_step 1`, default `--fused_clip param`)

TinyStories tok4k, ZoomGPT d=256, 6 layers, Muon lr 1.6e-2, 6.8e13 model FLOPs, 1 thread.

| run | seed | final val loss | same-seed baseline (default step) | difference | steps where the global norm was > 1 (where `param` and the default differ) | max global norm | train time (s) |
|---|---|---|---|---|---|---|---|
| `fusedstep_param_s0` | 0 | 2.7456 | 2.7365 (`up_base_s0`) | +0.009 | 32 of 450 | 7.7 | 946 |
| `fusedstep_param_s1` | 1 | 2.7354 | 2.7250 (`up_base_s1`) | +0.010 | 33 of 450 | 14.4 | 960 |
| mean of 2 | | 2.7405 | 2.7370 +- 0.0114 (3 seeds, `main_muon_base_s0..2`) | +0.004 | | | |

Compute to match the baseline: 1.00x (s0 is above the 6.8e13 baseline mean, s1 needs 1.004x
the budget on the baseline curve). Neutral: both differences are below the ~0.015
single-seed noise, though both seeds come out slightly worse than their own baseline.
Short runs of the same commands (`--stop_step`) place the clip events early: s0 has all 32
in its first 50 steps, and s1 has 32 of its 33 in the first 40 with one later (review,
below). The LR warmup is the first ~23 steps (0.05 of 450), so most of the events fall
inside it, but not all. Outside these steps both runs apply the same update rule. The memory
saving does not change the loss here; the cost of `param` clipping, if any, comes from
these early steps.
The train times are not comparable with the baselines' (other jobs on the machine). Per-run
logs: `fusedstep_param_s0.json`, `fusedstep_param_s1.json`; summary with the eval curves of
both arms: `fusedstep_protocol.json`.

## Review (independent re-measurement)

`fusedstep_review.json` holds the reviewer's numbers and commands.

| check | result |
|---|---|
| peak live tensor bytes, recounted from torch.profiler's allocator timeline (not RSS, not MemTracker), 102M, batch 1: AdamW 8-bit fp32 ckpt 1 / ckpt 0, Muon 8-bit fp32 ckpt 1 (`experiments/fused_step_review_mem.py`) | 1051.8 -> 690.3 MiB (-361.5), 1051.8 -> 875.7 (-176.2), 954.4 -> 592.9 (-361.5); the RSS deltas above are -362, -175, -370. Gradient bytes at the peak 390 -> 12.0 MiB in all three |
| default path, 50 real protocol steps, this branch vs 93e1fcd | bit-identical weights, optimizer state and losses; both reproduce `up_base_s0`'s recorded losses and step-45 eval |
| `--fused_step 1`, 50 real steps, seed 0 | reproduces `fusedstep_param_s0`'s recorded losses and step-45 eval exactly |
| clip events, `--stop_step` runs | s0: 32 by step 50 (32 in total); s1: 32 by step 40 (33 in total) |
| `global` with `grad_ckpt` + `ce_chunk` + zoom k=2 (retain_graph through the recomputation) | bit-identical weights and norms (`tests/test_u4fusedstep_review.py`) |
| mixed fp32/bf16 gradients (Python API) | **bug, fixed**: the per-tensor norms were stacked in first-appearance order, not torch's group order, so the global norm (`param` and `global`) differed from `clip_grad_norm_`'s in the last bits. The CLI paths train a single dtype and were not affected |
| DDP through the Python API | **fixed**: only the CLIs refused it; `FusedStep` now raises under an initialized process group with more than one rank |
| mutation testing (8 single-line mutations of `fused_step.py`, `optim.py`, `cli/pretrain.py`) | 7 caught by the tests. One survivor is benign: it builds the group map only once, and the map holds group indices that both step paths resolve live |
