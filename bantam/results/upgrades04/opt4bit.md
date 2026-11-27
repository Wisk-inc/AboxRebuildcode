# opt4bit: 4-bit optimizer state (`--state_bits 4`)

Li et al. 2023 / torchao AdamW4bit design: signed state (Muon momentum, Adam m) on the
4-bit dynamic-exponent map with B128 absmax blocks; Adam v on a linear map without zero,
rank-1 normalized (B128 for 1-D / small matrices); tensors < 4096 elements stay 8-bit.
Details: docs/METHOD.md §3.1. Machine: 4-core CPU shared by 10 jobs, torch 2.15 CPU,
OMP_NUM_THREADS=1, `--threads 1`. Commands: `opt4bit_summary.json` (runs) and the
`"command"` field of each other JSON.

## Optimizer state, protocol model (5.77M params), exact (`opt4bit_bytes.json`)

| optimizer | 32-bit | 8-bit | 4-bit | 4-bit vs 8-bit |
|---|---|---|---|---|
| Muon (+ AdamW part) | 27,289,656 B (4.73 B/p) | 6,945,436 B (1.20) | 3,612,316 B (0.63) | 0.52x |
| AdamW | 46,164,120 B (8.00) | 11,811,484 B (2.05) | 6,069,916 B (1.05) | 0.51x |

## Loss (final_val_loss; seed 0 unless noted; one run each)

| run | budget | 32-bit | 8-bit | 4-bit | 4-bit, stochastic m |
|---|---|---|---|---|---|
| Muon lr 1.6e-2 | 1.5e13 | 3.5719 | 3.5746 | **3.6383** (+0.066) | 3.6806 |
| AdamW lr 1e-3 | 1.5e13 | 4.4824 (0.2 run) | 4.4826; s1 4.3910 | 4.4538; s1 4.3887 | |
| Muon lr 1.6e-2 | 6.8e13 | 2.737 ± 0.012 (n=3) | 2.728 (bf16 w, 0.2) | **2.7849** (+0.048); s1 2.7685 (+0.044 vs 32-bit s1) | |

1.5e13 runs: `--evals 2 --final_eval_seqs 1024` (as results/llm_lowmem/lm_*). The 32-bit
short run reproduces lm_muon32 (3.571913). Full-run periodic-subset gap to
main_muon_base_s0: +0.06, +0.07, +0.04, +0.03, +0.03, +0.04, +0.04, +0.05, +0.05, +0.06
at 10 %..100 %. Compute-equivalent (log-linear between the 32-bit 1.5e13 and 6.8e13
runs, rough): 2.785 is reached by 32-bit with ~0.92x the compute.

## Open-loop state fidelity, 80 steps on real gradients (`opt4bit_fidelity_*.json`)

| state | Muon: rel. err of NS update | Muon: rel. err of momentum | AdamW: rel. err of update |
|---|---|---|---|
| 8-bit | 0.214 | 0.025 | 0.018 |
| 4-bit DE B128 (chosen) | 1.088 | 0.512 | 0.391 (with rank-1 v) |
| 4-bit DE B128, stochastic | 1.171 | 0.746 | 0.511 |
| 4-bit DE B64 / B256 | 1.066 / 1.106 | 0.476 / 0.546 | |
| 4-bit sqrt / linear map | 1.049 / 1.039 | 0.473 / 0.457 | |
| v: B128 linear (torchao) / log4 / rank-1 SR | | | 0.393 / 0.365 / 0.393 |
| 4-bit m, fp32 v / fp32 m, 4-bit v | | | 0.357 / 0.179 |

## Cost

| | Muon 32 / 8 / 4 | AdamW 32 / 8 / 4 |
|---|---|---|
| `opt.step()` median ms (5x5 steps, `opt4bit_step_time.json`) | 264 / 316 / 401 | 21 / 110 / 245 |
| peak RSS MB, fresh process, 5.8M params (`opt4bit_rss.json`) | 390 / 392 / 402 | 404 / 397 / 392 |
| peak RSS MB, d=768, 45.6M params (`opt4bit_rss_d768.json`) | 904 / 810 / 792 | 1046 / 838 / 819 |

Peak RSS = ru_maxrss of a process that builds the model, sets random gradients, builds
the optimizer and runs 3 steps (no data). At 5.8M params repeats vary by ~5-10 MB.

## Checks

- 32-/8-bit trajectories bit-identical to 0.3.0 (`opt4bit_identity.json`).
- The faster encoder/decoder used now gives bit-identical 4-bit trajectories to the one
  the runs used (sha256 of parameters + state after 5 steps, 4 configs;
  `opt4bit_encoder_identity.json`).
- Tests: `tests/test_u4opt4bit_state.py`, `tests/test_u4opt4bit_cli.py`.

## Review (adversarial re-check, `opt4bit_review.json`)

| check | engineer | reviewer |
|---|---|---|
| 4-bit Muon, 6.8e13, seed 1 (`opt4bit_review_full_muon4_s1.json`) | not run | 2.7685; 32-bit s1 2.7250 (up_base_s1): +0.044; behind at all 10 evals |
| 4-bit Muon, 6.8e13, 2-seed mean | 2.7849 (n=1) | 2.7767, +0.040 vs 2.737 (n=3), paired +0.046 |
| 4-bit Muon, 1.5e13 rerun with the committed encoder | 3.638256 | 3.638256, train losses bit-identical |
| state bytes, Muon / AdamW 4-bit | 3,612,316 / 6,069,916 | same, from storage bytes of `state_dict()` and a per-tensor closed form |
| `opt.step()` median ms, Muon 32/8/4, AdamW 32/8/4 | 264/316/401, 21/110/245 | 256/305/399, 19/110/253 |
| peak RSS d=768, Muon 8/4, AdamW 8/4 (MB) | 810/792, 838/819 | 811/792, 839/820 |
| 32/8-bit bit-identity vs 0.3.0 (after the review fix) | 8/8 | 8/8; tiny CLI runs identical too |

Fixes: with `state_rounding="stochastic"`, AdamWLowMem reseeded its one per-device
generator for the m codes after seeding the one that v and the bf16 weight write draw
from, so the "separate stream" was not separate (now seeded after m is stored; nearest
and default trajectories unchanged). The 4-bit decode table is cached per device (it was
copied to the device on every `get()`; GPU only, not measured). Two mutants survived the
original tests (rank-1 pass 2 storing the old v; stochastic m codes on the global RNG);
new tests kill both.

## Verdict

Neutral to negative. 4-bit halves 8-bit's optimizer bytes, but with Muon it costs
+0.040 at full budget (2 seeds, about 3 seed SDs; 8-bit costs nothing), and stochastic
rounding is worse. AdamW 4-bit matched 8-bit on two short runs. Use 4-bit only when ~0.5 B/param
decides whether a run fits; at 5.8M params it does not lower peak process memory.
