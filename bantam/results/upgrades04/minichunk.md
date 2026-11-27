# minichunk: mini-sequence MLP (`--mlp_chunk N`)

Opt-in (`bantam pretrain --mlp_chunk N`, `bantam finetune --mlp_chunk N`,
`bantamtrain.minichunk.enable_mlp_chunk`). Each MLP runs over N tokens at a time under
checkpoint, so its hidden is never kept for the whole micro-batch. CPU only, 1 thread,
PyTorch 2.15, transformers 5.24, on a shared 4-core machine. Method and caveats:
[docs/METHOD.md §16](../../docs/METHOD.md#16-mini-sequence-mlp).

Files: `minichunk_mc1024_s0.json` (protocol run), `minichunk_memory_zoom.json`,
`minichunk_memory_smollm2.json`, `minichunk_memory_smollm2_ce128.json` (peak memory vs
sequence length), `minichunk_time.json` (step time), `minichunk_summary.json` (commands,
activation constants, scoreboard outputs). Measuring script: `experiments/minichunk_bench.py`.

## Same loss

| run (6.8e13 FLOPs, Muon 1.6e-2, seed 0, 1 thread) | final val loss | max train-loss diff |
|---|---|---|
| `up_base_s0` (reference, no `--mlp_chunk`) | 2.73648 | |
| `minichunk_mc1024_s0` (`--mlp_chunk 1024`) | 2.73647 | 0.016 |
| `main_muon_base_s0` (reference at 2 threads: the summation-order noise) | 2.73412 | 0.022 |

`model_flops` (the budget) is unchanged; `model_flops_exact` 7.39e13 -> 7.97e13 (+7.8 %,
the recomputed `fc`). Unit tests: loss and logits bit-identical, gradients within 1e-13
(fp64) on ZoomGPT and HF Llama / GPT-2 with LoRA, int8 base, `--grad_ckpt`, `--ce_chunk`.

## Peak memory of one training step (batch 1, fp32)

Peak = live-tensor high-water mark (torch.profiler memory events); the subprocess's peak
RSS agreed within 3 % on every point. "1 GiB holds" extrapolates the line through the two
longest runs.

ZoomGPT d=256, 6 layers, vocab 4096, `--mlp_chunk 1024`:

| `--grad_ckpt`, `--ce_chunk` | MiB at 2K / 4K / 8K tokens, without | with | bytes per token | 1 GiB holds |
|---|---|---|---|---|
| 0, 0 | 342 / 685 / 1369 | 222 / 444 / 889 | 175K -> 114K | 6.1K -> 9.4K |
| 0, 1024 | 300 / 549 / 1045 | 180 / 308 / 565 | 127K -> 66K | 8.0K -> 15.5K |
| 1, 0 | 114 / 228 / 456 | 114 / 228 / 456 | 58K -> 58K | 18.4K -> 18.4K (the full logits set the peak) |
| 1, 1024 | 72 / 125 / 245 (16K: 485) | 72 / 92 / 157 (16K: 309) | 31K -> 19K | 34.8K -> 54.9K |

SmolLM2-135M + LoRA r=16 (dropout 0.05, all linear), fp32:

| setting | MiB, without | with | 1 GiB holds |
|---|---|---|---|
| no ckpt, `--ce_chunk 512`, `--mlp_chunk 64`; 128 / 256 / 384 tokens | 326 / 653 / 979 | 188 / 376 / 565 | 401 -> 696 |
| `--grad_ckpt`, `--ce_chunk 128`, `--mlp_chunk 1024`; 2K / 4K tokens | 298 / 595 | 251 / 454 | 7.0K -> 9.9K |
| `--grad_ckpt`, `--ce_chunk 512`, `--mlp_chunk 1024`; 2K / 4K tokens | 438 / 595 | 438 / 588 | (the loss chunk sets the peak below ~4.6K) |

## Step time (chunked / unchunked, median and range of A/B pairs)

| model, shape, flags | ratio |
|---|---|
| ZoomGPT 16 x 256 (protocol), chunk 1024 | 0.99 (0.94-1.06) |
| ZoomGPT 1 x 4096, `--ce_chunk 1024`, chunk 1024 | 0.99 (0.95-1.06) |
| ZoomGPT 1 x 4096, `--ce_chunk 1024 --grad_ckpt 1`, chunk 1024 | 1.02 (0.92-1.06) |
| SmolLM2 + LoRA 1 x 384, `--ce_chunk 512`, chunk 64 | 1.34 (1.32-1.35) |
| SmolLM2 + LoRA 1 x 1024, `--ce_chunk 512 --grad_ckpt 1`, chunk 256 | 1.13 (1.10-1.14) |

## Scoreboard (`bantam memory`, arithmetic from the measured constants)

Saved bytes per layer, token and d: ZoomGPT AMP 48.7 -> 26.7, bf16 40.7 -> 20.6; HF Llama
LoRA 44.2 -> 21.4 (+ dropout 25.4 -> 14.0).

| 5B on 96 GB, rows 2-5 | without | `--mlp_chunk 2048` |
|---|---|---|
| seq 2048: largest micro-batch / row-3 days | 7 / 94 | 13 / 104 |
| seq 16384: recompute needed? / row-3 days | yes / 125 | no / 104 |
| longest sequence at micro-batch 1, row 3, with / without recompute | 159K / 14K | 205K / 28K |
| 7B LoRA on 24 GB, seq 4096, micro 4, with recompute | 24.7 GiB | 23.0 GiB (still does not fit) |

Verdict: a real activation-memory saving (1.5-2x more tokens per GiB when the MLP is what
sets the peak) at no measurable time cost on ZoomGPT and 13-34 % on LoRA fine-tuning of
SmolLM2. It does nothing when the loss or the stored block inputs set the peak, and it
changes no loss or compute-to-target number.

## Review (independent re-measurement, `minichunk_review.json`)

Peak memory recounted with a separate script (fresh process per point, peak RSS of one step
with `MALLOC_MMAP_THRESHOLD_=65536`, not the profiler): every ZoomGPT point at 4K and 8K
tokens (16 configs) and four SmolLM2 points agree with the table above within 0.3 %
(e.g. ZoomGPT 8K, ckpt + ce1024: 245.0 -> 156.8 MiB; SmolLM2 256 tokens: 651.8 -> 375.0;
SmolLM2 4K ckpt ce128: 594.8 -> 453.0). Exact FLOPs at the protocol shape: FlopCounterMode
counts +7.84 % (+9.84 % with `--grad_ckpt`), equal to `flops_per_step(exact=True)`; the
budget is unchanged. The default path (loss, gradients, generate) is bit-identical to the
0.3.0 code, and the default `bantam memory` output is byte-identical.

A second A/B timing (separate script, same toggling scheme, machine load ~2):

| case | chunked / unchunked |
|---|---|
| ZoomGPT 16 x 256, chunk 1024 | 1.01 (0.99-1.07), 6 pairs |
| ZoomGPT 1 x 4096, ce1024, chunk 1024 | 1.03 (0.99-1.05), 6 pairs |
| ZoomGPT 1 x 4096, ce1024 + ckpt, chunk 1024 | 1.01 (0.96-1.03), 4 pairs |
| SmolLM2 + LoRA 1 x 384, ce512, chunk 64 | 1.43 (1.37-1.46), 4 pairs |

Fixed: `bantam memory --mlp_chunk N` planned every micro-batch with the chunked constants,
but the code runs the MLP unchunked when a micro-batch has at most N tokens (for example
`--seq 16384 --mlp_chunk 16384` reported "fits without recompute" at micro-batch 1). The
scoreboard, `--max_seq` and the fine-tune table now plan such micro-batches (and sequences)
unchunked; default and earlier `--mlp_chunk 2048` outputs are unchanged. Added a test that
LoRA-dropout masks are reused in the recompute (the HF tests used dropout 0, so passing
`preserve_rng_state=False` went unnoticed). The verdict stands: small win.
