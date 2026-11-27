# actmem: compressed saved activations (`--act_bits`)

The tensors autograd saves for backward inside the MLPs and at the attention-projection
inputs are kept in 8 or 4 bits: blocks of 64, a bf16 min and step per block, through
`saved_tensors_hooks` (`bantamtrain/actmem.py`). The forward pass is exact; the gradient
is approximate. Everything below ran on CPU (PyTorch 2.15, 1 thread, the shared 4-core
machine). Method and caveats: [docs/METHOD.md §16](../../docs/METHOD.md). Commands and
versions are in the JSON files.

## Saved activations: bytes per token per layer / d_model (`actmem_bytes.json`)

Counted through the hooks: distinct saved storages (parameters excluded) plus packed codes
and scales. Inside the blocks only; embedding, head and loss add 12.7 (ZoomGPT) and 11.5–11.7
(SmolLM2), unchanged.

| model, dtype | exact | 8-bit | 4-bit | 8-bit, `--act_scope block` | 4-bit, block |
|---|---|---|---|---|---|
| ZoomGPT d256 L6 fp32, 16×256 (and 8×512, same) | 80.1 | 50.7 (1.58×) | 45.7 (1.75×) | 39.0 (2.05×) | 32.0 (2.50×) |
| SmolLM2-135M LoRA r16 fp32, 1×512 | 70.1 | 32.3 (2.17×) | 25.9 (2.71×) | 26.5 (2.64×) | 19.1 (3.67×) |
| SmolLM2-135M LoRA r16 bf16, 1×512 | 40.1 | 28.1 (1.43×) | 21.6 (1.86×) | 22.3 (1.80×) | 14.9 (2.70×) |
| SmolLM2-135M full fine-tune bf16, 1×512 | 42.8 | 30.9 (1.39×) | 24.5 (1.74×) | 23.1 (1.85×) | 14.8 (2.89×) |

## Peak RSS growth during one fwd+bwd (`actmem_rss.json`)

The peak minus RSS before the forward, in a fresh process (`ru_maxrss`), as [min, max] of 2
repeats.

| run | exact | 8-bit | 4-bit | 8-bit, block |
|---|---|---|---|---|
| ZoomGPT fp32, 4×1024 | 0.739–0.747 GiB | 0.620–0.624 (−16 %) | 0.551–0.560 (−25 %) | 0.543–0.547 (−27 %) |
| SmolLM2 LoRA bf16, 1×512 | 0.877–0.879 GiB | 0.749–0.757 (−14 %) | 0.684–0.688 (−22 %) | 0.710–0.714 (−19 %) |

## Gradient error vs exact, same batch (`actmem_grads.json`)

Relative L2 error of the whole gradient, with the smallest per-parameter cosine in
brackets. For scale, the exact gradients of two batches differ by 50 % / 114 % / 134 %.

| model | 8-bit RTN (default) | 8-bit SR | 4-bit RTN | 4-bit SR (default) | 8-bit block |
|---|---|---|---|---|---|
| ZoomGPT, init (batch 16×256) | 0.12 % (0.99999) | 0.16 % | 2.1 % (0.995) | 2.6 % (0.9988) | 0.12 % |
| ZoomGPT, trained (8-bit run's final weights) | 0.43 % (0.99997) | 0.59 % | 7.2 % (0.990) | 10.0 % (0.980) | 0.44 % |
| SmolLM2-135M LoRA r16 fp32, 1×512 | 0.91 % (0.99984) | 1.3 % | 17 % (0.947) | 25 % (0.884) | 0.98 % |

The mean of 8 stochastic-rounding draws on the trained ZoomGPT: 4-bit 10.0 % → 4.1 % and 8-bit 0.59 % → 0.21 %
(unbiased). 4-bit with the block scope on SmolLM2: smallest cosine 0.68.

## Pretraining (protocol: TinyStories tok4k, ZoomGPT d256 L6, Muon 1.6e-2, 6.8e13 FLOPs, seed 0)

| run | final val loss | train time |
|---|---|---|
| Muon baseline | 2.737 ± 0.012 (3 seeds); same seed, 1 thread: 2.7365 | 1,067 s |
| `--act_bits 8` (`actmem_bits8_s0.json`) | **2.7351** (−0.0014) | 1,094 s |
| `--act_bits 4` (`actmem_bits4_s0.json`) | **2.7385** (+0.0020) | 1,343 s |

The eval curves stay within 0.012 (8-bit) and 0.010 (4-bit) of the same-seed baseline at all 11
points. Commands, versions and per-point deltas are in `actmem_runs.json`.

## Step time (`actmem_time.json`)

One ZoomGPT step (batch 16×256, Muon). Median over 3 interleaved repeats of 5 steps:

- exact: 2.28 s;
- 8-bit: 2.50 s (+10 %; repeat medians 2.35–2.78 s);
- 4-bit: 3.03 s (+33 %).

## Verdict

8-bit (the default scope) is a small win for memory. The saved block activations shrink
1.4–2.2×, and peak RSS growth falls 14–16 %, with no measurable effect on the loss and
about +10 % step time on CPU. 4-bit saves more (1.74–2.71×, RSS −22–25 %) and was also
neutral for the loss in pretraining from scratch (+0.0020), at +26–33 % time. Its gradient
error on the pretrained SmolLM2 (17–25 %) is large enough that 4-bit fine-tuning should be
checked before it is relied on. The experimental block scope saves the most (8-bit 2.05×
for ZoomGPT) with the same 8-bit gradient error, but has had no training run.

Not measured: anything on a GPU (memory, speed, `--act_offload`), fine-tuning runs with
`--act_bits`, more than one seed.
