# How Bantam works

This file explains each technique in Bantam 0.3.0: what the code does, why,
and what it costs. It is written for an engineer who wants to read or change
the code. The literature behind each idea is in [RESEARCH.md](../RESEARCH.md).
The full result tables are in [RESULTS.md](../RESULTS.md) and
[results/SUMMARY.md](../results/SUMMARY.md). How Bantam compares with other
tools is in [COMPARISON.md](COMPARISON.md).

**Conditions for every number in this file.** All of them were measured on one
CPU-only sandbox: 4 cores, 16 GB RAM, PyTorch 2.15 for CPU. Nothing has been
run on a GPU. The language-model numbers come from TinyStories with a 4,096-token
BPE vocabulary (about 117M training tokens after deduplication), a 5.8M-parameter
model (d=256, 6 layers, 4 heads, context 256) and a fixed budget of 6.8e13 model
FLOPs. Loss is validation cross-entropy in nats per token (lower is better).
"n" is the number of seeds; "± x" is the sample standard deviation over seeds.
A result with n=1 is a single run and can be off by about one baseline standard
deviation (0.012).

Most of the ideas here are other people's. Bantam implements them in one small
pure-PyTorch package. Zoom training is the one piece that is Bantam's own
design, and it is a variant of earlier work (patch-level training, Hourglass,
sequence-length warm-up; see §1.10).

Contents

1. [Zoom training](#1-zoom-training)
2. [Muon](#2-muon)
3. [8-bit optimizer state](#3-8-bit-optimizer-state)
4. [bf16 weights with stochastic rounding](#4-bf16-weights-with-stochastic-rounding)
5. [Quantized frozen weights (int8, int4, NF4)](#5-quantized-frozen-weights-int8-int4-nf4)
6. [LoRA, DoRA, LoRA+, rsLoRA](#6-lora-dora-lora-rslora)
7. [Chunked cross-entropy](#7-chunked-cross-entropy)
8. [Packed fine-tuning data](#8-packed-fine-tuning-data)
9. [Data storage: TokPack, dedup, GridPack](#9-data-storage-tokpack-dedup-gridpack)
10. [Weather model: ZoomViT and low-resolution warm-up](#10-weather-model-zoomvit-and-low-resolution-warm-up)
11. [Model options for the small GPT](#11-model-options-for-the-small-gpt)
12. [Checkpoints, resume and saved models](#12-checkpoints-resume-and-saved-models)
13. [Runtime details](#13-runtime-details)
14. [What has not been measured](#14-what-has-not-been-measured)
15. [Where the code lives](#15-where-the-code-lives)
16. [Optimizer step inside backward (`--fused_step`)](#16-optimizer-step-inside-backward---fused_step)
16. [Mini-sequence MLP](#16-mini-sequence-mlp)
16. [Sequence-length warm-up (experimental)](#16-sequence-length-warm-up-experimental)
16. [Random layerwise token dropping (`--tokdrop`, experimental)](#16-random-layerwise-token-dropping---tokdrop-experimental)
16. [Progressive depth growth (experimental)](#16-progressive-depth-growth-experimental)

---

## 1. Zoom training

### 1.1 The idea

The expensive part of a transformer is the stack of blocks (attention and
MLP). Its cost grows with the number of positions it processes. Zoom training
makes early training cheaper by letting the blocks run on fewer, coarser
positions:

- Early in training, every group of `k` neighbouring tokens is merged into one
  position. The blocks run on `T/k` positions instead of `T`.
- The output is split back into `k` per-token states, so every token still gets
  its own prediction and its own loss.
- Later, `k` drops to 1. The model ends as an ordinary transformer.

Every input token and every target token is used in every stage. Only the
internal resolution of the blocks changes.

This is not a new idea. The closest prior work is *patch-level training*
(Shao, Meng and Zhou, ICLR 2025): average K token embeddings into one patch,
train on the shorter sequence, then switch to tokens. Zoom differs in three
details (a learned merge, a per-token split at the output, and the schedule
that worked here); see §1.10 and [RESEARCH.md §2.3](../RESEARCH.md).

### 1.2 The data path

```
token ids (B, T)
   |  embedding (tied with the output head)
   v
x  (B, T, d)  --view-->  (B, T/k, k, d)
   |  SlotMerge[k]          z_p = merge(x_p1 ... x_pk)
   v
z  (B, T/k, d)             RoPE angle of group p = p*k + (k-1)/2
   |  L causal transformer blocks over the T/k groups      <- the part that gets cheaper
   v
h  (B, T/k, d)
   |  SlotUnmerge[k]        y_pj = unmerge_j(h_p),  j = 1..k
   v
y  (B, T/k, k, d) --> tied head --> logits (B, T, V) --> cross-entropy against w[k : T+k]
```

At `k = 1` the merge and unmerge are skipped and the model is a plain causal
language model (`ZoomGPT.forward(idx, targets, k=1)`).

### 1.3 Three merge modes

`--merge_mode` (or the older `--gated 1/0`) picks how a group is merged and
split. The code is `SlotMerge` and `SlotUnmerge` in `bantamtrain/zoom.py`.

| mode | merge | split | trainable parameters per zoom level | notes |
|---|---|---|---|---|
| `gate` (default) | `z = Σ_j g_j ⊙ x_j`, one vector `g_j ∈ R^d` per slot, init `1/k` | `y_j = h ⊙ u_j`, init `u_j = 1` | `2·k·d` (1,024 at k=2, d=256) | The per-slot gates let the merged vector keep which slot a token was in ("the cat sat" vs "sat the cat"). |
| `mean` (`--gated 0`) | fixed `1/k` average | fixed copy, `y_j = h` | 0 | All `k` slots of a group get the same vector, so the same logits. The loss is then the "bag of next tokens" loss of patch-level training. This is the closest Bantam gets to Shao et al. |
| `linear` | `z = Σ_j W_j x_j`, `W_j ∈ R^{d×d}`, init `I/k` | `y_j = U_j h`, init `U_j = I` | `2·k·d²` | A learned patch embedding and un-embedding. Its FLOPs are charged since 0.3. No committed run uses it. |

`--out_mode bag` is a fourth variant: it skips the split and scores one
distribution per group against all `k` next tokens (Shao's loss). It works
with any merge mode; the one committed bag run used the gated merge.

Measured (Muon, 4:0.35,2:0.25,1:0.4 schedule, n=1 except where stated):
gate 2.874 ± 0.002 (n=3), mean 2.943, bag 2.860. All three lost to the
baseline (2.737 ± 0.012, n=3) under that schedule, which is the schedule that
does not work (§1.5). The mean-vs-gate comparison has not been repeated under
the schedule that does work.

### 1.4 Targets, and why the merged model cannot see the future

The training loop reads windows of `T + max(4, kmax)` tokens and passes

```
x = window[0 : T]          (input)
y = window[k : T + k]      (targets: shifted by k, not by 1)
```

Slot `j` of group `p` predicts token `p·k + k + j`, which is a token of the
*next* group. Here is `k = 2`, `T = 8`:

```
window:      t0 t1 | t2 t3 | t4 t5 | t6 t7 | t8 t9
groups:        g0      g1      g2      g3
g0 sees t0..t1   -> predicts t2, t3
g1 sees t0..t3   -> predicts t4, t5
g2 sees t0..t5   -> predicts t6, t7
g3 sees t0..t7   -> predicts t8, t9
```

Attention is causal over groups. Group `p` sees groups `0..p`, which hold
tokens up to `p·k + k − 1`. Its targets start at `p·k + k`. So no slot can see
the token it predicts or any later token. A naive per-token split with the
usual shift of 1 would leak: slot 0 of group `p` would predict token `p·k + 1`,
which is inside its own merged input. Hourglass transformers handle the same
problem with an explicit shift (Nawrot et al., 2022). Patch-level training
avoids it by predicting the next patch, as Zoom does.

The cost of this design: during the merged phase the model predicts 1 to `k`
tokens ahead, not always 1. That is a multi-token-prediction objective, and it
is a harder task than next-token prediction. Bantam evaluates at `k = 1`
only, and only the final `k = 1` loss is reported.

RoPE positions: with `--rope_pos token` (default) group `p` sits at angle
position `p·k + (k−1)/2`, the centre of its tokens, so the positional geometry
matches what the model sees at `k = 1`. `--rope_pos patch` uses the group index
`p` instead. One run (4:0.35,2:0.25,1:0.4) gave 2.857 with patch positions vs
2.874 ± 0.002 (n=3) with token positions. That is a single-seed difference of
0.017, about 1.4 baseline standard deviations, under the schedule that lost to
the baseline. It was not repeated.

### 1.5 Schedules

`--zoom` takes a list of `k:fraction` stages. The fractions are shares of the
FLOP budget and must sum to 1, for example `2:0.5,1:0.5`. `--zoom 1` is the
baseline. `ZoomSchedule` raises an error for a bad schedule and warns when the
last stage is not `k = 1` (the model would never train at the resolution it is
evaluated at). Every `k` must divide `--seq`.

The learning-rate schedule (`--sched cosine` or `wsd`) runs over the whole
budget and does not restart at a stage switch. `--lr_restart 1` restarts
warm-up and decay inside every stage; it was worse (2:0.5,1:0.5, seed 0: 2.760
with restart vs 2.723 without; with batch ×2: 2.787 vs 2.690). `--mix_fine p` runs a
`k = 1` step with probability `p` during coarse stages; no committed run uses
it.

Measured schedules (Muon, n=1 unless stated; compute-to-match explained in
§1.8):

| `--zoom` | batch during merged phase | final val loss | n | baseline compute to match |
|---|---|---|---|---|
| `1` (baseline) | 16 | 2.737 ± 0.012 | 3 | 1.00x |
| `4:0.35,2:0.25,1:0.4` (the 0.1/0.2 design) | 16 | 2.874 ± 0.002 | 3 | worse than baseline |
| `4:0.35,2:0.25,1:0.4` | × k (`--batch_scale_k 1`) | 2.730 | 1 | 1.02x |
| `4:0.2,2:0.2,1:0.6` | 16 | 2.800 | 1 | worse |
| `4:0.5,1:0.5` | 16 | 2.947 | 1 | worse |
| `4:0.6,2:0.2,1:0.2` | 16 | 3.022 | 1 | worse |
| `2:0.5,1:0.5` | 16 | 2.723 | 1 | 1.03x |
| `2:0.5,1:0.5` | × 2 (`--batch_scale_k 1`) | **2.685 ± 0.004** | 3 | **1.12x** |
| `2:0.5,1:0.5` | × 4 (`--batch_scale 4`) | 2.727 | 1 | 1.02x |
| `2:0.33,1:0.67` | × 2 (`--batch_scale 2`) | **2.680 ± 0.005** | 2 | **1.14x** |
| `2:0.65,1:0.35` | × 2 | 2.713 | 1 | 1.05x |

What made Zoom work at this scale: `k = 2` only, and a larger batch during the
merged phase. Every `k = 4` schedule at a fixed batch lost; with batch × k the
`4 → 2 → 1` staircase only tied the baseline (2.730, n=1). The schedule the old
docs presented as "the method" (`4 → 2 → 1`, fixed batch) loses on all three
seeds.

### 1.6 Batch scaling during the merged phase

`--batch_scale_k 1` uses `batch × k` sequences per step while zoomed, so the
number of positions per step stays constant. `--batch_scale s` multiplies the
batch by `s` while `k > 1` and overrides `--batch_scale_k`. The function is
`stage_batch` in `bantamtrain/cli/pretrain.py`.

Why it matters is not fully understood. Two plausible reasons, not tested
separately:

1. At a fixed batch, a `k = 2` step costs about 0.57x the FLOPs of a `k = 1`
   step (§1.7), so the same budget buys more, smaller steps. The 4→2→1 schedule
   took 808 steps against the baseline's 450. A `k = 2` step sees half the
   positions of a `k = 1` step (a `k = 4` step a quarter), so its gradient is
   noisier.
2. Muon's per-step cost is fixed and is not charged to the budget (§1.7). More
   steps also mean more uncharged optimizer work and more wall-clock.

With batch × 2 at `k = 2`, the `2:0.5,1:0.5` run takes 422 steps, close to the
baseline's 450. Batch × 4 was worse (2.727), so "bigger is better" does not
hold either.

### 1.7 FLOP accounting

Every run stops at a fixed FLOP budget (`--budget`). Each step is charged the
analytic training FLOPs of `ZoomGPT.flops_per_step(batch, seq, k)`
(3 × forward):

```
n    = seq / k                       positions through the blocks
s    = k  in slot mode with k > 1, else 1      (head evaluations per group)
step = 3 · batch · n · [ L·(24·d² + 2·n·d)  +  2·d·V·s  +  m ]
m    = 2·k·d² for each linear-mode merge or unmerge map, else 0
```

What this counts and what it does not:

- **The head is not made cheaper.** In slot mode the tied head runs once per
  token at every `k`. At d=256 and V=4,096 the head is about 17% of a baseline
  position's FLOPs. So one token costs 0.57x at `k = 2` and 0.37x at `k = 4`,
  not 0.5x and 0.25x (main config, seq 256).
- **Attention is charged at the causal half** (`2·n·d` per position per layer).
  SDPA computes the full `n × n` product, so the default undercounts attention.
- **Gate and mean merges are not charged.** They are elementwise and tiny.
  Linear merges are charged (since 0.3).
- **Optimizer FLOPs are not charged by default.** Muon's Newton-Schulz costs
  3.03e10 FLOPs per step for the main config, independent of `k` and batch. That
  is 20% of a charged `k = 1` step at batch 16, 35% of a `k = 2` step and 55%
  of a `k = 4` step. In the one 0.3 run that logs it
  (`results/published/save_muon_base_repro.json`), optimizer FLOPs are 1.37e13
  next to 6.81e13 model FLOPs. Runs with more steps get more uncharged compute:
  the 4→2→1 schedule received about 13% more real compute than its baseline and
  still lost. The winning `k = 2`, batch × 2 recipe takes slightly fewer steps
  than the baseline (422 vs 450), so this bias runs slightly against it.
  `--flops_mode total` charges optimizer FLOPs to the budget. Every run logs
  `opt_flops` and `total_flops` from 0.3 on; the committed Zoom runs predate
  that logging.
- **`exact=True`** counts the matmuls the kernels actually run: full `n × n`
  attention, the SDPA backward recompute (2.5x the attention forward), and the
  forward passes that `--grad_ckpt` and chunked cross-entropy recompute. At
  `k = 1` in the main config it is 1.085x the default count. `bantam pretrain`
  logs it as `model_flops_exact`; it is not used for the budget.

Wall-clock is not the same as FLOPs on this CPU. The old docs said coarse steps
run faster per FLOP. The logs show the opposite. At a fixed batch, `k = 2` steps
took 1.16-1.25x and `k = 4` steps 1.34-1.57x the wall-clock per charged FLOP
of the `k = 1` steps in the same run. With batch × k the cost per FLOP is about
the same as at `k = 1`. The 4→2→1 Muon runs took 1087, 944 and 957 s against
942, 790 and 807 s for their baselines. On weather (AdamW, 1 thread each) the
Zoom run took 1632 s against 1513 s. The machine was shared, so treat these
timings as rough. No wall-clock speedup from Zoom has been shown.

### 1.8 How "compute to match" is computed

`experiments/summarize.py` reads the final losses of plain Muon baselines at
1x, 1.25x, 1.5x and 2x the budget (the longer ones are single runs). It
averages seeds at each budget, interpolates linearly in log-FLOPs, and reports
how many baseline FLOPs reach a run's final loss. The 1.12x figure for the
3-seed Zoom recipe ranges from 1.11x to 1.13x across its seeds. A ±1 sd change
in the single-seed 1.25x baseline would move it between about 1.11x and
1.14x.

The evaluation set is the first 2,048 validation windows of 256 tokens. Early
windows are easier than later ones, so losses from different eval sizes are not
comparable (the periodic `evals[]` curve uses the first 256 windows and reads
0.27-0.30 nats lower than the 2,048-window final of the same run). Every
full-budget final loss in this file uses the 2,048-window set. Two tables are
exceptions and say so: the learning-rate sweep (§2.3, 512 windows) and the
short low-memory runs (§3, 1,024 windows). Every run's logged `data_epochs`
matches the same 116.8M-token deduplicated TokPack stream, which excludes the
1,550 training copies of validation stories (§9.2).

### 1.9 After training: the zoom modules

During training the merge and unmerge parameters stay in the model's
`state_dict` (3,072 extra parameters for levels 2 and 4 at d=256). They are
unused at `k = 1`. `--save PATH` writes the raw `state_dict` (with them) and
`<root>_pretrained/` through `ZoomGPT.save_pretrained(strip_zoom=True)`, which
drops them and writes a plain `k = 1` model (§12.3). Only the stripped export
is "an ordinary model with no extra parameters".

### 1.10 What Zoom borrows and what is new

Known ideas that Zoom reuses:

- Coarse token granularity first, then tokens, keeping all weights: patch-level
  training (Shao et al., 2025).
- Shortening a sequence inside the network and upsampling for per-token output:
  Hourglass (Nawrot et al., 2022), Funnel-Transformer (Dai et al., 2020).
- Cheap positions early in training: sequence-length warm-up (Li et al., 2022),
  progressive resizing in vision, dataset decomposition.
- A learned merge decision: dynamic token pooling (Nawrot et al., 2023).

Bantam's own choices: a learned per-slot gate instead of averaging, a
per-token split at the output instead of a bag loss, `k = 2`, a larger batch in
the merged phase, and running it with Muon. These are design variants worth an
ablation, not a new method.

Size of the effect: about 11-12% less compute for the same loss (the baseline
needs 1.12-1.14x the compute to match), at 5.8M parameters on TinyStories.
Patch-level training reports about 2x at 370M-2.7B parameters. The gain stacks with QK-norm: QK-norm alone gives 2.639 ± 0.003
(n=2, 1.24x), QK-norm plus `2:0.33,1:0.67` with batch × 2 gives 2.589 ± 0.006
(n=2, 1.41x). The Zoom gain (about −0.05) is the same with and without
QK-norm. On the weather model Zoom did not pay off under Muon (§10). Zoom has
not been tested at larger scale or on a GPU.

Commands for the two best recipes (data prepared as in the README):

```bash
bantam pretrain --data DATA/tok4k --budget 6.8e13 --optim muon --lr 1.6e-2 \
    --zoom 2:0.5,1:0.5 --batch_scale_k 1 --name zoom_k2 --out results/mine

bantam pretrain --data DATA/tok4k --budget 6.8e13 --optim muon --lr 1.6e-2 \
    --qk_norm 1 --zoom 2:0.33,1:0.67 --batch_scale 2 --name qk_zoom --out results/mine
```

`--recipe best` sets the second command's optimizer, LR, QK-norm and Zoom flags for
every one of them the command line does not give (`bantam pretrain --data DATA/tok4k
--budget 6.8e13 --recipe best --name qk_zoom`). It is the best combination measured at
this one size (2 seeds, CPU), not a recipe tested at larger scale.

---

## 2. Muon

Muon (Keller Jordan, 2024) is an optimizer for the 2-D weight matrices inside
the blocks. It keeps a momentum buffer, and each step replaces the update with
the nearest semi-orthogonal matrix: it keeps the directions of the momentum
matrix and sets all its singular values to about 1. Bantam implements it in
`bantamtrain/optim.py` (`Muon`, `newton_schulz`, `build_optimizer`).

### 2.1 One Muon step

For each parameter `W` (shape `out × in`) with gradient `G`:

```
buf  <- lerp(buf, G, 1 - 0.95)                 momentum 0.95
M    <- lerp(G, buf, 0.95)                     Nesterov (default)
U    <- NewtonSchulz(M)                        ≈ U_svd · V_svdᵀ of M
W    <- W · (1 - lr·wd)  -  lr · scale · U     decoupled weight decay
scale = 0.2 · sqrt(max(rows, cols))            "moonlight" scaling (default)
```

The moonlight scale (Liu et al., Moonshot AI, 2025) is meant to give the update
roughly the RMS of an AdamW update. `scale="jordan"` (library only, not a CLI
flag) uses the original `sqrt(max(1, rows/cols))`.

Newton-Schulz runs in fp32 on CPU and bf16 on CUDA. The matrix is first divided
by its Frobenius norm and transposed so that rows ≤ cols. Each iteration is

```
A = X Xᵀ
X <- a·X + (b·A + c·A²)·X
```

using `baddbmm`, with two buffers the size of `X`.

- `--ns quintic` (default): five iterations with the fixed coefficients
  `(a, b, c) = (3.4445, −4.7750, 2.0315)` from the Muon reference code. The
  reference code describes the output singular values as roughly 0.5 to 1.5;
  exact orthogonality is not the goal.
- `--ns polar`: Polar Express (Amsel et al., 2025) uses a different
  coefficient triple at each iteration. Bantam uses the paper's 8 tuples
  (listed in [RESEARCH.md §2.1](../RESEARCH.md)), divides `a, b, c` of the first
  seven by 1.01, 1.01³, 1.01⁵ for safety, repeats the 8th tuple
  `(1.875, −1.25, 0.375)` for any further steps, and normalizes the input with
  a 1.01 margin. 0.2 kept only five tuples and repeated the fifth, which does
  not converge to 1 (audit OPT-8; fixed). With the default 5 steps the change
  is small: in a hand check on random Gaussian matrices the largest output
  singular value was 1.124; how close the smallest get to 1 depends on the
  input's conditioning (about 0.87 for a 256 × 1,024 matrix, below 0.2 for a
  square one).

Measured: `--ns polar` gave 2.755 vs 2.737 ± 0.012 for quintic (n=1). It did
not help at this scale. That run used the 0.2 coefficient list (before the
OPT-8 fix), so it should be rerun before it is quoted as a 0.3 result.

### 2.2 Which parameters Muon gets

- **Bantam's own models** (`ZoomGPT`, `ZoomViT`) list their Muon parameters in
  `muon_params()`: `qkv`, `proj`, `fc` and `fc_out` of every block. The fused
  `qkv` weight is orthogonalized as three separate `d × d` blocks (q, k, v),
  given by `muon_splits()`.
- **Hugging Face models** go through `default_muon_params`: every trainable 2-D
  `nn.Linear` weight and transformers `Conv1D` weight (GPT-2, stored
  transposed), except embeddings, the output head and quantized modules.
- **Everything else stays on AdamW**: embeddings, the (tied) head, norms,
  biases, zoom gates, DoRA magnitudes.
- **LoRA**: with `--optim muon` and `--lora > 0`, the LoRA `A` and `B`
  matrices go to Muon (`--muon_lora -1`, auto). This is new in 0.3. In 0.2
  `--optim muon` with LoRA silently trained the adapters with 8-bit AdamW, so
  the old "Muon with 8-bit state" fine-tuning results were really 8-bit AdamW
  results. No learning rate has been tuned for Muon on LoRA here. In the
  fine-tuning race (SmolLM2-135M, one run per arm, [RESULTS.md §15.2](../RESULTS.md))
  it did not beat AdamW at either LR tried: 2.303 vs 2.259 at 2e-4, 2.241 vs 2.228
  at 1e-3.

### 2.3 Learning rate: one LR for both halves

`build_optimizer` gives the Muon part and the AdamW part the same learning rate
and weight decay. The old docs said Moonlight scaling makes that safe. The
sweep here says otherwise. At 2.3e13 FLOPs (one third of the budget, n=1 each,
scored on the first 512 validation windows, so not comparable with the
2,048-window finals):

| lr | AdamW only | Muon (+ AdamW part at the same lr) |
|---|---|---|
| 5e-4 | 4.225 | 4.226 |
| 1e-3 | **3.961** | 3.937 |
| 2e-3 | 4.090 | 3.692 |
| 4e-3 | (not run) | 3.440 |
| 8e-3 | (not run) | 3.230 |
| 1.6e-2 | (not run) | **3.176** |
| 3.2e-2 | (not run) | 3.208 |
| 6.4e-2 | (not run) | 3.522 |

The best LRs differ by 16x (AdamW 1e-3, Muon 1.6e-2). In every Muon run the
AdamW part (the embedding and tied head plus norms: 1.05M of 5.77M parameters)
also runs at 1.6e-2. So "Muon 2.737 vs AdamW 3.332 at equal FLOPs" changes two
things at once: the optimizer of the block matrices and the LR of the
embedding/head. At the same LR (1e-3) the two were about equal. An ablation with
AdamW-part LR 1e-3 under Muon has not been run. Muon is still the largest
single improvement measured here, but how much of it is Muon itself is not
known.

### 2.4 Cost

`ns_flops(rows, cols, steps)` gives the Newton-Schulz cost:
`steps · (4a²b + 2a³ + 2a² + 2ab) + 3ab` with `a = min(rows, cols)`,
`b = max(...)`. Elementwise work adds about 10 FLOPs per element. For the main
config that is 3.03e10 FLOPs per step, 20% of a baseline step (§1.7). The
q/k/v split costs more than one fused matrix would (the `a³` term).
Updates are applied in chunks of 4M elements (`STEP_CHUNK`), so the fp32
temporaries stay small, but Newton-Schulz still needs fp32 copies of each whole
matrix.

---

## 3. 8-bit optimizer state

`--state_bits 8` stores optimizer state in 8 bits (`bantamtrain/lowmem.py`,
`QState`). It follows the blockwise idea of Dettmers et al. (2022, the
bitsandbytes 8-bit optimizers): every block of 256 consecutive values has its
own fp32 scale, so one outlier cannot ruin the precision of the whole tensor.

Two value maps:

- **Momentum (signed, int8):** `q = sign(x)·round(sqrt(|x|/absmax)·127)`. The
  square root gives small values finer steps than a linear map. Most momentum
  entries are far below their block's maximum. Muon's momentum and Adam's first
  moment use this map.
- **Adam's second moment (non-negative, uint8, log map):** code 0 is exact zero;
  codes 1-255 cover `[log min, log max]` of the block's positive entries in
  254 steps. About 2% relative precision when a block spans many orders of
  magnitude, 0.45% for one decade. When `beta2 > 0.95` the codes are rounded
  stochastically so the stored average stays unbiased; Bantam's default betas
  are (0.9, 0.95), so CLI runs round to nearest.

The 0.2 log map padded partial blocks with zeros and let them stretch the
range, which cost about 25x precision on every tensor smaller than 256 elements
(norm weights, biases, gates) and on the tail block of others (audit OPT-4;
fixed in 0.3). That changes 8-bit AdamW numerics, so the committed 8-bit runs
used the old map.

Bytes per parameter during training:

| configuration | weights | grads | AdamW state | Muon state |
|---|---|---|---|---|
| fp32 everything | 4 | 4 | 8 | 4 |
| bf16 weights + 8-bit state | 2 | 2 | ~2 | ~1 |

Measured (5.8M model; n=1 each; 0.2 numerics; the 1.5e13 runs are scored on
the first 1,024 validation windows, the 6.8e13 run on 2,048):

| run | budget | 32-bit state | 8-bit state |
|---|---|---|---|
| Muon, fp32 weights | 1.5e13 | 3.572 | 3.581 |
| AdamW, fp32 weights | 1.5e13 | 4.482 | 4.479 |
| Muon, 8-bit state + bf16 weights | 1.5e13 | 3.572 (fp32 weights) | 3.575 |
| Muon, 8-bit state + bf16 weights | 6.8e13 | 2.737 ± 0.012 (fp32 weights, n=3) | 2.728 |

Both bf16 rows were scored with 0.2's bf16 cross-entropy and have no saved
checkpoint, so they cannot be re-scored. Their evaluation error is about
±0.001 (full budget) and ±0.004 (short run)
(`results/llm_lowmem/bf16_eval_bias.json`); both are marked for a rerun.
Weights plus optimizer state went from 50.4 MB to 18.5 MB (2.7x) for this
model. The bf16 path ran 1.6-2.6x slower in wall-clock on this CPU (5039 s vs
3072 s at full budget, against fp32 weights and 32-bit state; 718 s vs 271 s for
the short runs, against the same 8-bit run with fp32 weights; 1 thread each). The
cause was not profiled.

The same techniques are available elsewhere: bitsandbytes ships fused CUDA
8-bit optimizers, and torchao ships pure-PyTorch AdamW8bit/4bit/FP8 with a
`bf16_stochastic_round` flag. 8-bit Muon momentum is studied in Gupta et al.
(2025). Bantam's version is portable and readable; it is not faster.

### 3.1 4-bit state (`--state_bits 4`, experimental)

`--state_bits 4` (`lowmem.QState4`) follows Li et al. (2023,
[Memory Efficient Optimizers with 4-bit States](https://arxiv.org/abs/2309.01507))
and torchao's [AdamW4bit](https://github.com/pytorch/ao/tree/main/torchao/optim):

- Two 4-bit codes per byte.
- **Signed state (Muon momentum, Adam's m):** bitsandbytes' signed
  dynamic-exponent map (`create_dynamic_map(True, 3, 4)`: 0, +1 and
  ±{0.0055, 0.0325, 0.0775, 0.2125, 0.4375, 0.6625, 0.8875}) with an fp32
  absmax per block of 128 (the paper's B128). The map has +1 but not -1, so a
  block whose largest entry is negative stores that entry 11% too small, as
  in torchao.
- **Adam's v:** a linear map without zero, (i + 1)/16. Each element is scaled
  by min(max of its row, max of its column) of the `(shape[0], -1)` matrix
  (rank-1 normalization). A positive v never decodes to 0. That is the paper's
  zero-point problem: 1/sqrt(v) of a zero explodes. Rank-1 is used when the
  row and column maxima take no more bytes than block scales would, which
  means both sides of about 256 or more. 1-D tensors and smaller matrices use
  the max of each block of 128.
- Tensors under 4,096 elements keep the 8-bit format. bitsandbytes and torchao
  keep them in 32 bits. Either way the bytes are negligible.
- Rank-1 statistics depend on the whole new v, so AdamW stores a 4-bit v in a
  second pass over the chunks. Pass 1 computes m, v and the update and collects
  the new row and column maxima. Pass 2 recomputes v with the same arithmetic,
  so it gets the same bits, and stores it with those maxima. The fp32 working
  set stays O(chunk), and the result does not depend on the chunk size
  (tested).
- Codes are rounded to nearest. `state_rounding="stochastic"` (Python API,
  `Muon` / `AdamWLowMem`) rounds momentum and m codes stochastically instead.
  It measured worse (below).
- Checkpoints hold plain tensors (`buf.q4` + `buf.s`; `v.q4` + `v.r` + `v.c`,
  or `v.u` for block scales), so they load with `weights_only=True`. Resume is
  bit-exact (tested), and resuming with another `--state_bits` is refused. The
  32- and 8-bit paths are bit-identical to 0.3.0
  (`results/upgrades04/opt4bit_identity.json`).

Optimizer state of the 5.77M-parameter protocol model, counted exactly by
`lowmem.state_bytes` (`results/upgrades04/opt4bit_bytes.json`):

| optimizer | 32-bit | 8-bit | 4-bit |
|---|---|---|---|
| Muon (with its AdamW part) | 27.29 MB (4.73 B/param) | 6.95 MB (1.20) | 3.61 MB (0.63) |
| AdamW | 46.16 MB (8.00) | 11.81 MB (2.05) | 6.07 MB (1.05) |

A 4-bit buffer costs 68 bytes per 128 elements (0.531 B): 64 bytes of codes plus
one fp32 scale. A rank-1 v costs a little less.

**State fidelity.** `experiments/u4_opt4bit_fidelity.py` trains the protocol model
for 80 steps with 32-bit state. On the same gradients, it runs each candidate's
quantized state recurrence and compares the update that recurrence would give
with the fp32 one. This is open loop: the gradients come from the fp32
trajectory. The table gives the relative L2 error of the update, averaged over
steps (`results/upgrades04/opt4bit_fidelity_{muon,adamw}.json`):

| state | Muon (orthogonalized update) | AdamW (m̂ / (sqrt(v̂) + eps)) |
|---|---|---|
| 8-bit (Bantam) | 0.21 | 0.018 |
| 4-bit, this design | 1.09 | 0.39 |
| 4-bit, stochastic rounding of the momentum / m | 1.17 | 0.51 |
| best other 4-bit variant tried | 1.04 (linear map) | 0.36 (log map for v) |

The 4-bit momentum itself is 51% off in relative L2; 8-bit is 2.5% off. Each step
re-quantizes an EMA that moves by 5% of (g - m) (Muon's β = 0.95), against a code step of 10-20% of
the block maximum. The error then accumulates over about 1/(1 - β²) ≈ 10 steps.
For AdamW, most of the error comes from m: fp32 m with 4-bit v gives 0.18.

The block size (64 or 256 instead of 128) and the map (dynamic exponent,
sqrt-companded or linear) move these numbers by at most about 10%. Stochastic
rounding removes the bias but doubles the per-step variance, and it is worse on
real gradients. It does fix one failure: on a deterministic quadratic,
round-to-nearest codes freeze and Muon stalls
(`tests/test_u4opt4bit_state.py`).

Muon momentum at 4 bits has been reported to lose accuracy before. MuonQ
([2026](https://arxiv.org/abs/2605.11396)) measures a large gap for naive 4-bit
Muon and narrows it with normalization, companding and a low-rank split. None of
that is implemented here.

**Training.** These are protocol-model runs with fp32 weights and seed 0, one
run each unless noted. The 1.5e13 runs use `--evals 2 --final_eval_seqs 1024`,
as in §3. Results are in `results/upgrades04/opt4bit_*.json`, collected in
`opt4bit_summary.json`.

| run | budget | 32-bit | 8-bit | 4-bit | 4-bit, stochastic m |
|---|---|---|---|---|---|
| Muon, lr 1.6e-2 | 1.5e13 | 3.572 | 3.575 | 3.638 | 3.681 |
| AdamW, lr 1e-3 | 1.5e13 | 4.482 (§3, 0.2) | 4.483; seed 1: 4.391 | 4.454; seed 1: 4.389 | |
| Muon, lr 1.6e-2 | 6.8e13 | 2.737 ± 0.012 (n=3) | 2.728 (§3: bf16 weights, 0.2) | 2.785; seed 1: 2.769 | |

With Muon, 4-bit state costs loss here: +0.066 at 1.5e13 and, at 6.8e13, +0.048
on seed 0 and +0.044 on seed 1 against the 32-bit run of the same seed
(`opt4bit_review_full_muon4_s1.json`, from the review). The two-seed mean, 2.777,
is 0.040 above the three-seed 32-bit mean, about three seed standard deviations.
On the periodic eval subset 4-bit was behind at all ten evals of both seeds:
+0.03 to +0.07 early, +0.03 at 40-50% of the budget, then widening to +0.05-0.06
at the end as the LR decays.
Interpolating the 32-bit runs log-linearly between 1.5e13 and 6.8e13, the 32-bit
baseline reaches 2.777 with about 0.93x the compute. That estimate is rough: two
points and two eval subsets. The 8-bit state costs nothing measurable.

AdamW at lr 1e-3 is far from converged at 1.5e13. There, 4-bit matched 8-bit:
it was 0.029 lower on seed 0 and 0.002 lower on seed 1, against a seed-to-seed
spread of 0.09. The update error above gives no reason to expect a real gain.
A run this short and this undertrained mostly tests stability and step size.
AdamW at full budget was not run.

**Cost.** `opt.step()` alone on the protocol model (1 thread, median of 5×5
steps, `results/upgrades04/opt4bit_step_time.json`) takes 264 / 316 / 401 ms
for Muon at 32 / 8 / 4 bits, and 21 / 110 / 245 ms for AdamW. AdamW's 32 bits
is torch's AdamW, and its 4 bits includes the second pass over v. The training
runs used an earlier encoder (bucketize, unpacked decode) that produced the same
codes and took 518 and 422 ms per step. Their train time was 204 / 213 / 232 s for Muon at 32 /
8 / 4 bits (short runs, one each on a shared machine) and 1049 s for the full
4-bit run.

Peak RSS of a fresh process holding a model with gradients, after building the
optimizer and taking 3 steps, was measured with `ru_maxrss`
(`results/upgrades04/opt4bit_rss*.json`). At 5.8M parameters, every bit width
lands at 390-404 MB: the 3-5 MiB of state saved is below the step temporaries
and the repeat noise (±5-10 MB). At d=768 (45.6M parameters), Muon peaks at 904
/ 810 / 792 MB for 32 / 8 / 4 bits, and AdamW at 1046 / 838 / 819 MB. Going
from 8 to 4 bits lowers the peak by 18-19 MB while the state shrinks by 23-44
MiB, because the 4-bit encode and decode temporaries (O(chunk)) are larger.

Verdict: 4-bit roughly halves the 8-bit optimizer state, but at this scale it is
not free with Muon. Use it only when about 0.5 B/param decides whether a run
fits. On the 5B scoreboard (`bantam memory --opt4bit`, row 6) it saves 2.4 GiB of
the 81.6 usable and does not raise the largest micro-batch. `bantam finetune` and
`bantam weather` do not offer it yet.

---

## 4. bf16 weights with stochastic rounding

`--param_dtype bf16` keeps the weights in bf16 with no fp32 master copy. The
optimizer computes each update in fp32 and writes the result back with
stochastic rounding (`lowmem.to_bf16_stochastic`).

Why: bf16 stores 7 mantissa bits (8 with the implicit leading bit). A weight
near 1.0 has a step of about 0.008.
A typical update `lr × u` is far smaller, so round-to-nearest would drop it and
the weight would never move. Stochastic rounding rounds up with probability
equal to the remainder, so the expected stored value equals the fp32 value and
small updates add up over many steps (Gupta et al., 2015; Zamirai et al.,
2020).

How, on the bit pattern of each fp32 value:

```
bits    = float32 as int32
noise   = uniform integer in [0, 2^16)
rounded = (bits + noise) & 0xFFFF0000        keep the top 16 bits = bf16
```

**Counter-based noise, the same on every rank.** 0.2 drew the noise from the
global RNG. 0.3 seeds a `torch.Generator` for every chunk of every update from
a hash (splitmix64) of five integers:

```
(sr_seed, optimizer tag, parameter index, per-parameter step, chunk index)
```

Consequences:

- Every DDP rank rounds identically, so replicas stay bit-identical without
  broadcasting weights.
- A resumed run draws exactly the noise an uninterrupted run would.
- Training noise does not depend on anything else that uses the global RNG.
- Changing the chunk size changes the noise (not its distribution).

New bf16 runs are therefore not bit-identical to 0.2 runs. The idea of deriving
random numbers from counters instead of a sequential stream is the
counter-based RNG approach (Salmon et al., 2011); Bantam uses a hash-derived
seed per chunk rather than a Philox stream.

Evaluation of a bf16 model now runs in fp32 on an fp32 copy of the rounded
weights, and the training loss is computed in fp32. In 0.2 the whole evaluation
ran in bf16 arithmetic. That added rounding noise to the reported losses, not a
fixed offset: measured on bf16-rounded copies of an fp32 checkpoint it was
+0.0007 at 2,048 windows and up to ±0.007 on smaller window sets
(`results/llm_lowmem/bf16_eval_bias.json`; audits ZG-3 and CLM-18). Rounding
the weights themselves to bf16 changed the loss by less than 1e-4.

---

## 5. Quantized frozen weights (int8, int4, NF4)

`bantamtrain/qweights.py` stores frozen weights in 8 or 4 bits and computes in
float. It is the base-model half of QLoRA (Dettmers et al., 2023), written in
pure PyTorch with no bitsandbytes dependency.

| format | codes | default block | bytes per parameter |
|---|---|---|---|
| `8` | int8 in [−127, 127] | 128 | ~1.02 |
| `4` | linear int4 in [−7, 7], two per byte | 64 | ~0.53 |
| `nf4` | 4-bit NormalFloat: 16 code values at quantiles of N(0, 1) (the bitsandbytes table), two per byte | 64 | ~0.53 |

Each block of consecutive input columns has one scale (fp16, or fp32 when a
tensor's scales leave the fp16 normal range). When a row width is not a
multiple of the block, the largest divisor between `block/2` and `block` is
used (width 576 with block 128 uses 96), so common widths need no padding.
Unlike the QLoRA paper, the scales are not themselves quantized ("double
quantization").

**`QLinear` saves only the codes.** It multiplies through a custom autograd
function (`_QMatmul`). Forward dequantizes the weight in row chunks, in the
input's compute dtype, multiplies, and frees it. Backward dequantizes again to
compute the input gradient. No weight gradient is computed, and the float
weight is never kept between forward and backward. So a 4-bit frozen base
costs about 0.53 B/param during training too.

Other pieces:

- `QEmbedding` dequantizes only the rows it gathers.
- A tied output head (`QTiedHead`) reuses the embedding's codes, stored once.
- The chunked loss (§7) receives the quantized head itself and dequantizes it
  block by block per chunk, so no full float vocabulary table exists.
- `load_quantized` (`--low_ram 1`) builds the model on the meta device and
  quantizes each safetensors tensor as it is read, so the float model is never
  in RAM at once. A checkpoint with only `pytorch_model.bin` weights falls back
  to `from_pretrained` + `quantize_model` with a warning (the float model is then
  in RAM first; `report.quant.low_ram` is `false`).
- `--embed_quant 8` (default) keeps embeddings and the head at int8 whatever
  `--quant` is; `same` uses the `--quant` format; `none` keeps them in float.
- Linear subclasses with their own forward (Gemma's scaled embeddings, OPT's
  learned positions) keep their class; only the weight storage changes.

Measured quality on SmolLM2-135M, before any training: held-out loss on 88
Dolly examples (one run, CPU). The windows were packed before the block-diagonal
mask existed (§8.4), so the deltas include cross-example attention. "Model MB"
includes 19.5 MB of fp32 LoRA adapters.

| linears | embeddings/head | loss change vs fp32 | model MB |
|---|---|---|---|
| fp32 | fp32 (nothing quantized) | 0 (2.702) | 558 |
| int8 | int8 | +0.003 | 200 |
| NF4 | int8 (default with `--quant nf4`) | +0.18 | 140 |
| NF4 | float | +0.17 | 189 |
| linear int4 | int8 | +0.33 | 140 |
| NF4 | NF4 | +0.34 | 106 |
| linear int4 | int4 | +0.52 | 106 |

NF4 is the better 4-bit format for pretrained weights; int8 is nearly free.
A 4-bit base costs real quality at 135M parameters. In the one committed QLoRA
run (int4 everything, 40 CPU steps, 8 eval windows of about 17 examples, n=1)
the loss went from 3.389 to 3.178, which is still worse than the untouched
float base (2.871; LoRA on the float base reached 2.792). Those two runs also
used 8-bit AdamW, not Muon (§2.2).

---

## 6. LoRA, DoRA, LoRA+, rsLoRA

`bantamtrain/lora.py` wraps linear layers with low-rank adapters (Hu et al.,
2021). Each targeted `nn.Linear`, transformers `Conv1D` or `QLinear` becomes

```
y = base(x) + (dropout(x) · Aᵀ · Bᵀ) · scale
A: r × d_in   (Kaiming-uniform init)
B: d_out × r  (zeros, so training starts exactly at the base model)
scale = alpha / r,  or alpha / sqrt(r) with rsLoRA
```

The base is frozen. Adapters are created in fp32 on the base layer's device.
Trainable parameters per layer: `r · (d_in + d_out)`. SmolLM2-135M with r=16 on
all seven projection types has 210 adapted modules and 4,884,480 trainable
parameters.

Flags of `bantam finetune`:

| flag | default | what it does | source |
|---|---|---|---|
| `--lora R` | 16 | rank; `--lora 0` = full fine-tuning | Hu et al., 2021 |
| `--lora_alpha` | 32 | scale numerator | |
| `--lora_dropout` | 0.05 | dropout on the adapter input | |
| `--lora_targets` | all-linear | every linear layer except the output head; or a comma list of module names | |
| `--rslora` | −1 (auto: on when r ≥ 64) | `scale = alpha/sqrt(r)` | Kalajdzievski, 2023 |
| `--dora 1` | off | weight = `m · (W + scale·BA) / ‖W + scale·BA‖` per output row, with a trainable magnitude `m` initialised to `‖W‖`; the norm is detached from the graph, as in the paper and PEFT | Liu et al., 2024 |
| `--lora_plus RATIO` | 0 (off) | the `B` matrices get `lr × RATIO` | Hayou et al., 2024 |
| `--quant 8/4/nf4` | 0 | quantize the frozen base (§5) | Dettmers et al., 2023 |
| `--optim muon` | adamw | Muon on the `A`/`B` matrices (§2.2) | |

The 0.2 default target list was a set of leaf names that missed some
architectures (Phi-3 `qkv_proj`/`gate_up_proj`, OPT and Phi `fc1`/`fc2`, GPT-J
`fc_in`). 0.3 defaults to all linear layers.

**PEFT interop.** `save_peft_adapter` and `load_peft_adapter` write and read
PEFT's `adapter_config.json` plus `adapter_model.safetensors`. `bantam finetune`
writes one by default (`--save_peft -1`), so `PeftModel.from_pretrained` loads
Bantam adapters and PEFT adapters load into Bantam. Mixed ranks are written as
`rank_pattern`/`alpha_pattern`. PEFT options Bantam does not support
(`layers_to_transform`, `modules_to_save`, trained biases) raise an error
instead of loading wrongly. `merge_lora` folds `W += scale·BA` into the base;
`--save_merged 1` writes a merged model (with `--quant`, into the reloaded
float base).

Example:

```bash
bantam finetune --model HuggingFaceTB/SmolLM2-135M \
    --dataset databricks/databricks-dolly-15k --max_examples 2000 \
    --lora 16 --quant nf4 --low_ram 1 --out runs/dolly
```

---

## 7. Chunked cross-entropy

For a large vocabulary the logits are the largest activation. At 16K tokens per
step and a 128K vocabulary they take 8 GB in fp32. `chunked_cross_entropy`
(`bantamtrain/losses.py`) never builds them all at once:

```
for each chunk of `chunk` positions (default 2048):
    logits = softcap(scale · (h_chunk · Wᵀ + b))      in fp32
    loss  += sum of cross-entropy over the chunk      (weighted if token_weights)
    -- torch.utils.checkpoint: the chunk's logits are freed and recomputed in backward
loss /= number (or total weight) of supervised targets
```

Peak loss memory falls from `tokens × V × 4` bytes to `chunk × V × 4`. The
result matches `F.cross_entropy` up to summation order. The price is one extra
head matmul per chunk in backward.

Details:

- `softcap` (Gemma-2 style `c·tanh(z/c)`) and `scale` (Cohere `logit_scale`,
  Granite `1/logits_scaling`, Falcon-H1 `lm_head_multiplier`) are applied
  inside the chunk. `bantam finetune` reads them from the model config, so the
  chunked loss trains the same objective as the model's own forward. In 0.2 the
  chunked path skipped them for these families (audit FT-1; fixed).
- `token_weights` gives a weighted mean, used for `--prompt_loss_weight`.
- `weight` can be a quantized head; each chunk dequantizes it (§5).
- A loss with nothing supervised returns 0, never NaN.

Where it is used: `bantam finetune --ce_chunk 2048` (default; 0 turns it off),
`bantam pretrain --ce_chunk N` (off by default, which builds the full logits; fine
for a 4K vocabulary), and `ZoomGPT(ce_chunk=...)` from Python. In pretraining the
budget is unchanged; the recomputed head is counted only in `model_flops_exact`, and
`--out_mode bag` at `k > 1` is not chunked.

When it does not help: if a micro-batch holds fewer tokens than one chunk,
there is nothing to save (the fine-tuning race uses about 1,024 tokens per
micro-batch, below 2,048). On GPUs, fused kernels (Liger's fused linear
cross-entropy, Apple's Cut Cross-Entropy) do the same job faster and with less
memory; see [COMPARISON.md](COMPARISON.md).

---

## 8. Packed fine-tuning data

### 8.1 From examples to tokens

`bantam finetune` reads a Hugging Face dataset (`--dataset`) or a local JSONL
(`--jsonl`). It accepts prompt/response columns, Dolly-style
instruction/context/response, chat `messages`, or ShareGPT `conversations`. It
uses the tokenizer's chat template when there is one. A base checkpoint without
a template gets ChatML when its vocabulary has the `<|im_end|>` token (SmolLM2,
Qwen2.5 bases), otherwise a plain format. The loss covers response tokens
only by default; `--prompt_loss_weight w` gives prompt tokens weight `w`.

### 8.2 Packing

`--pack` groups examples into windows of `--seq + 1` tokens:

- `bfd` (default): best-fit-decreasing bin packing. Examples are sorted by
  length and each goes into the fullest window it fits. Examples are never
  split (one longer than the window is truncated to it). It runs in
  O(n log n).
- `wrapped`: concatenate everything and cut every `--seq` tokens (examples can
  be split across windows).
- `none`: one example per window, padded.

Each window carries segment ids: 0, 1, 2, ... for its examples, −1 for padding.
The first token of each example is never a target, so no example is asked to
predict its own start from the previous example.

### 8.3 Block-diagonal attention

`segment_mask` turns the segment ids into a causal mask that only allows
attention inside an example, and into position ids that restart at 0 for each
example:

```
window:      A0 A1 A2 A3 | B0 B1 B2 | C0 C1 | pad pad
segments:     0  0  0  0    1  1  1    2  2    -1  -1
positions:    0  1  2  3    0  1  2    0  1

mask (row may attend to column):
        A0 A1 A2 A3 B0 B1 B2 C0 C1
   A0    x
   A1    x  x
   A2    x  x  x
   A3    x  x  x  x
   B0                x
   B1                x  x
   B2                x  x  x
   C0                         x
   C1                         x  x
```

So a packed example is computed as if it were alone. A wave-2 check compared
Bantam's packed eval loss on SmolLM2-135M with an independent computation
(plain transformers + `peft.PeftModel`, one example at a time, no packing): they
differed by 2.9e-7. The fine-tuning race repeats this cross-check on its own
held-out set ([COMPARISON.md](COMPARISON.md) §4). When every row is a single unpadded example,
no mask is built and the plain causal fast path is used.

The mask is passed in the form the model's attention implementation expects:
a boolean mask for SDPA, and an additive float mask (0 or the dtype's minimum)
for eager and flex attention, which add the mask to the scores.

**Sliding-window layers.** A prepared 4-D mask replaces the mask transformers
would build, including its sliding window. So for models with a window
(`window_layout` reads it from the config and the decoder's code),
`packed_attention` also cuts the block-diagonal mask to the window, with
transformers' rule (a key is visible when `q − window < kv ≤ q`):

- every layer has the window (`sliding_window` set and no `layer_types`:
  Mistral, Mixtral, Phi-3, Starcoder2; or `layer_types` all sliding): one
  windowed mask;
- sliding and full layers mixed (`layer_types`: Gemma-2/3, Cohere2, Qwen2/3 with
  `use_sliding_window`) and a decoder that accepts transformers' prepared mapping:
  `{"full_attention": mask, "sliding_attention": windowed mask}`;
- any other mix: a note is printed once and the layers get the plain mask.

Models without a window are unchanged. The test suite checks packed logits
against each example run alone for Mistral, Gemma-2 (eager), Gemma-3 and Qwen2 at
a window of 8 tokens; the 0.3 review also checked Mixtral, Phi-3, Starcoder2,
Qwen3 and Cohere2 by hand (within 2e-5). Before this, every layer got the
unwindowed mask, which changed the logits of packed examples longer than the
window.

### 8.4 The leak in 0.2

- Early 0.2 builds packed examples with no mask at all: an example could attend
  to the examples before it in its window. The committed quantization-quality
  runs (§5) were made that way.
- Late 0.2 added the block-diagonal mask, but always as a boolean tensor.
  SDPA honours that. Eager and flex attention add the mask to the scores, so a
  boolean mask added 0 or 1 and masked nothing, not even future tokens. That hit
  models that load with eager attention, such as Gemma-2.
- 0.3 passes an additive float mask to non-SDPA implementations. SDPA models
  (Llama, SmolLM2, Qwen, GPT-2) are unchanged.

### 8.5 Known limits

- A decoder that mixes sliding-window and full layers but takes only one mask
  cannot give its sliding layers their window in packed or padded windows (see
  §8.3; a note is printed). Remote-code models whose source cannot be read get
  the plain mask too.
- `flash_attention_*` implementations cannot take a 4-D mask. The CLI never
  selects them.
- A dense `T × T` mask is slower than FlashAttention's variable-length packing
  (used by TRL padding-free and Axolotl multipack). That matters on GPUs.

### 8.6 Loss normalisation

With `--accum > 1` or several processes, the loss is the sum of token losses
over the whole step divided by the number of supervised tokens in the step. In
0.2 it was the mean of per-micro-batch means, which over-weights short
micro-batches. The two agree for `--accum 1` on one process.

### 8.7 Epochs and optimizer steps

- An epoch trains on every window once (`step_windows`). Steps per epoch are
  `ceil(ceil(windows / batch) / accum)` per process; the last step may hold fewer
  micro-batches, and its loss is the mean over its own supervised tokens (§8.6).
  The window order is reshuffled when an epoch starts.
- `--drop_last 1` gives the 0.2 schedule: full steps only, `windows // (batch ×
  accum)` per epoch, which skips up to `batch × accum − 1` windows (3 of 235 in
  the race's 2 x 2 arms, which ran on that code). A checkpoint written before
  full epochs resumes with it.
- Packing puts several examples in one window, so a step sees more examples
  than `batch × accum`. `log.json` records `examples_per_window`,
  `examples_per_step` and `steps_per_epoch`. `--examples_per_step N` sets
  `accum = max(1, round(N / (batch × processes × examples per window)))` after
  packing; it cannot go below one micro-batch per step.

---

## 9. Data storage: TokPack, dedup, GridPack

### 9.1 TokPack (token streams)

`bantam pack-text` writes `train.tokpack` and `val.tokpack` next to the raw
`.bin` files (`bantamtrain/data/tokpack.py`). Format v2:

1. **Frequency-rank remap.** Each token id becomes the rank of its corpus
   frequency, so common tokens become small numbers.
2. **LEB128 varint.** Ranks below 128 take one byte, below 16,384 two, below
   2²¹ three.
3. **zstd level 19 per chunk** of 16,384 tokens (`--chunk`), every chunk using
   one shared zstd dictionary trained on a sample of the corpus and stored in
   the file.

The dictionary lets small chunks (cheap random access) compress like large
ones. On TinyStories with the 4,096-token vocabulary this gives about 6
bits/token (0.75 bytes/token, against 2 bytes for uint16). That figure was
measured by hand during development; no `pack_stats.json` for TinyStories is
committed under `results/`. Decoding is exact: `decode(encode(x)) == x`.

Also in the file: an optional document index (zstd-compressed document lengths,
about 1.15 bytes per document) and a `source` record of which prepared data the
pack was made from. Readers raise `StalePackError` when the pack no longer
matches `meta.json`; `bantam pretrain` then falls back to the `.bin` with a
warning.

Format v1 (rank remap, byte-plane shuffle, zstd) is still readable but no
longer written. The byte shuffle made the files larger (8.55 vs 7.86 bits/token
for plain zstd on uint16), because it splits each symbol across two byte planes
and breaks zstd's matches. The 0.2 METHOD.md still described v1.

**Format v3 (opt-in, experimental): context-rank transform.** `bantam pack-text
--format 3` (or `tokpack.write(..., version=3)`) replaces v2's first stage with
a static context model (`bantamtrain/data/ctx_codec.py`). LEB128 and the zstd-19
chunks with a shared dictionary stay the same.

1. **Model.** It is built from the first `--model_tokens` tokens (default 2²⁵)
   and stored in the file (2.0 MB for TinyStories). For every token b it keeps
   the tokens seen after b at least twice, sorted by count (order 1). For every
   context (a, b) seen at least 8 times it keeps the tokens seen after it at
   least twice (order 2).
2. **Codes.** A token x after (a, b) becomes its position in the order-2 list.
   If x is not there, the code is that list's length plus x's position in the
   order-1 list of b. If x is in neither list, the code is both lengths plus
   x's global frequency rank. This nesting works like PPM's escapes
   ([Cleary & Witten 1984](https://doi.org/10.1109/TCOM.1984.1096090)) and
   keeps codes small. It beat a layout with fixed code ranges per level by
   0.4 bits/token. zstd still finds repeated phrases, because a phrase maps
   to the same codes after its first two tokens.
3. **Segments.** The transform restarts every `--segment` tokens (default
   128): a segment's first token is coded by global rank, its second with
   order 1 only. A chunk therefore decodes as independent lanes, one numpy
   step per position for all lanes at once. A segment longer than the chunk
   is stored as the chunk length (the codes are the same). This is the
   layout of CRAM 3.1's order-1 rANS codec
   ([htscodecs](https://github.com/samtools/htscodecs)), which gives each
   interleaved state ([Giesen 2014](https://arxiv.org/abs/1402.3392)) a
   contiguous slice.
   Order-2 lists sit in a hash table indexed by hash(a) XOR b. The writer
   keeps the most frequent context of each bucket, and other contexts that
   land in a kept bucket use its list, so decoding never compares keys.

Why not code the model's probabilities directly with rANS or arithmetic
coding: a numpy decode step costs about 1 µs per array operation whatever the
width, so it needs hundreds of lanes per call. Each rANS lane costs 16-32 bits
of flushed state, while a transform lane costs only its reset. The reset costs
0.04 bits/token at segment 128 vs 1024, and 0.09 at segment 64.

Measured on TinyStories tok4k with one thread
(`results/upgrades04/tokpack3_*.json`; sizes include the model and dictionary):

| | v2 | v3 |
|---|---|---|
| train, 116.8M tokens | 5.974 bits/token, 87.3 MB | **5.045 bits/token, 73.7 MB (−15.6 %)** |
| val, 4.9M tokens | 6.522 bits/token | 6.040 bits/token (−7.4 %) |
| decode one isolated chunk | 26.7M tokens/s | 8.4M tokens/s |
| decode long reads / `stream(256)` | 25-27M / 21-24M tokens/s | 18-23M / 20-21M tokens/s |
| 16 random windows of 260 tokens, `read_many` | 10.6 ms (whole chunks) | 2.8 ms |
| 16 random windows of 260 tokens, one `read()` each | 10.4 ms | 32 ms |

For reference, the train stream's empirical conditional entropies (in-sample,
with free statistics) are H0 8.66, H1 5.19, H2 3.89 and H3 2.94 bits/token. v3
(which also uses order-2 contexts) codes below H1; v2 is above it.

- **Long reads, `stream()` and `read_many` decode many lanes per numpy call.**
  `read_many` decodes only the segments a batch of windows covers. On v2 it
  still decodes whole chunks; zstd is only ~1 ms of v2's ~11 ms per batch, so
  most of the read_many gap comes from decoding only the needed bytes, which
  v2 could do too (not done: v2 reading is unchanged).
  `bantam pretrain` reads batches through `read_many`, which returns the same
  tokens for every source.
- **One `read()` of one cold chunk runs at a third of v2's speed.** A loader
  that reads windows one at a time is slower on v3.
- **A reader holds about 50 MB for this model** (24 MB of decode tables;
  tracemalloc after one read, 105 MB peak while the model loads; v2: 2 MB).
  The writer holds the model sample (64 MB as uint16); the train write peaked
  at 0.85-0.91 GB RSS.
- **v3 helps only where context helps.** On the first 4M train tokens it gave
  6.09 vs 6.55 bits/token, but on 120K i.i.d. Zipf tokens it is larger than v2
  (137 vs 121 KB): the model costs more than it saves.
- **Settings that changed little.** A model built from the whole train split
  is estimated at most 0.04 bits/token smaller, with twice the model and 1.5
  GB peak RSS to build. 64K-token chunks were 0.5 % smaller for both formats.
  zstd level 22 matched level 19. Order-3 contexts and context-adaptive
  entropy coding were not tried.

### 9.2 Deduplication

`bantamtrain/data/dedup.py`, run by `bantam pack-text --dedup 1` (default),
works on the token stream with documents separated by EOS:

- **Exact:** a 64-bit hash of each document's tokens.
- **Near:** MinHash over token 8-gram shingles (`--ngram 8`), 64 permutations
  (`--num_perm`), LSH with 8 bands of 8 rows (`--bands`). Candidate pairs that
  share a bucket are confirmed when their estimated Jaccard similarity is at
  least 0.8 (`--threshold`), then clustered with union-find; one document per
  cluster is kept.
- **Train vs validation:** training documents identical to a validation
  document are dropped by default (`--drop_val_overlap 1`, in both
  `prepare-text` and `pack-text`).

On TinyStories this drops 21,800 documents: 20,250 exact duplicates inside the
training split and 1,550 training copies of validation stories. No near
duplicates were found. These counts come from the pack's `pack_stats.json`,
which lives with the prepared data, not under `results/`, plus the 0.3 audit's
recount. `dedup_stream` gives the same result out of core (about 14 bytes of
RAM per document).

The raw 0.2 `train.bin` still contained the validation copies (audit DATA-1).
The published runs read the deduplicated TokPack, so they are not affected,
but a run that falls back to the raw `.bin` trains on a different corpus.
`bantam pretrain` warns when that happens.

MinHash deduplication follows Lee et al. (2022) and FineWeb's pipeline
(5-grams, 112 hashes); Bantam's parameters are smaller and suited to small
corpora.

### 9.3 GridPack (weather fields)

`bantam pack-era5` writes `fields.gridpack` (`bantamtrain/data/gridpack.py`).
float16 is a poor fit for weather fields: at z500 ≈ 5.4e4 m²/s² its step is 32
m²/s², about the size of a 6-hour forecast error, and surface pressure (≈ 1e5
Pa) does not fit at all. GridPack instead:

1. Quantizes each channel to int16 around its mean, with one scale per channel,
   chosen so the error is at most `err_frac` (default 0.05) of that channel's
   6-hour-change standard deviation.
2. Stores, inside each chunk of 64 time steps (`--chunk`), the difference from
   the previous step. Consecutive 6-hour states differ by about 10
   quantization steps, so the deltas are small integers.
3. Byte-shuffles the deltas and compresses each chunk with zstd level 10
   (`--level`).

The error bound `|x̂ − x| ≤ err_frac · diff_std` is checked on every value, in
float64, when the pack is written. Constant channels round-trip exactly.

### 9.4 GridPack v2: predictive coding (opt-in)

`bantam pack-era5 --format 2` (`gridpack.write(..., version=2)`,
`bantamtrain/data/gridpack2.py`) writes GridPack v2. v1 stays the default and v1 packs
still load; the reader detects the format. v2 keeps v1's quantizer, so at the same
`err_frac` it stores the same integers and decodes to bit-identical floats: the error
bound and every error statistic are v1's. Only the lossless coding of the integers
changes. Working in the integer domain is what keeps the bound exact: the prediction
residuals are coded losslessly, so nothing accumulates (the "prequantization" of
[cuSZ](https://arxiv.org/abs/2007.09625)).

1. **Prediction.** The first step of each chunk uses the 2-D Lorenzo predictor
   (Ibarria et al. 2003, as in [SZ](https://arxiv.org/abs/2111.02925)). Each later step
   is predicted from the previous five by an integer linear predictor with 11 features:
   the last 6-hour change and its four neighbours, centred gradients and Laplacians of the
   previous field (a linearised advection), and the changes one and three steps earlier
   (the diurnal cycle). The weights are a least-squares fit per channel and latitude row
   on up to 32 chunks, stored in the header in 2.14 fixed point. Encoder and decoder
   compute the prediction in exact int64 arithmetic, so it is the same on any machine.
   The residual is then differenced along longitude, and the weights are fitted for
   that target. `--predictor delta` keeps v1's previous-step prediction instead.
2. **Zigzag.** v1 stores two's-complement deltas, whose high byte (0x00 or 0xFF)
   repeats the sign that the low byte already carries. Zigzag puts the sign in the low
   bit, so small residuals of either sign have a zero high byte.
3. **Context split.** Each residual goes to one of 15 streams per channel, chosen from
   values the decoder already has: the chunk's first step, its second step, or one of
   13 classes of the summed `|residual|` over the 3x3 neighbourhood one step earlier
   (how volatile that place is right now). Each stream is byte-shuffled and compressed
   alone with zstd (`min_match 7`, because short matches in near-random residual bytes
   cost more than literals), so its entropy stage fits one residual distribution.
4. **Range.** The integers may reach ±2²⁴ (the float32 integer limit) instead of
   int16, so `--err_frac` can go below v1's limit (about 8e-4 on ERA5).

Random access still decodes one chunk. Measured on ERA5 2010-2018 (13,148 steps, six
channels, 646 MB float32; `experiments/gridpack2_bench.py`,
`results/upgrades04/gridpack2.md`):

| `--err_frac` | v1 | v2 (`lpc`) | v2 / v1 |
|---|---|---|---|
| 0.001 | 217.4 MB (2.97x vs float32) | 202.1 MB (3.20x) | 0.93 |
| 0.01 | 171.3 MB (3.77x) | 127.4 MB (5.07x) | 0.74 |
| 0.02 | 153.0 MB (4.22x) | 106.8 MB (6.05x) | 0.70 |
| **0.05** (default) | 123.4 MB (5.24x, 6.11 bits/value) | **81.1 MB (7.97x, 4.02 bits/value)** | **0.66** |
| 0.1 | 103.1 MB (6.27x) | 63.9 MB (10.12x) | 0.62 |
| 0.2 | 85.2 MB (7.58x) | 49.6 MB (13.02x) | 0.58 |
| 0.0001 | not possible (int16) | 269.9 MB (2.39x) | |

v1 is at its default zstd level 10 here. At the same level the ratio is about the same: v1
at level 19 is 119.2 MB (0.68 for v2 at 19, and v1's write takes 150 s), and v2 at level
10 is 82.7 MB (0.67 of v1 at 10). At 0.05, `--predictor delta` (zigzag, context split and
the Lorenzo first step, without the fitted predictor) gives 100.5 MB (6.43x): of the 42 MB
saved, 23 MB come from the coding and 19 MB from the fitted predictor. Every v2 pack
decodes to exactly v1's floats, and the bound held on every value. The gain shrinks at
tight bounds, where most of each residual is noise below what a predictor can know.

What it costs: decoding loops over the time steps of a chunk in numpy (each step needs
the previous one), so reading all 646 MB takes 10.1 s instead of v1's 3.0 s (`delta`:
5.1 s; one thread, two runs each, spread under 0.3 s). A review rerun measured 10.5 to 11.1 s
against 2.5 to 2.7 s (4.0x), and 4.3x and 4.7x at err_frac 0.2 and 0.001
(`results/upgrades04/gridpack2_review.json`). Peak memory of that read is the
same (742 vs 778 MiB, of which 616 MiB is the output array). Writing takes 37 s at the
default zstd level 19 (24 s at level 3, 0.9% larger) against 10 to 28 s for v1. Every
chunk length from 1 to 256 steps is smaller in v2 on this grid
(`results/upgrades04/gridpack2_chunks.json`). A 6-hour forecaster trained for
5e12 FLOPs from a v1 pack and from a v2 pack of the same data gets the same losses, to
the last bit (final validation loss 0.4636 in both, every periodic evaluation and
training loss equal), as it must, since it reads the same floats; the v2 run's process
took 8.7 s longer (169 vs 160 s, one run each), about the extra decode time.

Prior art for error-bounded and information-preserving climate compression:
[SZ3](https://arxiv.org/abs/2111.02925) (Lorenzo, regression and interpolation
predictors, linear quantization, Huffman + zstd), [ZFP](https://computing.llnl.gov/projects/zfp)
(block transform), [CliZ](https://par.nsf.gov/servlets/purl/10524971) (climate-specific
predictors and multi-Huffman coding), and
[Klöwer et al. 2021](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10766530/) (bit rounding
to the real information content, then lossless zstd; a relative, not absolute, error).
GridPack v2 is a small numpy-only variant of the predictive approach, tuned for a fixed
per-channel absolute bound and time-chunked random access; it has not been compared with
those tools on the same data.

---

## 10. Weather model: ZoomViT and low-resolution warm-up

### 10.1 The model and the task

`bantam weather` trains a 6-hour forecaster on ERA5 at 5.625° (a 64 × 32 grid,
from WeatherBench 2) with six channels: z500, t850, t2m, u10, v10, msl.

- **Input:** the current state (normalized per channel) plus six forcing
  channels: two static fields, local solar time (sin, cos) and day of year
  (sin, cos).
- **Target:** the 6-hour change, divided by each channel's standard deviation
  of 6-hour changes (a residual target).
- **Loss:** latitude-weighted MSE over all channels. A persistence forecast
  (predict no change) scores roughly 1.0 on this scale.
- **Model:** `ZoomViT` (`bantamtrain/models/vit_weather.py`). Each 2 × 2 cell
  patch is one token, so 512 tokens. d=128, 6 layers, 4 heads, a learned
  position embedding, 1.26M parameters. The output layer is zero-initialised,
  so training starts at persistence.
- **Metrics:** latitude-weighted RMSE in physical units at 6, 24 and 72 hours
  (autoregressive rollout), next to persistence. 0.3 adds latitude-weighted
  anomaly correlation (ACC) against a training-years climatology, and a
  climatology RMSE baseline.

### 10.2 Zoom on a grid

At zoom level `k = f²`, each `f × f` block of tokens is merged into one token
with the same `SlotMerge`/`SlotUnmerge` as the language model, the blocks run
on `512/k` tokens, and the result is split back to every token. The position
embedding is added before the merge. Attention is not causal here, so the
causality issue of §1.4 does not arise. Levels must be perfect squares (4, 16)
whose root divides the 16 × 32 token grid.

### 10.3 Low-resolution warm-up (`--coarse_mode lowres`)

This is progressive resizing, an established technique. During a coarse stage
the input fields and targets are area-averaged by `f` (so `--zoom 4:0.6,1:0.4`
trains on a 32 × 16 grid for 60% of the compute), the position embedding is
average-pooled the same way, and the same weights are trained on that smaller
problem. Then training continues at full resolution. The fine-scale detail is
not seen during the coarse stage. FLOPs for coarse steps charge embedding and
decoding for the coarse patches only (a 0.3 fix, WX-11). The committed lowres
runs predate that fix: they were charged like merge runs (2,128 steps each, as
the merge runs), so they were slightly over-charged (about 2% per coarse step
at `k = 4`). The bias runs against low-res warm-up.

### 10.4 What was measured

ERA5 64 × 32, train 2010-2017, evaluated on 2018. FLOP-matched at 5.5e13.
Muon lr 1.6e-2, AdamW lr 2e-3, batch 16 (no batch scaling in any weather Zoom
run). Val MSE is the normalized one-step loss; z500 RMSE is in m²/s² (mean of
the seeds; the two Muon baseline seeds give 539 and 551 at 72 h).

| run | optimizer | val MSE | n | z500 RMSE 24 h | z500 RMSE 72 h |
|---|---|---|---|---|---|
| baseline | Muon | **0.1240 ± 0.0006** | 2 | 217.5 | 545 |
| Zoom merge, k=4 for 60% | Muon | 0.1588 ± 0.0005 | 2 | 255 | 612 |
| Zoom merge, k=4 for 40% | Muon | 0.129 | 1 | 219 | 548 |
| Zoom, mean merge, k=4 for 60% | Muon | 0.128 | 1 | 206 | 527 |
| Zoom 16:0.3,4:0.3,1:0.4 | Muon | 0.180 | 1 | 275 | 634 |
| low-res warm-up, 4:0.6 | Muon | **0.112** | 1 | **194** | **511** |
| baseline at 2x compute | Muon | 0.094 | 1 | 172 | 461 |
| baseline | AdamW | 0.229 | 1 | 346 | 737 |
| Zoom merge, k=4 for 60% | AdamW | 0.180 | 1 | 282 | 647 |
| low-res warm-up, 4:0.6 | AdamW | 0.158 | 1 | 257 | 601 |
| persistence | - | - | - | 569 | 907 |

Reading it:

- Muon is again much better than AdamW (0.124 vs 0.229), with the same LR
  caveat as §2.3.
- **Zoom merging does not pay off on weather under Muon.** Every merge schedule
  has a worse val MSE than the baseline. (The mean-merge run had a lower z500
  RMSE, 206 vs 217.5 at 24 h, but a worse val MSE; one seed.) With AdamW Zoom beats the AdamW
  baseline, but all AdamW runs lose to the Muon baseline; the AdamW gain most
  likely reflects an under-tuned AdamW, not a compute saving.
- **Low-resolution warm-up helped** with both optimizers: about 10% lower MSE
  than the Muon baseline (1 seed), z500 24-hour RMSE 194 vs 217.5.
- The model beats persistence clearly (217.5 vs 569 at 24 h). It is a small demo
  at the coarsest WeatherBench resolution, not a competitive forecaster.

Two caveats. First, the learning rates were chosen on 2018, the same year the
results are reported on; the committed runs had no separate validation year
(audit WX-3). New runs can hold out a validation year with `--val_year` (train
before it, evaluate periodically on it, touch the test year only at the end).
Second, no wall-clock gain has been shown. Coarse stages take many more,
cheaper steps (2,128 steps against 567 for the baseline) and each step has a
fixed cost. Timings on the shared machine were too noisy to rank the runs:
the AdamW and Muon baselines ran the same number of steps in 1513 s and
700-817 s.

```bash
bantam weather --data DATA/era5_64x32 --budget 5.5e13 --optim muon --lr 1.6e-2 \
    --zoom 4:0.6,1:0.4 --coarse_mode lowres --val_year 2017 --name lowres_v \
    --out results/mine
```

---

## 11. Model options for the small GPT

`ZoomGPT` (`bantamtrain/models/gpt.py`) is a pre-norm decoder: RMSNorm, fused
qkv projection, RoPE, SDPA attention, a 4x MLP, tied embedding and head, no
biases. Residual projections are initialised with std `0.02/sqrt(2L)`. Options
borrowed from the literature and from the modded-nanogpt speedrun, with their
measured effect here (Muon, 6.8e13 FLOPs, vs baseline 2.737 ± 0.012):

| flag | what it does | result | n | from |
|---|---|---|---|---|
| `--qk_norm 1` | RMSNorm on q and k per head before RoPE | **2.639 ± 0.003 (1.24x)** | 2 | Henry et al. 2020; Dehghani et al. 2023 |
| `--softcap 15` | logits `15·tanh(z/15)` | 2.726 (1.02x) | 1* | Gemma 2; modded-nanogpt |
| `--zero_init_proj 1` | zero-init attention and MLP output projections | 2.732 (1.01x) | 1* | modded-nanogpt |
| `--softcap 15 --zero_init_proj 1` | both | 2.728 (1.02x) | 1 | |
| `--mlp relu2` | ReLU² instead of GELU | 2.829 (worse) | 1* | So et al. 2021 (Primer) |
| `--sched wsd` | warm-up, flat, linear decay over the last 45% | 2.773 (worse) | 1* | Hägele et al. 2024 |
| `--ns polar` | Polar Express orthogonalizer (§2.1) | 2.755 (worse) | 1† | Amsel et al. 2025 |
| `--softcap 15 --zero_init_proj 1 --zoom 2:0.5,1:0.5 --batch_scale 2` | both, plus Zoom | 2.691 (1.11x) | 1 | |

\* made earlier in the project with an older build of the code, before the
environment was rebuilt (their logs lack fields later runs have). Their
`data_epochs` matches the same 116.8M-token deduplicated stream as every other
run. Indicative only.
† run with the 0.2 Polar Express coefficients (before the OPT-8 fix); to be
rerun.

Softcap plus zero-init added nothing on top of Zoom: 2.691 vs 2.690 for the
same Zoom recipe alone on seed 0.

QK-norm is the one that clearly helped, and it beat Zoom alone. It is a known
trick, not Bantam's. It is not the default yet (`--qk_norm 0`), so the
published baselines do not use it.

`generate()` decodes with a KV cache (greedy, temperature, top-k, top-p,
repetition penalty, per-row EOS). In a hand-timed development check on the
main config with 1 thread (not committed as a result file) it produced the
same tokens as the no-cache reference at 351 vs 59 tokens/s.

---

## 12. Checkpoints, resume and saved models

### 12.1 Language-model pretraining

- `--ckpt_every N` writes a resumable checkpoint every N steps to `--ckpt`
  (default `<out>/<name>.ckpt`). `--resume PATH` continues from one.
  `--stop_step N` stops early (for tests and for splitting a run).
- A checkpoint holds the weights, the optimizer state, the data stream position
  and epoch, budget progress (model, optimizer and exact FLOPs, tokens, step,
  time, next eval), the log so far, the torch RNG, the Zoom mixing RNG, and on
  CUDA the CUDA RNG and GradScaler state.
- It is written to a temporary file and renamed, so a crash never leaves a
  half-written checkpoint.
- It contains only plain tensors and containers. 8-bit state is stored as codes
  plus fp32 scales. So it loads with `torch.load(weights_only=True)`. Pre-0.3
  checkpoints that pickled `QState` objects load with that one class
  allow-listed, with a warning. Those written before the package was renamed
  need PyTorch 2.6 or newer for this.
- Resume refuses changes that would change the run: model options, sequence
  length, seed, budget, zoom and batch scaling, optimizer, state bits, weight
  dtype, LR and schedule options, weight decay, orthogonalizer, eval count,
  FLOP mode, `batch × accum`, the world size and the training data size.
  `--allow_arg_change` overrides. Changing only the split between `--batch`
  and `--accum` is allowed with a warning.
- Resume on CPU is bit-exact (tested: the train losses, every eval point and the
  FLOP counters match an uninterrupted run).

### 12.2 Weather and fine-tuning

- `bantam weather` has the same `--ckpt_every`, `--ckpt`, `--resume` and
  `--stop_step`, and refuses changes to the model, budget, FLOP mode, batch,
  batch scaling, LR and schedule options, orthogonalizer, `--mix_fine`, weight
  decay and seed. `--save PATH` writes the weights with their config and
  normalization statistics. `bantam weather --forecast --load PATH --init
  2018-03-01T00 --steps 12` rolls a saved model forward and writes the
  forecast in physical units.
- `bantam finetune --save_every N` writes `<out>/checkpoint/state.pt`
  (trainable parameters, optimizer, step, every rank's data order and RNG,
  GradScaler, log). `--resume DIR` continues and refuses changed model, data,
  schedule, weight-decay, orthogonalizer or dropout options (also `--drop_last`
  and `--examples_per_step`) and a different world size. A checkpoint written
  before full epochs (§8.7) resumes with `--drop_last 1`, with a note. Outputs
  are `adapter.pt` plus `adapter_meta.json` (with the run's `--quant` and
  `--embed_quant`, which `bantam chat` reuses by default), a PEFT adapter, and
  the tokenizer, all a few MB; `--save_merged 1` adds a merged model.

### 12.3 Saved language models

`bantam pretrain --save PATH` writes, before the final evaluation:

- `PATH`: the raw `state_dict` (with the zoom modules).
- `<root>_pretrained/`: `config.json` (constructor arguments, dtype, EOS id and
  `weights_file`), `model.safetensors` (or `model.pt` without safetensors), and
  the data directory's `tokenizer.json`. The zoom modules are stripped.
  `from_pretrained` loads the file `weights_file` names, so a directory re-saved
  without safetensors never loads an older `model.safetensors`.

`bantam generate --model <root>_pretrained --prompt "Once upon a time"` samples
from it. `ZoomGPT.from_pretrained` rebuilds the model on the meta device and
loads the weights in place (no second copy).

A run whose loss becomes non-finite stops at once, writes its log with status
`diverged`, saves no model and exits with code 3.

### 12.4 Lossless compression: floatzip

`bantamtrain/floatzip.py` stores tensors bit-exactly in fewer bytes, after ZipNN
([Hershcovitch et al., 2024](https://arxiv.org/abs/2411.05239)) and DFloat11
([Zhang et al., 2025](https://arxiv.org/abs/2504.11651)). It is opt-in:
`bantam pretrain|finetune --ckpt_codec floatzip|floatzip-huff` for resumable
checkpoints (default `torch`, unchanged; `--resume` reads every format and the
codec is not a run option), `weightpack.save(path, sd, bits, codec="floatzip")` for
weight files, and `floatzip.save(path, obj)` / `floatzip.load(path)` for any tree of
dicts, lists, tuples, tensors and scalars.

- **Bit planes.** A bf16 value is split into its 8 exponent bits and its sign plus 7
  mantissa bits, one byte plane each; fp32 gives an exponent plane and three
  sign/mantissa byte planes; fp16 and fp64 likewise. Integer tensors (8-bit
  optimizer codes, step counters, RNG states) are split into byte planes. Large
  tensors are cut into segments of 4M values, which bounds the temporary memory.
- **Why it works.** Trained weights use few exponents: the exponent plane's order-0
  entropy is 2.59 bits (ZoomGPT, fp32) and 2.66 bits (SmolLM2-135M, bf16) of 8,
  while the mantissa bits are close to random. Coding the exponent at its entropy
  and storing the rest raw bounds the size at 0.831 (ZoomGPT) and 0.666 (SmolLM2)
  of the raw bytes.
- **Coding.** Each plane is stored raw, zstd-compressed (level 1) or, with
  `coder="huff"`, Huffman-coded, whichever is smallest. A plane whose 256 KB sample
  does not compress (mantissa bytes) is stored raw without compressing the rest.
  zstd's match finder hurts on exponent bytes: on SmolLM2's exponent plane zstd -1
  reached 2.93 bits, -3 3.32, -9 3.13 and -19 2.70 (at ~1 MB/s), against an order-0
  entropy of 2.66. The Huffman coder is canonical with codes of at most 12 bits;
  numpy packs the codes with a cumulative sum and decodes all lanes of a plane
  (~2√n symbols each) in lockstep, one table lookup per symbol per step. It reaches
  2.69 bits there, at tens of MB/s.
- **Container.** The plane streams, then a JSON header (the object tree, a tensor
  table with each plane's method, size, offset and CRC32) and a trailer with the
  header's offset, length and CRC32. Loading parses no pickle, checks every size and
  checksum, and decodes one tensor at a time. Tensors that share storage are stored
  once. WeightPack version 3 is this container holding WeightPack's own header and
  per-tensor parts (int8 codes, scales, bf16 or raw tensors), so `bits=8/4/16` keep
  their meaning; versions 1 and 2 still load, and the default `codec="zstd"` still
  writes the same version-2 bytes (tested against the 0.3.0 code).
- **Delta.** `floatzip.save(path, obj, ref=earlier_file)` XORs each tensor with the
  tensor at the same tree path in `earlier_file` (same shape; a float reference of
  another dtype is first rounded to the tensor's) when a sample shows that is smaller,
  as ZipNN does for checkpoints and fine-tuned models. Unchanged high bits become zeros.
  The reference can also be a base model's `.safetensors` files
  (`floatzip.SafetensorsRef`). Loading needs the reference: an earlier file is found
  next to the delta and checked by a random id in its header, safetensors files at the
  path they had; every delta tensor also stores the CRC32 of its decoded bits, so a
  changed reference raises an error instead of decoding wrong values. Writing a delta
  over its own reference, or over a file the reference is itself a delta against, is
  refused (`floatzip.save` and `lowmem.save_checkpoint`, whose rename would otherwise
  replace the reference). `bantam finetune --ckpt_delta_base 1` (with a floatzip codec) stores the trainable
  tensors that match the base model's safetensors, which is full fine-tuning, as deltas
  against them; the base files must stay in place to resume.

Measured (one 4-core CPU sandbox, 1 thread per process, size over raw tensor bytes;
all lossless rows verified bit for bit after decoding;
[results/upgrades04/floatzip.md](../results/upgrades04/floatzip.md)):

| source (raw size) | zstd -3 | WeightPack v2 bits=32 | floatzip | floatzip-huff |
|---|---|---|---|---|
| ZoomGPT 5.8M fp32 weights (23 MB) | 0.926 | 0.888 | 0.845 | 0.834 |
| SmolLM2-135M bf16 (269 MB) | 0.782 | 0.699 | 0.683 | 0.667 |
| gpt2 fp32 without its 0/1 mask buffers (498 MB) | 0.929 | not run | 0.841 | 0.833 |
| resumable checkpoint, Muon 8-bit state (30 MB) | 0.933 | | 0.873 | 0.863 |
| resumable checkpoint, Muon 32-bit state (50 MB) | 0.928 | | 0.845 | 0.835 |
| resumable checkpoint, AdamW 32-bit state (69 MB) | 0.921 | | 0.832 | 0.824 |
| resumable checkpoint, bf16 weights + 8-bit state (18 MB) | 0.849 | | 0.795 | 0.777 |

zstd at level 19 is no better on fp32 data (0.93) and runs at 2-5 MB/s. The 8-bit
optimizer codes barely compress (0.95-0.97), so 8-bit-state checkpoints gain less.
floatzip's zstd coder encodes at 200-300 MB/s and decodes at 220-530 MB/s, the Huffman
coder at 50-130 MB/s (one thread). Peak RSS for SmolLM2: WeightPack v2 1273 MB to save,
917 MB to load; v3 512 / 492 MB. A resume from a floatzip checkpoint of the protocol
run reproduced the uninterrupted run's step-250 checkpoint bit for bit (every value; any
resume reorders the keys of the per-parameter Muon state dicts), and a run resumed from
a floatzip checkpoint written by `--ckpt_codec floatzip` at step 225 ended with the
uninterrupted run's final validation loss in every digit (2.7351692467927933).

Delta, measured: between checkpoints of one pretraining run (Muon lr 1.6e-2, every
25 steps) the XOR delta is 0.96 of the standalone size on average and 1.00 at a 200-step
gap, since most weights change by more than their low mantissa bits and the momentum is
uncorrelated after a few dozen steps; it reaches 0.91 only as the cosine schedule ends.
For a full fine-tune of SmolLM2-135M (10 steps, lr 2e-5, bf16 weights with stochastic
rounding) against its base `model.safetensors`, 23 % of the weights had changed and the
delta took 0.15 of the raw weight bytes (0.22 of standalone floatzip); the whole
checkpoint with 8-bit AdamW state was 0.53 of torch.save instead of 0.80.

With `--ckpt_delta_base 1` that fine-tune's checkpoint was 291 MB (435 MB with plain
floatzip, 545 MB with torch.save) and decoded to the same values.

What this does not do: no GPU decoder (DFloat11's kernel decodes on the fly during
inference; here everything decodes on the CPU). `bantam pretrain` has no delta option:
its checkpoint is overwritten in place, so a delta would need a second, full file kept
next to it, and between its checkpoints the delta saved 0-9 %.


---

## 13. Runtime details

- **Flush-to-zero on CPU.** Denormal numbers in gradients can slow CPU matmuls
  sharply; with flush-to-zero they are treated as zero. No timing of this is
  committed, so no speed-up is claimed. `bantam pretrain` and `weather` call
  `torch.set_flush_denormal(True)` when their modules are imported, so importing
  them turns it on for the whole process. `bantam finetune` and `bantam chat` set
  it in `main()` with `--ftz` (default 1; 0 keeps IEEE denormals), and importing
  `bantamtrain.finetune` no longer changes the process (it did before 0.3.0;
  the fine-tuning race ran on that code).
- **CPU precision.** Bantam never uses autocast on CPU, so a default CPU run
  is fp32 throughout. With `--param_dtype bf16` the weights are bf16, so the
  forward and backward run in bf16 arithmetic (the loss and the evaluation are
  computed in fp32). On the sandbox that was 1.6-2.6x slower than fp32 (§3).
  The run logs do not record the CPU model; the CPU of the 0.3 sandbox reports
  `avx512_bf16` and `amx_bf16`, the 2026-10 development box did not.
- **GPU path (untested here).** Precision `auto` picks bf16 autocast on compute
  capability 8.0 and above, fp16 with a GradScaler below. TF32, fused AdamW,
  `--compile` and SDPA are used when available. `bantam pretrain --auto_batch`
  splits `batch × accum` into the largest micro-batch that keeps peak memory
  under 85% of the card. `--duty` caps the average load. None of this has run on
  a GPU.
- **Several processes.** `torchrun` starts DDP. Ranks share one data order and
  read disjoint slices; the global batch is `batch × accum × WORLD_SIZE`. This
  is tested with CPU processes only.

---

## 14. What has not been measured

- Anything on a GPU: speed, memory, `--auto_batch`, mixed precision, compile,
  multi-GPU training.
- The 5B-on-one-96 GB-GPU scoreboard ([SCOREBOARD_5B.md](SCOREBOARD_5B.md) and
  `bantam memory`) is arithmetic, not a measurement. Bantam has no FP8 code
  path, so the scoreboard's FP8 row is a literature-based estimate. The chunked
  loss its later rows assume is `bantam pretrain --ce_chunk` (off by default);
  its memory saving has not been measured on a GPU.
- Zoom above 5.8M parameters, on other data, or in wall-clock. (Sequence-length
  warm-up at equal FLOPs, alone and stacked with Zoom: §16.)
- Mean merge and bag loss under the `k = 2`, batch × 2 recipe.
- Muon with a separate (AdamW-tuned) LR for the embedding/head.
- The Polar Express, 8-bit and bf16 runs with 0.3 numerics (the committed
  ones used the 0.2 coefficient list, log map and bf16 evaluation).
- A tuned LR for Muon on LoRA matrices (the race tried 2e-4 and 1e-3 only).
- 4-bit optimizer state with more than two seeds, with bf16 weights, above 5.8M
  parameters, at full budget with AdamW, or in fine-tuning (`bantam finetune`
  and `bantam weather` do not offer `--state_bits 4`).
- Weather Zoom with batch scaling, and weather results on a held-out
  validation year.
- Fine-tuning speed against GPU tools (Unsloth, TRL, Axolotl). The one
  comparison so far is the CPU race against Hugging Face Trainer + PEFT on
  SmolLM2-135M, one run per arm ([RESULTS.md §15](../RESULTS.md),
  [COMPARISON.md §4](COMPARISON.md)).
- `--examples_per_step`, which was added after the race.
- Compressed saved activations (§16) on a GPU (memory, speed, `--act_offload`), in
  fine-tuning runs, and `--act_scope block` in a training run.

---

## 15. Where the code lives

| technique | code |
|---|---|
| Zoom merge/split, schedules, LR schedule | `bantamtrain/zoom.py` |
| Small GPT, FLOP count, generate, save/load | `bantamtrain/models/gpt.py` |
| Weather ViT | `bantamtrain/models/vit_weather.py` |
| Muon, Polar Express, AdamWLowMem, optimizer FLOPs, parameter routing | `bantamtrain/optim.py` |
| 8-bit and 4-bit state, bf16 stochastic rounding, checkpoint loader | `bantamtrain/lowmem.py` |
| int8/int4/NF4 frozen weights, streaming loader | `bantamtrain/qweights.py` |
| LoRA, DoRA, PEFT save/load | `bantamtrain/lora.py` |
| Chunked cross-entropy | `bantamtrain/losses.py` |
| Fine-tuning: data, packing, masks, training loop | `bantamtrain/finetune.py` |
| Pretraining and weather training loops | `bantamtrain/cli/pretrain.py`, `bantamtrain/cli/weather.py` |
| TokPack, dedup, GridPack | `bantamtrain/data/tokpack.py` (v3 transform: `bantamtrain/data/ctx_codec.py`), `bantamtrain/data/dedup.py`, `bantamtrain/data/gridpack.py`, `bantamtrain/data/gridpack2.py` (v2 coding) |
| Runtime (FTZ, precision, batch finder, duty cycle) | `bantamtrain/device.py` |
| Memory scoreboard | `bantamtrain/memory.py` |
| Mini-sequence MLP, peak-memory probe | `bantamtrain/minichunk.py` |
| Weight files (WeightPack) | `bantamtrain/weightpack.py` |
| Lossless bit-plane compression (floatzip), checkpoint codecs | `bantamtrain/floatzip.py`, `bantamtrain/lowmem.py` |
| Result tables, compute-to-target | `experiments/summarize.py` |
| Optimizer step inside backward | `bantamtrain/fused_step.py`, `experiments/fused_step_bench.py` |
| Compressed saved activations | `bantamtrain/actmem.py` |
| Sequence-length warm-up | `bantamtrain/seqwarm.py` |
| Random layerwise token dropping | `bantamtrain/tokdrop.py` |
| Progressive depth growth | `bantamtrain/grow.py` |
| Low-bit formats (c4/c3/c2), bit packing | `bantamtrain/qweights.py` |
| Calibrated quantization, recovery, compressed directories, the header check | `bantamtrain/compress/{gptq,pipeline,recover,store}.py` |
| Experts: layouts, per-expert calibration, one at a time, pager, cache-aware router | `bantamtrain/compress/moe.py` |
| Release formats: FP8 / E8M0, MXFP4 / FP4, int4 pack-quantized | `bantamtrain/compress/{fp8,mxfp4,packq}.py` |
| Ranged hub reads, placement planner, model catalog | `bantamtrain/compress/{remote,plan,catalog}.py` |
| `bantam quantize`, `fit`, `models`, `eval` | `bantamtrain/cli/{quantize,fit,models,eval}.py` |

---

## 16. Optimizer step inside backward (`--fused_step`)

Experimental and off by default: `bantam pretrain --fused_step 1`, `bantam finetune
--fused_step 1`, or `bantamtrain.fused_step.FusedStep` from Python.

### 16.1 The idea

A normal step keeps a gradient for every trainable parameter from the moment backward
produces it until `optimizer.step()` runs. With `--fused_step 1` a post-accumulate-grad
hook (`Tensor.register_post_accumulate_grad_hook`) runs the parameter's own update as soon
as autograd has finished its gradient (Newton-Schulz for a Muon matrix, the 32- or 8-bit
Adam moments for the rest) and then drops the gradient. At most one gradient is alive at a
time with `--accum 1`. This is the fused update of LOMO
([Lv et al. 2023](https://arxiv.org/abs/2306.09782), plain SGD) with stateful optimizers, done
the way PyTorch's
[optimizer-step-in-backward tutorial](https://docs.pytorch.org/tutorials/intermediate/optimizer_step_in_backward_tutorial.html),
[torchtune](https://github.com/pytorch/torchtune)'s `optimizer_in_bwd`, GaLore's per-layer weight updates
([Zhao et al. 2024](https://arxiv.org/abs/2403.03507)) and FlashOptim's gradient release
([Gonzalez-Ortiz et al. 2026](https://arxiv.org/abs/2602.23349)) do it.

```python
fs = FusedStep(opt, list(model.parameters()), clip=1.0, clip_mode="param")
for g in opt.param_groups: g["lr"] = lr * g["lr_scale"]
fs.backward(loss)          # every parameter steps in here
norm = fs.finish()         # instead of clip_grad_norm_ + opt.step()
```

It does not save the whole gradient buffer. In a normal backward the activations are freed
layer by layer while the gradients pile up, so the peak is about weights + optimizer state
+ max(activations, gradients + step temporaries). The fused peak is weights + state +
activations + one gradient. The mode therefore helps when gradients outweigh the
activations: small micro-batches, `--grad_ckpt 1`, and full fine-tuning of a model that is
large next to its batch. It does nothing when the activations dominate. LoRA gradients are
small, so LoRA gains little.

### 16.2 Gradient clipping

The global gradient norm needs every gradient, and they never exist at once.
`--fused_clip` chooses what happens instead (max norm 1.0, as in the default step):

| mode | what it does | cost | relation to the default global clip |
|---|---|---|---|
| `param` (default) | `clip_grad_norm_` applied to each parameter's gradient on its own | one norm per tensor | identical on every step where the global norm is <= 1 (each tensor's norm is <= the global one); when the global norm is above 1, only the tensors whose own norm is above 1 are scaled, and by less |
| `global` | LOMO's two passes: a first backward (`retain_graph`) only measures the norms, a second one steps with the clip coefficient | one more backward per step: `bantam pretrain` charges 2/3 of the step's model FLOPs to the budget (`model_flops_exact`, logged only, adds 2/3 of the exact step, slightly less than the second backward runs with `--grad_ckpt` / `--ce_chunk`, whose recomputation it repeats) | bit-identical |
| `none` | no clipping | 0 | identical when no step clips |

`FusedStep.finish()` returns the global norm (from the per-tensor norms in `param` mode), and
the run log counts the steps where it was above the threshold (`fused_step_stats`), so a
run shows how often `param` differed from the default. AdaLomo's grouped update
normalization ([Lv et al. 2023](https://arxiv.org/abs/2310.10195)) is a related per-tensor
replacement for the global norm; it normalizes the update rather than the gradient and is
not implemented.

### 16.3 What carries over, and what is refused

- The optimizer object is the one `build_optimizer` returns, so its `state_dict` and the
  checkpoints are the same as without the flag (a run can resume with or without it).
- LR schedules and `lr_scale` groups work unchanged: each parameter reads its group's `lr`
  when it steps, and the group dicts are looked up again every step (`load_state_dict`
  replaces them).
- Muon orthogonalizes each matrix (and each `muon_split` block) on its own anyway.
  Stochastic rounding of bf16 weights is seeded by (seed, step, parameter index, chunk);
  `Muon.step(only=p)` / `AdamWLowMem.step(only=p)` update one parameter and keep its index,
  so the noise is the same as in a full step. torch optimizers are stepped through a
  one-parameter view of the parameter's group.
- Gradient accumulation: the micro-batches before the last accumulate in `p.grad` as usual
  and the parameters step during the last backward, so the update is the normal one. The
  gradient buffers then exist between micro-batches and nothing is saved. A parameter that
  got a gradient only in an earlier micro-batch is stepped by `finish()`. With `global`, the
  last micro-batch takes the normal clip + step path.
- Refused: DDP (`torchrun` in the CLIs; `FusedStep` itself raises under an initialized
  process group with more than one rank): its reducer writes the averaged gradient after
  the bucket all-reduce, later than the hook, and its buckets hold a gradient-sized buffer
  anyway (the same limit as torchtune and FlashOptim). fp16 with a GradScaler: an overflow
  is only known after the whole backward. A parameter that receives a second gradient in
  one backward (reentrant activation checkpointing that reuses it) raises instead of
  stepping twice; Bantam's own `--grad_ckpt` is non-reentrant.
- `--auto_batch` still probes with the normal step, so it over-estimates the memory a
  fused run needs. Nothing of this has run on a GPU.

### 16.4 Measured

Measured on the sandbox (CPU, 1 thread per process); details and commands in
[results/upgrades04/fusedstep.md](../results/upgrades04/fusedstep.md).

- **Exactness.** Without clipping, and with `--fused_clip global`, the parameters and the
  optimizer state are bit-identical to backward + clip + `opt.step()` for torch AdamW, 8-bit
  AdamW, Muon (32/8-bit), bf16 weights with stochastic rounding, `lr_scale` groups,
  accumulation, `--grad_ckpt`, `--ce_chunk` and mixed fp32/bf16 gradients (the per-tensor
  norms are combined in torch's (device, dtype) group order) (`tests/test_u4fusedstep_*.py`),
  and after 40 real TinyStories steps of the protocol model (constant LR).
- **Memory** (peak RSS of a fresh process, and the peak of live gradient bytes from
  `MemTracker`), on a 102M-parameter ZoomGPT (d=768, 14 layers, seq 256):

  | optimizer, weights | grad_ckpt | batch | normal | fused | change |
  |---|---|---|---|---|---|
  | AdamW 8-bit, fp32 | 1 | 1 | 1155 MiB | 793 MiB | -31 % |
  | AdamW 8-bit, fp32 | 0 | 1 | 1151 MiB | 976 MiB | -15 % |
  | AdamW 8-bit, fp32 | 0 | 4 | 1599 MiB | 1620 MiB | +1 % |
  | AdamW 8-bit, bf16 | 1 | 1 | 801 MiB | 612 MiB | -24 % |
  | Muon 8-bit, fp32 | 1 | 1 | 1062 MiB | 692 MiB | -35 % |
  | Muon 32-bit, bf16 | 1 | 1 | 986 MiB | 805 MiB | -18 % |

  The gradients alive at the peak drop from all of them (390 MiB fp32, 195 MiB bf16) to one
  tensor (4.5-12 MiB). The total follows only where the gradients outweighed the
  activations. At the LM protocol settings (5.8M parameters, batch 16) the activations are
  557 MiB and the gradients 22 MiB, and the peak does not move (836 vs 834 MiB). A review
  recount of live tensor bytes from torch.profiler's allocator timeline (not RSS) gives the
  same savings for rows 1, 2 and 5: -361.5, -176.2 and -361.5 MiB.
- **Time.** Paired per-step wall time on the protocol model: fused / normal = 0.98-1.02
  (medians; interquartile ranges within 0.96-1.05) for Muon fp32, Muon 8-bit bf16 and AdamW.
  `global` clipping took +60-64 % wall time in the 40-step runs.
- **Loss** (protocol, `--fused_clip param`, 2 seeds): 2.7456 and 2.7354 against 2.7365 and
  2.7250 for the same seeds with the default step (+0.009, +0.010; baseline 2.737 +- 0.011
  over 3 seeds). Neutral within the noise; the global norm exceeded 1 on 32 and 33 of 450
  steps (the only steps where `param` and the default clip differ): all 32 of s0's within
  its first 50 steps, 32 of s1's 33 within its first 40 (the LR warmup is the first ~23).

In short: no loss or speed change, and a 15-35 % lower peak when gradients, not activations,
set the peak (micro-batch 1, activation checkpointing, full fine-tuning of a model that is
large next to its batch); nothing at the small-model protocol settings.
| Compressed saved activations (`--act_bits`) | `bantamtrain/actmem.py` |

---

## 17. Compressed saved activations (`--act_bits`)

Besides weights, gradients and optimizer state, training memory holds the tensors
autograd saves for backward. They grow with batch × sequence length and dominate at long
sequences. `bantamtrain/actmem.py` stores part of them in 8 or 4 bits (activation
compressed training: ActNN, [Chen et al. 2021](https://arxiv.org/abs/2104.14129); GACT,
[Liu et al. 2022](https://arxiv.org/abs/2206.11357)):

```
forward:  op saves tensor t inside a region -> pack(t): uint8 codes + bf16 min/step per block
backward: unpack -> a dequantized copy, used by that one backward op, then freed
```

It is built on `torch.autograd.graph.saved_tensors_hooks`. A forward pre-hook on a region's
first module pushes the hooks and a forward hook on its last module pops them, so no model
code changes. The forward pass computes with the exact tensors: the loss and every
forward output are bit-identical. Only backward reads rounded values, so the gradient is
approximate.

**Regions.** With the default `--act_scope mlp_attn`, a region is the MLP of a block (its
input, the pre-activation and the activation output) or the input of an attention
projection (ZoomGPT `qkv`/`proj`; Hugging Face `q/k/v/o_proj` or GPT-2 `c_attn`/`c_proj`,
LoRA-wrapped or not). These are the inputs of matmuls whose error only reaches that
layer's weight gradient, plus the elementwise MLP activation. Everything else stays exact:

- norms, rotary embedding and the attention kernel's own q/k/v/output/logsumexp (errors
  there feed the activation gradient of every earlier layer);
- the residual stream, embeddings, the output head and the loss.

Inside a region only token-major floating tensors are packed: those whose leading dims are
the region input's (B, T), or (B·T, features) once flattened, with at least 1024
elements. Parameters, buffers, weight casts (autocast, LoRA A/B), per-token scalars and
masks are kept as they are. A 2-D tensor shaped like one of the region's weights (or its
transpose) counts as a weight cast unless it is a view of a tensor with more than two dims,
so a bf16 `W^T` stays exact even when B·T happens to equal the weight's input dim.

`--act_scope block` (experimental) makes each whole block one region. The norms' saved
inputs are then packed as well. The attention kernel's tensors are head-major
(B, H, T, ·), fail the token-major test and stay exact.

**Format.** Values are grouped in blocks of 64 consecutive elements (along the feature dim).
Each block stores a bf16 minimum, rounded down, and a bf16 step, rounded up, so no value
clips; the codes are `round((x − min) / step)`. That is 1.0625 B per element at 8 bits
(3.8× less than fp32, 1.9× less than bf16) and 0.5625 B at 4 bits (two codes per byte).

- 8 bits: round-to-nearest.
- 4 bits: stochastic rounding (unbiased, as in ActNN), from a private generator, so
  dropout and the global RNG stream are unchanged.

**Two details that the byte count showed.**

- *Dedup.* q/k/v (and gate/up) save the same input tensor. It is packed once, cached by
  (storage, view, version) while the storage is alive.
- *Shared storage.* On CPU the output projection's input is a view of the attention
  kernel's output, which the kernel saves anyway (HF's `.transpose(1, 2).contiguous()`
  is also a view). Packing it would add 1.06 B/element and save nothing. When the model's
  forward returns, any pack whose original storage is still alive is held exactly
  elsewhere, so it is swapped for a view of that storage (exact; `stats["shared"]`).
  This took ZoomGPT at 8 bits from 51.8 to 50.7 B per token per layer per d_model.
  The same hooks sit on the decoder of a Hugging Face model (`model.model`), which
  `bantam finetune`'s chunked loss calls on its own; a nested call is counted once.

`--act_offload 1` moves what the regions save (packed, or raw with `--act_bits 0`) to
pinned CPU memory and back in backward, like `torch.autograd.graph.save_on_cpu`
restricted to the regions. It does nothing on CPU and has not run on a GPU.

**Measured** (CPU, 1 thread; [results/upgrades04/actmem.md](../results/upgrades04/actmem.md)
and the `actmem_*.json` files; `experiments/actmem_eval.py`).

Bytes saved for backward inside the blocks, per token per layer, divided by d_model. They
are counted through the hooks: the distinct storages autograd keeps (parameters excluded)
plus the packed codes and scales. ZoomGPT is d=256, 6 layers; SmolLM2-135M is at seq 512
with LoRA r=16 on all linears.

| model, dtype | exact | 8-bit | 4-bit | 8-bit, block | 4-bit, block |
|---|---|---|---|---|---|
| ZoomGPT fp32 (16×256 and 8×512) | 80.1 | 50.7 (1.58×) | 45.7 (1.75×) | 39.0 (2.05×) | 32.0 (2.50×) |
| SmolLM2 LoRA fp32 | 70.1 | 32.3 (2.17×) | 25.9 (2.71×) | 26.5 (2.64×) | 19.1 (3.67×) |
| SmolLM2 LoRA bf16 | 40.1 | 28.1 (1.43×) | 21.6 (1.86×) | 22.3 (1.80×) | 14.9 (2.70×) |
| SmolLM2 full fine-tune bf16 | 42.8 | 30.9 (1.39×) | 24.5 (1.74×) | 23.1 (1.85×) | 14.8 (2.89×) |

Embedding, head and loss add 12.7 (ZoomGPT) and 11.5–11.7 (SmolLM2) B per token per layer
per d_model, unchanged. In the default scope the exact remainder is the norms and the attention
core: 40 B/d of ZoomGPT's 80 in fp32.

An independent recount, the heap in use after the forward minus before it (glibc
`mallinfo2`; `actmem_eval.py heap`, `actmem_heap.json`), agrees within 0.1 % for ZoomGPT
and 1 % for SmolLM2. Through `bantam finetune`'s chunked loss (no full logits) the SmolLM2
LoRA bf16 forward at 1×512 keeps 344.0 MiB exact, 242.4 MiB at 8 bits (1.42×) and
188.1 MiB at 4 bits (1.83×).

Compared with activation checkpointing (`--grad_ckpt 1`, ZoomGPT fp32, same machine;
`actmem_review.json`), checkpointing saves more:

| | exact | `--act_bits 8` | `--grad_ckpt 1` |
|---|---|---|---|
| kept after the forward, 16×256 | 556.9 MiB | 380.7 MiB (1.46×) | 100.3 MiB (5.6×) |
| peak RSS growth, 4×1024 | 0.74 GiB | 0.62 GiB (−16 %) | 0.41–0.43 GiB (−42 to −44 %) |
| step time, 16×256 (one interleaved measurement) | 2.21 s | 2.38 s (+7 %) | 2.42 s (+9 %) |

On this CPU the recomputation costs about as much time as the packing, and the two do not
combine. `--act_bits` can only pay off where a second forward pass costs more than the
packing (perhaps on a GPU), which has not been measured.

Peak RSS growth during one fwd+bwd in a fresh process (`ru_maxrss`, 2 repeats, which
agree within 0.01 GiB):

| run | exact | 8-bit | 4-bit | 8-bit, block |
|---|---|---|---|---|
| ZoomGPT fp32, 4×1024 | 0.74 GiB | 0.62 GiB (−16 %) | 0.55 GiB (−25 %) | 0.55 GiB (−27 %) |
| SmolLM2 LoRA bf16, 1×512 | 0.88 GiB | 0.75 GiB (−14 %) | 0.69 GiB (−22 %) | 0.71 GiB (−19 %) |

Gradient error is the relative L2 error of the whole gradient against the exact gradient
on the same batch, with the smallest per-parameter cosine in brackets. For scale, the
exact gradients of two different batches differ by 50 % (ZoomGPT at init), 114 % (trained)
and 134 % (SmolLM2).

| model | 8-bit RTN | 8-bit SR | 4-bit RTN | 4-bit SR | 8-bit block |
|---|---|---|---|---|---|
| ZoomGPT, init | 0.12 % (0.99999) | 0.16 % | 2.1 % (0.995) | 2.6 % (0.9988) | 0.12 % |
| ZoomGPT, trained (the 8-bit run's final weights) | 0.43 % (0.99997) | 0.59 % | 7.2 % (0.990) | 10.0 % (0.980) | 0.44 % |
| SmolLM2-135M LoRA, fp32 | 0.91 % (0.99984) | 1.3 % | 17 % (0.947) | 25 % (0.884) | 0.98 % |

Stochastic rounding is unbiased: averaging 8 draws cuts the 4-bit SR error on the trained
ZoomGPT from 10.0 % to 4.1 % (√8 would give 3.5 %). Round-to-nearest keeps its 7.2 %
bias. 4-bit with the block scope on SmolLM2 is clearly worse (smallest cosine 0.68). That
scope also packs the norms' fp32 inputs, the residual stream; the cause was not
investigated further.

Pretraining loss (TinyStories tok4k, ZoomGPT d=256 with 6 layers, Muon at LR 1.6e-2,
6.8e13 FLOPs, seed 0; final val loss on 2,048 windows):

| run | final val loss |
|---|---|
| Muon baseline | 2.737 ± 0.012 (3 seeds); 2.7365 for the same seed and thread count |
| `--act_bits 8` | 2.7351 |
| `--act_bits 4` | 2.7385 |

Both differences from the same-seed baseline are below the ~0.015 single-seed noise: −0.0014
for 8 bits and +0.0020 for 4 bits. Neither run shows a measurable effect. The periodic eval
curves stay within 0.012 (8-bit) and 0.010 (4-bit) of the baseline at every point.
Training from scratch at this scale absorbs even the 7–10 % gradient error of 4 bits.
The pretrained SmolLM2's 17–25 % suggests caution with 4 bits in fine-tuning, which has
not been trained here.
(`results/upgrades04/actmem_runs.json`)

Step time for ZoomGPT, batch 16×256 with Muon, on the shared machine (median of 3
interleaved repeats of 5 steps):

- exact: 2.28 s;
- 8-bit: 2.50 s (+10 %; repeat medians 2.35–2.78 s);
- 4-bit: 3.03 s (+33 %; the stochastic-rounding draws).

The full runs trained in 1,094 s (8-bit) and 1,343 s (4-bit), against 1,067 s for the
same-seed baseline.

**Limits.**

- Nothing has run on a GPU: no GPU memory or speed numbers, and `--act_offload` is untested.
- It does not combine with `--grad_ckpt` (checkpointing's own hooks would be overridden),
  and `bantam pretrain` also refuses `--compile`.
- Resumed 4-bit runs draw different rounding noise.
- The savings cover only the saved activations. They are worth most when activations
  dominate: long sequences, big batches, few parameters.
- Peak RSS falls by less than the saved bytes: one dequantized tensor at a time exists in
  backward, and the logits are unchanged.

Prior art not implemented here:

- FP8 activations and optimizer states (COAT, [Xi et al. 2024](https://arxiv.org/abs/2410.19313)).
- INT8 data flow with per-block quantization (Jetfire, [Xi et al. 2024](https://arxiv.org/abs/2403.12422)).
- Quantized activation-function derivatives (Few-bit backward,
  [Novikov et al. 2023](https://arxiv.org/abs/2202.00441)).
- PyTorch's [saved-tensor hooks tutorial](https://docs.pytorch.org/tutorials/intermediate/autograd_saved_tensors_hooks_tutorial.html),
  which is the mechanism `--act_offload` follows.

---

## 18. Mini-sequence MLP

`--mlp_chunk N` (pretrain and finetune; off by default) is the MLP half of Mini-Sequence
Transformer ([MsT, Luo et al. 2024](https://arxiv.org/abs/2407.15892)); the LM-head half
is the chunked cross-entropy of §7. The MLP is the widest part of a block: ZoomGPT keeps
its 4d-wide hidden and the GELU input for backward, a Llama block its gate and up
projections (2.7d each). The MLP is position-wise, so it can be run a few tokens at a time
without changing the result:

```
x (B, T, d) -> flatten to B*T tokens -> chunks of N tokens
for each chunk (torch.utils.checkpoint, non-reentrant):
    y_c = fc_out(act(fc(ln2(x_c))))       ZoomGPT: the pre-MLP norm is inside the chunk
y = concat(y_c)                           only x is kept for backward
backward, chunk by chunk: recompute ln2, fc, act (checkpoint stops before fc_out), differentiate
```

The 4d hidden then exists for one chunk at a time, in forward and in backward.
`bantamtrain/minichunk.py` holds `chunked_ffn(fn, x, N)` and `enable_mlp_chunk(model, N)`:
on ZoomGPT it sets every block's `mlp_chunk`; on a Hugging Face model it gives every
submodule named `mlp` a subclass of its own class whose forward runs per chunk (LoRA
adapters, quantized linears and dropout inside it included; parameter names and the
state_dict do not change; mixture-of-experts blocks, which have `.experts`, are skipped).
A micro-batch of at most N tokens runs the unchunked code unchanged.

**Exactness.** Each output row is computed from the same input row by the same ops, so the
forward is unchanged (in the tests the loss and logits were bit-identical on this CPU; a
kernel may block a smaller matrix differently). The weight gradients are sums over chunks,
so they differ in summation order: 1e-17 in fp64, 1e-8 in fp32 on the tiny test models. A
6.8e13-FLOP protocol run (Muon, seed 0, 1 thread, `--mlp_chunk 1024`: 4 chunks of the
4,096-token micro-batch) ended at 2.73647, against 2.73648 for the same run without it
(`up_base_s0`); its train-loss trace drifts from that run's by up to 0.016 mid-run, less
than the 0.022 between the 1-thread and 2-thread baselines (`main_muon_base_s0`), so this is
summation-order noise. Dropout inside the MLP (LoRA dropout) draws its
masks per chunk, so they differ from an unchunked run's; checkpoint restores the RNG, so
backward uses the forward's masks.

**What it saves.** Bytes kept for backward per layer, token and unit of d
(`memory.measure_saved_bytes`, tiny models):

| model | fp32 | AMP (fp32 weights, bf16 autocast) | bf16 weights |
|---|---|---|---|
| ZoomGPT, 4x GELU MLP | 80.2 -> 40.2 | 48.7 -> 26.7 | 40.7 -> 20.6 |
| HF Llama, full fine-tune | | 55.7 -> 34.2 | 45.7 -> 24.2 |
| HF Llama + LoRA r=8 (no dropout) | | 44.2 -> 21.4 (bf16 base) | |

Peak training memory of one forward + backward, batch 1, fp32, measured as the high-water
mark of live CPU tensors (`minichunk.measure_peak_bytes`, torch.profiler memory events;
the subprocess's peak RSS agreed within 3 %). ZoomGPT d=256, 6 layers, vocab 4096,
`--mlp_chunk 1024`; MiB at 2,048 / 4,096 / 8,192 tokens, and the longest sequence that
fits 1 GiB on the line through the two longest runs (4K and 8K; 8K and 16K for the last
row):

| `--grad_ckpt`, `--ce_chunk` | without | with `--mlp_chunk 1024` | 1 GiB holds (tokens) |
|---|---|---|---|
| 0, 0 | 342 / 685 / 1369 | 222 / 444 / 889 | 6.1K -> 9.4K |
| 0, 1024 | 300 / 549 / 1045 | 180 / 308 / 565 | 8.0K -> 15.5K |
| 1, 0 | 114 / 228 / 456 | 114 / 228 / 456 | 18.4K -> 18.4K |
| 1, 1024 | 72 / 125 / 245 | 72 / 92 / 157 | 34.8K -> 54.9K |

The 1 GiB column is an extrapolation. The last row was also run at 16,384 tokens: 485 ->
309 MiB, where the line through 4K and 8K had predicted 485 and 287 (the chunked arm grows a
little faster at the long end).

SmolLM2-135M + LoRA r=16 (dropout 0.05, all linear layers), fp32, chunked CE: without
`--grad_ckpt` (`--mlp_chunk 64`, 384 tokens, the most that fits in ~2 GB here) the peak
fell from 979 to 565 MiB (2.67 -> 1.54 MB per token, 1 GiB holds 401 -> 696 tokens).
With `--grad_ckpt` (transformers' layer checkpointing; `--mlp_chunk 1024`) the saving is
in the one layer being recomputed: with `--ce_chunk 128` the peak at 2,048 / 4,096 tokens
fell from 298 / 595 to 251 / 454 MiB (152 -> 104 KB per token; 1 GiB holds about 7.0K ->
9.9K tokens). With `--ce_chunk 512` the loss chunk's logits (512 x 49,152) set the peak up to
about 4.6K tokens, and the MLP chunk changed it by 1 % (595 -> 588 MiB at 4,096).

Where it does not help: a micro-batch of at most one chunk; and whenever something else
sets the peak. With `--grad_ckpt` and the full logits (row 3 above), the (T, vocab) loss
tensors are the peak; with `--grad_ckpt` the saving is only in the one layer being
recomputed, so it shrinks as depth grows (the stored block inputs, 2-4 bytes per layer,
token and d, are untouched).

**What it costs.** One extra forward of `fc` per chunk: 8d^2 FLOPs per token and layer
(+11 % of the body's training FLOPs; +7.8 % of `model_flops_exact` at the protocol shape,
+1.5-3 % at 4-8K tokens where attention dominates). Under `--grad_ckpt` the block
recompute no longer stops before `fc_out`: it runs the MLP of every chunk but the last
(16d^2 more), so the overhead there is 8d^2 + 16d^2 (C-1)/C for C chunks. `exact=True`
counts both (checked against `torch.utils.flop_counter`); the budget does not change.
For LoRA on a frozen base the relative cost is higher: the base has no weight-gradient
matmuls, so recomputing the gate and up projections (4dI FLOPs per token and layer) adds
about 25 % to the matmul FLOPs of a SmolLM2-135M step without `--grad_ckpt`.

Wall time per step, one thread, the same model with chunking toggled between steps (A/B
then B/A, median of 5 pairs for ZoomGPT and 3 for SmolLM2; range in brackets; the machine
was shared with other jobs):

| model, shape | `--mlp_chunk` | other flags | chunked / unchunked |
|---|---|---|---|
| ZoomGPT, 16 x 256 (the protocol) | 1024 | | 0.99 (0.94-1.06) |
| ZoomGPT, 1 x 4096 | 1024 | `--ce_chunk 1024` | 0.99 (0.95-1.06) |
| ZoomGPT, 1 x 4096 | 1024 | `--ce_chunk 1024 --grad_ckpt 1` | 1.02 (0.92-1.06) |
| SmolLM2 + LoRA, 1 x 384 | 64 | `--ce_chunk 512` | 1.34 (1.32-1.35) |
| SmolLM2 + LoRA, 1 x 1024 | 256 | `--ce_chunk 512 --grad_ckpt 1` | 1.13 (1.10-1.14) |

On ZoomGPT the recompute is within the noise. On SmolLM2 it is not: the extra FLOPs above,
plus many small matmuls at 64-token chunks. A second A/B run (review, busier machine) gave
1.01 (0.99-1.07), 1.03 (0.99-1.05), 1.01 (0.96-1.03) and 1.43 (1.37-1.46) for the first four
rows (`results/upgrades04/minichunk_review.json`). The protocol run took 1,014 s of training time
against 1,067 s for the reference run on another day (not a like-for-like timing).

**On the 96 GB scoreboard.** `bantam memory --mlp_chunk N` uses the constants above
(`ZOOM_ACT_MLP_CHUNK`, `HF_ACT_MLP_CHUNK`), holds one chunk's hidden on top, and charges the
recompute. At the default 2,048 tokens it only doubles the largest micro-batch (rows 2-5:
6-7 -> 12-13) and costs about 10 % more days, since the table assumes a fixed MFU. Between
about 16K and 26K tokens it changes the plan: rows 2-5 then fit without full activation
recompute (row 3: 125 -> 104 days at 16,384 tokens). `--max_seq` prints the longest single
sequence each row fits: row 3 159K -> 205K tokens with recompute, 14K -> 28K without. A
micro-batch (or sequence) of at most N tokens is planned without the chunk, since the code
then runs the MLP unchunked. These are arithmetic from CPU-measured constants, not GPU
measurements.

Related work: Blockwise Parallel Transformer ([Liu & Abbeel
2023](https://arxiv.org/abs/2305.19370)) computes the FFN block by block, fused with
blockwise attention, and reports 32x longer sequences than a vanilla transformer and 2-4x
longer than memory-efficient attention. MsT reports 12-24x longer sequences for
Llama-3/Qwen/Mistral/Gemma-2 on one A100 80 GB with its HF integration (Llama3-8B: 5K
vanilla, 14K with activation recomputation, 60K with MsT), with about 2-5 % lower
throughput. There the LM head is the largest intermediate (32x its input for Llama 3's 128K
vocabulary, against about 7x for the MLP).
[Liger Kernel](https://github.com/linkedin/Liger-Kernel)'s fused linear cross-entropy does
the head half on GPUs and computes its gradients during the forward instead of recomputing.
| Sequence-length warm-up | `bantamtrain/seqwarm.py` (hooks in `bantamtrain/cli/pretrain.py`) |
| Result tables, compute-to-target | `experiments/summarize.py` |

---

## 19. Sequence-length warm-up (experimental)

`bantam pretrain --seq_warmup SPEC` (`bantamtrain/seqwarm.py`; off by default) trains on
short windows first and grows the length to `--seq`. This is sequence-length warm-up
(SLW) from Li, Zhang and He, "The Stability-Efficiency Dilemma" (NeurIPS 2022,
[arXiv:2108.06084](https://arxiv.org/abs/2108.06084)). Composer's
[SeqLengthWarmup](https://docs.mosaicml.com/projects/composer/en/stable/method_cards/seq_length_warmup.html),
[GrowLength](https://arxiv.org/abs/2310.00576) (Jin et al., 2023) and the length
curriculum of [Dataset Decomposition](https://arxiv.org/abs/2405.13226) (Pouransari et al.,
NeurIPS 2024) are variants. [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)
grows the attention window rather than the sequence.

What the prior work reports, and under which conditions: Li et al. (GPT-2 117M/1.5B,
GPT-3 125M, Adam, sequence 1-2K, truncation with a fixed number of sequences per step,
token-matched) train stably at 8x the batch and 4x (GPT-3 125M: 40x) the LR, and reach
the baseline's quality with up to 2.2x fewer tokens (GPT-3 125M: 10x less data at 99% of
the accuracy). At the baseline's own batch and LR the gain is small (GPT-2 117M:
WikiText perplexity 27.01 vs 27.78 at the same tokens). Composer's method card reports about
1.5x faster training to the same loss for GPT-style models; 30% was the longest warm-up
that kept full quality on GPT-2 125M. GrowLength and Dataset Decomposition keep tokens per batch
constant; their wall-clock gains come mostly from cheaper attention at long contexts
(Dataset Decomposition: 8K context, "significant only when the target sequence length is
long enough").

### 19.1 How it works

- **Schedule.** `START:FRAC` ramps the length linearly from START to `--seq` over the
  first FRAC of the FLOP budget (Li et al.'s pacing), rounded down to a multiple of 8 as
  in Li et al. and Composer (`START:FRAC:STEP` for another step). `steps:L:F,...` is a
  staircase. Every length must be a multiple of every `--zoom` level.
- **Tokens per step stay constant.** A step at length `s` trains on `batch·seq/s` rows,
  rounded to the nearest whole row. Li et al. and Composer's default instead keep the
  number of sequences and train on fewer tokens per step. Here the batch grows, as in
  GrowLength and Dataset Decomposition, so the LR schedule (a function of the budget
  fraction) and the tokens per step are those of the run without warm-up.
- **Two ways to form the rows.** `truncate` (default): every row is the next window of
  the shuffled stream cut to its first `s` tokens (`ChunkStream.next(rows, length=s)`),
  so a step at `s = 64` reads 64 places in the corpus instead of 16. `split:` cuts each
  of the step's usual 16 windows into `seq/s` consecutive rows (Composer's
  `truncate=False`), so the run trains on exactly the tokens and targets of the run
  without warm-up, in the same order (a test checks this); only attention stops at the
  row boundaries, like a block-diagonal mask. `s` must then divide `--seq`, so
  `split:64:0.3` is 64 for 10% of the budget and 128 for 20%.
- **FLOPs.** Each step is charged `flops_per_step(rows, s, k)`. Only attention gets
  cheaper; the MLP and the head cost the same per token. At seq 256 a token costs 0.952x
  at `s = 64` and 0.968x at `s = 128`, so a `64:0.3` ramp buys only about 0.7% more
  tokens for the same budget (1.855M vs 1.843M; `split:64:0.3` 1.864M).
- **Evaluation** always scores full `--seq` windows. On resume the length follows from
  the restored budget fraction and the stream position from the checkpoint; `--resume`
  refuses a changed `--seq_warmup`. The run log adds `seq_warmup` (the schedule and its
  breakpoints), `seq_warmup_by_length` (steps, tokens and FLOPs at each length) and a
  `seq` field in `train[]`.

### 19.2 What it costs

`experiments/seqwarm_bench.py` (main config, 4,096 tokens per step, Muon, 1 thread on the
shared machine, 5 interleaved rounds of 4 steps; `results/upgrades04/seqwarm_bench.json`):

| length | rows | charged FLOPs per token | wall-clock per step: median [min, max of round medians] | bytes saved for backward |
|---|---|---|---|---|
| 64 | 64 | 0.952x | 2.087 s [1.995, 2.118], 0.94x | 578.7 MiB |
| 128 | 32 | 0.968x | 2.128 s [2.037, 2.196], 0.96x | 578.7 MiB |
| 256 | 16 | 1.000x | 2.217 s [2.158, 2.282], 1.00x | 578.7 MiB |

Wall-clock follows the FLOPs. At constant tokens per step it saves no memory here: the
saved activations (counted with `saved_tensors_hooks`) do not depend on `s`, because CPU
SDPA keeps O(n) per row, not the n x n scores. The 6.8e13 runs took 944-977 s of
training time against 790-1111 s for the reference runs; those were measured at other
times on the shared machine, so no wall-clock gain is claimed. The exact matmul count
(`model_flops_exact`) of a `64:0.3` run is 7.32e13, against 7.39e13 computed for the
baseline's 450 steps, because full n x n attention shrinks more than the charged causal
half; uncharged Muon
FLOPs grow by 3 steps (0.7%).

### 19.3 Measured

Protocol and compute-to-match as in §1.8 (TinyStories tok4k, 5.8M ZoomGPT, seq 256, batch 16, Muon LR 1.6e-2,
6.8e13 model FLOPs, final loss on the first 2,048 validation windows). One schedule was
chosen before any run: `64:0.3`, Composer's suggested 30% duration with Li et al.'s
GPT-2 1.5B start length. All runs are listed; files in `results/upgrades04/`.

| run | `--seq_warmup` | seeds | final val loss | steps | baseline compute to match |
|---|---|---|---|---|---|
| Muon baseline | off | 3 | 2.737 ± 0.012 | 450 | 1.00x |
| SLW, truncate | `64:0.3` | 3 | **2.707 ± 0.004** (2.7052, 2.7115, 2.7036) | 453 | **1.07x** (1.073, 1.058, 1.077) |
| SLW, split (same tokens as the baseline) | `split:64:0.3` | 1 | 2.706 | 455 | 1.07x |
| `--recipe best` | off | 2 | 2.589 ± 0.006 | 432 | 1.41x |
| `--recipe best` + SLW | `64:0.3` | 2 | **2.572 ± 0.001** (2.5733, 2.5716) | 433 | **1.47x** (1.463, 1.470) |

Per seed against the baseline of the same seed: −0.030 (seed 0), −0.015 (seed 1) and
−0.046 (seed 2, run by the review after the first two) for truncate, −0.030 for split
(seed 0), and −0.012 and −0.022 for the stack against
`--recipe best`. The extra tokens that the cheaper short steps buy (0.7%, split 1.1%)
explain only about 0.003-0.005 of that (the baseline curve gains about 0.45 nats per
e-fold of compute here). The gain is largest early: on the periodic eval (first 256
windows) the truncate runs lead their baselines by 0.15-0.17 nats at 10% of the budget
and by 0.06-0.07 at 30%, where the ramp ends, and keep 0.016-0.045 at the end. Split mode
gives the same final loss as truncate on seed 0, which suggests that the gain does not come
from reading more distinct windows per step but from the short contexts early (one seed). With
`--recipe best` (QK-norm, Zoom k=2 for the first third with batch × 2) the two warm-ups
overlap (k=2 on rows of 64-256 tokens) and the gain is about 0.017 (2 seeds each), a
little smaller than alone but outside the seed spread of either. Alone, all three
warm-up seeds are below all five baseline runs (2.7250-2.7495), and the mean gain of 0.030
is about 2.5x the baseline's seed sd of 0.012 (Welch t = 4.2, 3 vs 3 seeds). The stacked
gain (2 seeds) and the split ablation (1 seed) are closer to the noise.

Not measured: other schedules, start lengths or durations (no sweep was run), longer
contexts (where attention is a larger share and SLW should save more FLOPs), larger
batches or LRs (Li et al.'s main claim), AdamW, and the weather model.
| Random layerwise token dropping | `bantamtrain/tokdrop.py`, `experiments/tokdrop_bench.py`, `experiments/tokdrop_report.py` |

---

## 20. Random layerwise token dropping (`--tokdrop`, experimental)

Off by default. `bantam pretrain --tokdrop KEEP[:END[:GRAIN]]` follows random-LTD
([Yao et al. 2022](https://arxiv.org/abs/2211.11586)), adapted to a RoPE decoder and a
FLOP budget. Code: `bantamtrain/tokdrop.py`, plus a three-line hook in
`ZoomGPT.hidden()`.

**How it works.** In training mode, every block except the first and the last runs
on a random subset of `m` of the `n` positions of each sequence. The subset is drawn
uniformly without replacement, independently per block, per sequence and per step,
and sorted. The kept states are gathered, run through the block with their original
RoPE angles (`cos[idx]`, `sin[idx]`) and scattered back. The dropped positions skip
the block: their residual stream is unchanged, and the kept positions in that block
do not attend to them. The first and last blocks, the head and the loss see every
position, so every token still gets its own prediction and loss.

Causality. Because the subset is sorted, `is_causal=True` over it is causal in the
original order: a kept query attends to the kept keys at or before its own position.
`tests/test_u4tokdrop_model.py` checks that a dropping block equals the full block
under a mask that hides the dropped keys (outputs and gradients, to 1e-6), and that
changing token `t` changes no output before `t` (also under Zoom `k = 2`). The same
perturbation test fails when the kept positions are left unsorted, so it can see a
leak. Which positions are kept does not depend on the data, so routing carries no
information about later tokens. Learned top-k routing (Mixture-of-Depths,
[Raposo et al. 2024](https://arxiv.org/abs/2404.02258)) does: a token's selection
depends on the router scores of later tokens in the sequence, which MoD handles at
sampling time with an auxiliary predictor. That is not implemented here.

**Schedule.** `m = KEEP · n` at the start, rising linearly with the budget fraction to
`n` at `END` (default 0.7), rounded to a multiple of `GRAIN` positions (default 16,
the step size of random-LTD's schedule; at least `min(GRAIN, n)`). From `END` on, and
in every eval, `generate()` and saved model, the network is a plain transformer.
`--tokdrop 0.0625:0.7` is random-LTD's GPT pretraining schedule (128 of 2,048
positions kept at the start, full length after 70% of training). random-LTD needs a
"LayerToken" learning-rate schedule that follows the compute consumed instead of the
step count. Bantam's LR schedule is already a function of the FLOP fraction, so it
needs no change. Under `--zoom` the positions are the merged groups. With `--compile`
each new `m` is a new shape (at most `n / GRAIN` of them).

**FLOP accounting.** Each step is charged `ZoomGPT.flops_per_step` minus what the
dropping blocks skip: a dropping block costs `3·m·(24·d² + 2·m·d)` per sequence
instead of `3·n·(24·d² + 2·n·d)`, attention over `m` keys included. The same change
is applied to `exact=True`, which matches `torch.utils.flop_counter` exactly in the
tests. Gather and scatter move memory and are not charged. At `KEEP = 1/16` a main-config
step (d=256, 6 layers, seq 256, batch 16) is charged 0.479x a full step. The head
(17% of a full step) and the first and last blocks never get cheaper. Muon's
optimizer step costs the same per step and is not charged by default (§1.7). Token
dropping takes about 30% more steps in the same budget, so it gets about 30% more
uncharged optimizer compute. The results below are also given with optimizer FLOPs
counted.

**Per-step cost on this CPU** (`experiments/tokdrop_bench.py`, 1 thread, fwd+bwd of
one main-config step, middle 4 of 6 blocks dropping, no optimizer step). Saved bytes
are the unique non-parameter storages that autograd keeps for backward, which is the
activation memory a step holds at its peak. Wall time is the median of 3 interleaved
rounds of 6 steps on a shared machine. Two invocations are shown.

| kept of 256 | charged FLOPs | saved activation bytes | wall time per step |
|---|---|---|---|
| 256 (full) | 1.00 | 1.00 (557 MiB) | 1.00 (1.94 s) |
| 128 | 0.713 | 0.745 | 0.72 / 0.70 |
| 64 | 0.577 | 0.599 | 0.57 / 0.53 |
| 16 | 0.479 | 0.490 | 0.46 / 0.44 |

Wall time follows the charged FLOPs (0.92-1.01x per charged FLOP): the gather and
scatter cost little on CPU. A Muon step takes 0.25 s (range 0.249-0.255 s, 6 repeats).
Activation memory falls in proportion to the FLOPs, but only early in training. From
`END` on, the peak is that of a normal step, so `--tokdrop` does not lower the peak
memory of a run.

**Measured** (protocol: TinyStories, ZoomGPT d=256, Muon 1.6e-2, 6.8e13 model FLOPs,
1 thread; `results/upgrades04/tokdrop_protocol.json`; compute-to-target as in §1.8):

| run | n | final val loss | baseline FLOPs to match | with optimizer FLOPs | baseline tokens to match / tokens used | steps |
|---|---|---|---|---|---|---|
| Muon baseline | 3 | 2.737 ± 0.012 | 1.00x | 1.00x | 1.00 | 450 |
| `--tokdrop 0.0625:0.7` | 2 | **2.665 ± 0.006** (2.660, 2.669) | **1.17x** (1.19, 1.16) | 1.12x | 0.90 | 584 |
| `--qk_norm 1` (reference, 0.3) | 2 | 2.639 ± 0.003 | 1.24x | 1.24x | 1.24 | 450 |
| `--qk_norm 1 --tokdrop 0.0625:0.7` | 1 | 2.593 | 1.39x | 1.33x | 1.07 | 584 |
| `--recipe best` (reference, 0.3) | 2 | 2.589 ± 0.006 | 1.41x | 1.42x | 1.12 | 432 |
| `--recipe best --tokdrop 0.0625:0.7` | 1 | 2.587 | 1.42x | 1.38x | 0.88 | 529 |

"With optimizer FLOPs" adds 3.03e10 FLOPs (one Muon step) per step to both the run and
the baseline curve. The baseline logs predate `opt_flops`, so their steps are used.

Alone, `--tokdrop 0.0625:0.7` beat the baseline by 0.072 on both seeds, about six
baseline standard deviations. The plain baseline needs 1.17x the model FLOPs to reach
the same loss, or 1.12x with optimizer FLOPs counted. That is slightly more than Zoom
alone gives (k=2 for 50%, batch × 2: 2.685 ± 0.004, n=3, 1.12x). The gain comes from
cheaper steps, not from better use of each token. In the same budget the run reads 1.30x the
tokens (2.39M vs 1.84M) in 1.30x the steps, and the baseline reaches the same loss
with 0.90x of those tokens. The periodic eval curve (first 256 windows, both seeds
averaged) is 0.22 nats ahead of the baseline at 30% of the budget. The gap narrows to
0.07 at the end, after the ramp reaches full length at 70%. random-LTD reports equal
quality with a third fewer layer-tokens for GPT-3 350M and 1.3B on 300B tokens. That
comparison holds the data fixed, whereas this one holds the FLOPs fixed.

It did not add to Zoom. With `--recipe best` (QK-norm, `--zoom 2:0.33,1:0.67
--batch_scale 2`) it ended at 2.587 against 2.589 ± 0.006 for the recipe alone (1
seed, inside the noise). With optimizer FLOPs counted it is slightly behind (1.38x vs
1.42x), because it took 529 steps instead of 432. Zoom and token dropping both make
the early part of training cheaper by running the blocks on fewer positions, so they
compete for the same saving. With QK-norm and no Zoom it did help: 2.593 against
2.639 ± 0.003 for `--qk_norm 1` alone (1 seed), close to the recipe's 2.589. Token
dropping can therefore take Zoom's place next to QK-norm, but the two do not add up.
With optimizer FLOPs counted, QK-norm plus token dropping is behind the recipe (1.33x
vs 1.42x), again because of the extra steps.

Wall-clock: the two `--tokdrop` runs took 1,016 and 1,017 s of train time. The
baselines took 790-1,067 s at other times on the same shared machine, so no
wall-clock claim is made. From the per-step timings above, equal model FLOPs take
about equal forward and backward time, and each extra Muon step adds about 0.25 s
(134 extra steps, about 34 s). On that estimate the baseline would need about 1.1x
the wall-clock time to reach the same loss on this CPU. This was not measured end to
end.

Commands (`results/upgrades04/tokdrop_ltd_*.json`, `tokdrop.md`):

```bash
bantam pretrain --data DATA/tok4k --budget 6.8e13 --zoom 1 --optim muon --lr 1.6e-2 \
    --tokdrop 0.0625:0.7 --threads 1 --name tokdrop_ltd_s0      # and --seed 1 (_s1)
bantam pretrain --data DATA/tok4k --budget 6.8e13 --zoom 1 --optim muon --lr 1.6e-2 \
    --qk_norm 1 --tokdrop 0.0625:0.7 --threads 1 --name tokdrop_ltd_qk_s0
bantam pretrain --data DATA/tok4k --budget 6.8e13 --recipe best --tokdrop 0.0625:0.7 \
    --threads 1 --name tokdrop_ltd_best_s0
python3 experiments/tokdrop_report.py --out results/upgrades04/tokdrop_protocol.json
```

**Not measured or not done.** Learned (MoD-style) routing; other keep fractions or
ramp ends (one setting was run, the one from the paper); second seeds of the two
stacked runs; models above 5.8M parameters, longer contexts, GPUs, and `--compile`.

---

## 21. Progressive depth growth (experimental)

`bantam pretrain --grow 3:0.25,6:0.75` trains only blocks 0-2 for the first 25% of
the FLOP budget, then copies them into blocks 3-5 and trains all six for the rest.
A 3-block step costs fewer FLOPs, so the same budget buys more steps and tokens.
This is model stacking: G_stack of [Du et al. 2024](https://arxiv.org/abs/2405.15319)
and the progressive stacking of [Gong et al. 2019](https://proceedings.mlr.press/v97/gong19a.html).
It is off by default. The code is `bantamtrain/grow.py`, a `depth` attribute on
`ZoomGPT` and a few lines in `cli/pretrain.py`.

### 21.1 How it works

- **One model, a running depth.** The model is built at full depth from the start.
  `ZoomGPT.depth` is how many blocks `forward()` and `generate()` run, and
  `flops_per_step` charges that many blocks. The idle blocks get no gradient, so
  neither Muon nor AdamW touches them: no optimizer state, no weight decay. The
  optimizer and the checkpoints therefore never change shape. All blocks are
  initialized as for the full model (output projections at std 0.02/sqrt(2·6)),
  also while only three of them run.
- **The growth step.** At the first step whose budget fraction reaches the next
  stage, block `j` is overwritten with a copy of block `map[j]`. The map repeats
  the trained stack end to end: 3 → 6 gives `0 1 2 0 1 2`. When the new depth is
  not a multiple of the old one, the top blocks are repeated once more (4 → 6
  gives `0 1 2 3 2 3`), because Du et al. found stacking the top or middle of the
  small model better than stacking its bottom. Du et al. also found the whole
  stack repeated better than interpolation (each block repeated next to itself,
  `0 0 1 1 2 2`), so interpolation is not offered.
- **Weights of the new blocks** (`--grow_init`). `copy` (default) uses exact
  copies. The grown model is then a different function, and the loss jumps at the
  growth step (below). `zero` also zeroes each new block's attention and MLP
  output projections (`proj`, `fc_out`). Each new block then adds nothing to the
  residual stream, so the grown model computes exactly what the shallow one did
  (tested bit for bit). This is `copying_zeroL` in
  [Bu 2025](https://arxiv.org/abs/2511.04981), the one study here that also uses
  Muon. Du et al. and Gong et al. found that strict function preservation is not
  needed. Gong et al.'s zero-output variant, with random rather than copied
  weights, trained much more slowly than stacking.
- **Optimizer state** (`--grow_state`). `keep` (default): the old parameters
  keep their Muon momentum and Adam moments; the new ones start empty. This is
  what MSG does ([Yao et al. 2023](https://arxiv.org/abs/2305.02869)). `copy`
  gives each new parameter a deep copy of its source's state. `reset` clears all
  state, as Gong et al. do and as the G_stack code does (it starts a new
  optimizer). Bu 2025 compared all three with Muon and found similar final losses,
  with copying a little less stable. A fresh Muon momentum is harmless: the update
  is orthogonalized, so its size does not depend on the momentum's.
- **Learning rate.** The schedule is a function of the budget fraction, so it
  just continues across the growth step. Gong et al. keep the schedule; Bu 2025
  uses the same hyperparameters before and after. MSG resets the LR to its peak at
  growth (BERT), and the G_stack code restarts warm-up and cosine (it starts a new
  run). A restart was not tried here; for Zoom stages it measured worse
  (`--lr_restart`, §1.5).
- **Evals and logs.** Periodic evals run at the current depth, and each eval
  entry records `depth`. The final eval always runs at full depth, because the
  last stage is the full model. `log["grow"]["events"]` records each growth step:
  the eval-subset loss right before it and right after it (no update in between),
  the train losses of the 25 steps before and the 50 after, and the eval-subset
  loss 50 steps later.
- **Resume.** The checkpoint's progress record stores the depth. Resume is
  bit-exact from a checkpoint written before or after the growth step (tested:
  losses, evals, growth log and FLOP counters match an uninterrupted run).
- **DDP.** Runs with `--grow` set `find_unused_parameters`, because the idle
  blocks have no gradient. The ranks grow identically (tested with 2 gloo ranks).
- **Caveat.** A `--save_every_eval` file written during the shallow phase holds
  the idle blocks at their initial values. The eval entry's `depth` says how many
  blocks to run.

### 21.2 What it costs

- **FLOPs.** On the main config a 3-block step costs 0.585x a 6-block step
  (8.86e10 vs 1.51e11 FLOPs). It is not 0.5x because the tied head (17% of a
  6-block step) runs at every depth. With 25% of the budget at depth 3, the run
  takes 1.18x the steps and tokens of the baseline (529 vs 450 steps).
- **Optimizer FLOPs** (not charged by default, §1.7). Muon on 3 blocks is half
  the Newton-Schulz work. The `--grow 3:0.25,6:0.75` runs log 1.31e13 optimizer
  FLOPs, against 450 × 3.03e10 = 1.37e13 for a baseline. So they get slightly
  less uncharged compute than the baseline, not more.
- **Memory.** Nothing is saved: all six blocks are allocated from the start.
  Only the idle blocks' optimizer state waits until the growth step. This is a
  speed technique, not a memory one.
- **Wall time** (1 thread, shared machine). In the two `--grow 3:0.25,6:0.75`
  runs, 3-block steps took 1.24 s and 6-block steps 2.14-2.15 s (sd ≤ 0.05 s over
  25-step windows), a ratio of 0.58 that tracks the FLOP ratio. Run totals are in
  §21.3.

### 21.3 Measured

Protocol of §1 (TinyStories, 5.8M parameters, Muon, 6.8e13 model FLOPs, final loss
on the first 2,048 validation windows). The growth setting was chosen from the
literature before any run (G_stack's 2x factor; growth early, as Bu 2025
recommends for short runs, and well before half the budget, past which Bu finds
that runs with a cosine schedule no longer catch up), and not tuned. Files:
`results/upgrades04/grow*.json` (run logs, and `grow.json` with commands, versions
and the compute-to-target), table `results/upgrades04/grow.md`, made by
`experiments/grow_summary.py`.

| run | n | final val loss | vs the same recipe without `--grow` | compute to match the plain baseline |
|---|---|---|---|---|
| plain Muon baseline | 3 | 2.737 ± 0.012 | | 1.00x |
| `--grow 3:0.25,6:0.75` | 2 | **2.664 ± 0.010** (2.657, 2.671) | −0.073 | **1.18x** (1.19x, 1.16x) |
| `--recipe best` (§1.5) | 2 | 2.589 ± 0.006 | | 1.41x |
| `--recipe best --grow 3:0.25,6:0.75` | 2 | **2.551 ± 0.007** (2.556, 2.546) | −0.038 | **1.55x** (1.53x, 1.57x) |
| `--recipe best --grow 3:0.25,6:0.75 --seq_warmup 64:0.3` | 2 | 2.546 ± 0.003 (2.544, 2.548) | −0.027 (against `--recipe best --seq_warmup 64:0.3`, 2.572) | 1.58x (1.58x, 1.57x) |

Both seeds of both `--grow` settings beat their reference by more than the noise level
(0.015 for one seed). Growth alone gained about as much as giving the baseline 18%
more compute, and it took 18% more steps and tokens (529 vs 450 steps, 2.17M vs
1.84M tokens) for the same FLOPs. It also stacked with the best recipe (Zoom +
QK-norm): −0.030 and −0.047 against the two seeds of `--recipe best`, which it
moves from 1.41x to 1.55x. `--recipe best` itself is unchanged (it does not set
`--grow`).

The last row adds the sequence-length warm-up of §19 to growth on the recipe
(`results/upgrades04/combo_best_grow_seqwarm_s*.json`). It is 0.005 below the row
above it, inside that row's seed spread: the warm-up, worth 0.017 on the recipe by
itself (2.572 against 2.589), adds no measurable gain once depth growth is used.

The growth step of `--grow 3:0.25,6:0.75` (eval-subset losses: the first 256
validation windows, which read lower than the final 2,048-window loss):

| | seed 0 | seed 1 |
|---|---|---|
| eval loss of the 3-block model right before growth (step 192, 25% of the budget) | 3.051 | 3.069 |
| right after growth, before any update | 3.300 (+0.25) | 3.288 (+0.22) |
| 50 steps later (step 242, 36% of the budget) | 2.918 | 2.941 |
| baseline at 20% / 30% of the budget (mean of 2 runs per seed) | 3.440 / 3.208 | 3.433 / 3.208 |
| train loss: mean of the last 10 steps before / the first step after / mean of the first 10 after | 3.313 / 3.571 / 3.362 | 3.292 / 3.420 / 3.336 |

So the copied model loses about a quarter of a nat at the growth step, but it is
still no worse than the baseline at the same compute, and by the next eval, 23
steps later, it is below its pre-growth loss (3.011 and 3.007). From there on the
grown run's eval curve stays below the baseline's at every eval point, but the gap
shrinks over training: −0.20 at 30% of the budget, −0.12 to −0.16 at 50%, −0.06
to −0.08 at the end (seeds 0 and 1). With `--recipe best` the eval runs at k=1
while training still merges pairs (k=2) at the growth step. There the eval loss
jumps more (3.92 → 4.37 for seed 0), while the k=2 train loss barely moves (3.77
before, 3.82 on the first step after, 3.78 over the first 10).

Wall time follows the FLOPs: the `--recipe best --grow` runs trained for
1034-1035 s, against 1082-1111 s for `--recipe best`; the plain `--grow` runs
958-962 s, against 790-1067 s for the baselines (one thread, shared machine).

`--grow_init zero` and `--grow_state copy|reset` are implemented and tested
but have no full run.

### 21.4 Limits

- One model size, one dataset, one budget, CPU only. Du et al. and Gong et al.
  report their gains at 100M-7B parameters and with far longer training. This
  run is very short (about 2M tokens for a 5.8M-parameter model), and a shallow
  model is relatively strong at small compute. The gain may shrink or vanish at
  larger budgets.
- The growth point (25%) and factor (2x) were chosen from the literature, not
  tuned. Du et al.'s growth-timing formula, `log10(d) = 0.88·log10(N) +
  163.27/log10(C) − 5.74`, was fitted at 410M-7B parameters and does not apply
  here: for N = 5.8M and C = 6.8e13 it gives d ≈ 1e12 tokens, against 2.2M
  tokens for the whole run.

---

## 22. Compressing large models (`bantam quantize`, `fit`, `models`, `eval`; experimental)

Sections 5 and 6 quantize a frozen base to 4 or 8 bits by rounding. This section is
about going further on models that are too large for the machine: fewer bits with less
damage, without ever holding the float model, and running a mixture-of-experts model
whose experts do not fit in memory. Everything is post-training: no access to the
model's training data or optimizer is needed.

What is measured and what is not, in one place: the quality numbers (22.6) are from
135M to 1.3B-parameter models on a 4-core CPU. For the released models with hundreds of
billions of parameters, three things were checked on the real files, none of which
needs the weights on this machine: the parameter counts (from the checkpoint headers),
the readers of their weight formats (on single tensors fetched by ranged requests), and
that Bantam's loader maps every stored tensor to a parameter of the architecture
(22.8). None of those models has been compressed or run here.

### 22.1 The low-bit formats: `c4`, `c3`, `c2`

`bantamtrain.qweights` gains three formats next to int8, int4 and NF4. A weight matrix
is stored as

    W[r, j] = cb[code[r, j]] * s[r, j // block]

- `code`: 4, 3 or 2 bits per weight, bit-packed per row (`pack_codes`: 8 three-bit
  codes in 3 bytes, 4 two-bit codes in 1 byte);
- `cb`: a codebook of 16, 8 or 4 levels **per tensor**, stored with it. It starts as
  the Lloyd-Max levels of a unit Gaussian and can be fitted to the tensor;
- `s`: one fp16 scale per row and per `block` consecutive input columns (128 by
  default), chosen to minimize the squared error of its block, not as the block's
  largest weight.

At block 128 that is 4.125, 3.125 and 2.125 bits per weight. NF4 and int4 use blocks of
64 and cost 4.25. The layers are ordinary `QLinear` modules, so a model in these formats
fine-tunes with LoRA (`bantam finetune`), runs in `bantam chat`, and its frozen codes
cost the same memory in training as in inference (section 5).

An optional low-rank correction, `W = cb[code] * s + A B`, can be stored with a layer
(`set_lowrank`); `A` and `B` are fp16.

### 22.2 Calibrated quantization

Rounding each weight to its nearest level ignores which weights matter. `bantam
quantize` follows GPTQ (Frantar et al. 2022): it runs calibration text through the
model, records for every linear layer the second moments `H = sum x x^T` of its inputs
(`compress.gptq.Hessian`), and quantizes the columns of `W` one at a time; after each
column, the columns not yet quantized are shifted to cancel the output error it caused,
using the Cholesky factor of `H^-1`. Four details matter at 3 bits and below, and each
is measured in section 22.6:

1. **Fitted codebook.** The levels of each tensor are fitted with Lloyd's algorithm on
   its scale-normalized weights, weighted by the input energy of each column
   (`fit_codebook`).
2. **Error-weighted scales.** A block's scale minimizes the error of its weights
   weighted by how much each column's error costs (the Hessian diagonal, or `1/U_jj^2`
   inside GPTQ), not the plain squared error.
3. **Column order.** `--order act` (the default of the command) quantizes the columns
   in order of decreasing input energy, GPTQ's `act_order`: the most important columns
   go first, while the most columns are left to absorb their error. The block scales
   are then fixed beforehand, because a storage block is no longer a contiguous run of
   the processing order.
4. **Sequential blocks.** Blocks are processed in order and each block is calibrated on
   the outputs of the already-quantized blocks before it, so later layers compensate
   for earlier errors instead of adding to them.

`--method aware` keeps 1 and 2 but skips the error feedback; `--method rtn` uses no
calibration data at all.

**Linear layers that are not plain products.** Some architectures subclass `nn.Linear`
and give it a forward of its own. DeepSeek-V4's output projection is one
(`DeepseekV4GroupedLinear`): its weight is `g` stacked blocks and block `i` is applied to
the `i`-th group of attention heads only. Such a layer is quantized in place and keeps
its forward (`qweights._quantize_subclass`); a grouped one is calibrated with one
Hessian per row group (`pipeline.GroupedHessian`), since rows of group `i` never see the
other groups' inputs. LoRA and the recovery step, which assume `y = x W^T`, leave these
layers alone (`qweights.plain_forward`).

### 22.3 Quality recovery

Two optional steps run per block after its codes are chosen. Neither needs more than
one block in memory.

- **Low-rank correction** (`--rank r`). The residual `W - Wq` is approximated by the
  rank-`r` matrix that minimizes the output error on the calibration inputs: with
  `H = L L^T`, the top singular triplets of `(W - Wq) L`, mapped back through `L^-1`
  (the closed form of QERA, Zhang et al. 2024). It costs `16 r (in + out) / (in * out)`
  extra bits per weight.
- **Block-wise distillation** (`--recover steps`). The codes stay fixed; the scales,
  the codebook levels and the low-rank factors are trained with Adam so that the
  quantized block, fed the quantized prefix's activations, reproduces the float block's
  output on the float prefix's activations (BRECQ, Li et al. 2021; EfficientQAT's
  Block-AP, Chen et al. 2024). It adds nothing to the stored size. A result that does
  not lower the block's error on the calibration set is discarded. The error is the
  mean squared error of the block's output; `--recover_loss token` uses every
  position's squared error over its own squared norm instead, which made no difference
  where it was measured (22.6).

A compressed directory is also a base model for `bantam finetune`: LoRA adapters trained
on the low-bit base are a third way to recover quality, on your own data.

### 22.4 One block in memory

`compress.store.stream_compress` builds the model's skeleton with every parameter on
PyTorch's `meta` device, loads everything outside the decoder blocks, and then, for
each block: reads its tensors from the source safetensors (through transformers' own
key-conversion rules, `get_model_conversion_mapping`, so every model family loads as
`from_pretrained` would load it), calibrates and quantizes it, writes one shard, and
releases it. Peak memory is one float block, its Hessians and the calibration
activations, whatever the model's size. `load_compressed` builds the same skeleton and
assigns the stored tensors: its peak is the compressed size.

**The skeleton costs nothing.** A parameter is normally created as a real tensor and
moved afterwards; the 3-D experts tensor of one DeepSeek-V4-Flash layer is then a single
16 GiB allocation, which a 16 GB machine refuses although no page of it would be
touched. Inside `qweights._params_on_meta` the tensor factories therefore put anything
of 64 MiB or more straight on the meta device. Measured on the 16 GB sandbox: the
skeletons of DeepSeek-V3 (671.0B parameters), DeepSeek-V4-Flash (284.3B) and
DeepSeek-V4-Pro (1,573B) each build in one to two seconds with 0.36 GiB of memory.

**Sources read without downloading** (`--remote 1`). `compress.remote.RemoteCheckpoint`
reads a hub repository's safetensors headers and then single tensors by HTTP range
requests; `prefetch` merges the ranges of the tensors a block needs into few requests.
With `--remote 1` the shards never touch the local disk: only the tensors of the block
being quantized are ever on the machine. The result is identical to quantizing the
downloaded files (tested, and measured on a real model in 22.6).

**Release formats.** Large models are often released already quantized. The source
reader decodes these on the fly, so they can be re-quantized to fewer bits, paged, or
fine-tuned like float checkpoints:

| format | stored as | models | check on real tensors |
|---|---|---|---|
| float | F32, F16, BF16 | most | |
| block-scaled FP8 | `weight` F8_E4M3 + `weight_scale_inv` F32, one scale per 128 x 128 block | DeepSeek-V3, R1, V3.2, Kimi K2, MiniMax-M2, GLM-5.3 | equals PyTorch's float8 conversion for all 256 codes; one DeepSeek-V3 expert |
| FP8 with E8M0 scales | `weight` F8_E4M3 + `scale` F8_E8M0 (a power of two per block) | DeepSeek-V4 (trunk) | 3 tensors of V4-Flash, bit-identical to transformers' `Fp8Dequantize` |
| packed FP4 | `weight` I8 (two E2M1 codes per byte) + `scale` F8_E8M0 per 32 weights | DeepSeek-V4 (routed experts) | 3 experts of V4-Flash, bit-identical to `Fp8Dequantize`; exact re-encoding |
| MXFP4, compressed-tensors | `weight_packed` U8 + `weight_scale` U8 | Kimi K3 (routed experts) | 6 experts of Kimi K3, exact re-encoding |
| MXFP4, stacked | `*_blocks` (E, out, in/32, 16) + `*_scales` | gpt-oss | 3 expert slices of gpt-oss-20b, bit-identical to transformers' `convert_moe_packed_tensors` |
| int4 pack-quantized | `weight_packed` I32 (eight 4-bit codes per word) + `weight_scale` + `weight_shape` | Kimi-K2-Thinking, llm-compressor W4A16 models | 3 experts of Kimi-K2-Thinking: decoded shape equals the stored one, every group's largest weight is exactly 7 scales |
| int8 int-quantized | `weight` I8 + `weight_scale` (+ zero point) | llm-compressor W8A8 models | synthetic only |

(`compress.fp8`, `compress.mxfp4`, `compress.packq`; the probes are
`results/compress/probe_*.json` and `k3_probe.json`.) A format that is not in the table
makes a model "plan only" in `bantam models`.

### 22.5 Mixture-of-experts models

A mixture-of-experts layer sends each token to `top_k` of its `E` experts. transformers
stores the experts of nearly every MoE family in one layout (two 3-D parameters,
`gate_up_proj` (E, 2I, H) and `down_proj` (E, H, I), in an `...Experts` module called as
`experts(hidden, indices, weights)`), and `compress.moe` works on that layout. gpt-oss
differs (transposed matrices applied as `x @ W`, a bias per expert, its own gate
function) and has its own adapter (`moe.LAYOUTS`).

- **Calibration per expert.** Each expert is quantized against the tokens that were
  actually routed to it. With few routed tokens its Hessian is shrunk toward the
  layer's shared one (all tokens); an expert no calibration token reached is rounded
  with fitted scales. `--expert_stats shared` keeps one Hessian per layer and
  per-expert diagonals. An expert that receives fewer tokens than its input width has
  an underdetermined fit: a layer of `E` experts with `top_k` active needs about
  `E / top_k` times the calibration text of a dense layer of the same width. The manifest
  records the tokens each expert received, and the command says when experts fell short
  (`store.expert_calibration`).
- **One expert at a time** (`--lazy_experts`, automatic above 1 GiB of experts per
  block). "One block in memory" is not enough for the largest models: one block of
  DeepSeek-V3 holds 256 experts, 11.3B parameters, 45 GB as float32, and one of Kimi
  K3 holds 29.6B. `moe.LazyExperts` stands in for the experts module while its block is
  compressed. The block's other layers are calibrated and quantized first (the routed
  experts' output only goes to the residual stream, so no layer of the block reads it);
  the block is then run once more to record what each expert receives; and the experts
  are read from the source, quantized and written **one by one**
  (`quantize_lazy_experts`), with the same statistics as the in-memory path (a Hessian
  per expert, shrunk toward the layer's). Reading one expert applies the family's own
  conversion rules to that expert's tensors (`_Source.expert_fetcher`; for every tested
  MoE family the result equals the slice `from_pretrained` builds). The peak is one
  expert, its two Hessians and the calibration activations; the experts' codes go to
  their own shards (`block_00012.x0003.safetensors`). The stored tensors are identical
  to the in-memory path's, all of them, when every expert is well calibrated (tested);
  22.6 shows what underdetermined experts do to that. `--recover` needs a block's float
  output and cannot be combined with it.
- **Paging.** `load_compressed(dir, expert_budget=bytes)` (or `--expert_budget_gb` of
  `bantam chat`, `eval` and `finetune`) keeps at most that many bytes of routed experts
  in memory. An expert's codes are read from the directory when a token is routed to it
  and the least recently used experts of the same layer are dropped (`moe.Pager`). The
  outputs are bit-identical to the fully loaded model; only the speed changes. The
  pager counts hits, misses and bytes read.
- **Cache-aware routing** (`--cache_bias b`, off by default). Experts already in memory
  get `b` added to their router logit for the top-k choice only; the mixing weights of
  the chosen experts follow the router's own rule. This changes the model's outputs:
  it trades quality for fewer reads (Skliar et al. 2024).
- **Fine-tuning.** `--lora_targets all-linear` adapts the trunk and leaves the routed
  experts alone, as it does on the float model, whose experts are 3-D parameters and not
  linear modules; `--lora_targets gate_up,down` adapts them (not with paging: an adapter
  needs its expert in memory).

`bantam fit` (22.7) estimates what such a model needs on a given GPU.

### 22.6 Measured

All on the 4-core, 16 GB CPU sandbox. Result files: `results/compress/`.

**Quality after quantization.** Protocol of the GPTQ and AWQ papers
(`experiments/compress_eval.py`): only the linear layers inside the decoder blocks are
quantized; calibration on 64 windows of 512 tokens of the WikiText-2 train split;
perplexity on the test split in non-overlapping windows of 512 tokens (40,880 tokens
for SmolLM2-135M, 20,440 for Qwen2.5-0.5B). One seed.

| format | bits per quantized weight | SmolLM2-135M | Qwen2.5-0.5B |
|---|---|---|---|
| float | 16 | 20.49 | 16.52 |
| NF4, round to nearest (Bantam 0.3) | 4.25 | 25.43 | 18.63 |
| `bantam quantize --bits 4` | 4.16 / 4.13 | 22.04 | 17.45 |
| ... with `--recover 60` | 4.16 | 21.60 | |
| `bantam quantize --bits 3` | 3.16 / 3.13 | 28.08 | 21.40 |
| ... with `--recover 60` | 3.16 | 26.86 | |
| `bantam quantize --bits 2` | 2.16 / 2.13 | 117.4 | 99.57 |

At 4 bits the calibrated format loses about a third of what round-to-nearest NF4 loses
on SmolLM2-135M (+1.55 against +4.94 perplexity) and under half on Qwen2.5-0.5B (+0.93
against +2.11), with slightly fewer bits. At 3 bits the loss is 30 to 37 % in
perplexity; at 2 bits both models are unusable.

What each ingredient of 22.2 and 22.3 is worth, at 3 bits on SmolLM2-135M with a
shorter protocol (32 windows of 256 calibration tokens, 10,220 test tokens; float
24.11, NF4 30.09; `smollm2_135m_ablation.json`):

| variant | bits per weight | perplexity |
|---|---|---|
| error-weighted scales, no error feedback (`--method aware`) | 3.16 | 59.70 |
| GPTQ with the Gaussian codebook (`--fit_codebook 0`) | 3.16 | 49.77 |
| GPTQ with a codebook fitted per tensor | 3.16 | 38.08 |
| ... with scales per 64 weights (`--block 64`) | 3.25 | 36.42 |
| ... with columns ordered by input energy (`--order act`) | 3.16 | 34.37 |
| ... with block-wise recovery, 60 steps (`--recover 60`) | 3.16 | 33.62 |
| ... with both | 3.16 | 33.68 |
| ... with a rank-8 correction (`--rank 8`) | 3.53 | 34.24 |

The fitted codebook and the column order are the two large steps. Recovery and the
column order bring the same gain and do not add up.

Block-wise recovery at the full protocol (SmolLM2-135M, float 20.49;
`smollm2_135m.json`, one seed):

| | 4 bits | 3 bits |
|---|---|---|
| GPTQ, fitted codebook, `--order act` | 22.04 | 28.08 |
| ... with `--recover 60` | 21.60 | 26.86 |
| ... with `--recover 60 --recover_loss token` |  | 26.88 |

Here recovery is worth more than in the shorter ablation above: it closes 16 % of the
gap to the float model at 3 bits and 29 % at 4 bits, at no cost in size.

`--recover_loss token` counts every position's squared error over its own squared norm
instead. The reason to try it (`experiments/first_position.py`,
`first_position_smollm2_135m.json`): from its 12th block on, this model carries a vector
about 150 times larger than the others in the residual of a window's first position.
After block 12, 8 positions of 4,096 hold 98 % of the squared norm of the block's output
and, in the 3-bit model, 81 % of its squared error (49 % after block 22). The token loss
gives the same perplexity at 3 bits (26.88 against 26.86). The first position's relative
error is 7.0 % after every block from 12 to 27: it is made once, in block 12, and
carried along the residual stream, so for the later blocks it is a constant in either
loss. Giving block 12 four bits instead of three (3.19 bits per weight overall) moves
the perplexity from 28.08 to 27.94, less than its proportional share of the way to the
4-bit model (22.04): that block is not a special case for the bit allocation either. The
mean squared error stays the default. (The large vector is also why the relative error
of a block's output in the log of `bantam quantize` falls from 0.03 to about 0.001 at
that block: the denominator grows.)

**Expert paging.** `ibm-granite/granite-3.1-1b-a400m-base` (1.3B parameters; 24 layers of 32 experts, 8 per
token) was quantized to 4 bits with one decoder block in memory (4.126 bits per
quantized weight, 717 MB on disk) and then scored one token at a time with the KV cache
over 4 passages of 128 WikiText-2 test tokens, so the pager sees the access pattern of
generation (`experiments/moe_paging.py`, `moe_paging.json`). On those 508 tokens the
float model's perplexity is 10.13 and the 4-bit model's 11.83 (a larger gap than on the
dense models above: the 4,096 calibration tokens are shared among 32 experts per layer,
so most experts got fewer tokens than their input width; and 508 tokens is a short
text). One expert is 0.81 MB of codes; a token uses 192 of the 768.

| share of each layer's experts the cache holds | hit rate | read per token | perplexity | hit rate if routing were uniform / Zipf (the planner's two cases) |
|---|---|---|---|---|
| 100 % | 99.2 % | 1.3 MB | 11.829 | 100 % / 100 % |
| 50 % | 69.8 % | 47.0 MB | 11.829 | 50 % / 83 % |
| 25 % | 48.2 % | 80.7 MB | 11.829 | 25 % / 67 % |
| 12.5 % | 23.5 % | 119.2 MB | 11.829 | 12.5 % / 51 % |

Cache-aware routing at the 25 % cache (`--cache_bias`: resident experts get a bonus on
their router logit; this changes the outputs):

| bias | hit rate | read per token | perplexity |
|---|---|---|---|
| 0 | 48.2 % | 80.7 MB | 11.829 |
| 0.5 | 59.9 % | 62.5 MB | 12.107 |
| 1 | 70.5 % | 46.0 MB | 13.390 |
| 2 | 92.2 % | 12.1 MB | 87.514 |

The perplexity is the same in every row of the first table: paging does not change the
outputs. The hit rates are those of a least-recently-used cache per layer. They lie
between the two cases `bantam fit` reports for a paged model (routing spread evenly: the
hit rate equals the cached share; Zipf-distributed popularity with the most popular
experts cached), nearer the first as the cache gets small. That is the only check of the
planner's bracket this project has: one small model, one text. The router bias trades
reads for quality, and not cheaply: a bias of 0.5 cuts the bytes read by 23 % for 2 %
more perplexity; a bias of 1 cuts the bytes read by 43 % for 13 % more perplexity; a
bias of 2 breaks the model (perplexity 88).

**One expert at a time, read from the hub.** The same 1.3B-parameter model, quantized to 4 bits twice with the same calibration text
(16 windows of 256 tokens), each run in its own process (`experiments/lazy_remote.py`,
`lazy_remote.json`): once from the downloaded files with each block's experts held
whole, and once with `--remote 1 --lazy_experts on`, reading the hub by ranged requests
and handling one expert at a time.

| run | time | peak RSS | read from the hub | size on disk | perplexity |
|---|---|---|---|---|---|
| local files, a block's experts held whole | 20 min | 2.55 GiB | - | 717.1 MB | 12.64 |
| read from the hub by ranged requests, one expert at a time | 46 min | 1.97 GiB | 2.67 GB in 1,563 requests | 717.1 MB | 12.58 |

The remote run read 2.67 GB, which is the checkpoint's size: every byte once, and no
shard was written to disk. Its peak memory is 22 % lower even on this model, whose
blocks hold only 0.2 GiB of experts each; the difference that matters is on models whose
single block does not fit (22.5). It took 2.3 times as long (46 against 20 minutes):
1,563 requests, most of them for one expert's two matrices.

The two results are the same size and not the same bytes, and the reason is the
calibration, not the path. The first block's codes are identical. In the second block
the attention projections differ in 0.1 % of their code bytes and the experts in 27 %:
with 16 windows of 256 tokens, 440 of the 768 experts received fewer tokens than their
input width (1,024; the median expert got 934), so their least-squares problem is
underdetermined and a difference in the last bits of the input picks another, equally
good solution. From the third block on the inputs differ by that much and about a third
of all code bytes differ (33 % and 36 % in block 13). The perplexities are within 0.5 %
of each other (12.64 and 12.58 on 4,080 WikiText-2 test tokens). On models where every
expert gets more tokens than its width, the two paths give identical files (tested on
tiny models). `bantam quantize` now reports how many experts were underdetermined and
how much more calibration text would fix it.

**Kimi K3's released experts.** `experiments/k3_probe.py` fetched 18 matrices of 6 routed experts (layers 2, 46 and 90;
105 MB) by ranged requests (`k3_probe.json`). Decoding them and encoding the result
again gives back the stored bytes exactly, for all of them. Their weights have a
standard deviation of 0.025; 11.6 % are zero. The 4-bit codes carry 3.76 bits of entropy
each and the 8-bit scales 0.66, so an entropy coder could store the experts losslessly
at about 3.78 bits per weight instead of 4.25 (zstd -19 reaches 3.77 bits per code): 11
% less disk, nothing less in memory. Re-encoding them into Bantam's formats without
calibration data changes the weights, relative to their norm, by 4.9 % at 4.125 bits,
16.5 % at 3.125 and 34.6 % at 2.125. What that does to the model's outputs cannot be
measured without running the model.

### 22.7 What fits on one GPU: `bantam fit`

`compress.plan.describe` counts a checkpoint's parameters exactly from its safetensors
headers. For a hub repository it reads only those headers, with range requests
(`compress.remote.RemoteCheckpoint`), so a multi-terabyte model is counted in a minute or
two from any machine. Tensors of routed experts (`...experts.<n>...`, or the stacked 3-D
layout) are separated from the trunk that every token uses; packed tensors are counted
as the weights they encode (two per byte of FP4, eight per int32 word of int4), scales
and integer index tables as none. Modules a decoder does not run are counted in the
total and set apart: DeepSeek's checkpoints ship their multi-token-prediction module
(`mtp.0.*` in V4; layer 61 of the 61-layer V3). With that, DeepSeek-V3 comes out at
684.5B stored parameters, 671.0B in the model and 37.6B used per token, which are the
figures DeepSeek publishes (685B, 671B, 37B).

Tensor names do not always show which weights are routed experts (Granite-MoE's
checkpoints use an older naming), and a checkpoint may hold tensors the architecture
ignores. Where the model has a transformers class, `bantam fit --check 1` and the
catalog therefore take the split from the class itself (`store.expert_split`,
`plan.refine`). With it the per-token counts match the sizes in the models' names:
0.43B for Granite-3.1-1B-A400M, 47.9B for ERNIE-4.5-300B-A47B, 56.1B for
Nemotron-3-Ultra-550B-A55B.

`plan` then does arithmetic. For a dense model: its size at a given width against the
VRAM budget. For a mixture-of-experts model: the trunk's size, the size of one expert,
how many expert uses one token makes (`top_k` times the number of MoE layers), what
fraction of the experts a GPU cache and a RAM cache hold, and the token rate that
paging alone would allow. The last number needs the cache hit rate, which depends on
how the model routes and cannot be read off a checkpoint. `plan` therefore reports two
cases: routing spread evenly over the experts (the worst case for a cache: the hit rate
equals the cached fraction) and a Zipf-distributed expert popularity with the most
popular experts cached (an assumption, and an optimistic one for models trained with a
load-balancing loss). A measured hit rate can be passed with `--hit_rate`.

**Kimi K3 on one 96 GB card.** Counted from the 96 shard headers of
`moonshotai/Kimi-K3` (`results/compress/describe_kimi_k3.json`):

| | |
|---|---|
| parameters | 2,779.9B in 497,220 tensors; 1,453.7 GiB (1,560.9 GB) as released |
| trunk (attention, shared experts, projections, embeddings: used by every token) | 57.2B, released in bf16: 106.5 GiB |
| routed experts | 92 layers x 896 experts = 82,432, each 33.03M weights (three matrices of 3072 x 3584), released in MXFP4 at 4.25 bits per weight: 1,347 GiB |
| used per token | 16 experts in each of 92 layers = 1,472 experts = 48.6B weights, plus the trunk: 105.8B |

What follows from the counts alone:

- **The whole model cannot be held in 96 GiB at any useful precision.** 90 GiB of
  weights for 2.78 trillion parameters is 0.28 bits per weight. No quantization method
  keeps a model working at a quarter of a bit per weight; the best published
  post-training methods lose measurable quality at 2 bits.
- **The trunk alone does not fit as released** (106.5 GiB in bf16). At 4.25 bits per
  weight it is 28.3 GiB, which leaves about 62 GiB for experts.
- **One token's experts do fit**: 24.1 GiB at the released 4.25 bits. That is what
  makes running the model on one card conceivable at all: the experts live on disk and
  are paged in as tokens are routed to them.
- **Paging sets the speed.** 62 GiB caches 4.6 % of the experts at 4.25 bits (9.2 % at
  2.125 bits). With 128 GiB of RAM and a 7 GiB/s NVMe drive, `bantam fit` gives, from
  paging alone and before any compute:

  | expert width in memory | experts on disk | one token's experts | evenly spread routing | Zipf popularity (assumed) |
  |---|---|---|---|---|
  | 4.25 bits (as released) | 1,347 GiB | 24.1 GiB | 0.3 tokens/s | 1.5 tokens/s |
  | 3.125 bits | 991 GiB | 17.7 GiB | 0.5 tokens/s | 2.3 tokens/s |
  | 2.125 bits | 674 GiB | 12.0 GiB | 0.7 tokens/s | 4.1 tokens/s |

So the honest answer for Kimi K3 is: it can be made to run on one RTX PRO 6000
Blackwell, with the trunk re-quantized to about 4 bits, the experts on a fast 1-2 TB
NVMe drive and paged, at a speed somewhere around one token per second, more if its
routing is strongly local. It cannot be made to fit. And Bantam cannot do it today:
Kimi K3's architecture is its repository's own code, not a transformers class, so
Bantam reads, counts and decodes its tensors but does not run it (22.9).

### 22.8 Choosing a model: `bantam models`

`bantam models` prints, for a GPU and an amount of RAM, what can be done with each
model of a catalog shipped with the package (`compress/catalog.json`, built by
`experiments/build_catalog.py` from header reads): its exact parameter count, the
parameters one token uses, the format it is released in, the highest-precision setup
that fits (`plan.suggest`: the whole model at 16, 8.125, 4.125, 3.125 or 2.125 bits per
weight, a mixture-of-experts model with its trunk at 4.125 bits and its experts lower,
or its experts paged), and how Bantam supports it. `--add org/name` counts any other
repository on the spot.

"Full" support means two things were established for the model, neither on its
weights as a whole:

**1. Its architecture goes through the whole path as a tiny random model.**
`tests/test_compress_families.py` builds a two-to-eight-layer random model of each
family, saves it as `save_pretrained` would, and runs: quantize one block at a time ->
compressed directory -> load -> logits close to the float model's -> generate ->
(mixture-of-experts) page the experts within a third of their size with identical
logits -> a LoRA step whose adapters receive gradients while the codes stay fixed. It
also requires that at least 90 % of the blocks' matrix weights end up as codes, so an
experts layout Bantam does not understand cannot pass unnoticed. 110 of the causal-LM
families of transformers 5.24 pass: 18 with explicit configurations, 92 more from one
generic set of small sizes or their own (`SWEEP`, `SPECIAL`; marked slow). Of them 47
are mixture-of-experts families, and for each a `QExperts` given the float weights
reproduces the family's own experts module to 1e-5 (orientation, gate, biases and
calling convention are read off the module by `moe.Layout`).

Families that do not pass and are not listed: stacks whose blocks take different
arguments from one layer to the next (LFM3; the calibration replays the first block's
call), JetMoE's older parallel-experts layout, and families whose tiny configuration
could not be built from the generic sizes (Gemma 3n and 4, BART-style encoder-decoders,
and a few others); the latter are untested, not known to fail.

**2. The released checkpoint matches the class, tensor by tensor**
(`store.check_source`, `bantam fit --check 1`). The skeleton is built with no weight
memory, every stored tensor is mapped to a parameter with the family's conversion
rules, and the element counts are compared: a parameter without a stored tensor, or
with one of another size, fails the check; stored tensors the class has no place for
are reported. Only `config.json` and the safetensors headers are read. For the catalog,
51 of the 55 models pass (10.2 trillion parameters in all); the other four are two
gated repositories and two custom architectures. The 19 models above 100B parameters:

| model | class | parameters covered | stored but unused | routed experts | one at a time |
|---|---|---|---|---|---|
| `deepseek-ai/DeepSeek-V4-Pro` | DeepseekV4 | 1,573.0B | 25.8B | 23,424 | yes |
| `deepseek-ai/DeepSeek-V4-Flash` | DeepseekV4 | 284.3B | 6.6B | 11,008 | yes |
| `deepseek-ai/DeepSeek-V3.2` | DeepseekV32 | 671.9B | 13.5B | 14,848 | yes |
| `deepseek-ai/DeepSeek-V3` | DeepseekV3 | 671.0B | 13.5B | 14,848 | yes |
| `deepseek-ai/DeepSeek-R1` | DeepseekV3 | 671.0B | 13.5B | 14,848 | yes |
| `moonshotai/Kimi-K2-Instruct` | DeepseekV3 | 1,026.4B | - | 23,040 | yes |
| `moonshotai/Kimi-K2-Thinking` | DeepseekV3 | 1,026.4B | - | 23,040 | yes |
| `Qwen/Qwen3-235B-A22B` | Qwen3Moe | 235.1B | - | 12,032 | yes |
| `openai/gpt-oss-120b` | GptOss | 116.8B | - | 4,608 | yes |
| `zai-org/GLM-5.3` | GlmMoeDsa | 743.4B | 10.0B | 19,200 | yes |
| `zai-org/GLM-4.6` | Glm4Moe | 352.8B | 4.0B | 14,240 | yes |
| `zai-org/GLM-4.5` | Glm4Moe | 352.8B | 5.5B | 14,240 | yes |
| `zai-org/GLM-4.5-Air` | Glm4Moe | 106.9B | 3.6B | 5,760 | yes |
| `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16` | NemotronH | 549.3B | 11.2B | 24,576 | yes |
| `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16` | NemotronH | 120.7B | 2.9B | 20,480 | yes |
| `MiniMaxAI/MiniMax-M2.7` | MiniMaxM2 | 228.7B | - | 15,872 | yes |
| `MiniMaxAI/MiniMax-M2` | MiniMaxM2 | 228.7B | - | 15,872 | yes |
| `baidu/ERNIE-4.5-300B-A47B-PT` | Ernie4_5_Moe | 299.5B | 1.0B | 3,264 | yes |
| `mistralai/Mistral-Large-Instruct-2411` | Mistral | 122.6B | - | 0 | |

The "stored but unused" columns are multi-token-prediction modules and similar extras
that ship with the checkpoints. What the check does not establish: that the values
are right (the format readers of 22.4 cover that, on a few tensors per format), or
that the quantized model is any good (nothing but running it can).

**Aliases.** Kimi K2's repositories declare `model_type: kimi_k2` with remote code;
the architecture is DeepSeek-V3's. `store.ALIASES` reads such a config into the class
it is an alias of, and no remote code is run. The entry is backed by the check above:
all 1,026.4B parameters of `moonshotai/Kimi-K2-Instruct` and `Kimi-K2-Thinking` are
covered by `DeepseekV3ForCausalLM` built from their configs.

**Plan only.** A model whose architecture exists only as its repository's own code
(Kimi K3, Solar Pro) can be counted and planned, and its tensors can be decoded, but
Bantam does not run remote code and has no class for it.

### 22.9 Limits

- **Nothing large has been run.** The quality numbers are from 135M to 1.3B-parameter
  models on a 4-core CPU. For the models of the catalog, counts, format readers and the
  loader's mapping were checked on the real files; no such model was compressed,
  loaded or evaluated. Large models are known to lose less from quantization than small
  ones; that is the literature's finding, not a measurement here.
- **CPU only.** `--device cuda` places the same tensors on a GPU and has not been run.
  GPTQ on a CPU takes minutes per block for a 0.5B model; the models this section is
  about need a GPU for it, and a large one days.
- **Not the state of the art at 2 bits.** GPTQ with scalar codebooks is a 2022 method
  with refinements. Vector and trellis quantizers (AQLM, QuIP#, QTIP), PV-Tuning and
  quantization-aware training reach better quality at 2 bits; Kimi K3 itself was
  trained quantization-aware for its 4-bit format. Bantam's 2-bit results are a
  baseline, not a recommendation.
- **No fused kernels.** A layer is dequantized on every call (or kept as a float copy
  with `set_dense`). On a GPU that is a small cost per layer; it is not measured.
- **Expert paging is measured on a 1.3B-parameter model on a CPU**, where "the GPU" is
  ordinary memory and "the disk" is the page cache. The hit rates carry over as far as
  routing behaviour does; the speeds do not.
- **Remote code is not run.** Architectures that exist only as a repository's own
  modeling code are plan-only. Kimi K3 is the case that matters here: its text model
  declares `model_type: kimi_linear`, but transformers' Kimi-Linear class cannot be built
  from its config (`results/compress/probe_kimi_k3_class.json`): K3 uses an activation
  transformers does not have (`situ`), routed experts in a latent space of width 3584
  with their own projections and norms, attention residual blocks and output gates.
  Bantam reads K3's tensors, counts them and decodes its MXFP4 experts (verified on real
  weights); it does not run the model.
- **transformers 5 for mixture-of-experts models.** Everything in this section was
  developed and measured on transformers 5.24, which builds a mixture-of-experts layer
  as one module of stacked expert tensors: that is what `QExperts`, the pager and the
  one-expert-at-a-time reader work on. transformers 4 builds one module per
  expert. There a mixture-of-experts model still compresses and runs, its experts
  quantized as ordinary layers, but `--expert_budget_gb` and `--lazy_experts` do not
  apply, the classes added in transformers 5 are missing, and `bantam models` reports
  such models as plan-only. A compressed directory records the version that wrote it,
  and a mixture-of-experts directory is refused under the other layout (a directory
  written under transformers 5 cannot be used under 4 at all: its tokenizer files do
  not load there). On 4.57.6 the
  core tests and the eight dense families of the family tests pass and a tiny Mixtral
  was quantized and scored; nothing else was run there.
- **Blocks must be called alike.** The calibration records the first block's call and
  replays it for the others with the hidden states replaced. Stacks whose layers take
  different arguments (LFM3) are not supported; hybrid stacks whose layers share a
  signature (Jamba, Granite-MoE-Hybrid, Nemotron-H, Kimi-Linear) are.
- **One expert at a time excludes `--recover`**, which needs a block's float output.
- **Calibration data.** Results depend on the calibration text; WikiText-2 is used for
  both calibration (train split) and scoring (test split), as in the GPTQ and AWQ
  papers.
