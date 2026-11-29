# Bantam (`bantamtrain`)

**Train and fine-tune small language models and small weather models on limited
compute, in plain PyTorch.**

Made by Nathan from Jamaica. MIT license. Version 0.4.0.

Bantam is a small, readable toolkit. The core needs only PyTorch, NumPy and
zstandard. One command, `bantam`, covers the whole path:

- **pretrain** a small GPT on a Hugging Face text dataset (or local parquet files) at
  a fixed compute budget;
- **fine-tune** a Hugging Face causal language model with LoRA, QLoRA (a 4-bit NF4
  base in pure PyTorch, no bitsandbytes) or DoRA, and export a standard PEFT adapter;
- **compress** a large Hugging Face model to 2, 3 or 4 bits per weight, then run,
  score and fine-tune the result (new in 0.4, experimental: measured on models up to
  1.3B parameters only);
- **forecast weather**: train a small 6-hour ERA5 forecaster;
- **plan**: estimate GPU memory (`bantam memory`) and print an environment report
  (`bantam doctor`).

It is meant for learning how training works, for testing training ideas at small
scale, and for a CPU or a single GPU. It is not a replacement for Unsloth, Axolotl,
TRL + PEFT or LLaMA-Factory on GPUs: Bantam has no fused GPU kernels, no multi-node
training, no RL/DPO, and no GPU benchmarks yet.

**Where the numbers come from.** Every result below was measured in one CPU-only
sandbox (4 cores, 16 GB RAM, PyTorch 2.15 CPU build). **Nothing has been run on a GPU
yet.** `n` is the number of seeds; `±` is the sample standard deviation.

## Install

```bash
pip install bantamtrain                  # core: torch, numpy, zstandard
pip install 'bantamtrain[data]'          # prepare-text, generate (tokenizers, pyarrow, huggingface_hub)
pip install 'bantamtrain[finetune]'      # finetune, chat, quantize, fit, models, eval (transformers, safetensors, datasets, sentencepiece)
pip install 'bantamtrain[weather]'       # prepare-era5 (xarray, zarr, fsspec, aiohttp)
pip install 'bantamtrain[test]'          # pytest and what the test suite imports
```

The quotes keep zsh from treating the brackets as a pattern. Python 3.10+ and
PyTorch 2.4+. `bantam --help` lists the 15 commands; `bantam <command> --help` lists
a command's options. `python -m bantamtrain <command>` works the same way.

## New in 0.4: compress, run and fine-tune large models (experimental)

```bash
pip install 'bantamtrain[finetune]'
bantam models --vram_gb 96 --ram_gb 128        # 55 released models: what your GPU can do with each
bantam fit --model deepseek-v3 --check 1       # the plan for one model, from its file headers
bantam quantize --model Qwen/Qwen2.5-0.5B --out q3 --bits 3   # calibrated 2-, 3- or 4-bit weights
bantam eval --model Qwen/Qwen2.5-0.5B q3       # perplexity before and after
bantam chat --model q3 --prompt "Hello"        # the result is an ordinary model
bantam finetune --model q3 --dataset databricks/databricks-dolly-15k --out runs/q3
```

- **Calibrated low-bit weights.** GPTQ with a codebook fitted per tensor, error-weighted
  scales and columns ordered by input energy: 4, 3 or 2 bits per weight plus one scale
  per 128 weights. `--recover` distills each block against its float original at no
  cost in size; `--rank` adds a low-rank correction.
- **The float model is never built.** One decoder block is in memory at a time, and for
  a mixture-of-experts model one expert at a time. `--remote 1` reads a Hub checkpoint
  by ranged requests, so it never has to fit on your disk.
- **Expert paging.** A compressed mixture-of-experts model runs with only part of its
  routed experts in memory (`--expert_budget_gb`); the outputs are bit-identical.
- **Many models to choose from.** `bantam models` lists 55 released models (DeepSeek,
  Kimi, Qwen, GLM, gpt-oss, Llama, Mistral, MiniMax and others) with exact parameter
  counts and what a given GPU can do with each. 110 architecture families go through
  quantize, load, generate, paging and a LoRA step as tiny random models in the test
  suite, and the release formats FP8, FP4, MXFP4 and int4 are decoded as they are
  read. Catalog models can be named without their organization (`--model deepseek-v3`).
- **transformers 5 for mixture-of-experts models.** The compression commands are
  developed on transformers 5.24. With a 4.x release (4.57.6 was tried) dense models
  work the same way;
  expert paging, reading one expert at a time and the architectures added since need
  transformers 5 or later, and `bantam models` says so per model.

WikiText-2 perplexity (lower is better; one seed; `--recover` measured on the smaller
model only):

| format | bits per quantized weight | SmolLM2-135M | Qwen2.5-0.5B |
|---|---|---|---|
| float | 16 | 20.49 | 16.52 |
| NF4, round to nearest (Bantam 0.3) | 4.25 | 25.43 | 18.63 |
| `bantam quantize --bits 4` | 4.16 / 4.13 | 22.04 | 17.45 |
| ... with `--recover 60` | 4.16 | 21.60 | |
| `bantam quantize --bits 3` | 3.16 / 3.13 | 28.08 | 21.40 |
| ... with `--recover 60` | 3.16 | 26.86 | |
| `bantam quantize --bits 2` | 2.16 / 2.13 | 117.4 | 99.57 |

At 2 bits these small models are unusable. The largest model taken through the whole
path is a 1.3B-parameter mixture-of-experts model (Granite 3.1): 2.67 GB as released,
717 MB at 4 bits, and with half of each layer's experts in memory 70 % of the experts
a token needed were already there.

**No large model has been compressed or run with Bantam.** For the models of the
catalog, the parameter counts, the weight-format readers and the loader's mapping were
checked on the real files (51 of 55 match the architecture tensor by tensor); placement
and paged speeds are arithmetic. `bantam quantize --device cuda` has never been
executed. Kimi K3 is plan-only: its architecture exists only as its repository's own
code, and its 2,780B parameters do not fit a 96 GB card at any usable width.

**Also new in 0.4** (all off by default; same small CPU protocol as below, 2 seeds
unless noted): progressive depth growth (`--grow 3:0.25,6:0.75`: the baseline needs
1.18x the compute to match, 1.55x together with `--recipe best`), sequence-length
warm-up (`--seq_warmup 64:0.3`: 1.07x, 1.47x with the recipe; no further gain once
depth growth is used), token dropping (`--tokdrop`: 1.17x alone, no gain with the
recipe in 1 seed), the optimizer step inside backward (`--fused_step 1`: 31 % lower peak memory
at batch 1 with `--grad_ckpt`), a mini-sequence MLP (`--mlp_chunk`), and smaller
stores (TokPack v3: 15.6 % fewer bits per token; lossless floatzip checkpoints;
GridPack v2). Two did not pay: 8-bit saved activations (`--act_bits 8`, neutral) and
4-bit optimizer state with Muon (`--state_bits 4`, worse loss).

## Results at a glance

**LLM pretraining.** A 5.8M-parameter GPT (d=256, 6 layers, context 256) on
TinyStories (4,096-token BPE, about 117M training tokens), every run at the same
budget of 6.8e13 model FLOPs (Muon's optimizer FLOPs not charged). Validation loss
in nats per token on 2,048 held-out windows (lower is better). "Compute-to-target"
is how much more compute the plain Muon baseline needs to reach the same loss (read
off baseline runs at 1x, 1.25x, 1.5x and 2x the budget; the runs above 1x are single
seeds).

| recipe | val loss | n | compute-to-target |
|---|---|---|---|
| AdamW baseline (tuned LR) | 3.332 | 1 | |
| Muon baseline | 2.737 ± 0.012 | 3 | 1.00x |
| Zoom: k=2 for the first 50 % of compute, batch x2 | 2.685 ± 0.004 | 3 | 1.12x |
| QK-norm (a known trick) | 2.639 ± 0.003 | 2 | 1.24x |
| QK-norm + Zoom (k=2 for 33 %, batch x2) | 2.589 ± 0.006 | 2 | **1.41x** (about 29 % less compute for that loss) |

`bantam pretrain --recipe best` sets the last row's flags (Muon at LR 1.6e-2, QK-norm,
Zoom k=2 for 33 % with batch x2); that evidence is the 2 seeds above, at this one size,
on a CPU.

Muon is the biggest single win at this size (one caveat: the AdamW-side parameters
in Muon runs get 16x the tuned AdamW learning rate, and the AdamW baseline is one
seed). Zoom, which merges pairs of neighbouring tokens for the first part of
training, gives a small gain that repeats across seeds. It is a learned-gate variant
of patch-level training (Shao et al., ICLR 2025, which reports about half the
training cost at 370M-2.7B parameters). QK-norm alone beat Zoom alone, and the two
stack. Several upgrades did not help (one seed each: WSD schedule, ReLU², Polar
Express, k=4 Zoom schedules), and the original 4→2→1 Zoom schedule lost on all 3
seeds (2.874).

**Weather.** ERA5 at 5.625°, a 1.26M-parameter ViT, 5.5e13 FLOPs per run, trained on
2010-2017, normalized 6-hour forecast MSE on 2018 (the learning rates were also
chosen on 2018; new runs can hold out a validation year).

| recipe | val MSE | n |
|---|---|---|
| AdamW baseline | 0.229 | 1 |
| Muon baseline | 0.124 ± 0.001 | 2 |
| Muon + Zoom merge (k=4 for 60 %) | 0.159 ± 0.001: **worse** | 2 |
| Muon + low-resolution warm-up (progressive resizing, a known method) | 0.112 | 1 |

**Against published models.** 1,000 TinyStories validation stories that no compared
model trained on, in bits per byte, each model family in its own text format. Bantam
(one CPU run of the plain Muon baseline recipe, 5.8M parameters, 6.4e13 FLOPs)
scores 1.029. That is **behind every TinyStories model**: TinyStories-1M scores 0.822
with about 3,350x more compute, and TinyStories-33M 0.542. It beats llama2.c
stories260K (1.097) with at least 157x less compute, but that is one run against a
22x smaller model.

**Low memory.** 8-bit Muon state + bf16 weights with stochastic rounding: loss 2.728
(n = 1, scored with 0.2's bf16 arithmetic, about ±0.001) vs 2.737 (n = 3), weights +
optimizer state 50.4 MB → 18.5 MB (2.7x smaller). On this CPU it ran 1.6x slower in
wall-clock.

**Quantized bases.** On SmolLM2-135M before any training (88 held-out Dolly
examples, one run each, 0.2 code, which packed eval examples without a
block-diagonal mask): int8 costs +0.003 loss, NF4 with int8 embeddings +0.18. On a
model this small, 4-bit costs real quality.

**5B on one 96 GB GPU.** About 6 bytes per parameter of model state with bf16
weights and 8-bit state, against 16-18 for standard mixed-precision AdamW. This is
arithmetic from `bantam memory`, **not measured**.

**Fine-tuning race** (Hugging Face Trainer + PEFT against `bantam finetune` on
SmolLM2-135M, fp32 on the same 4-core CPU: one epoch over 800 Dolly examples with
the same LoRA modules, learning rate and schedule in every arm; speed, peak memory,
and held-out loss on 200 examples judged the same way for every arm):

| arm | train min | real tok/s | peak RSS GB | held-out loss |
|---|---:|---:|---:|---:|
| Hugging Face Trainer + PEFT (AdamW) | 13.2 | 151 | 4.17 | 2.260 |
| Bantam, the same AdamW, one packed window per step | 9.7 | 206 | 2.57 | 2.259 |
| Bantam, QLoRA NF4 base, AdamW | 9.4 | 212 | 2.12 | 2.368 |

With the same optimizer and a comparable number of optimizer steps, Bantam matched
the held-out loss 1.36x faster with 38 % less peak RAM, mainly because packing
computes no padding. Packing also means fewer, larger optimizer steps at a given
batch setting: at 2 x 2 packed windows per step Bantam took 58 steps instead of 200
and lost 0.056. Muon on the LoRA matrices did not beat AdamW. One run per arm (wall
time varies by about 9 %), fp32 on a 4-core CPU; GPU tools with fused kernels are not
in this comparison. The race ran on the code before 0.3.0's full epochs (its "1 epoch"
left out the 3 windows that did not fill a last 2 x 2 step; `--drop_last 1` reproduces
that). `--examples_per_step N`, added since, picks the gradient accumulation for about
N examples per optimizer step; it has not been raced.

## Quickstart

### Pretrain a small language model

```bash
pip install 'bantamtrain[data]'
bantam prepare-text --hf roneneldan/TinyStories --out data/tinystories --vocab 4096
bantam pack-text --data data/tinystories          # dedup + compressed token store
bantam pretrain --data data/tinystories --budget 6.8e13 --recipe best \
    --name qk_zoom --out runs/tinystories --save runs/tinystories/qk_zoom.pt
bantam generate --model runs/tinystories/qk_zoom_pretrained --prompt "Once upon a time"
```

`--recipe best` is `--optim muon --lr 1.6e-2 --qk_norm 1 --zoom 2:0.33,1:0.67
--batch_scale 2` (the QK-norm + Zoom row above); any of these you pass yourself wins.
Without it, pretrain uses AdamW at LR 1e-3.

Other Hub text datasets work too (`--column` names the text field; repos without
parquet files are read through the Hub's parquet conversion), as do local parquet
files (`--train ... --val ...`) and an existing tokenizer (`--tokenizer gpt2`).

### Fine-tune a Hugging Face model

```bash
pip install 'bantamtrain[finetune]'

# LoRA r=16 on every linear layer, 8-bit AdamW (the defaults)
bantam finetune --model HuggingFaceTB/SmolLM2-135M \
    --dataset databricks/databricks-dolly-15k --max_examples 2000 \
    --out runs/dolly

# QLoRA (NF4 base) or DoRA: add --quant nf4 --low_ram 1 --grad_ckpt 1, or --dora 1
bantam chat --model HuggingFaceTB/SmolLM2-135M --adapter runs/dolly \
    --prompt "Give me three tips for staying healthy."
```

Defaults: 8-bit optimizer state, examples packed into 512-token windows with
block-diagonal masks (sliding-window layers keep their window), every window once per
epoch, loss on response tokens only, chunked cross-entropy. A packed window holds
several examples, so an optimizer step sees more examples than `--batch x --accum`;
`log.json` reports `examples_per_step`, and `--examples_per_step N` (with a small
enough `--batch`) sets the accumulation for about N. `--optim muon` puts the LoRA
matrices on Muon; in the race it did not beat AdamW. Data can
be a Hub dataset or a JSONL file with `prompt`/`response`,
`instruction`/`context`/`response`, `messages` or `conversations` rows. The output
directory holds a standard PEFT adapter (`adapter_config.json` +
`adapter_model.safetensors`) and the tokenizer. Loading it in PEFT needs
`pip install peft`:

```python
import torch
from transformers import AutoModelForCausalLM
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M", dtype=torch.float32)
model = PeftModel.from_pretrained(base, "runs/dolly")
```

Load the base in fp32 as above: transformers 5 otherwise loads SmolLM2 in its stored
bf16, and the logits then no longer match Bantam's.

### Train a small weather model

```bash
pip install 'bantamtrain[weather]'
bantam prepare-era5 --out data/era5          # WeatherBench2 ERA5, 5.625 deg, 2010-2018
bantam pack-era5 --data data/era5            # optional error-bounded compressed copy
# Muon + low-resolution warm-up, the best measured weather run (1 seed; = --recipe best)
bantam weather --data data/era5 --val_year 2017 --budget 5.5e13 \
    --optim muon --lr 1.6e-2 --zoom 4:0.6,1:0.4 --coarse_mode lowres \
    --name lowres --out runs/era5 --save runs/era5/lowres.pt
bantam weather --forecast --load runs/era5/lowres.pt --init 2018-03-01T00 --steps 12
```

### Check your setup and plan memory

```bash
bantam doctor                                       # versions, CUDA, threads, RAM, extras
bantam memory --params 1e9 --gpu_gb 24              # memory / time estimate for one GPU
bantam memory --finetune --params 7e9 --gpu_gb 24   # full / LoRA / QLoRA fine-tuning
```

### Stop and resume

`bantam pretrain` and `bantam weather` take `--ckpt_every N` and `--resume PATH`;
`bantam finetune` takes `--save_every N` and `--resume OUT_DIR`. On CPU a resumed run
matches an uninterrupted one bit for bit (tested).

## Use it from Python

```python
import torch
from bantamtrain.models import ZoomGPT
from bantamtrain.optim import build_optimizer
from bantamtrain.zoom import ZoomSchedule, lr_at

model = ZoomGPT(vocab=4096, d=256, n_layer=6, n_head=4, zoom_ks=[2], qk_norm=True)
opt = build_optimizer(model, "muon", lr=1.6e-2, weight_decay=0.1, state_bits=8)
sched = ZoomSchedule.parse("2:0.33,1:0.67")    # k=2 for the first 33% of the budget

x = torch.randint(0, 4096, (8, 258))           # stand-in for real token windows
for frac in (0.1, 0.5):                         # fraction of the compute budget spent
    k = sched.k_at(frac)
    for g in opt.param_groups:
        g["lr"] = lr_at(frac, 1.6e-2) * g.get("lr_scale", 1.0)
    loss = model(x[:, :256], x[:, k:256 + k], k=k)   # targets: the inputs shifted by k
    opt.zero_grad(); loss.backward(); opt.step()

model.save_pretrained("my_model")               # zoom gates stripped: a plain k=1 model
tokens = ZoomGPT.from_pretrained("my_model").generate(torch.tensor([[0]]), 50)
```

Also importable: `bantamtrain.lora` (LoRA, DoRA, PEFT save/load), `bantamtrain.qweights`
(int8 / int4 / NF4 weight-only layers), `bantamtrain.weightpack` (compressed
checkpoints), `bantamtrain.losses` (chunked cross-entropy), `bantamtrain.data`
(TokPack, MinHash dedup, GridPack).

## On a GPU (should work, untested)

The CUDA paths exist but have only been tested with CPU stand-ins: bf16 autocast on
Ampere and newer (fp16 with a gradient scaler before), TF32, `--compile`,
`bantam pretrain --auto_batch`, and multi-GPU DDP through `torchrun` for pretrain and
finetune (tested only with 2 CPU processes), and `bantam quantize --device cuda`.
There is no FSDP, no FP8 training and no fused kernel; packed fine-tuning uses a dense block-diagonal mask,
so expect it to be slower than padding-free packing with FlashAttention.

## Limitations

- No GPU measurements of speed or memory.
- Compression was measured on models of 135M to 1.3B parameters on a CPU. No model of
  the catalog was compressed or run; at 2 bits the method is a baseline, behind vector
  and trellis quantizers (AQLM, QuIP#, QTIP); a quantized layer is dequantized on every
  call (no fused kernel).
- One small model per task (5.8M pretraining, 135M fine-tuning, 1.26M weather), and
  2-3 seeds at most. Gains at larger scale are not measured.
- Comparisons are matched in model FLOPs, not wall-clock. Muon's own optimizer FLOPs
  (about 20 % of the model FLOPs at this size) are not charged to the budget.
- The committed weather runs had no separate validation year (their learning rates
  were chosen on the test year), and the scores are not WeatherBench scorecards.
- The low-resolution weather run is one seed, and the quantized-base costs above
  were measured with 0.2 code.
- The fine-tuning race is one run per arm on one 135M model. Packing changes the
  number of optimizer steps, so check `steps_per_epoch` in `log.json`.
- Importing the pretrain and weather command modules turns on flush-to-zero for the
  whole process (`bantam finetune` and `bantam chat` set it with `--ftz`, default on).

## Credit

Most of Bantam is other people's ideas, re-implemented in plain PyTorch: Muon (Keller
Jordan et al.), Polar Express (Amsel et al.), QK-norm (Henry et al.; Dehghani et
al.), 8-bit optimizer state (Dettmers et al.), bf16 stochastic rounding (Zamirai et
al.), LoRA, QLoRA / NF4, DoRA, LoRA+ and rsLoRA, the PEFT adapter format,
progressive resizing, GPTQ (Frantar et al.), QERA's low-rank correction (Zhang et
al.), block-wise reconstruction (BRECQ, Li et al.; EfficientQAT, Chen et al.) and
depth growth by stacking (Du et al.). Zoom is a learned-gate variant of patch-level
training ([Shao et al., ICLR 2025](https://arxiv.org/abs/2407.12665)), related to
Hourglass, Funnel-Transformer and sequence-length warm-up. Data: TinyStories (Eldan &
Li), llama2.c models (Karpathy), WeatherBench 2 (Rasp et al.).

Made by Nathan from Jamaica. MIT license.
