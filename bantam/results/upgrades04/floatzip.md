# floatzip: lossless compression of weights and checkpoints

`bantamtrain/floatzip.py` (bit planes; exponent entropy-coded, mantissa raw; after
[ZipNN](https://arxiv.org/abs/2411.05239) and [DFloat11](https://arxiv.org/abs/2504.11651)),
used by `--ckpt_codec floatzip|floatzip-huff` and `weightpack.save(..., codec="floatzip")`.
Everything here is lossless and checked bit for bit after decoding, except the rows marked
"no" (WeightPack's lossy bits=16/8/4 modes, for comparison).

Conditions: one CPU-only sandbox (4 cores shared with other jobs, PyTorch 2.15, numpy 2.5.3,
zstandard 0.25.0), one thread per process, one method per subprocess. Size is the stored
bytes over the raw tensor bytes. Speeds are MB of raw tensor bytes per second: median of 3
repeats (slowest-fastest) where three were run; the machine was shared, so treat them as
rough. Peak RSS is `ru_maxrss` of a process that only loads the source and saves once, and
of one that only loads the file once (it includes ~220 MB of Python + torch; safetensors
sources are memory-mapped). Commands: the `command` field of each JSON;
the source runs: [floatzip_sources.json](floatzip_sources.json).

## Summary (size / raw, lower is better)

| source | zstd -3 of the file | best zstd (-19) | WeightPack v2 bits=32 | floatzip | floatzip-huff | split estimate |
|---|---|---|---|---|---|---|
| ZoomGPT 5.8M, fp32 (protocol model, trained 450 steps) | 0.926 | 0.926 | 0.888 | 0.845 | 0.834 | 0.831 |
| SmolLM2-135M, bf16 (HF safetensors) | 0.782 | 0.774 | 0.699 | 0.683 | 0.667 | 0.666 |
| gpt2, fp32 (HF safetensors) | 0.843 | 0.813 | not run (memory) | 0.764 | 0.757 | 0.842 |
| gpt2 without its 12 fp32 0/1 `attn.bias` mask buffers (50 MB) | 0.929 | 0.929 | - | 0.841 | 0.833 | 0.833 |
| resumable checkpoint: Muon 8-bit state, fp32 weights (step 450) | 0.933 | 0.933 | - | 0.873 | 0.863 | 0.871 |
| resumable checkpoint: Muon 32-bit state, fp32 weights (step 150) | 0.928 | 0.929 | - | 0.845 | 0.835 | 0.882 |
| resumable checkpoint: Muon 8-bit state, bf16 weights (step 60) | 0.849 | 0.841 | - | 0.795 | 0.777 | 0.790 |
| resumable checkpoint: AdamW 32-bit state, fp32 weights (step 60) | 0.921 | 0.922 | - | 0.832 | 0.824 | 0.894 |

"best zstd (-19)" was measured on the first 64 MiB of each file (it runs at 2-5 MB/s).
"split estimate": exponents at their pooled order-0 entropy, sign and mantissa raw, other
tensors (8-bit optimizer codes, RNG state) raw. For a single model it is close to a bound;
for checkpoints that mix weights with optimizer moments the per-segment code tables beat
the pooled number. torch.save itself is 1.001-1.002 of the raw bytes. gpt2's file holds
50 MB of fp32 causal masks (0 and 1), which every method compresses to almost nothing, so
its first row flatters all methods; the row without them is the fair one (its zstd
columns compress the kept tensors' bytes instead of the file).

Findings:

- floatzip stores trained fp32 weights in 0.84 of their size and bf16 weights in 0.68;
  with `coder="huff"` 0.83 and 0.67, at the estimate. Plain zstd at any level gets 0.93
  on fp32 weights and 0.77-0.78 on bf16; WeightPack v2 (2-byte shuffle + zstd -10) 0.89
  and 0.70 (for bf16 its shuffle already groups the exponent bytes, so the gain there is
  small: 0.683 vs 0.699).
- Resumable checkpoints: 0.82-0.85 with 32-bit optimizer state, 0.86-0.87 with 8-bit Muon
  state (the int8 momentum codes are nearly incompressible: 0.96-0.97), 0.78-0.80 with bf16
  weights and 8-bit state.
- Memory: WeightPack v2 peaks at 1273 MB (save) and 917 MB (load) for the 270 MB SmolLM2
  file; WeightPack v3 (floatzip) at 512 / 492 MB, the plain floatzip file at 490 / 490 MB.
- Speed: the zstd coder encodes at 200-300 MB/s and decodes at 220-530 MB/s here; the
  Huffman coder at 50-130 MB/s both ways (numpy, one thread). torch.save writes at
  ~1.2 GB/s, so floatzip costs ~0.1 s per 30 MB checkpoint of the protocol model.

## Exponent plane alone: zstd vs Huffman (bits per exponent)

| model | exponents | order-0 entropy | order-1 entropy | zstd -1 | zstd -3 | zstd -9 | zstd -19 | floatzip Huffman |
|---|---|---|---|---|---|---|---|---|
| ZoomGPT (fp32) | 5.8 M | 2.594 | 2.588 | 2.878 | 3.251 | 3.056 | 2.621 | 2.641 |
| SmolLM2-135M (bf16) | 134.5 M | 2.660 | 2.655 | 2.927 | 3.322 | 3.128 | 2.695 | 2.686 |

zstd's match finder spends bits on short matches in what is nearly i.i.d. data: level 3 is
worse than level 1, and only level 19's optimal parser (at ~1 MB/s; measured on the first
16 M exponents for SmolLM2) approaches the entropy. The numpy Huffman coder (canonical,
codes <= 12 bits, one table per 4M-symbol segment) is within 1.0-1.8 % of the order-0
entropy; on ZoomGPT's small tensors zstd -19 (a table per 128 KB block) is 0.8 % smaller
still, at ~1 MB/s. The order-1 entropy is no lower, so a context model would not help.
Sources: [floatzip_exponents_zoomgpt.json](floatzip_exponents_zoomgpt.json),
[floatzip_exponents_smollm2.json](floatzip_exponents_smollm2.json).

## Delta between checkpoints of one pretraining run (neutral)

XOR of each checkpoint against the one `gap` steps earlier in run A (protocol model,
Muon lr 1.6e-2, 8-bit state, cosine schedule; 18 checkpoints every 25 steps), coder zstd,
as a fraction of the same checkpoint stored alone:

| gap | pairs | whole checkpoint, mean (min) | weights only, mean | last checkpoint (step 450): whole / weights |
|---|---|---|---|---|
| 25 steps | 17 | 0.961 (0.907) | 0.953 | 0.907 / 0.879 |
| 50 steps | 16 | 0.979 (0.934) | 0.973 | 0.934 / 0.911 |
| 100 steps | 14 | 0.991 (0.958) | 0.988 | 0.958 / 0.943 |
| 200 steps | 10 | 1.000 (1.000) | 1.000 | 1.000 / 1.000 |

At this learning rate most weights move by more than their low mantissa bits between
checkpoints, and the momentum codes are uncorrelated after a few dozen steps (beta 0.95),
so a delta saves 4 % at a 25-step gap on average and nothing at 200 steps; it helps more
as the cosine schedule decays (12 % of the weights at the last checkpoint). The delta is
therefore kept as a library call (`floatzip.save(path, obj, ref=earlier)`) and
`bantam pretrain` has no delta option. Source: [floatzip_delta.json](floatzip_delta.json).

## Delta of a full fine-tune against its base model

SmolLM2-135M, full fine-tuning (`--lora 0`, bf16 weights with stochastic rounding, 8-bit
AdamW, lr 2e-5, 10 of 20 steps, 400 dolly examples), its checkpoint compared with the base
`model.safetensors`:

| what | bytes | / raw | / torch.save |
|---|---|---|---|
| trainable weights, raw | 269,030,016 | 1 | |
| trainable weights, floatzip | 183,841,425 | 0.683 | |
| trainable weights, floatzip XOR delta vs base | 40,285,320 | 0.150 | |
| whole checkpoint (weights + 8-bit AdamW + data/RNG state), torch.save | 544,799,912 | | 1 |
| whole checkpoint, floatzip | 435,007,224 | | 0.798 |
| whole checkpoint, floatzip with the weights as delta vs base | 291,450,938 | | 0.535 |

23.0 % of the weights differ from the base after 10 steps and 0.51 % changed sign or exponent. This is one short run: with stochastic rounding every step flips more low bits, so the delta grows with training. Source: [floatzip_ftdelta.json](floatzip_ftdelta.json).

The same run with `bantam finetune --ckpt_codec floatzip --ckpt_delta_base 1` (the delta
taken against the base `model.safetensors` in the HF cache directly) wrote a 291.5 MB
checkpoint instead of 435.0 MB (545.0 MB with torch.save), and its decoded contents equal
those of the run without the flag (`cli_check` in the JSON). The run's peak RSS was the
same (1532 vs 1530 MB): base tensors are read one at a time from the memory-mapped file.

## Resume from a floatzip checkpoint (real data)

Run A's step-225 checkpoint was converted to floatzip and resumed to step 250 with
`--ckpt_codec floatzip`; the step-250 checkpoint it wrote equals run A's own step-250
checkpoint bit for bit (weights, every optimizer value, data position, torch and Zoom RNG,
FLOP counters; the step-250 train loss is 3.16955 in both). Only the key order inside
per-parameter Muon state dicts differs, which any resume changes (also from a torch.save
checkpoint). The floatzip file is 26.2 MB vs 30.1 MB. Source:
[floatzip_sources.json](floatzip_sources.json) (`resume_check`). The tests do the same on
tiny models for pretrain and finetune, against uninterrupted runs.

## All measurements

**zoomgpt** (23.1 MB of tensors; exponent entropy 2.594 bits, split bound 0.831)

| method | lossless | size / raw | encode MB/s | decode MB/s | peak RSS MB: save / load (source alone: 245) |
|---|---|---|---|---|---|
| zstd -1 of the file | yes | 0.926 | 439 (434-463) | 736 (694-808) | - |
| zstd -3 of the file | yes | 0.926 | 344 (329-353) | 621 (562-628) | - |
| zstd -9 of the file | yes | 0.926 | 334 | 772 | - |
| zstd -19 of the file (first 64 MiB) | yes | 0.926 | 4 | 582 | - |
| WeightPack v2 bits=32 (shuffle + zstd -10) | yes | 0.888 | 77 (69-78) | 200 (197-208) | 319 / 288 |
| WeightPack v2 bits=16 (bf16) | no | 0.347 | 46 | 280 | 300 / 267 |
| WeightPack v2 bits=8 (int8) | no | 0.235 | 336 | 658 | 295 / 260 |
| WeightPack v2 bits=4 (int4) | no | 0.115 | 330 | 586 | 288 / 262 |
| WeightPack v3 bits=32, floatzip | yes | 0.845 | 246 (229-288) | 245 (240-301) | 260 / 254 |
| WeightPack v3 bits=32, floatzip-huff | yes | 0.834 | 92 (78-94) | 74 (68-79) | 277 / 255 |
| WeightPack v3 bits=16, floatzip | no | 0.345 | 241 | 373 | 266 / 252 |
| WeightPack v3 bits=16, floatzip-huff | no | 0.333 | 99 | 64 | 287 / 253 |
| WeightPack v3 bits=8, floatzip | no | 0.235 | 413 | 624 | 260 / 250 |
| floatzip file (coder zstd) | yes | 0.845 | 266 (255-272) | 391 (375-391) | 260 / 252 |
| floatzip file (coder huff) | yes | 0.834 | 89 (62-91) | 86 (86-86) | 279 / 253 |

**smollm2** (269.0 MB of tensors; exponent entropy 2.660 bits, split bound 0.666)

| method | lossless | size / raw | encode MB/s | decode MB/s | peak RSS MB: save / load (source alone: 278) |
|---|---|---|---|---|---|
| zstd -1 of the file | yes | 0.782 | 697 (667-701) | 649 (640-651) | - |
| zstd -3 of the file | yes | 0.782 | 406 (316-437) | 622 (606-656) | - |
| zstd -9 of the file | yes | 0.775 | 40 | 475 | - |
| zstd -19 of the file (first 64 MiB) | yes | 0.774 | 2 | - | - |
| WeightPack v2 bits=32 (shuffle + zstd -10) | yes | 0.699 | 32 (32-32) | 203 (190-214) | 1273 / 917 |
| WeightPack v2 bits=16 (bf16) | yes | 0.699 | 31 | 197 | 1272 / 917 |
| WeightPack v2 bits=8 (int8) | no | 0.457 | 190 | 280 | 979 / 759 |
| WeightPack v2 bits=4 (int4) | no | 0.224 | 166 | 306 | 763 / 627 |
| WeightPack v3 bits=32, floatzip | yes | 0.683 | 234 (230-238) | 360 (355-383) | 512 / 492 |
| WeightPack v3 bits=32, floatzip-huff | yes | 0.667 | 90 (90-91) | 56 (55-58) | 526 / 493 |
| WeightPack v3 bits=16, floatzip | yes | 0.683 | 239 | 361 | 513 / 492 |
| WeightPack v3 bits=16, floatzip-huff | yes | 0.667 | 96 | 55 | 527 / 493 |
| WeightPack v3 bits=8, floatzip | no | 0.457 | 287 | 482 | 629 / 515 |
| floatzip file (coder zstd) | yes | 0.683 | 231 (230-241) | 529 (432-534) | 490 / 490 |
| floatzip file (coder huff) | yes | 0.667 | 90 (90-93) | 58 (57-60) | 526 / 491 |

**gpt2** (548.1 MB of tensors; exponent entropy 2.953 bits, split bound 0.842)

| method | lossless | size / raw | encode MB/s | decode MB/s | peak RSS MB: save / load (source alone: 230) |
|---|---|---|---|---|---|
| zstd -1 of the file | yes | 0.843 | 690 (674-712) | 887 (868-892) | - |
| zstd -3 of the file | yes | 0.843 | 575 (528-583) | 877 (850-889) | - |
| zstd -9 of the file | yes | 0.843 | 466 | 888 | - |
| zstd -19 of the file (first 64 MiB) | yes | 0.813 | 5 | - | - |
| WeightPack v2 bits=16 (bf16) | no | 0.318 | 67 | 364 | 1537 / 1184 |
| WeightPack v2 bits=8 (int8) | no | 0.210 | 451 | 568 | 1246 / 994 |
| WeightPack v2 bits=4 (int4) | no | 0.104 | 404 | 553 | 1016 / 908 |
| WeightPack v3 bits=32, floatzip | yes | 0.764 | 298 (263-309) | 242 (234-243) | 782 / 820 |
| WeightPack v3 bits=32, floatzip-huff | yes | 0.757 | 132 (131-136) | 101 (99-105) | 802 / 822 |
| WeightPack v3 bits=16, floatzip | no | 0.310 | 369 | 505 | 1047 / 812 |
| WeightPack v3 bits=16, floatzip-huff | no | 0.303 | 181 | 149 | 1107 / 814 |
| WeightPack v3 bits=8, floatzip | no | 0.210 | 621 | 955 | 898 / 763 |
| floatzip file (coder zstd) | yes | 0.764 | 269 (265-298) | 282 (270-289) | 781 / 788 |
| floatzip file (coder huff) | yes | 0.757 | 131 (127-131) | 107 (100-110) | 805 / 792 |

**gpt2_nomask** (497.6 MB of tensors; exponent entropy 2.664 bits, split bound 0.833)

| method | lossless | size / raw | encode MB/s | decode MB/s | peak RSS MB: save / load (source alone: 230) |
|---|---|---|---|---|---|
| zstd -1 of the tensor bytes | yes | 0.928 | 615 (509-620) | 715 (644-716) | - |
| zstd -3 of the tensor bytes | yes | 0.929 | 380 (374-399) | 660 (611-662) | - |
| zstd -9 of the tensor bytes | yes | 0.928 | 395 | 733 | - |
| zstd -19 of the tensor bytes (first 64 MiB) | yes | 0.929 | 4 | - | - |
| WeightPack v3 bits=32, floatzip | yes | 0.841 | 253 (250-293) | 222 (218-225) | 735 / 789 |
| WeightPack v3 bits=32, floatzip-huff | yes | 0.833 | 122 (122-127) | 97 (94-98) | 758 / 790 |
| floatzip file (coder zstd) | yes | 0.841 | 256 (253-259) | 256 (247-266) | 735 / 740 |
| floatzip file (coder huff) | yes | 0.833 | 123 (119-125) | 98 (98-102) | 758 / 743 |

**muon_s8_fp32w** (30.0 MB of tensors; exponent entropy 2.640 bits, split bound 0.871)

| method | lossless | size / raw | encode MB/s | decode MB/s | peak RSS MB: save / load (source alone: 253) |
|---|---|---|---|---|---|
| torch.save | yes | 1.002 | 1397 (839-1437) | 924 (297-1311) | 253 / 253 |
| zstd -1 of the file | yes | 0.933 | 657 (631-669) | 827 (824-827) | - |
| zstd -3 of the file | yes | 0.933 | 517 (478-525) | 818 (807-822) | - |
| zstd -9 of the file | yes | 0.933 | 370 | 820 | - |
| zstd -19 of the file (first 64 MiB) | yes | 0.933 | 4 | 713 | - |
| floatzip file (coder zstd) | yes | 0.873 | 273 (200-309) | 516 (383-525) | 267 / 255 |
| floatzip file (coder huff) | yes | 0.863 | 65 (61-75) | 88 (84-88) | 286 / 257 |

**muon_s32_fp32w** (50.4 MB of tensors; exponent entropy 4.231 bits, split bound 0.882)

| method | lossless | size / raw | encode MB/s | decode MB/s | peak RSS MB: save / load (source alone: 272) |
|---|---|---|---|---|---|
| torch.save | yes | 1.001 | 1226 (973-1702) | 1490 (1308-1620) | 272 / 272 |
| zstd -1 of the file | yes | 0.928 | 633 (515-657) | 789 (788-809) | - |
| zstd -3 of the file | yes | 0.928 | 513 (499-520) | 791 (786-796) | - |
| zstd -9 of the file | yes | 0.928 | 391 | 809 | - |
| zstd -19 of the file (first 64 MiB) | yes | 0.929 | 4 | 747 | - |
| floatzip file (coder zstd) | yes | 0.845 | 279 (219-291) | 351 (335-358) | 287 / 279 |
| floatzip file (coder huff) | yes | 0.835 | 98 (88-102) | 93 (93-93) | 305 / 279 |

**muon_s8_bf16w** (18.5 MB of tensors; exponent entropy 2.638 bits, split bound 0.790)

| method | lossless | size / raw | encode MB/s | decode MB/s | peak RSS MB: save / load (source alone: 241) |
|---|---|---|---|---|---|
| torch.save | yes | 1.002 | 1225 (728-1284) | 1063 (217-1193) | 242 / 241 |
| zstd -1 of the file | yes | 0.849 | 596 (589-651) | 719 (689-736) | - |
| zstd -3 of the file | yes | 0.849 | 418 (416-438) | 739 (697-739) | - |
| zstd -9 of the file | yes | 0.845 | 74 | 618 | - |
| zstd -19 of the file (first 64 MiB) | yes | 0.841 | 3 | 487 | - |
| floatzip file (coder zstd) | yes | 0.795 | 204 (129-242) | 432 (365-478) | 250 / 244 |
| floatzip file (coder huff) | yes | 0.777 | 55 (46-56) | 51 (51-53) | 271 / 246 |

**adamw_s32_fp32w** (69.3 MB of tensors; exponent entropy 4.621 bits, split bound 0.894)

| method | lossless | size / raw | encode MB/s | decode MB/s | peak RSS MB: save / load (source alone: 290) |
|---|---|---|---|---|---|
| torch.save | yes | 1.001 | 1168 (1035-1522) | 1499 (588-1570) | 290 / 290 |
| zstd -1 of the file | yes | 0.920 | 585 (557-586) | 783 (773-804) | - |
| zstd -3 of the file | yes | 0.921 | 511 (509-514) | 812 (810-815) | - |
| zstd -9 of the file | yes | 0.921 | 403 | 818 | - |
| zstd -19 of the file (first 64 MiB) | yes | 0.922 | 4 | - | - |
| floatzip file (coder zstd) | yes | 0.832 | 217 (212-246) | 368 (361-368) | 305 / 297 |
| floatzip file (coder huff) | yes | 0.824 | 105 (87-109) | 100 (93-101) | 323 / 298 |

## Review (independent re-measurement)

[floatzip_review.json](floatzip_review.json): the reviewer's own scripts, sizes from the file
sizes, bit-exactness checked with integer views, exponent entropy computed from the raw bits.

| check | engineer | reviewer |
|---|---|---|
| SmolLM2-135M bf16: floatzip / huff / WeightPack v2 / zstd -3 | 0.683 / 0.667 / 0.699 / 0.782 | 0.6833 / 0.6674 / 0.6992 / 0.7822, bit-exact |
| gpt2 fp32: floatzip / huff (without masks) | 0.764 / 0.757 (0.841 / 0.833) | 0.7641 / 0.7568 (0.8413 / 0.8333), bit-exact |
| 8-bit Muon checkpoint, step 450: floatzip / huff; weights alone | 0.873 / 0.863; 0.845 / 0.834 | 0.8731 / 0.8629; 0.8448 / 0.8335 |
| SmolLM2 exponent plane, bits: zstd -1 / -3 / -9 / -19, Huffman | 2.927 / 3.322 / 3.128 / 2.695, 2.686 | the same to 4 digits |
| SmolLM2 peak RSS MB, save / load: WeightPack v2, v3 | 1273 / 917, 512 / 492 | 1272 / 917, 512 / 491 (v2 save with the 0.3.0 code: 1508) |
| full fine-tune, `--ckpt_delta_base 1` checkpoint / plain floatzip / torch.save | 291.5 / 435.0 / 544.8 MB | 291.5 / 435.0 / 544.9 MB |
| resume from a CLI-written floatzip checkpoint (step 225) to the end of the budget | - | final val loss 2.7351692467927933 = run A's, every digit |
| pretraining delta, 225-step gap | 1.000 at 200 steps | 0.9999 |

Also: the default `weightpack.save` writes the same bytes as the 0.3.0 module (bits 32/16/8/4),
300 random bit flips of a file all raise `ValueError`, 8 fine-tune configurations (AdamW/Muon,
8/32-bit state, LoRA/full, `--quant 8/4/nf4`) decode to the torch checkpoint's state, and the
new tests catch 16 of 16 deliberate code mutations. One bug was fixed: a delta checkpoint
written with `lowmem.save_checkpoint(..., ref=path)` over its own reference was renamed over it
(the call succeeded; the file could not be decoded and the previous checkpoint was lost); this
and overwriting a file the reference depends on are now refused.
