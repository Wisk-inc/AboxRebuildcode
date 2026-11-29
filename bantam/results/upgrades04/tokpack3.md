# TokPack v3 (context-rank transform): measurements

TinyStories tok4k (vocab 4096), the deduplicated streams decoded from the existing v2 packs.
One CPU thread on the shared 4-core sandbox. Python 3.13, numpy 2.5.3, zstandard 0.25.0
(libzstd 1.5.7). Sizes count chunks, zstd dictionary and v3 model (`payload_bytes`); file
sizes add header, offsets and rank table. All v3 packs round-trip exactly; every train
token was compared.

## Size

| stream | method | random access | bits/token | vs v2 |
|---|---|---|---|---|
| train, 116.8M | uint16 | yes | 16.000 | |
| | v2: rank remap, LEB128, zstd-19 + 1 MB dictionary, 16K chunks | yes | 5.974 | |
| | **v3: order-2/1 context ranks, LEB128, zstd-19 + dictionary, 16K chunks, segment 128** | yes | **5.045** | **−15.6 %** |
| | empirical H0 / H1 / H2 / H3 (in-sample, statistics free) | n/a | 8.660 / 5.186 / 3.887 / 2.940 | |
| val, 4.9M | v2 | yes | 6.522 | |
| | v3 | yes | 6.040 | −7.4 % |
| | H0 / H1 / H2 / H3 | n/a | 8.662 / 5.087 / 3.439 / 2.134 | |
| first 16M of train | v2 (own dictionary) | yes | 6.172 | |
| | v3 (own model and dictionary) | yes | 5.640 | −8.6 % |
| | zstd-19 `--long=27`, whole stream of v2 ranks | no | 5.403 | |
| | xz -9e, whole stream of v2 ranks | no | 5.260 | |
| | adaptive PPM-C, order 1 / 2 / 3 (one pass, pays for learning) | no | 5.356 / 4.646 / 4.646 | |
| | H0 / H1 / H2 / H3 | n/a | 8.661 / 5.149 / 3.678 / 2.506 | |

v3 on train: 73.70 MB file (v2: 87.27 MB); model 2.02 MB, dictionary 1.05 MB. Model: 150,806
order-2 contexts, 1.42M order-2 and 0.37M order-1 entries, 2^21 hash buckets, built from the first
2^25 tokens. Write time 156 s; peak RSS 846 MB (includes pages of the memory-mapped source).

## Segment length and chunk size

Stream bits only, on train tokens 40M to 48M (outside the model sample), with the same model and a
1 MB dictionary (`tokpack3_tradeoff.json`):

| format | chunk | segment | stream bits/token |
|---|---|---|---|
| v2 | 16384 | | 5.905 |
| v2 | 65536 | | 5.869 |
| v3 | 16384 | 64 | 4.940 |
| v3 | 16384 | **128 (default)** | 4.890 |
| v3 | 16384 | 256 | 4.866 |
| v3 | 16384 | 1024 | 4.848 |
| v3 | 65536 | 128 | 4.864 |

Model settings, estimated for the whole train split from an in-sample and an out-of-sample 8M piece
(scratch sweep, not a full pack): order-2 thresholds (contexts ≥ 4/8/16, entries ≥ 2/2/3) moved the
total by ≤ 0.02 bits/token. Building the model from the whole split instead of 2^25 tokens: ≤ 0.04
smaller, with a 4.4 MB model and 1.46 GB peak RSS to build. A bigger dictionary trades stream bits
for dictionary bits one for one. zstd level 22 gave the same size as 19.

## Decode speed

Wall clock, three repeats (min to max), cold cache for each measurement (`tokpack3_train.json`):

| read pattern | v2 | v3 |
|---|---|---|
| 64 random chunks, one at a time | 26.5-26.9M tokens/s | 8.4-8.5M tokens/s |
| one 16M-token read (v3: 16 chunks per batch) | 25.1-26.6M tokens/s | 20.4-22.8M tokens/s |
| `stream(256)`, 20M tokens | 21.1-24.4M tokens/s | 20.4-21.0M tokens/s |
| 16 random 260-token windows, one `read()` each | 10.1-10.5 ms | 31.2-34.6 ms |
| 16 random 260-token windows, `read_many` (used by `bantam pretrain`) | 9.9-12.9 ms | 2.7-2.8 ms |

A reader holds 24 MB of v3 decode tables and 20.6 MB of model arrays for the train pack (array
`nbytes`, `tokpack3_reader_ram.json`); counted with tracemalloc it held 65 MB, because two model
arrays were views pinning the whole decoded model buffer. Fixed in review: 50 MB (105 MB peak while
the model loads; v2: 2 MB), see below. The isolated-chunk decode misses the 20M tokens/s target. A
chunk is 128 lanes, and each of the ~128 numpy steps costs ~12 µs whatever the width. The batched
paths reach it: 4096 lanes decode at ~46-49M tokens/s.

## Commands

    OMP_NUM_THREADS=1 python3 experiments/tokpack3_eval.py --src TMP/train.npy \
        --v2 /home/user/data/tinystories/tok4k/train.tokpack --work TMP/work_train \
        --out results/upgrades04/tokpack3_train.json --reps 3        # and the same for val
    OMP_NUM_THREADS=1 python3 experiments/tokpack3_tradeoff.py --src TMP/train.npy \
        --out results/upgrades04/tokpack3_tradeoff.json
    OMP_NUM_THREADS=1 python3 experiments/tokpack3_refs.py --src TMP/train.npy \
        --out results/upgrades04/tokpack3_refs_train.json --max_order 3   # peaked at 2.4 GB RSS
    OMP_NUM_THREADS=1 python3 experiments/tokpack3_refs.py --src TMP/train.npy --n 16777216 --whole \
        --out results/upgrades04/tokpack3_refs_slice16m.json
    OMP_NUM_THREADS=1 python3 experiments/tokpack3_ppm.py TMP/train.npy 4096 16777216 4

TMP/train.npy and TMP/val.npy are copies decoded from the v2 packs (the data directory was only read).

## Review (adversarial re-measurement, `tokpack3_review.json`)

The source streams were decoded again from the v2 packs with the original 0.3.0 reader, and the
measurements above were re-run on the same machine.

| claim | engineer | reviewer |
|---|---|---|
| train v3 size | 73,636,941 B payload, 5.045 bits/token | identical bytes (73,702,534-byte file, 5.050 bits/token incl. header) |
| train exact round trip | batched long reads | also every chunk one at a time, a pure-Python decoder written from the format description (12 chunks), 40 random `read_many` batches (lengths 1-40000): all exact |
| val v3 size | 6.040 bits/token | identical bytes; exact (same three checks) |
| H0 / H1 (full train), H2 (first 16M) | 8.660 / 5.186 / 3.678 | 8.660 / 5.186 / 3.678 (independent bincount / sort code) |
| isolated chunk decode, v3 / v2 | 8.4-8.5M / 26.5-26.9M tok/s | 8.0-8.3M / 26.8-27.4M tok/s |
| long read, v3 / v2 | 20.3-22.8M / 25.1-26.6M tok/s | 18.5-21.3M / 26.6-26.9M tok/s |
| `stream(256)`, v3 / v2 | 20.4-21.0M / 21.1-24.4M tok/s | 20.0-20.1M / 21.8-24.5M tok/s |
| 16 x 260 windows, `read_many`, v3 / v2 | 2.7-2.8 / 9.9-12.9 ms | 2.7-2.9 / 9.8-11.9 ms |
| default v2 writer byte-identical to 0.3.0 | golden-hash test | also the real val split at defaults (sha256 equal) |
| first 4M train tokens, v3 vs v2 (METHOD.md, no JSON before) | 6.11 vs 6.57 | 6.09 vs 6.55 |
| 120K i.i.d. Zipf tokens, v3 vs v2 (METHOD.md, no JSON before) | 139 vs 124 KB | 137 vs 121 KB payload (140 vs 123 KB files) |
| train write | 156 s, 846 MB peak RSS | 211 s, 910 MB (busier machine; RSS includes mapped source pages) |

Found and fixed in review:

- `--segment` above `--chunk` produced the same bytes but readers decoded padded lanes of the
  segment length: 400K val tokens with chunk 1024 took 17.0 s to read at segment 65536 vs 0.29 s at
  1024. The writer now stores min(segment, chunk) and readers clamp the header value.
- A deserialized model kept len1/len2 as views of the whole decoded value buffer (+17 MB per open
  train pack). They are copied now.
- The `read_many` gap is mostly not the format: zstd is ~1.0 ms of v2's ~11.5 ms per batch, the rest
  is varint-decoding whole chunks, which v2 could also skip. The docs now say so.
