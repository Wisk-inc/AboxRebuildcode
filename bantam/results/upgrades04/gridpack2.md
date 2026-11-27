# gridpack2: GridPack v2 for ERA5 fields

Opt-in format (`bantam pack-era5 --format 2`). Same quantizer as v1, so the same
`--err_frac` stores the same integers and decodes to bit-identical floats; the integers are
coded with a fitted integer linear predictor (11 features, per channel and latitude row),
a longitude difference, zigzag and context-split zstd streams. Method: docs/METHOD.md §9.4.

Data: ERA5 2010-2018, 13,148 six-hourly steps x 6 channels x 32 x 64 (646.3 MB float32),
`/home/user/data/era5_64x32` (read only). One thread on a shared 4-core CPU sandbox;
Python 3.13, numpy 2.5.3, zstandard 0.25.0, torch 2.15.0+cpu.

## Size, error and speed (`gridpack2_bench.json`)

```
OMP_NUM_THREADS=1 python3 experiments/gridpack2_bench.py --data /home/user/data/era5_64x32 \
    --out results/upgrades04/gridpack2_bench.json --err_fracs 0.05,0.01,0.02,0.1,0.2,0.001,0.0001 --reps 2
```

Decode = `read_chunk` over every chunk (what `bantam weather` does), two runs. "Same floats"
= every decoded value equal to the v1 pack's. The bound was checked on every value in float64.

| err_frac | format | predictor | zstd | MB | vs float32 | bits/value | write s | decode s | same floats as v1 | bound holds |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.05 | 1 | temporal-delta | 10 | 123.4 | 5.24x | 6.11 | 28 | 3.0, 3.0 | | yes |
| 0.05 | 2 | lpc | 19 | **81.1** | **7.97x** | **4.02** | 37 | 10.1, 10.1 | yes | yes |
| 0.05 | 2 | delta | 19 | 100.5 | 6.43x | 4.98 | 17 | 5.2, 5.0 | yes | yes |
| 0.05 | 2 | lpc | 3 | 81.9 | 7.90x | 4.05 | 24 | 10.6, 10.3 | yes | yes |
| 0.01 | 1 | temporal-delta | 10 | 171.3 | 3.77x | 8.48 | 9 | 2.2, 2.2 | | yes |
| 0.01 | 2 | lpc | 19 | 127.4 | 5.07x | 6.31 | 45 | 11.6, 11.4 | yes | yes |
| 0.02 | 1 | temporal-delta | 10 | 153.0 | 4.22x | 7.58 | 12 | 2.7, 2.4 | | yes |
| 0.02 | 2 | lpc | 19 | 106.8 | 6.05x | 5.29 | 35 | 11.1, 10.7 | yes | yes |
| 0.1 | 1 | temporal-delta | 10 | 103.1 | 6.27x | 5.11 | 14 | 2.2, 2.2 | | yes |
| 0.1 | 2 | lpc | 19 | 63.9 | 10.12x | 3.16 | 46 | 10.4, 10.4 | yes | yes |
| 0.2 | 1 | temporal-delta | 10 | 85.2 | 7.58x | 4.22 | 16 | 2.2, 2.2 | | yes |
| 0.2 | 2 | lpc | 19 | 49.6 | 13.02x | 2.46 | 65 | 10.8, 10.6 | yes | yes |
| 0.001 | 1 | temporal-delta | 10 | 217.4 | 2.97x | 10.77 | 10 | 2.5, 2.2 | | yes |
| 0.001 | 2 | lpc | 19 | 202.1 | 3.20x | 10.01 | 90 | 11.9, 12.1 | yes | yes |
| 0.0001 | 1 | | | v1 cannot (int16 range; needs err_frac >= 0.000803) | | | | | | |
| 0.0001 | 2 | lpc | 19 | 269.9 | 2.39x | 13.36 | 42 | 11.8, 12.2 | | yes |

Per channel at err_frac 0.05 (v2 lpc; errors are identical to v1's):

| channel | bound | max err | RMS err | v2 bits/value |
|---|---|---|---|---|
| z500 | 11.38 | 11.38 | 6.568 | 3.38 |
| t850 | 0.06196 | 0.06195 | 0.03576 | 4.48 |
| t2m | 0.1181 | 0.1181 | 0.06819 | 3.56 |
| u10 | 0.07679 | 0.07679 | 0.04434 | 4.57 |
| v10 | 0.0927 | 0.09269 | 0.05351 | 4.53 |
| msl | 12.5 | 12.49 | 7.214 | 3.60 |

Peak RSS of reading the whole pack into one float32 array (VmHWM of a fresh process; the
array is 616 MiB): v1 778 MiB, v2 lpc 742 MiB, v2 delta 760 MiB.

Write and decode times are single wall-clock runs on a shared host (the first v1 write
took 28 s, later v1 writes 9 to 16 s).

## Chunk length (`gridpack2_chunks.json`, first 2048 steps, err_frac 0.05)

```
OMP_NUM_THREADS=1 python3 experiments/gridpack2_bench.py --data /home/user/data/era5_64x32 \
    --out results/upgrades04/gridpack2_chunks.json --steps 2048 --chunks 1,8,16,64,256 \
    --err_fracs 0.05 --extra 0 --reps 1
```

| chunk | v1 vs float32 | v2 lpc vs float32 | v1 decode s | v2 decode s |
|---|---|---|---|---|
| 1 | 3.75x | 5.30x | 0.34 | 0.93 |
| 8 | 4.77x | 7.15x | 0.37 | 1.58 |
| 16 | 5.01x | 7.59x | 0.35 | 1.58 |
| 64 | 5.24x | 7.97x | 0.43 | 1.53 |
| 256 | 5.32x | 8.07x | 0.59 | 1.77 |

## Training is unaffected (`gridpack2_weather_compare.json`)

`bantam pack-era5` (v1 default, and `--format 2`) into two scratch copies of the data dir,
then `bantam weather --budget 5e12 --optim muon --lr 1.6e-2 --threads 1` from each
(`gridpack2_weather_v1.json`, `gridpack2_weather_v2.json`; exact commands in the compare JSON).

| | v1 pack | v2 pack |
|---|---|---|
| pack file | 123.4 MB | 81.1 MB |
| pack-era5 wall, peak RSS | 24.9 s, 1928 MiB | 57.5 s, 1999 MiB |
| data source used | gridpack | gridpack |
| final val loss | 0.463606 | 0.463606 |
| every eval and training loss | | identical to v1 |
| weather process wall, peak RSS | 159.8 s, 1451 MiB | 168.5 s, 1453 MiB |

## Verdict

At the default bound the pack is 0.66x the size of v1 (7.97x instead of 5.24x vs float32),
with the same values, so training results do not change. The cost is decoding: 3.4x to 4.7x
slower (10-12 s instead of 2.5-3 s for the whole dataset, once per training run), and a slower
write. The gain is larger at looser bounds (0.58x at 0.2) and small at very tight ones
(0.93x at 0.001). v2 also allows bounds below v1's int16 limit.

## Review re-measurement (`gridpack2_review.json`)

An independent script (source embedded in the JSON) wrote v1 and v2 packs of the full
dataset, compared every decoded chunk of v2 with v1 using both decoders, checked
`|x_hat - x| <= err_frac * diff_std` in float64 against meta.json, and timed decoding three
times. File sizes are `os.path.getsize` of the written files.

| err_frac | v1 bytes | v2 lpc bytes | v2 / v1 | same floats | bound holds | v1 decode s | v2 decode s |
|---|---|---|---|---|---|---|---|
| 0.05 | 123,386,353 (5.238x) | 81,150,568 (7.964x) | 0.658 | yes | yes | 2.65, 2.45, 2.68 | 10.59, 11.09, 10.49 |
| 0.2 | 85,250,836 (7.581x) | 49,652,241 (13.016x) | 0.582 | yes | yes | 2.69, 2.61, 2.70 | 11.46, 11.46, 10.56 |
| 0.001 | 217,438,381 (2.972x) | 202,148,607 (3.197x) | 0.930 | yes | yes | 2.84, 2.55, 2.47 | 11.71, 12.14, 11.93 |

Sizes, ratios and errors reproduce. Decoding is 4.0x to 4.7x slower in this rerun (3.4x in
the engineer's run). At the same zstd level the gain holds: v1 at level 19 is 119,186,377
bytes (write 150 s), so v2/v1 = 0.681 at level 19; v2 lpc at level 10 is 82,661,432 bytes,
0.670 of v1 at level 10. A v1 pack of the real data written by the 93e1fcd code and by this
branch has the same sha256.
