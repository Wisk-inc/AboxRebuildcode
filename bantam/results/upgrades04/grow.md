# Progressive depth growth (`--grow`)

Baseline (plain Muon, n=3 seeds): final val 2.7370 ± 0.0118, 2.06 ± 0.28 s/step (6 layers, 5 runs). Conditions and commands: grow.json.

| run | grow | init/state | final val | vs base | vs same recipe without --grow | steps | tokens | compute to match | val before/after growth | val 50 steps after | s/step by depth |
|---|---|---|---|---|---|---|---|---|---|---|---|
| grow_3-25_s0 | 3:0.25,6:0.75 | copy/keep | 2.6569 | -0.080 | -0.080 (n=3) | 529 | 2.17M | 1.19x (ok) | 3.0512 / 3.3003 | 2.9183 | 3: 1.24, 6: 2.14 |
| grow_3-25_s1 | 3:0.25,6:0.75 | copy/keep | 2.6707 | -0.066 | -0.066 (n=3) | 529 | 2.17M | 1.16x (ok) | 3.0692 / 3.2883 | 2.9412 | 3: 1.24, 6: 2.15 |
| grow_best_3-25_s0 | 3:0.25,6:0.75 | copy/keep | 2.5558 | -0.181 | -0.034 (n=2) | 485 | 2.74M | 1.53x (ok) | 3.9245 / 4.3743 | 2.9786 | 3: 1.68, 6: 2.32 |
| grow_best_3-25_s1 | 3:0.25,6:0.75 | copy/keep | 2.5463 | -0.191 | -0.043 (n=2) | 485 | 2.74M | 1.57x (ok) | 3.9606 / 4.3640 | 2.9854 | 3: 1.69, 6: 2.32 |
| **grow_3-25 (mean of 2)** |  |  | **2.6638 ± 0.0098** | -0.073 |  |  |  | 1.18x (ok) |  |  |  |
| **grow_best_3-25 (mean of 2)** |  |  | **2.5511 ± 0.0067** | -0.186 |  |  |  | 1.55x (ok) |  |  |  |

References (results/llm, same protocol): up_qknorm_zoom 2.5894 ± 0.0057 (1.41x); up_qknorm 2.6385 ± 0.0029 (1.24x); up_zoom_2-33_bs2 2.6795 ± 0.0053 (1.14x). up_qknorm_zoom is --recipe best.

final val: the first 2048 val windows. val before/after growth and 50 steps after: the periodic eval subset (first 256 windows; reads lower). s/step: wall time, 1 thread, shared machine.
