"""Review of fusedstep: independent recount of the peak live tensor bytes of one training
step, normal vs FusedStep, from torch.profiler's allocator timeline
(torch.profiler._memory_profiler), not RSS and not MemTracker. One config per process:
    python experiments/fused_step_review_mem.py one <optim> <bits> <dtype> <ckpt> <batch> <fused>
    python experiments/fused_step_review_mem.py all  -> one JSON line per row
Results: results/upgrades04/fusedstep_review.json.
"""
import json
import os
import resource
import subprocess
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bantamtrain.fused_step import FusedStep  # noqa: E402
from bantamtrain.models import ZoomGPT  # noqa: E402
from bantamtrain.optim import build_optimizer  # noqa: E402


def tensor_bytes(obj, seen):
    tot = 0
    if torch.is_tensor(obj):
        st = obj.untyped_storage()
        if st.data_ptr() not in seen:
            seen.add(st.data_ptr())
            tot += st.nbytes()
    elif isinstance(obj, dict):
        for v in obj.values():
            tot += tensor_bytes(v, seen)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            tot += tensor_bytes(v, seen)
    elif hasattr(obj, "__dict__"):
        tot += tensor_bytes(vars(obj), seen)
    return tot


def one(optim, bits, dtype, ckpt, batch, fused):
    from torch.profiler import ProfilerActivity, profile
    from torch.profiler._memory_profiler import Action, Category
    torch.set_num_threads(1)
    torch.manual_seed(0)
    V, d, L, H, T = 4096, 768, 14, 12, 256
    m = ZoomGPT(V, d, L, H, grad_ckpt=bool(ckpt), block_size=T)
    if dtype == "bf16":
        m = m.to(torch.bfloat16)
    opt = build_optimizer(m, optim, 1e-3 if optim == "adamw" else 1.6e-2, 0.1, state_bits=bits)
    params = list(m.parameters())
    fs = FusedStep(opt, params, clip=1.0, clip_mode="param") if fused else None
    g = torch.Generator().manual_seed(1)

    def step():
        x = torch.randint(0, V, (batch, T + 1), generator=g)
        opt.zero_grad(set_to_none=True)
        loss = m(x[:, :T], x[:, 1:])
        if fs is not None:
            fs.backward(loss)
            fs.finish()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
    step()                                          # optimizer state now exists
    opt.zero_grad(set_to_none=True)
    seen = set()
    pre = tensor_bytes(params, seen)
    pre += tensor_bytes([opt.state[p] for p in params], seen)
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True, record_shapes=True,
                 with_stack=True) as prof:
        step()
    mp = prof._memory_profile()
    live = peak = 0
    glive = gpeak = 0
    sizes = {}
    for t, action, (key, ver), size in mp.timeline:
        if action == Action.CREATE:
            live += size
            sizes[(key, ver)] = size
        elif action == Action.DESTROY:
            live -= size
        cat = mp._categories.get(key, ver) if action in (Action.CREATE, Action.DESTROY) else None
        if cat == Category.GRADIENT:
            glive += size if action == Action.CREATE else -size
            gpeak = max(gpeak, glive)
        peak = max(peak, live)
    rec = {"optim": optim, "bits": bits, "dtype": dtype, "ckpt": ckpt, "batch": batch,
           "fused": fused, "preexisting_bytes": pre, "step_peak_new_bytes": peak,
           "peak_live_bytes": pre + peak, "peak_gradient_bytes": gpeak,
           "param_bytes": sum(p.numel() * p.element_size() for p in params),
           "ru_maxrss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    print("RESULT " + json.dumps(rec), flush=True)


CONFIGS = [("adamw", 8, "fp32", 1, 1), ("adamw", 8, "fp32", 0, 1), ("muon", 8, "fp32", 1, 1)]

if __name__ == "__main__":
    if sys.argv[1] == "one":
        a = sys.argv[2:]
        one(a[0], int(a[1]), a[2], int(a[3]), int(a[4]), int(a[5]))
    else:
        env = {**os.environ, "OMP_NUM_THREADS": "1", "MALLOC_MMAP_THRESHOLD_": "65536"}
        for c in CONFIGS:
            for fused in (0, 1):
                r = subprocess.run([sys.executable, __file__, "one", *map(str, c), str(fused)],
                                   env=env, capture_output=True, text=True)
                line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
                if not line:
                    print(r.stderr[-3000:])
                    raise SystemExit(1)
                rec = json.loads(line[0][7:])
                print(json.dumps(rec), flush=True)
