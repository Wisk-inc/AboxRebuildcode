"""Default path unchanged (upgrade opt4bit): 32- and 8-bit training trajectories of this
tree vs an export of an older tree (e.g. 0.3.0) must be bit-identical.

    git archive 93e1fcd bantam/bantamtrain | tar -x -C /tmp/base
    python3 experiments/u4_opt4bit_identity.py --base /tmp/base/bantam --out results/upgrades04/opt4bit_identity.json
"""
import argparse
import json
import os
import subprocess
import sys

CHILD = r"""
import hashlib, sys, torch
sys.path.insert(0, sys.argv[1])
from bantamtrain.models import ZoomGPT
from bantamtrain.optim import build_optimizer
torch.set_num_threads(1)
out = {}
for optim in ("muon", "adamw"):
    for bits in (32, 8):
        for dtype in (torch.float32, torch.bfloat16):
            torch.manual_seed(0)
            m = ZoomGPT(512, 128, 2, 2, zoom_ks=[2]).to(dtype)
            opt = build_optimizer(m, optim, 1e-2, 0.1, state_bits=bits, fused=False)
            for i in range(6):
                x = torch.randint(0, 512, (2, 34), generator=torch.Generator().manual_seed(i))
                k = 2 if i % 2 == 0 else 1
                loss = m(x[:, :32], x[:, k:32 + k], k=k)
                opt.zero_grad(set_to_none=True)
                loss.float().backward()
                opt.step()
            h = hashlib.sha256()
            for p in m.parameters():
                h.update(p.detach().float().numpy().tobytes())
            for st in opt.state_dict()["state"].values():
                for k2 in sorted(st):
                    v = st[k2]
                    if torch.is_tensor(v):
                        h.update(v.detach().cpu().reshape(-1).contiguous().view(torch.uint8).numpy().tobytes())
            out[f"{optim}_{bits}bit_{str(dtype)[6:]}"] = h.hexdigest()
print(repr(out))
"""


def run(root):
    env = dict(os.environ, OMP_NUM_THREADS="1")
    r = subprocess.run([sys.executable, "-c", CHILD, root], capture_output=True, text=True,
                       env=env)
    if r.returncode:
        raise RuntimeError(r.stderr)
    return eval(r.stdout.strip().splitlines()[-1])      # noqa: S307 - our own child's repr


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="project dir of the older tree")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    old, new = run(os.path.abspath(a.base)), run(here)
    same = {k: old[k] == new[k] for k in old}
    rec = {"what": "sha256 of parameters + optimizer state after 6 steps (ZoomGPT 512x128, "
                   "2 layers, zoom 2), this tree vs --base",
           "command": "python3 " + " ".join(sys.argv), "base": os.path.abspath(a.base),
           "identical": same, "all_identical": all(same.values()), "old": old, "new": new}
    json.dump(rec, open(a.out, "w"), indent=1)
    print(json.dumps(same, indent=1), "all identical:", all(same.values()))
    return 0 if all(same.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
