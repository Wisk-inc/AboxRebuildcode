"""`bantam pretrain --grow`: FLOP accounting by the current depth, the growth log, exact resume
across the growth point, argument checks, DDP, and the default path bit-identical to 0.3.0."""
import io
import json
import os
import socket
import subprocess
import sys
import tarfile

import numpy as np
import pytest
import torch

from bantamtrain.grow import idle_frozen
from bantamtrain.models import ZoomGPT
from bantamtrain.optim import build_optimizer, optimizer_flops

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_COMMIT = "93e1fcd"         # bantamtrain 0.3.0, before --grow
COMMON = ["--d", "32", "--layers", "4", "--heads", "1", "--seq", "32", "--batch", "4",
          "--budget", "3e9", "--evals", "4", "--eval_seqs", "8", "--final_eval_seqs", "8",
          "--threads", "1", "--optim", "muon"]
GROW = ["--grow", "2:0.3,4:0.7"]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("tok")
    rng = np.random.default_rng(0)
    rng.integers(0, 64, 200_000).astype(np.uint16).tofile(os.path.join(d, "train.bin"))
    rng.integers(0, 64, 5_000).astype(np.uint16).tofile(os.path.join(d, "val.bin"))
    json.dump({"vocab_size": 64, "eos_id": 0}, open(os.path.join(d, "meta.json"), "w"))
    return str(d)


def run(data, name, out, extra, check=True, root=ROOT):
    env = {**os.environ, "OMP_NUM_THREADS": "1",
           "PYTHONPATH": root + os.pathsep + os.environ.get("PYTHONPATH", "")}
    r = subprocess.run([sys.executable, "-m", "bantamtrain", "pretrain", "--data", data,
                        "--name", name, "--out", out] + extra,
                       cwd=out, env=env, capture_output=True, text=True)
    if check:
        assert r.returncode == 0, r.stderr[-3000:]
    return r


def load(out, name):
    return json.load(open(os.path.join(out, f"{name}.json")))


def test_flops_are_charged_at_the_current_depth(data, tmp_path):
    out = str(tmp_path)
    run(data, "g", out, COMMON + GROW)
    log = load(out, "g")
    m = ZoomGPT(64, 32, 4, 1)
    opt = build_optimizer(m, "muon", 1e-3, 0.1)
    cost, ocost = {4: m.flops_per_step(4, 32, 1)}, {4: optimizer_flops(opt)}
    m.depth = 2
    cost[2] = m.flops_per_step(4, 32, 1)
    with idle_frozen(m):
        ocost[2] = optimizer_flops(opt)
    assert cost[2] < cost[4] and ocost[2] < ocost[4]
    flops = oflops = 0.0                                  # replay the loop's accounting
    steps, depth = 0, []
    while flops / 3e9 < 1.0:
        L = 2 if flops / 3e9 < 0.3 - 1e-12 else 4
        flops, oflops, steps = flops + cost[L], oflops + ocost[L], steps + 1
        depth.append(L)
    assert log["steps"] == steps and log["model_flops"] == flops and log["opt_flops"] == oflops
    assert log["tokens"] == steps * 4 * 32
    ev, = log["grow"]["events"]
    assert ev["step"] == depth.index(4) and (ev["from"], ev["to"], ev["map"]) == (2, 4, [0, 1, 0, 1])
    assert ev["model_flops"] == ev["step"] * cost[2] and ev["frac"] >= 0.3
    assert len(ev["train_before"]) == 25 and len(ev["train_after"]) == 50
    assert "val_after_window" in ev and ev["val_after_window_step"] == ev["step"] + 50
    assert "recent_train" not in log["grow"]
    assert [e["depth"] for e in log["evals"]] == [2 if e["frac"] < 0.3 else 4 for e in log["evals"]]
    assert log["evals"][-1]["depth"] == 4 and log["status"] == "finished"
    # the same budget at full depth from the start takes fewer steps
    run(data, "full", out, COMMON)
    full = load(out, "full")
    assert full["steps"] < steps and "grow" not in full and "depth" not in full["evals"][0]


def test_zero_init_growth_keeps_the_loss_and_other_modes_run(data, tmp_path):
    out = str(tmp_path)
    run(data, "z", out, COMMON + GROW + ["--grow_init", "zero", "--zoom", "2:0.5,1:0.5"])
    ev = load(out, "z")["grow"]["events"][0]
    assert ev["val_after"] == ev["val_before"]           # the new blocks start as the identity
    for mode in ("copy", "reset"):
        run(data, mode, out, COMMON + GROW + ["--grow_state", mode, "--state_bits", "8"])
        assert load(out, mode)["grow"]["state"] == mode


@pytest.mark.parametrize("stop", [30, 50])               # before / inside the after-window
def test_resume_across_the_growth_point_is_exact(data, tmp_path, stop):
    out = str(tmp_path)
    run(data, "full", out, COMMON + GROW)
    run(data, "part", out, COMMON + GROW + ["--ckpt_every", "10", "--stop_step", str(stop)])
    ck = torch.load(os.path.join(out, "part.ckpt"), map_location="cpu", weights_only=True)
    a = load(out, "full")
    assert ck["progress"]["depth"] == (2 if stop < a["grow"]["events"][0]["step"] else 4)
    run(data, "part", out, COMMON + GROW + ["--resume", os.path.join(out, "part.ckpt")])
    b = load(out, "part")
    assert a["grow"] == b["grow"]
    assert [{**e, "train_time": 0} for e in a["evals"]] == [{**e, "train_time": 0} for e in b["evals"]]
    assert [t["loss"] for t in a["train"]] == [t["loss"] for t in b["train"]]
    for k in ("steps", "tokens", "model_flops", "opt_flops", "final_val_loss"):
        assert a[k] == b[k], k


def test_bad_grow_options_and_resume_changes_are_refused(data, tmp_path):
    out = str(tmp_path)
    for spec, msg in (("2:0.5,3:0.5", "last depth"), ("4:0.5,2:0.5", "increase"),
                      ("2-0.5", "bad stage")):
        r = run(data, "bad", out, COMMON + ["--grow", spec], check=False)
        assert r.returncode == 2 and msg in r.stderr, r.stderr[-1000:]
    r = run(data, "bad", out, COMMON + GROW + ["--grow_init", "noise"], check=False)
    assert r.returncode == 2
    run(data, "p", out, COMMON + GROW + ["--ckpt_every", "5", "--stop_step", "5"])
    r = run(data, "p", out, COMMON + ["--grow", "2:0.5,4:0.5", "--resume",
                                      os.path.join(out, "p.ckpt")], check=False)
    assert r.returncode == 2 and "'grow'" in r.stderr


# ------------------------------------------------------------------ DDP
DRIVER = """
import os, sys, torch
sys.path.insert(0, {root!r})
from bantamtrain.cli import pretrain
from bantamtrain.models import gpt
seen, orig = [], gpt.ZoomGPT.flops_per_step
def fps(self, *a, **k):                   # capture the training model
    if not seen:
        seen.append(self)
    return orig(self, *a, **k)
gpt.ZoomGPT.flops_per_step = fps
rc = pretrain.main()
torch.save(seen[0].state_dict(), os.path.join(os.environ["OUT"], "w%s.pt" % os.environ["RANK"]))
sys.exit(rc)
"""


def _port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.dist
def test_ddp_ranks_grow_identically(tmp_path, data):
    out = str(tmp_path / "out")
    os.makedirs(out)
    driver = tmp_path / "driver.py"
    driver.write_text(DRIVER.format(root=ROOT))
    args = [sys.executable, str(driver), "--data", data, "--name", "ddp", "--out", out,
            "--d", "16", "--layers", "2", "--heads", "1", "--seq", "32", "--batch", "4",
            "--threads", "1", "--budget", "1.2e9", "--evals", "4", "--eval_seqs", "8",
            "--final_eval_seqs", "8", "--optim", "muon", "--grow", "1:0.4,2:0.6"]
    port, procs = str(_port()), []
    for r in range(2):
        env = {**os.environ, "OMP_NUM_THREADS": "1", "WORLD_SIZE": "2", "RANK": str(r),
               "LOCAL_RANK": str(r), "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": port, "OUT": out}
        procs.append(subprocess.Popen(args, env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, text=True))
    try:
        res = [(p.wait(timeout=120), p.stderr.read()) for p in procs]
    finally:
        for p in procs:
            p.kill()
    assert [rc for rc, _ in res] == [0, 0], [e[-2000:] for _, e in res]
    log = json.load(open(os.path.join(out, "ddp.json")))
    assert len(log["grow"]["events"]) == 1 and log["status"] == "finished"
    w0, w1 = (torch.load(os.path.join(out, f"w{r}.pt"), weights_only=True) for r in range(2))
    assert all(torch.equal(w0[k], w1[k]) for k in w0)
    assert not torch.equal(w0["blocks.1.qkv.weight"], w0["blocks.0.qkv.weight"])


# ------------------------------------------------------------------ default path
def _base_package(dest):
    """bantamtrain as of BASE_COMMIT (git archive), or None outside a git checkout."""
    try:
        top = subprocess.run(["git", "-C", ROOT, "rev-parse", "--show-toplevel"],
                             capture_output=True, text=True, check=True).stdout.strip()
        rel = os.path.relpath(ROOT, top)
        tar = subprocess.run(["git", "-C", top, "archive", BASE_COMMIT, f"{rel}/bantamtrain"],
                             capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(dest, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(dest)
    return os.path.join(dest, rel)


def test_default_run_is_bit_identical_to_0_3_0(data, tmp_path):
    base = _base_package(str(tmp_path / "base"))
    if base is None:
        pytest.skip(f"needs the git history ({BASE_COMMIT})")
    which = subprocess.run([sys.executable, "-c", "import bantamtrain; print(bantamtrain.__file__)"],
                           cwd=str(tmp_path), capture_output=True, text=True,
                           env={**os.environ, "PYTHONPATH": base}).stdout
    assert which.startswith(base), which
    extra = COMMON + ["--zoom", "2:0.5,1:0.5", "--state_bits", "8", "--evals", "10"]
    for name, root in (("new", ROOT), ("old", base)):
        os.makedirs(tmp_path / name)
        run(data, name, str(tmp_path / name), extra, root=root)
    a, b = load(str(tmp_path / "new"), "new"), load(str(tmp_path / "old"), "old")
    assert [t["loss"] for t in a["train"]] == [t["loss"] for t in b["train"]]
    strip = ("train_time",)
    assert ([{k: v for k, v in e.items() if k not in strip} for e in a["evals"]]
            == [{k: v for k, v in e.items() if k not in strip} for e in b["evals"]])
    for k in ("steps", "tokens", "model_flops", "opt_flops", "model_flops_exact",
              "final_val_loss", "final_val_loss_eval_seqs", "opt_flops_per_step"):
        assert a[k] == b[k], k
    assert "grow" not in a and set(a) == set(b)


def test_summarize_resets_grow_for_the_baseline_recipe():
    sys.path.insert(0, os.path.join(ROOT, "experiments"))
    import summarize
    old = {"args": {"zoom": "1", "optim": "muon", "lr": 0.016, "seed": 0, "budget": 6.8e13},
           "final_val_loss": 2.7}                             # a log from before --grow
    new = {"args": {**old["args"], "seed": 1, "grow": "", "grow_init": "copy",
                    "grow_state": "keep"}, "final_val_loss": 2.7}
    grown = {"args": {**new["args"], "grow": "3:0.25,6:0.75", "grow_state": "reset"},
             "final_val_loss": 2.6}
    assert summarize.recipe(old) == summarize.recipe(new) != summarize.recipe(grown)
    assert summarize.recipe(grown, reset=True) == summarize.recipe(old, reset=True)
