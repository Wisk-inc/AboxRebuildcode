"""`bantam pretrain --state_bits 4`: runs, logs the smaller state, and stop + resume
reproduces an uninterrupted run exactly from a weights_only checkpoint."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMMON = ["--zoom", "2:0.5,1:0.5", "--d", "64", "--layers", "1", "--heads", "1", "--batch", "4",
          "--seq", "32", "--budget", "2e9", "--evals", "2", "--eval_seqs", "8",
          "--final_eval_seqs", "8", "--threads", "1", "--mix_fine", "0.3"]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("tok")
    rng = np.random.default_rng(0)
    rng.integers(0, 64, 200_000).astype(np.uint16).tofile(os.path.join(d, "train.bin"))
    rng.integers(0, 64, 5_000).astype(np.uint16).tofile(os.path.join(d, "val.bin"))
    json.dump({"vocab_size": 64, "eos_id": 0}, open(os.path.join(d, "meta.json"), "w"))
    return str(d)


def run(data, name, out, extra):
    env = {**os.environ, "OMP_NUM_THREADS": "1",
           "PYTHONPATH": ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")}
    r = subprocess.run([sys.executable, "-m", "bantamtrain", "pretrain", "--data", data,
                        "--name", name, "--out", out] + COMMON + extra,
                       cwd=out, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.load(open(os.path.join(out, f"{name}.json")))


@pytest.mark.parametrize("optim", ["muon", "adamw"])
def test_4bit_stop_and_resume_matches_uninterrupted(data, tmp_path, optim):
    out, extra = str(tmp_path), ["--optim", optim, "--state_bits", "4"]
    a = run(data, "full", out, extra)
    run(data, "part", out, extra + ["--ckpt_every", "10", "--stop_step", "20"])
    ckpt = os.path.join(out, "part.ckpt")
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)      # plain tensors only
    keys = {k for st in ck["opt"]["state"].values() for k in st}
    assert "m.q4" in keys or "buf.q4" in keys
    b = run(data, "part", out, extra + ["--resume", ckpt])
    assert [t["loss"] for t in a["train"]] == [t["loss"] for t in b["train"]]
    assert a["final_val_loss"] == b["final_val_loss"] and a["steps"] == b["steps"]
    e8 = run(data, "e8", out, ["--optim", optim, "--state_bits", "8"])
    assert a["optimizer_state_bytes"] < 0.6 * e8["optimizer_state_bytes"]


def test_resume_refuses_other_state_bits(data, tmp_path):
    out = str(tmp_path)
    run(data, "p", out, ["--optim", "muon", "--state_bits", "4", "--ckpt_every", "5",
                         "--stop_step", "5"])
    env = {**os.environ, "OMP_NUM_THREADS": "1",
           "PYTHONPATH": ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")}
    r = subprocess.run([sys.executable, "-m", "bantamtrain", "pretrain", "--data", data,
                        "--name", "p", "--out", out] + COMMON +
                       ["--optim", "muon", "--state_bits", "8",
                        "--resume", os.path.join(out, "p.ckpt")],
                       cwd=out, env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "state_bits" in r.stderr
