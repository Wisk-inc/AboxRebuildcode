"""--ckpt_codec floatzip: resumable pretrain / finetune checkpoints in floatzip format load
back bit-exactly (8-bit Muon state included) and resume exactly like torch.save ones; the
default codec still writes a torch.save file."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch
from test_finetune_fixtures import rows, run_args, save_model_dir, write_jsonl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bantamtrain import finetune as ft  # noqa: E402
from bantamtrain import floatzip, optim  # noqa: E402
from bantamtrain.cli import pretrain  # noqa: E402
from bantamtrain.device import Runtime  # noqa: E402
from bantamtrain.lowmem import QState, load_checkpoint, save_checkpoint  # noqa: E402
from bantamtrain.models import ZoomGPT  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V = 64


def _same(a, b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape and \
            np.array_equal(floatzip._bits(a), floatzip._bits(b))
    if isinstance(a, dict):
        return isinstance(b, dict) and list(a) == list(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("tok")
    rng = np.random.default_rng(0)
    rng.integers(0, V, 200_000).astype(np.uint16).tofile(os.path.join(d, "train.bin"))
    rng.integers(0, V, 5_000).astype(np.uint16).tofile(os.path.join(d, "val.bin"))
    json.dump({"vocab_size": V, "eos_id": 0}, open(os.path.join(d, "meta.json"), "w"))
    return str(d)


def _trained(bits, dtype=torch.float32):
    torch.manual_seed(0)
    m = ZoomGPT(V, 32, 1, 2).to(dtype)
    opt = optim.build_optimizer(m, "muon", 1e-2, 0.1, state_bits=bits, fused=False)
    for s in range(2):
        torch.manual_seed(s)
        x = torch.randint(0, V, (2, 17))
        opt.zero_grad()
        m(x[:, :16], x[:, 1:17], k=1).float().backward()
        opt.step()
    return m, opt


@pytest.mark.parametrize("bits,dtype", [(8, torch.float32), (32, torch.float32), (8, torch.bfloat16)])
def test_floatzip_checkpoint_equals_the_torch_one(tmp_path, data, bits, dtype):
    m, opt = _trained(bits, dtype)
    rt = Runtime(torch.device("cpu"), None, torch.amp.GradScaler("cpu", init_scale=256.0), False)
    stream = pretrain.ChunkStream(pretrain.open_tokens(data, "train"), 16, 0)
    log = {"args": {"name": "x"}, "evals": [{"step": 1, "val_loss": float("nan")}], "train": []}
    rng = np.random.default_rng(3)
    a, b = str(tmp_path / "a.ckpt"), str(tmp_path / "b.ckpt")
    pretrain.save_ckpt(a, m, opt, stream, {"flops": 1.5, "step": 2}, log, rng, rt)
    pretrain.save_ckpt(b, m, opt, stream, {"flops": 1.5, "step": 2}, log, rng, rt, codec="floatzip")
    assert not floatzip.is_floatzip(a) and floatzip.is_floatzip(b)
    assert torch.load(a, weights_only=True)["progress"]["step"] == 2      # default: torch.save
    ca, cb = pretrain.load_ckpt(a), pretrain.load_ckpt(b)
    ca["log"]["evals"][0]["val_loss"] = cb["log"]["evals"][0]["val_loss"] = 0.0   # nan != nan
    assert _same(ca, cb)
    assert os.path.getsize(b) < os.path.getsize(a)
    # the decoded state drives the optimizer exactly like the torch one
    outs = []
    for ck in (ca, cb):
        m2, opt2 = _trained(bits, dtype)
        m2.load_state_dict(ck["model"])
        pretrain.load_optimizer_state(opt2, ck["opt"])
        if bits == 8:
            assert any(isinstance(v, QState) for o in opt2.optimizers for st in o.state.values()
                       for v in st.values())
        torch.manual_seed(9)
        x = torch.randint(0, V, (2, 17))
        opt2.zero_grad()
        m2(x[:, :16], x[:, 1:17], k=1).float().backward()
        opt2.step()
        outs.append([p.detach().clone() for p in m2.parameters()])
    assert all(torch.equal(p, q) for p, q in zip(*outs))


def test_save_checkpoint_codecs(tmp_path):
    obj = {"w": torch.randn(300, 200), "step": 4, "t": (1, 2)}
    sizes = {c: save_checkpoint(obj, str(tmp_path / c), c) for c in ("torch", "floatzip", "floatzip-huff")}
    assert sizes["floatzip-huff"] <= sizes["floatzip"] < sizes["torch"]
    for c in sizes:
        back, legacy = load_checkpoint(str(tmp_path / c))
        assert not legacy and _same(back, obj) and not os.path.exists(str(tmp_path / c) + ".tmp")
    with pytest.raises(ValueError, match="codec"):
        save_checkpoint(obj, str(tmp_path / "x"), "gzip")


def test_a_delta_checkpoint_cannot_replace_its_reference(tmp_path):
    w = torch.randn(256, 512, generator=torch.Generator().manual_seed(0)) * 0.02
    a, b = str(tmp_path / "run.ckpt"), str(tmp_path / "b.ckpt")
    save_checkpoint({"w": w}, a, "floatzip")
    # the temporary file passes floatzip.save's own check, but the rename would destroy the
    # reference and leave a checkpoint that cannot be decoded
    with pytest.raises(ValueError, match="own reference"):
        save_checkpoint({"w": w + 1e-7}, a, "floatzip", ref=a)
    assert torch.equal(load_checkpoint(a)[0]["w"], w) and not os.path.exists(a + ".tmp")
    save_checkpoint({"w": w + 1e-7}, b, "floatzip", ref=a)          # into another file: fine
    assert floatzip.stats(b)["delta_tensors"] == 1
    with pytest.raises(ValueError, match="own reference"):           # b is a delta against a
        save_checkpoint({"w": w}, a, "floatzip", ref=b)
    with pytest.raises(ValueError, match="own reference"):
        floatzip.save(a, {"w": w}, ref=b)
    assert torch.equal(load_checkpoint(b)[0]["w"], w + 1e-7)


def _run(data, name, out, extra):
    env = {**os.environ, "OMP_NUM_THREADS": "1",
           "PYTHONPATH": ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")}
    common = ["--zoom", "2:0.5,1:0.5", "--d", "32", "--layers", "1", "--heads", "1", "--batch", "4",
              "--evals", "2", "--eval_seqs", "8", "--final_eval_seqs", "8", "--threads", "1",
              "--optim", "muon", "--state_bits", "8", "--mix_fine", "0.3", "--seq", "32",
              "--budget", "3e9"]
    r = subprocess.run([sys.executable, "-m", "bantamtrain", "pretrain", "--data", data, "--name", name,
                        "--out", out] + common + extra, cwd=out, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.load(open(os.path.join(out, f"{name}.json"))), r.stderr


def test_pretrain_resume_from_a_floatzip_checkpoint_matches_uninterrupted(data, tmp_path):
    out = str(tmp_path)
    a, _ = _run(data, "full", out, [])
    _run(data, "part", out, ["--ckpt_every", "10", "--stop_step", "20", "--ckpt_codec", "floatzip"])
    ckpt = os.path.join(out, "part.ckpt")
    assert floatzip.is_floatzip(ckpt)
    b, err = _run(data, "part", out, ["--resume", ckpt])   # resumes with the default codec
    assert "warning: --resume" not in err                  # the codec is not a run option
    assert [t["loss"] for t in a["train"]] == [t["loss"] for t in b["train"]]
    assert a["final_val_loss"] == b["final_val_loss"]
    assert (a["model_flops"], a["opt_flops"]) == (b["model_flops"], b["opt_flops"])


def test_finetune_resume_from_a_floatzip_checkpoint_matches_uninterrupted(tmp_path):
    model_dir = save_model_dir(tmp_path / "m", "chatml")
    d = write_jsonl(tmp_path / "d.jsonl", rows(24))
    common = ("--lora_dropout", 0.1, "--max_steps", 6, "--eval_every", 3, "--lr", 1e-2)

    def run(out, *extra):
        ft.main(run_args(model_dir, d, out, *common, *extra))
        return json.load(open(os.path.join(out, "log.json")))
    a = run(tmp_path / "full")
    run(tmp_path / "part", "--save_every", 3, "--stop_step", 3, "--ckpt_codec", "floatzip-huff")
    ck = tmp_path / "part" / "checkpoint"
    assert floatzip.is_floatzip(ck / "state.pt")
    st = ft.load_state(str(ck))
    assert st["step"] == 3 and st["trainable"] and isinstance(st["data"][0]["rng"], tuple)
    c = run(tmp_path / "part", "--resume", ck)
    assert [t["loss"] for t in a["train"]] == [t["loss"] for t in c["train"]]
    assert [e["eval_loss"] for e in a["evals"]] == [e["eval_loss"] for e in c["evals"]]


def test_finetune_checkpoint_as_delta_against_the_base_model(tmp_path):
    model_dir = save_model_dir(tmp_path / "m", "chatml")
    assert os.path.exists(os.path.join(model_dir, "model.safetensors"))
    d = write_jsonl(tmp_path / "d.jsonl", rows(24))
    common = ("--lora", 0, "--max_steps", 6, "--eval_every", 3, "--lr", 1e-5)   # bf16 weights

    def run(out, *extra):
        ft.main(run_args(model_dir, d, out, *common, *extra))
        return json.load(open(os.path.join(out, "log.json")))
    a = run(tmp_path / "full")
    run(tmp_path / "plain", "--save_every", 3, "--stop_step", 3, "--ckpt_codec", "floatzip")
    run(tmp_path / "part", "--save_every", 3, "--stop_step", 3, "--ckpt_codec", "floatzip",
        "--ckpt_delta_base", 1)
    ck = tmp_path / "part" / "checkpoint"
    st = floatzip.stats(ck / "state.pt")
    assert st["delta_tensors"] > 0                         # fp32 base rounded to bf16, then XOR
    plain = tmp_path / "plain" / "checkpoint"
    assert os.path.getsize(ck / "state.pt") < 0.8 * os.path.getsize(plain / "state.pt")
    assert _same(ft.load_state(str(ck))["trainable"], ft.load_state(str(plain))["trainable"])
    c = run(tmp_path / "part", "--resume", ck)
    assert [t["loss"] for t in a["train"]] == [t["loss"] for t in c["train"]]
    assert [e["eval_loss"] for e in a["evals"]] == [e["eval_loss"] for e in c["evals"]]
    with pytest.raises(SystemExit):
        ft.main(run_args(model_dir, d, tmp_path / "x", *common, "--ckpt_delta_base", 1))   # codec torch
