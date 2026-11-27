"""--fused_step in bantam pretrain / finetune: the default path never builds a FusedStep, the
exact clip mode reproduces the default run, the second backward is charged to the budget,
resume is exact, and DDP is refused (in-process, tiny models)."""
import json
import os
import sys

import pytest
import torch
from test_finetune_fixtures import rows, run_args, save_model_dir, write_jsonl
from test_pretrain_cli import TINY, make_data

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bantamtrain import finetune as ft  # noqa: E402
from bantamtrain.cli import pretrain  # noqa: E402

CONST_LR = ["--sched", "wsd", "--warmup", "0", "--optim", "muon", "--lr", "1e-2"]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return make_data(tmp_path_factory.mktemp("tok"))


@pytest.fixture
def run(tmp_path, data):
    """pretrain.main in-process -> (exit status, run log or None)."""
    threads, rng = torch.get_num_threads(), torch.get_rng_state()
    out = str(tmp_path / "out")

    def _run(*extra, name="r", budget="5e8"):
        argv = ["--data", data, "--budget", budget, "--name", name, "--out", out] + TINY
        rc = pretrain.main(argv + [str(a) for a in extra])
        path = os.path.join(out, f"{name}.json")
        return rc, (json.load(open(path)) if os.path.exists(path) else None)
    _run.out = out
    yield _run
    torch.set_num_threads(threads)
    torch.set_rng_state(rng)


def test_default_path_never_builds_a_fused_step(run, monkeypatch):
    _, a = run("--optim", "muon", name="a")

    def boom(*a, **k):
        raise AssertionError("FusedStep built on the default path")
    monkeypatch.setattr(pretrain, "FusedStep", boom)
    _, b = run("--optim", "muon", "--fused_step", "0", name="b")
    assert a["args"]["fused_step"] == 0 and "fused_step_stats" not in a
    assert a["final_val_loss"] == b["final_val_loss"]
    assert [t["loss"] for t in a["train"]] == [t["loss"] for t in b["train"]]
    assert a["model_flops"] == b["model_flops"]


def test_fused_global_reproduces_the_default_run(run):
    """Constant LR (the budget fraction, which the second backward advances, then does not
    change the schedule): --fused_clip global == the default global clip, bit for bit."""
    ck = {}
    for name, extra in (("ref", []), ("fused", ["--fused_step", "1", "--fused_clip", "global"])):
        ck[name] = os.path.join(run.out, f"{name}.ckpt")
        rc, _ = run(*CONST_LR, "--stop_step", 4, "--ckpt_every", 4, "--ckpt", ck[name], *extra,
                    name=name, budget="1e15")
        assert rc == 0
    a, b = (torch.load(ck[n], weights_only=True) for n in ("ref", "fused"))
    assert a["model"].keys() == b["model"].keys()
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    assert b["progress"]["model_flops"] == pytest.approx(a["progress"]["model_flops"] * 5 / 3)
    assert b["log"]["fused_step_stats"]["two_pass_steps"] == 4


def test_fused_param_run_finishes_and_logs_clip_counts(run):
    _, a = run("--optim", "muon", name="a")
    _, b = run("--optim", "muon", "--fused_step", "1", name="b")
    st = b["fused_step_stats"]
    assert b["status"] == "finished" and st["steps"] == b["steps"] == a["steps"]
    assert b["model_flops"] == a["model_flops"]             # per-parameter clipping is free
    assert 0 <= st["global_over_clip"] <= st["steps"] and st["max_norm"] > 0
    assert abs(b["final_val_loss"] - a["final_val_loss"]) < 0.5


def test_fused_resume_matches_an_uninterrupted_run(run):
    common = ["--optim", "muon", "--state_bits", "8", "--fused_step", "1", "--zoom", "2:0.5,1:0.5"]
    _, a = run(*common, name="full")
    ck = os.path.join(run.out, "part.ckpt")
    run(*common, "--stop_step", 5, "--ckpt_every", 5, "--ckpt", ck, name="part")
    _, c = run(*common, "--resume", ck, name="part")
    assert [t["loss"] for t in a["train"]] == [t["loss"] for t in c["train"]]
    assert a["final_val_loss"] == c["final_val_loss"]
    assert a["fused_step_stats"] == c["fused_step_stats"]


def test_fused_step_is_refused_with_ddp(run, monkeypatch, capsys):
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(SystemExit) as e:
        run("--fused_step", "1")
    assert e.value.code == 2 and "single-process" in capsys.readouterr().err


@pytest.fixture(scope="module")
def chatml_dir(tmp_path_factory):
    return save_model_dir(tmp_path_factory.mktemp("chatml"), "chatml")


def _ft(model_dir, d, out, *extra):
    ft.main(run_args(model_dir, d, out, *extra))
    with open(os.path.join(out, "log.json")) as f:
        return json.load(f)


def test_finetune_fused_step(chatml_dir, tmp_path):
    """Full fine-tuning (bf16 weights, stochastic rounding, 8-bit AdamW), with and without
    activation checkpointing: --fused_clip global == the default; LoRA with --accum 2 and
    per-parameter clipping runs and counts its steps."""
    d = write_jsonl(tmp_path / "d.jsonl", rows(24))
    for ckpt in (0, 1):                  # 1: transformers' activation checkpointing
        common = ("--lora", 0, "--max_steps", 4, "--lr", 1e-3, "--grad_ckpt", ckpt)
        a = _ft(chatml_dir, d, tmp_path / f"a{ckpt}", *common)
        b = _ft(chatml_dir, d, tmp_path / f"b{ckpt}", *common, "--fused_step", 1,
                "--fused_clip", "global")
        assert [t["loss"] for t in a["train"]] == [t["loss"] for t in b["train"]]
        assert a["final_eval_loss"] == b["final_eval_loss"]
        assert b["fused_step_stats"]["two_pass_steps"] == 4
    c = _ft(chatml_dir, d, tmp_path / "c", "--max_steps", 3, "--accum", 2, "--fused_step", 1)
    assert c["fused_step_stats"]["steps"] == 3 and c["final_eval_loss"] == c["final_eval_loss"]
