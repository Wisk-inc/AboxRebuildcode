"""--act_bits / --act_offload in bantam pretrain and bantam finetune (tiny, in-process)."""
import json
import os

import pytest
import torch
from test_finetune_fixtures import rows, run_args, save_model_dir, write_jsonl
from test_pretrain_cli import TINY, make_data

from bantamtrain import finetune as ft
from bantamtrain.cli import pretrain


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return make_data(tmp_path_factory.mktemp("tok"))


def _pretrain(data, out, name, *extra):
    threads, rng = torch.get_num_threads(), torch.get_rng_state()
    try:
        pretrain.main(["--data", data, "--budget", "5e8", "--name", name, "--out", out, *TINY,
                       *map(str, extra)])
    finally:
        torch.set_num_threads(threads)
        torch.set_rng_state(rng)
    with open(os.path.join(out, f"{name}.json")) as f:
        return json.load(f)


def test_pretrain_default_path_is_unchanged_and_act_bits_runs(data, tmp_path):
    out = str(tmp_path)
    base = _pretrain(data, out, "base")
    zero = _pretrain(data, out, "zero", "--act_bits", 0, "--act_offload", 0)
    assert "act_mem" not in base and "act_mem" not in zero        # run-log format unchanged
    assert [t["loss"] for t in base["train"]] == [t["loss"] for t in zero["train"]]
    assert base["final_val_loss"] == zero["final_val_loss"]
    for bits in (8, 4):
        log = _pretrain(data, out, f"a{bits}", "--act_bits", bits)
        am = log["act_mem"]
        assert am["bits"] == bits and am["stochastic"] == (bits == 4) and am["regions"] == 3
        assert am["stats"]["packed"] > 0 and am["stats"]["forwards"] == log["steps"]
        assert am["packed_bytes_per_forward"] < am["raw_bytes_per_forward"] / (3 if bits == 8 else 6)
        assert log["evals"][0]["val_loss"] == base["evals"][0]["val_loss"]   # same init
        assert abs(log["final_val_loss"] - base["final_val_loss"]) < 0.05
        assert log["args"]["act_bits"] == bits


def test_pretrain_block_scope(data, tmp_path):
    log = _pretrain(data, str(tmp_path), "blk", "--act_bits", 8, "--act_scope", "block")
    assert log["act_mem"]["scope"] == "block" and log["act_mem"]["regions"] == 1
    assert log["act_mem"]["stats"]["packed"] > 0


@pytest.mark.parametrize("bad", [["--grad_ckpt", "1"], ["--compile"]])
def test_pretrain_refuses_act_bits_with_checkpointing_or_compile(data, tmp_path, bad):
    with pytest.raises(SystemExit) as e:
        _pretrain(data, str(tmp_path), "x", "--act_bits", 8, *bad)
    assert e.value.code == 2


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    return save_model_dir(tmp_path_factory.mktemp("chatml"), "chatml")


@pytest.fixture(scope="module")
def jsonl(tmp_path_factory):
    return write_jsonl(tmp_path_factory.mktemp("data") / "d.jsonl", rows(24))


def _finetune(model_dir, jsonl, out, *extra):
    ft.main(run_args(model_dir, jsonl, out, "--max_steps", 3, *extra))
    with open(os.path.join(out, "log.json")) as f:
        return json.load(f)


def test_finetune_act_bits(model_dir, jsonl, tmp_path):
    base = _finetune(model_dir, jsonl, tmp_path / "base")
    log = _finetune(model_dir, jsonl, tmp_path / "a8", "--act_bits", 8)
    assert "act_mem" not in base
    am = log["act_mem"]
    assert am["bits"] == 8 and am["regions"] == 10 and am["stats"]["packed"] > 0
    assert am["stats"]["dedup"] > 0                       # q/k/v and gate/up share inputs
    # the chunked loss calls the decoder directly: its root hooks still count the forwards
    # and refer the o_proj input to the attention output (one per layer and forward)
    assert am["stats"]["forwards"] > 0 and am["stats"]["shared"] == 2 * am["stats"]["forwards"]
    assert log["evals"][0]["eval_loss"] == base["evals"][0]["eval_loss"]
    assert abs(log["final_eval_loss"] - base["final_eval_loss"]) < 0.05
    with pytest.raises(SystemExit) as e:
        _finetune(model_dir, jsonl, tmp_path / "bad", "--act_bits", 8, "--grad_ckpt", 1)
    assert e.value.code == 2
