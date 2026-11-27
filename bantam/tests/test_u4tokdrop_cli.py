"""bantam pretrain --tokdrop: the run log, the budget, resume, and the default path."""
import json
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_pretrain_cli import make_data  # noqa: E402

from bantamtrain.cli import pretrain  # noqa: E402

SMALL = ["--d", "32", "--layers", "4", "--heads", "2", "--seq", "64", "--batch", "4",
         "--threads", "1", "--evals", "2", "--eval_seqs", "8", "--final_eval_seqs", "16",
         "--optim", "muon", "--lr", "1.6e-2"]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return make_data(tmp_path_factory.mktemp("tok"))


@pytest.fixture
def run(tmp_path):
    threads, rng = torch.get_num_threads(), torch.get_rng_state()
    out = str(tmp_path / "out")

    def _run(data, *extra, name="r", budget="2e9"):
        argv = ["--data", data, "--budget", budget, "--name", name, "--out", out] + SMALL
        code = pretrain.main(argv + [str(a) for a in extra])
        path = os.path.join(out, f"{name}.json")
        return code, (json.load(open(path)) if os.path.exists(path) else None)
    _run.out = out
    yield _run
    torch.set_num_threads(threads)
    torch.set_rng_state(rng)


def test_tokdrop_run_charges_kept_positions_and_ends_full(data, run):
    code, base = run(data, name="base", budget="1e10")
    assert code == 0 and "tokdrop" not in base and "tokdrop_kept" not in base["train"][0]
    code, log = run(data, "--tokdrop", "0.25:0.5:16", name="td", budget="1e10")
    assert code == 0 and log["status"] == "finished"
    assert log["tokdrop"] == {"keep": 0.25, "end": 0.5, "grain": 16, "layers": None}
    assert log["args"]["tokdrop"] == "0.25:0.5:16"
    # cheaper steps: more of them (and more tokens) in the same budget
    assert log["steps"] > base["steps"] and log["tokens"] > base["tokens"]
    assert 1e10 <= log["model_flops"] < 1e10 * 1.01
    kept = [t["tokdrop_kept"] for t in log["train"]]
    assert len(kept) >= 4 and kept == sorted(kept) and kept[0] <= 32 and kept[-1] == 64
    m = pretrain.build_model(log["args"], 64)
    from bantamtrain.tokdrop import TokDrop
    td = TokDrop.parse("0.25:0.5:16").attach(m)
    assert [td.count(64, t["frac"]) for t in log["train"]] == kept
    assert log["model_flops_exact"] > log["model_flops"]


def test_full_keep_is_bit_identical_to_the_default(data, run):
    """--tokdrop 1 never drops: same losses, FLOPs and final loss as no flag at all."""
    _, a = run(data, name="a", budget="1e9")
    _, b = run(data, "--tokdrop", "1", name="b", budget="1e9")
    assert [t["loss"] for t in a["train"]] == [t["loss"] for t in b["train"]]
    assert [e["val_loss"] for e in a["evals"]] == [e["val_loss"] for e in b["evals"]]
    assert (a["model_flops"], a["model_flops_exact"], a["final_val_loss"]) == \
        (b["model_flops"], b["model_flops_exact"], b["final_val_loss"])


@pytest.mark.parametrize("spec,extra", [("0.5:2", []), ("x", []), ("0.5", ["--layers", "2"])])
def test_bad_tokdrop_fails_before_any_file(data, run, spec, extra, capsys):
    with pytest.raises(SystemExit) as e:
        run(data, "--tokdrop", spec, *extra)
    assert e.value.code == 2 and "--tokdrop" in capsys.readouterr().err
    assert not os.path.exists(run.out)


def test_stop_and_resume_with_tokdrop_matches_uninterrupted(data, run, tmp_path):
    ck = str(tmp_path / "td.ckpt")
    _, full = run(data, "--tokdrop", "0.25:0.6:8", name="full")
    run(data, "--tokdrop", "0.25:0.6:8", "--ckpt", ck, "--ckpt_every", "5", "--stop_step", "10",
        name="part")
    _, part = run(data, "--tokdrop", "0.25:0.6:8", "--ckpt", ck, "--resume", ck, name="part")
    assert part["resumed_from"] == ck
    assert [t["loss"] for t in full["train"]] == [t["loss"] for t in part["train"]]
    assert (full["steps"], full["model_flops"], full["final_val_loss"]) == \
        (part["steps"], part["model_flops"], part["final_val_loss"])
    with pytest.raises(SystemExit):                    # a different schedule is refused
        run(data, "--tokdrop", "0.5:0.6:8", "--ckpt", ck, "--resume", ck, name="part")


def test_summarize_scores_tokdrop_runs_against_the_plain_baseline():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    "experiments"))
    import summarize

    def r(budget, loss, **kw):
        return {"args": {"data": "/d/tok4k", "budget": budget, "optim": "muon", "lr": 0.016,
                         "seed": 0, "tokdrop": "", **kw}, "final_val_loss": loss}
    runs = {"b1": r(1e13, 3.0), "b2": r(2e13, 2.8), "td": r(1e13, 2.9, tokdrop="0.0625:0.7")}
    rows = {x["run"]: x for x in summarize.compute_to_target(runs)}
    assert rows["b1"]["status"] == "baseline"
    assert rows["td"]["status"] == "ok" and rows["td"]["speedup"] == pytest.approx(2 ** 0.5)
