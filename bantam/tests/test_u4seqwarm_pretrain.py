"""bantam pretrain --seq_warmup: default path unchanged, FLOP/token accounting, eval at full
--seq, resume, zoom, argument errors (in-process, tiny)."""
import json
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from test_pretrain_cli import TINY, make_data  # noqa: E402
from bantamtrain.cli import pretrain  # noqa: E402
from bantamtrain.models import gpt  # noqa: E402
from bantamtrain.seqwarm import SeqWarmup  # noqa: E402

MUON = ["--optim", "muon", "--lr", "1e-2"]
# the default path at 93e1fcd (before --seq_warmup existed), torch 2.15.0+cpu, this config
GOLDEN_TORCH = "2.15.0+cpu"
GOLDEN = {"base": ([], {"final": 2.2143051624298096, "steps": 142, "tokens": 18176,
                        "model_flops": 502530048.0, "exact": 576978944.0,
                        "train": [3.119000196456909, 2.633265495300293, 2.3244357109069824,
                                  1.8941642045974731, 2.4846432209014893]}),
          "zoom": (["--zoom", "2:0.5,1:0.5", "--batch_scale", "2"],
                   {"final": 2.409064769744873, "steps": 132, "tokens": 24704,
                    "model_flops": 503119872.0, "exact": 556335104.0,
                    "train": [3.440404176712036, 2.8559627532958984, 2.713430643081665,
                              2.4619061946868896, 2.1891541481018066]})}


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return make_data(tmp_path_factory.mktemp("tok"))


@pytest.fixture
def run(tmp_path):
    threads, rng = torch.get_num_threads(), torch.get_rng_state()
    out = str(tmp_path / "out")

    def _run(data, *extra, name="r", budget="5e8"):
        argv = ["--data", data, "--budget", budget, "--name", name, "--out", out] + TINY + MUON
        rc = pretrain.main(argv + [str(a) for a in extra])
        return rc, (json.load(open(os.path.join(out, f"{name}.json")))
                    if os.path.exists(os.path.join(out, f"{name}.json")) else None)
    _run.out = out
    yield _run
    torch.set_num_threads(threads)
    torch.set_rng_state(rng)


def _summary(log):
    return {"final": log["final_val_loss"], "steps": log["steps"], "tokens": log["tokens"],
            "model_flops": log["model_flops"], "exact": log["model_flops_exact"],
            "train": [t["loss"] for t in log["train"]]}


@pytest.mark.parametrize("which", sorted(GOLDEN))
def test_default_path_is_bit_identical_to_before(data, run, which):
    extra, want = GOLDEN[which]
    _, log = run(data, *extra, name=which)
    _, off = run(data, *extra, "--seq_warmup", "off", name=which + "_off")
    assert _summary(off) == _summary(log)                    # "off" is the default path
    assert "seq_warmup" not in log and "seq_warmup_by_length" not in log
    assert all("seq" not in t for t in log["train"])
    if torch.__version__ != GOLDEN_TORCH:
        pytest.skip(f"golden values recorded with torch {GOLDEN_TORCH}")
    assert _summary(log) == want


@pytest.mark.parametrize("spec", ["8:0.5", "split:8:0.5", "steps:8:0.25,16:0.25"])
def test_warmup_run_accounting_and_full_length_eval(data, run, spec):
    rc, log = run(data, "--seq_warmup", spec)
    assert rc == 0 and log["status"] == "finished"
    w = SeqWarmup.parse(spec, 32)
    assert log["seq_warmup"] == w.describe()
    by = log["seq_warmup_by_length"]
    assert sum(e["tokens"] for e in by.values()) == log["tokens"]
    assert sum(e["steps"] for e in by.values()) == log["steps"]
    assert sum(e["model_flops"] for e in by.values()) == pytest.approx(log["model_flops"])
    assert log["model_flops"] >= 5e8 and log["evals"][-1]["frac"] >= 1
    for t in log["train"]:                         # logged length = the schedule at that frac
        assert t["seq"] == w.length_at(t["frac"])
    assert set(by) == {str(L) for _, L in w.breakpoints()}
    m = gpt.ZoomGPT(64, 16, 1, 1)
    for L, e in by.items():                        # each step charged flops_per_step(rows, L)
        assert e["model_flops"] == pytest.approx(e["steps"] * m.flops_per_step(
            w.rows(4, int(L)), int(L), 1), rel=1e-9)
    assert log["eval_subset"]["seq"] == 32         # evals score full --seq windows
    # tokens per step stay ~constant: shorter steps are cheaper, so the budget buys more
    _, base = run(data, name="base")
    assert log["tokens"] > base["tokens"] and log["steps"] >= base["steps"]


def test_split_mode_trains_on_the_baseline_tokens_in_the_same_order(data, run, monkeypatch):
    seen = {}
    orig = gpt.ZoomGPT.forward

    def fwd(self, idx, targets=None, k=1):
        if self.training:
            seen.setdefault(run.tag, []).append((idx.reshape(-1).clone(),
                                                 targets.reshape(-1).clone()))
        return orig(self, idx, targets, k)
    monkeypatch.setattr(gpt.ZoomGPT, "forward", fwd)
    for tag, extra in (("base", []), ("split", ["--seq_warmup", "split:8:0.5"])):
        run.tag = tag
        run(data, *extra, "--stop_step", "30", name=tag)
    assert len(seen["base"]) == len(seen["split"]) == 30
    for (xb, yb), (xs, ys) in zip(seen["base"], seen["split"]):
        assert torch.equal(xb, xs) and torch.equal(yb, ys)


def test_resume_mid_warmup_matches_an_uninterrupted_run(data, run, tmp_path):
    extra = ["--seq_warmup", "8:0.5", "--zoom", "2:0.5,1:0.5", "--batch_scale", "2"]
    _, full = run(data, *extra, name="full")
    ck = str(tmp_path / "p.ckpt")
    run(data, *extra, "--ckpt_every", "10", "--stop_step", "20", "--ckpt", ck, name="part")
    _, part = run(data, *extra, "--resume", ck, "--ckpt", ck, name="part")
    assert _summary(part) == _summary(full)
    assert part["seq_warmup_by_length"] == full["seq_warmup_by_length"]
    assert [t["seq"] for t in part["train"]] == [t["seq"] for t in full["train"]]
    with pytest.raises(SystemExit) as e:           # a different schedule is refused
        run(data, "--seq_warmup", "16:0.5", "--zoom", "2:0.5,1:0.5", "--batch_scale", "2",
            "--resume", ck, name="part")
    assert e.value.code == 2


def test_zoom_and_seq_warmup_stack(data, run):
    rc, log = run(data, "--seq_warmup", "split:8:0.5", "--zoom", "2:0.5,1:0.5", "--mix_fine",
                  "0.3")
    assert rc == 0
    assert {(t["seq"], t["k"]) for t in log["train"] if t["seq"] < 32} <= {(8, 2), (16, 2),
                                                                        (8, 1), (16, 1)}


@pytest.mark.parametrize("extra,msg", [
    (["--seq_warmup", "8"], "expected"),
    (["--seq_warmup", "40:0.5"], "--seq"),
    (["--seq_warmup", "split:12:0.5"], "divisor"),
    (["--seq_warmup", "6:0.5", "--zoom", "4:0.5,1:0.5"], "multiples of 4"),
    (["--seq_warmup", "1:0.5:1", "--batch", "64"], "windows")])   # truncate reads 64*32 windows
def test_bad_seq_warmup_fails_before_any_file_is_written(tmp_path, run, capsys, extra, msg):
    small = make_data(tmp_path / "small", n_train=40_000)
    with pytest.raises(SystemExit) as e:
        run(small, *extra)
    assert e.value.code == 2 and msg in capsys.readouterr().err
    assert not os.path.exists(run.out)


DDP_DRIVER = """
import json, os, sys
sys.path.insert(0, {root!r})
from bantamtrain.cli import pretrain

seen, orig = [], pretrain.ChunkStream.next

def nxt(self, batch, length=None):         # record the windows this rank reads
    c = orig(self, batch, length)
    i = self.pos - batch * self.world + self.rank * batch
    seen.extend(int(s) for s in self.starts[i:i + batch])
    return c

pretrain.ChunkStream.next = nxt
try:
    rc = pretrain.main()
finally:
    json.dump(seen, open(os.path.join(os.environ["OUT"], "seen%s.json" % os.environ["RANK"]), "w"))
sys.exit(rc)
"""


@pytest.mark.dist
@pytest.mark.parametrize("spec", ["8:0.5", "split:8:0.5"])
def test_ddp_ranks_read_disjoint_rows(tmp_path, monkeypatch, spec):
    import test_pretrain_ddp as ddp
    d = tmp_path / "tok"
    os.makedirs(d)
    rng = np.random.default_rng(0)
    rng.integers(0, 64, 120_000).astype(np.uint16).tofile(os.path.join(d, "train.bin"))
    rng.integers(0, 64, 3_000).astype(np.uint16).tofile(os.path.join(d, "val.bin"))
    json.dump({"vocab_size": 64}, open(os.path.join(d, "meta.json"), "w"))
    monkeypatch.setattr(ddp, "DRIVER", DDP_DRIVER)
    out, res = ddp._launch(tmp_path, str(d), extra=["--seq_warmup", spec])
    for rc, _, e in res:
        assert rc == 0, e[-3000:]
    log = json.load(open(os.path.join(out, "ddp.json")))
    assert log["status"] == "finished" and log["world_size"] == 2 and log["data_epochs"] < 1
    seen = [json.load(open(os.path.join(out, f"seen{r}.json"))) for r in range(2)]
    assert not set(seen[0]) & set(seen[1]) and len(set(seen[0])) == len(seen[0])
    w = SeqWarmup.parse(spec, 32, [2, 1])
    by = log["seq_warmup_by_length"]
    assert sum(e["tokens"] for e in by.values()) == log["tokens"]
    # truncate: one window per row; split: the usual windows of 32, cut into rows
    rows = sum(e["tokens"] // int(L) for L, e in by.items())      # over steps, accum, ranks
    if w.mode == "truncate":
        assert len(seen[0]) * 2 == rows
    else:
        assert len(seen[0]) * 2 * 32 == log["tokens"]
