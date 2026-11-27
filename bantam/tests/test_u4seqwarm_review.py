"""--seq_warmup review: an explicit "off" is the default path (log, --resume), spec parsing
edge cases, and no future-token leak through the warm-up rows (in-process, tiny)."""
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
from bantamtrain.cli.pretrain import ChunkStream  # noqa: E402
from bantamtrain.models import ZoomGPT  # noqa: E402
from bantamtrain.seqwarm import SeqWarmup  # noqa: E402

MUON = ["--optim", "muon", "--lr", "1e-2"]


@pytest.fixture
def run(tmp_path):
    threads, rng = torch.get_num_threads(), torch.get_rng_state()
    out = str(tmp_path / "out")

    def _run(data, *extra, name="r"):
        argv = ["--data", data, "--budget", "5e8", "--name", name, "--out", out] + TINY + MUON
        rc = pretrain.main(argv + [str(a) for a in extra])
        return rc, json.load(open(os.path.join(out, f"{name}.json")))
    yield _run
    torch.set_num_threads(threads)
    torch.set_rng_state(rng)


def test_explicit_off_logs_the_default_and_resumes_a_run_without_the_flag(tmp_path, run):
    data = make_data(tmp_path / "tok")
    _, full = run(data, name="full")
    _, off = run(data, "--seq_warmup", "off", name="off")
    assert off["args"]["seq_warmup"] == "" == full["args"]["seq_warmup"]
    ck = str(tmp_path / "p.ckpt")
    run(data, "--ckpt_every", "10", "--stop_step", "20", "--ckpt", ck, name="part")
    _, part = run(data, "--seq_warmup", "none", "--resume", ck, "--ckpt", ck, name="part")
    assert part["final_val_loss"] == full["final_val_loss"] and part["steps"] == full["steps"]


def test_linear_prefix_never_reads_as_a_staircase():
    with pytest.raises(ValueError, match="expected"):
        SeqWarmup.parse("linear:64:0.1,128:0.2", 256)
    assert SeqWarmup.parse("64:0.1,128:0.2", 256).kind == "steps"


@pytest.mark.parametrize("spec", ["8:0.5", "split:8:0.5"])
def test_no_future_token_leak_through_warmup_rows(spec):
    """Changing token t of a row changes no logit before t in that row, nor any other row."""
    torch.manual_seed(0)
    m = ZoomGPT(64, 16, 2, 2).eval()
    st = ChunkStream(np.random.default_rng(0).integers(0, 64, 4000), 32, 0)
    x, _ = SeqWarmup.parse(spec, 32).next(st, 2, 8, 1)
    assert x.shape == (8, 8)
    with torch.no_grad():
        ref = m(x)
        for r, t in ((0, 5), (3, 0), (7, 7)):
            x2 = x.clone()
            x2[r, t] = (x2[r, t] + 1) % 64
            got = m(x2)
            assert torch.equal(got[r, :t], ref[r, :t]) and not torch.equal(got[r, t:], ref[r, t:])
            keep = torch.arange(8) != r
            assert torch.equal(got[keep], ref[keep])
