"""bantamtrain.seqwarm: spec parsing, the length schedule, rows per step and batch forming."""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bantamtrain.cli.pretrain import ChunkStream  # noqa: E402
from bantamtrain.models import ZoomGPT  # noqa: E402
from bantamtrain.seqwarm import SeqWarmup, Tally  # noqa: E402

P = SeqWarmup.parse


def test_off_specs_parse_to_none():
    for spec in ("", "off", "none", "0", None, "  "):
        assert P(spec, 256) is None


def test_linear_ramp_rounds_down_to_the_step_and_ends_at_seq():
    w = P("64:0.3", 256)
    assert (w.mode, w.kind, w.step) == ("truncate", "linear", 8)
    assert [w.length_at(f) for f in (0.0, 0.0124, 0.0126, 0.15, 0.2999, 0.3, 1.0)] == \
        [64, 64, 72, 160, 248, 256, 256]
    bp = w.breakpoints()
    assert bp[0] == (0.0, 64) and bp[-1] == (0.3, 256) and len(bp) == 25    # 64, 72, ..., 256
    for f, L in bp[1:-1]:                                  # each level starts at its breakpoint
        assert w.length_at(f + 1e-9) == L and w.length_at(f - 1e-6) == L - 8
    assert P("linear:64:0.3", 256).breakpoints() == bp
    assert [L for _, L in P("linear:64:0.3:64", 256).breakpoints()] == [64, 128, 192, 256]


def test_split_mode_uses_divisors_of_seq():
    w = P("split:64:0.3", 256)
    assert w.mode == "split" and w.breakpoints() == [(0.0, 64), (pytest.approx(0.1), 128),
                                                     (0.3, 256)]
    assert [w.length_at(f) for f in (0.0, 0.099, 0.101, 0.29, 0.3)] == [64, 64, 128, 128, 256]
    with pytest.raises(ValueError, match="divisor"):
        P("split:96:0.3", 256)


def test_staircase():
    for spec in ("steps:64:0.1,128:0.2", "64:0.1,128:0.2", "split:steps:64:0.1,128:0.2"):
        w = P(spec, 256)
        assert w.kind == "steps" and w.end() == pytest.approx(0.3)
        assert [w.length_at(f) for f in (0.0, 0.0999, 0.1, 0.2999, 0.3, 0.9)] == \
            [64, 64, 128, 128, 256, 256]
    assert P("steps:32:0.5", 256).length_at(0.4) == 32           # one stage needs "steps:"


@pytest.mark.parametrize("spec,msg", [
    ("64", "expected"), ("a:0.3", "expected"), ("64:x", "expected"), ("1:2:3:4", "expected"),
    ("300:0.3", "--seq"), ("256:0.3", "--seq"), ("0:0.3", "--seq"), ("64:0", "> 0"),
    ("64:1.5", "<= 1"), ("steps:64:0.6,128:0.6", "more than 1"), ("steps:64", "expected"),
    ("64:0.3:0", "step")])
def test_bad_specs_raise(spec, msg):
    with pytest.raises(ValueError, match=msg):
        P(spec, 256)


def test_lengths_must_be_multiples_of_the_zoom_levels():
    with pytest.raises(ValueError, match="multiples of 4"):
        P("66:0.3", 256, ks=[4, 2, 1])
    w = P("68:0.3:1", 256, ks=[4, 1])              # ramp rounds to multiples of lcm(1, 4)
    assert all(L % 4 == 0 for _, L in w.breakpoints())
    w = P("split:64:0.3", 192, ks=[2, 1])           # 192 = 64 * 3: 64, 96 then 192
    assert [L for _, L in w.breakpoints()] == [64, 96, 192]


def test_rows_keep_tokens_per_step():
    t, s = P("64:0.3", 256), P("split:64:0.3", 256)
    for L in (64, 128, 256):
        assert t.rows(16, L) * L == s.rows(16, L) * L == 16 * 256
    assert t.rows(16, 72) == 57 and abs(t.rows(16, 72) * 72 - 4096) <= 72 / 2   # nearest row count
    assert t.rows(1, 248) == 1 and t.max_rows(16) == 64 == s.max_rows(16)


def _stream(n=4000, seq=32, seed=0, **kw):
    return ChunkStream(np.arange(n, dtype=np.int64), seq, seed, **kw)


def test_stream_length_reads_prefixes_of_the_same_windows():
    a, b = _stream(), _stream()
    full = a.next(5)
    short = b.next(5, length=8)
    assert short.shape == (5, 8 + a.pad) and torch.equal(short, full[:, :8 + a.pad])
    assert a.pos == b.pos == 5
    assert torch.equal(a.next(3), b.next(3))                   # the same order afterwards
    ranks = [_stream(rank=r, world=2) for r in range(2)]       # DDP slices stay disjoint
    got = [set(st.next(4, length=8)[:, 0].tolist()) for st in ranks]
    assert not got[0] & got[1] and len(got[0] | got[1]) == 8


@pytest.mark.parametrize("k", [1, 2])
def test_split_rows_are_the_baseline_tokens_and_targets(k):
    seq, s = 32, 8
    w = P(f"split:{s}:0.5", seq, ks=[k, 1])
    x, y = w.next(_stream(), 3, s, k)
    full = _stream().next(3)
    assert x.shape == (12, s) and y.shape == (12, s)
    assert torch.equal(x.reshape(3, seq), full[:, :seq])
    assert torch.equal(y.reshape(3, seq), full[:, k:seq + k])
    assert torch.equal(y - x, torch.full_like(x, k))           # arange stream: target = token + k


@pytest.mark.parametrize("k", [1, 2])
def test_truncate_rows_are_window_prefixes(k):
    seq, s = 32, 8
    w = P(f"{s}:0.5", seq, ks=[k, 1])
    x, y = w.next(_stream(), 3, s, k)
    full = _stream().next(12)                                    # rows(3, 8) = 12 windows
    assert torch.equal(x, full[:, :s]) and torch.equal(y, full[:, k:s + k])


def test_full_length_is_the_default_batch_in_both_modes():
    for spec in ("8:0.5", "split:8:0.5"):
        x, y = P(spec, 32).next(_stream(), 3, 32, 1)
        full = _stream().next(3)
        assert torch.equal(x, full[:, :32]) and torch.equal(y, full[:, 1:33])


def test_split_loss_equals_the_mean_over_independent_rows():
    torch.manual_seed(0)
    m = ZoomGPT(64, 16, 1, 1, zoom_ks=[2])
    w = P("split:8:0.5", 32, ks=[2, 1])
    st = ChunkStream(np.random.default_rng(0).integers(0, 64, 4000), 32, 0)
    x, y = w.next(st, 2, 8, 2)
    whole = m(x, y, k=2)
    rows = torch.stack([m(x[i:i + 1], y[i:i + 1], k=2) for i in range(x.shape[0])])
    assert torch.allclose(whole, rows.mean(), atol=1e-6)


def test_flops_per_step_charges_only_attention_less():
    m = ZoomGPT(4096, 256, 6, 4)
    full = m.flops_per_step(16, 256, 1)
    short = m.flops_per_step(64, 64, 1)                          # same 4,096 tokens
    assert 0.94 < short / full < 0.96
    body = 6 * 2 * 256 * (256 - 64) * 3 * 4096                  # causal attention saved
    assert full - short == body


def test_tally_accumulates_by_length():
    log = {}
    t = Tally(log)
    t.add(64, 4096, 1.0)
    t.add(64, 4096, 2.0)
    Tally(log).add(128, 4096, 0.5)                               # a resumed run continues
    assert log["seq_warmup_by_length"] == {"64": {"steps": 2, "tokens": 8192, "model_flops": 3.0},
                                           "128": {"steps": 1, "tokens": 4096,
                                                   "model_flops": 0.5}}
