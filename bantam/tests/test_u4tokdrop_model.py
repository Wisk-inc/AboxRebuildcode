"""Random layerwise token dropping (bantamtrain.tokdrop): exactness, causality, FLOPs."""
import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from bantamtrain.models import ZoomGPT
from bantamtrain.tokdrop import TokDrop

V = 96


def _model(L=4, **kw):
    torch.manual_seed(0)
    return ZoomGPT(V, 32, L, 2, zoom_ks=[2], **kw)


def _grads(m):
    return [p.grad.clone() for p in m.parameters() if p.grad is not None]


def test_schedule_ramps_to_full_on_the_grain():
    td = TokDrop(0.25, end=0.5, grain=8)
    counts = [td.count(64, f) for f in (0.0, 0.1, 0.25, 0.4, 0.5, 0.9)]
    assert counts == [16, 24, 40, 56, 64, 64]
    assert all(c % 8 == 0 for c in counts) and counts == sorted(counts)
    assert TokDrop(0.01, grain=8).count(64, 0.0) == 8          # at least one grain
    assert TokDrop(0.5, grain=16).count(8, 0.0) == 8            # grain capped at n
    assert TokDrop(0.3, end=0.0).count(64, 0.0) == 64           # end 0: never drops
    assert TokDrop(1.0).count(64, 0.0) == 64


def test_parse_and_validation():
    td = TokDrop.parse("0.0625:0.7")
    assert (td.keep, td.end, td.grain) == (0.0625, 0.7, 16)
    assert TokDrop.parse("0.5").describe() == {"keep": 0.5, "end": 0.7, "grain": 16,
                                               "layers": None}
    assert TokDrop.parse("0.25:0.5:4").grain == 4
    for bad in ("", "0", "1.5", "0.5:2", "a:b", "0.5:0.7:0", "0.5:0.7:4:1", "0.5:0.7:2.5"):
        with pytest.raises(ValueError):
            TokDrop.parse(bad)
    assert TokDrop(0.5).layer_ids(6) == [1, 2, 3, 4]
    with pytest.raises(ValueError):
        TokDrop(0.5).attach(_model(L=2))                         # no middle layer
    with pytest.raises(ValueError):
        TokDrop(0.5, layers=[5]).attach(_model(L=4))
    assert TokDrop(0.5, layers=[0]).attach(_model(L=1)).layer_ids(1) == [0]


def test_full_keep_and_eval_are_bit_identical_to_no_tokdrop():
    """The ramp's end (and eval at any point) runs the unchanged model."""
    ref, m = _model(), _model()
    td = TokDrop(0.25, end=0.5, grain=4).attach(m)
    x = torch.randint(0, V, (3, 34))
    for k in (1, 2):
        td.set_frac(0.5)
        a, b = ref(x[:, :32], x[:, k:32 + k], k=k), m(x[:, :32], x[:, k:32 + k], k=k)
        ref.zero_grad(), m.zero_grad()
        a.backward(), b.backward()
        assert torch.equal(a, b)
        assert all(torch.equal(g, h) for g, h in zip(_grads(ref), _grads(m)))
    td.set_frac(0.0)
    ref.eval(), m.eval()
    assert torch.equal(ref(x[:, :32], x[:, 1:33]), m(x[:, :32], x[:, 1:33]))
    assert torch.equal(ref.generate(x[:, :4], 5, temperature=0),
                       m.generate(x[:, :4], 5, temperature=0))


def test_dropping_block_equals_full_block_under_a_kept_key_mask():
    """A kept position's output (and every gradient) equals the full block run with
    the dropped keys masked out, at the original RoPE positions; dropped positions
    pass through unchanged."""
    torch.manual_seed(1)
    m = _model(L=3, qk_norm=True)
    blk, B, n = m.blocks[1], 3, 40
    cos, sin = m._rope(n, 1)
    td = TokDrop(0.25, grain=1, generator=torch.Generator().manual_seed(5)).attach(m)
    x = torch.randn(B, n, 32, requires_grad=True)
    out = td(blk, x, cos, sin)
    idx = TokDrop(0.25, grain=1, generator=torch.Generator().manual_seed(5)).sample(
        B, n, td.count(n), "cpu")
    kept = torch.zeros(B, n, dtype=torch.bool).scatter_(1, idx, True)
    assert kept.sum(1).tolist() == [10] * B
    w = torch.randn(B, n, 32)
    (out * w).sum().backward()
    g_x, g_p = x.grad.clone(), _grads(blk)
    blk.zero_grad()
    x2 = x.detach().clone().requires_grad_(True)
    i = torch.arange(n)
    mask = ((i[None, :] <= i[:, None]) & kept[:, None, :]) | (i[None, :] == i[:, None])
    full = blk(x2, cos, sin, mask=mask.unsqueeze(1))
    ref = torch.where(kept[..., None], full, x2)
    (ref * w).sum().backward()
    assert torch.allclose(out, ref, atol=1e-6)
    assert torch.equal(out[~kept], x.detach()[~kept])
    assert torch.allclose(g_x, x2.grad, atol=1e-6)
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(g_p, _grads(blk)))


def _logits(m, x, seed):
    td = m.tokdrop
    td.generator.manual_seed(seed)
    return m(x)


@pytest.mark.parametrize("k", [1, 2])
def test_no_future_token_leak(k):
    """Perturbing token t changes no output before t (training mode, dropping on)."""
    m = _model(L=4)
    TokDrop(0.25, grain=2, generator=torch.Generator()).attach(m).set_frac(0.0)
    m.train()
    x = torch.randint(0, V, (2, 32))
    base = _logits(m, x, 3)
    for t in (2, 9, 17, 30):
        y = x.clone()
        y[:, t] = (y[:, t] + 1 + torch.arange(2)) % V
        out = _logits(m, y, 3)
        first = t - t % k                                     # slot rows of t's group
        assert torch.allclose(out[:, :first], base[:, :first], atol=1e-6), t
        assert not torch.allclose(out[:, t:], base[:, t:], atol=1e-4)


def test_leak_test_catches_unsorted_positions(monkeypatch):
    """Positive control: kept positions out of order make is_causal look at the future."""
    m = _model(L=4)
    td = TokDrop(0.5, grain=1, generator=torch.Generator()).attach(m)
    monkeypatch.setattr(td, "sample", lambda B, n, mm, dev: torch.randperm(
        n, generator=td.generator)[:mm].expand(B, mm))
    x = torch.randint(0, V, (2, 32))
    base = _logits(m, x, 3)
    y = x.clone()
    y[:, 20] = (y[:, 20] + 1) % V
    assert not torch.allclose(_logits(m, y, 3)[:, :20], base[:, :20], atol=1e-6)


def test_drops_only_middle_layers_and_samples_per_layer():
    m = _model(L=4)
    td = TokDrop(0.25, grain=1).attach(m)
    seen = []
    orig = td.sample
    td.sample = lambda *a: seen.append(orig(*a)) or seen[-1]
    m(torch.randint(0, V, (2, 16)), torch.randint(0, V, (2, 16)))
    assert len(seen) == 2 and all(s.shape == (2, 4) for s in seen)   # blocks 1 and 2
    assert not torch.equal(seen[0], seen[1])


@pytest.mark.parametrize("ckpt", [False, True])
def test_exact_flops_match_flop_counter(ckpt):
    m = _model(L=4, grad_ckpt=ckpt)
    td = TokDrop(0.25, grain=4).attach(m)
    x = torch.randint(0, V, (2, 66))
    for k in (1, 2):
        for frac in (0.0, 0.3, 0.9):
            td.set_frac(frac)
            with FlopCounterMode(display=False) as fc:
                m(x[:, :64], x[:, k:64 + k], k=k).backward()
            assert td.flops_per_step(m, 2, 64, k, exact=True) == pytest.approx(
                fc.get_total_flops(), rel=1e-9)


def test_default_flops_charge_the_kept_positions():
    m = ZoomGPT(4096, 256, 6, 4, zoom_ks=[2])
    td = TokDrop(0.0625, end=0.7).attach(m)
    d, V_, B = 256, 4096, 16
    for k, frac in ((1, 0.0), (1, 0.35), (2, 0.0), (1, 0.7)):
        td.set_frac(frac)
        n = 256 // k
        mk = td.count(n)
        layer = lambda t: t * (24 * d * d + 2 * t * d)          # noqa: E731
        head = n * 2 * d * V_ * (k if k > 1 else 1)
        want = 3 * B * (2 * layer(n) + 4 * layer(mk) + head)
        assert td.flops_per_step(m, B, 256, k) == want
        if frac >= 0.7:
            assert td.flops_per_step(m, B, 256, k) == m.flops_per_step(B, 256, k)
    td.set_frac(0.0)
    assert td.count(256) == 16
    ratio = td.flops_fn(m)(B, 256, 1) / m.flops_per_step(B, 256, 1)
    assert ratio == pytest.approx(0.4789, abs=1e-3)


def test_bf16_and_training_step_run():
    m = _model(L=3).to(torch.bfloat16)
    TokDrop(0.5, grain=4).attach(m)
    x = torch.randint(0, V, (2, 33))
    loss = m(x[:, :32], x[:, 1:])
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in m.parameters()
                                        if p.grad is not None)
