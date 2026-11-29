"""Mini-sequence MLP (bantamtrain.minichunk, ZoomGPT(mlp_chunk=...)): exact logits and
gradients, the default path unchanged, FLOPs charged as executed, memory actually saved."""
import copy
import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bantamtrain import minichunk  # noqa: E402
from bantamtrain.memory import measure_saved_bytes  # noqa: E402
from bantamtrain.minichunk import chunked_ffn, enable_mlp_chunk, measure_peak_bytes  # noqa: E402
from bantamtrain.models import ZoomGPT  # noqa: E402
from bantamtrain.models.gpt import apply_rope  # noqa: E402


def _grads(m):
    return {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}


def _pair(chunk, dtype=torch.float64, **kw):
    torch.manual_seed(0)
    m = ZoomGPT(96, 32, 2, 2, zoom_ks=[2], **kw).to(dtype)
    c = copy.deepcopy(m)
    assert enable_mlp_chunk(c, chunk) == 2
    return m, c


@pytest.mark.parametrize("kw", [{}, {"mlp": "relu2", "qk_norm": True}, {"grad_ckpt": True},
                                {"ce_chunk": 40}, {"softcap": 15.0, "grad_ckpt": True}])
@pytest.mark.parametrize("k", [1, 2])
def test_loss_logits_and_gradients_match_unchunked(kw, k):
    m, c = _pair(23, **kw)                      # 23 does not divide the 3 x 64 tokens
    x = torch.randint(0, 96, (3, 66))
    for model in (m, c):
        model(x[:, :64], x[:, k:64 + k], k=k).backward()
    ga, gb = _grads(m), _grads(c)
    assert ga.keys() == gb.keys() and len(ga) >= len(list(m.parameters())) - 2   # merge maps: k=2
    for n in ga:
        assert torch.allclose(ga[n], gb[n], rtol=0, atol=1e-13), n
    with torch.no_grad():
        assert torch.allclose(m(x[:, :64], k=k), c(x[:, :64], k=k), rtol=0, atol=1e-13)
        assert torch.allclose(m(x[:, :64], x[:, k:64 + k], k=k), c(x[:, :64], x[:, k:64 + k], k=k),
                              rtol=0, atol=1e-13)


def test_fp32_and_bf16_match_to_rounding():
    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 3e-2)):
        m, c = _pair(16, dtype=dtype)
        x = torch.randint(0, 96, (2, 65))
        la, lb = m(x[:, :64], x[:, 1:]), c(x[:, :64], x[:, 1:])
        la.backward()
        lb.backward()
        assert torch.allclose(la.float(), lb.float(), rtol=tol)
        for n, g in _grads(m).items():
            h = _grads(c)[n]
            assert (g.float() - h.float()).abs().max() <= tol * (1 + g.float().abs().max()), n


def _old_block_forward(blk, x, cos, sin):
    """Block.forward as it was before mlp_chunk (0.3.0), for the bit-identity test."""
    B, T, D = x.shape
    q, k, v = blk.qkv(blk.ln1(x)).split(D, dim=-1)
    q = q.view(B, T, blk.n_head, -1).transpose(1, 2)
    k = k.view(B, T, blk.n_head, -1).transpose(1, 2)
    v = v.view(B, T, blk.n_head, -1).transpose(1, 2)
    if blk.qk_norm:
        q, k = blk.q_norm(q), blk.k_norm(k)
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    y = F.scaled_dot_product_attention(q, k, v, is_causal=T > 1)
    x = x + blk.proj(y.transpose(1, 2).reshape(B, T, D))
    h = blk.fc(blk.ln2(x))
    h = F.relu(h).square() if blk.mlp == "relu2" else F.gelu(h)
    x = x + blk.fc_out(h)
    return x


@pytest.mark.parametrize("mlp", ["gelu", "relu2"])
def test_default_path_is_bit_identical_to_before(mlp):
    torch.manual_seed(0)
    m = ZoomGPT(96, 32, 2, 2, mlp=mlp, qk_norm=mlp == "relu2")
    assert "mlp_chunk" not in m.config() and all(b.mlp_chunk == 0 for b in m.blocks)
    ref = copy.deepcopy(m)
    x = torch.randint(0, 96, (2, 49))
    m(x[:, :48], x[:, 1:]).backward()
    ref_blocks = list(ref.blocks)
    h = ref.emb(x[:, :48])
    cos, sin = ref._rope(48, 1)
    for blk in ref_blocks:
        h = _old_block_forward(blk, h, cos, sin)
    loss = F.cross_entropy(ref.logits(ref.ln_f(h)).float().view(-1, 96), x[:, 1:].reshape(-1))
    loss.backward()
    assert torch.equal(loss, m(x[:, :48], x[:, 1:]).detach())
    for (n, p), q in zip(m.named_parameters(), ref.parameters()):
        assert torch.equal(p.grad, q.grad), n


def test_one_chunk_takes_the_unchunked_path(monkeypatch):
    m, c = _pair(10 ** 6, dtype=torch.float32)
    x = torch.randint(0, 96, (2, 33))
    for model in (m, c):
        model(x[:, :32], x[:, 1:]).backward()
    assert all(torch.equal(a, b) for a, b in zip(_grads(m).values(), _grads(c).values()))
    calls, real = [], minichunk.checkpoint
    monkeypatch.setattr(minichunk, "checkpoint", lambda *a, **k: calls.append(1) or real(*a, **k))
    c(x[:, :32], x[:, 1:]).backward()
    assert not calls
    enable_mlp_chunk(c, 16)
    c(x[:, :32], x[:, 1:]).backward()
    assert len(calls) == 2 * 4                      # 2 layers x 64 tokens / 16
    with torch.no_grad():                           # no recompute without a backward
        c(x[:, :32])
    assert len(calls) == 8


def test_chunked_ffn_shapes_rng_and_errors():
    torch.manual_seed(0)
    lin = torch.nn.Linear(8, 5, dtype=torch.float64)
    drop = torch.nn.Dropout(0.3)

    def fn(t):
        assert t.dim() == 3 and t.shape[0] == 1          # chunks arrive as (1, n, d)
        return lin(drop(t))
    x = torch.randn(3, 7, 8, dtype=torch.float64, requires_grad=True)
    torch.manual_seed(1)
    y = chunked_ffn(fn, x, 4)
    assert y.shape == (3, 7, 5)
    (y.square().sum()).backward()
    gx, gw = x.grad.clone(), lin.weight.grad.clone()
    # reference: the same chunks without recompute draw the same dropout masks
    x.grad, lin.weight.grad = None, None
    torch.manual_seed(1)
    ref = torch.cat([fn(p) for p in x.reshape(1, 21, 8).split(4, dim=1)], 1).view(3, 7, 5)
    ref.square().sum().backward()
    assert torch.equal(y.detach(), ref.detach())
    assert torch.allclose(gx, x.grad, atol=1e-14) and torch.allclose(gw, lin.weight.grad, atol=1e-13)
    assert chunked_ffn(lambda t: t, x, 0) is x and chunked_ffn(lambda t: t, x, 21) is x
    with pytest.raises(TypeError):
        chunked_ffn(lambda t: (t, t), x, 4)
    with pytest.raises(ValueError):
        enable_mlp_chunk(ZoomGPT(16, 8, 1, 1), -1)
    with pytest.raises(ValueError):
        ZoomGPT(16, 8, 1, 1, mlp_chunk=-2)


@pytest.mark.parametrize("ck", [False, True])
@pytest.mark.parametrize("chunk", [16, 48, 128, 4096])
def test_exact_flops_match_flop_counter(ck, chunk):
    from torch.utils.flop_counter import FlopCounterMode
    torch.manual_seed(0)
    m = ZoomGPT(96, 32, 2, 2, zoom_ks=[2], grad_ckpt=ck, mlp_chunk=chunk, ce_chunk=40)
    base = ZoomGPT(96, 32, 2, 2, zoom_ks=[2], grad_ckpt=ck, ce_chunk=40)
    x = torch.randint(0, 96, (2, 66))
    for k in (1, 2):
        with FlopCounterMode(display=False) as fc:
            m(x[:, :64], x[:, k:64 + k], k=k).backward()
        assert m.flops_per_step(2, 64, k, exact=True) == pytest.approx(fc.get_total_flops(), rel=1e-6)
        assert m.flops_per_step(2, 64, k) == base.flops_per_step(2, 64, k)     # the budget is not
    d, L = 32, 2
    n_chunks = -(-128 // chunk)
    extra = m.flops_per_step(2, 64, 1, exact=True) - base.flops_per_step(2, 64, 1, exact=True)
    ran = (n_chunks - 1) * chunk / 128            # tokens before the last chunk
    want = 0 if n_chunks == 1 else 128 * L * d * d * (8 + ck * (16 * ran - 8))
    assert extra == pytest.approx(want)


def test_saved_and_peak_memory_drop():
    """The 4d hidden, its GELU input and the pre-MLP norm are no longer kept: 10 d-vectors per
    token and layer less; the peak of a whole step falls too."""
    torch.manual_seed(0)
    T, d, L = 512, 64, 3
    x = torch.randint(0, 128, (1, T + 1))
    res = {}
    for mc in (0, 64):
        m = ZoomGPT(128, d, L, 2, block_size=T, mlp_chunk=mc, ce_chunk=128)
        m(x[:, :T], x[:, 1:]).backward()                 # gradients exist before measuring
        saved, _ = measure_saved_bytes(lambda: m(x[:, :T], x[:, 1:]), list(m.parameters()))
        _, peak = measure_peak_bytes(lambda: m(x[:, :T], x[:, 1:]).backward())
        res[mc] = saved, peak
    assert res[0][0] - res[64][0] >= 9.9 * d * 4 * T * L
    assert res[64][1] < 0.75 * res[0][1]


def test_measure_peak_bytes_tracks_live_tensors():
    def f():
        a = torch.empty(1 << 20, dtype=torch.uint8)
        b = torch.empty(2 << 20, dtype=torch.uint8)
        del a
        c = torch.empty(1 << 20, dtype=torch.uint8)
        return b.numel() + c.numel()
    out, peak = measure_peak_bytes(f)
    assert out == 3 << 20 and (3 << 20) <= peak < (3 << 20) + 4096


def test_save_load_generate_and_toggle(tmp_path):
    torch.manual_seed(0)
    m = ZoomGPT(96, 32, 2, 2, mlp_chunk=8, block_size=64).eval()
    assert m.config()["mlp_chunk"] == 8
    r = ZoomGPT.from_pretrained(m.save_pretrained(str(tmp_path / "c")))
    assert all(b.mlp_chunk == 8 for b in r.blocks)
    plain = copy.deepcopy(m)
    enable_mlp_chunk(plain, 0)
    assert "mlp_chunk" not in plain.config() and all(b.mlp_chunk == 0 for b in plain.blocks)
    assert "mlp_chunk" not in ZoomGPT.from_pretrained(plain.save_pretrained(str(tmp_path / "p"))).config()
    p = torch.randint(0, 96, (2, 20))                   # 40 prompt tokens > 8: chunked prefill
    assert torch.equal(m.generate(p, 6, temperature=0), plain.generate(p, 6, temperature=0))
    assert torch.allclose(m(p), plain(p), atol=1e-6)
