"""bantamtrain.compress and the low-bit qweights formats: packing, GPTQ, the block
pipeline, compressed directories, MXFP4."""
import json
import os

import pytest
import torch
import torch.nn as nn

from bantamtrain import qweights as Q
from bantamtrain.compress import mxfp4
from bantamtrain.compress.gptq import Hessian, fit_codebook, gptq, lowrank_correction, out_error

transformers = pytest.importorskip("transformers")
from bantamtrain.compress import pipeline as P, store as S  # noqa: E402
from bantamtrain.compress.recover import recover_block  # noqa: E402


# ------------------------------------------------------------------ formats
@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 6, 8])
def test_pack_unpack_round_trip(k):
    torch.manual_seed(k)
    for n in (1, 7, 8, 37, 128):
        u = torch.randint(0, 1 << k, (3, n))
        p = Q.pack_codes(u, k)
        assert p.dtype == torch.uint8 and p.shape == (3, Q.packed_width(n, k))
        assert torch.equal(Q.unpack_codes(p, k, n).long(), u)
    assert Q.packed_width(128, k) == 128 * k // 8          # no waste on whole groups


@pytest.mark.parametrize("bits,bpw", [("c4", 4.125), ("c3", 3.125), ("c2", 2.125)])
def test_codebook_formats_store_what_they_say(bits, bpw):
    torch.manual_seed(0)
    lin = nn.Linear(256, 48, bias=True)
    m = Q.QLinear(lin, bits, 128)
    x = torch.randn(5, 256)
    assert 8 * (m.q.numel() + 2 * m.s.numel()) / lin.weight.numel() == pytest.approx(bpw)
    assert torch.allclose(m(x), x @ m.dequantize().T + lin.bias, atol=1e-5)
    # Lloyd-Max distortion of a Gaussian: about 9.5% / 18.6% / 34.3% relative error
    err = float((m.dequantize() - lin.weight.detach()).norm() / lin.weight.detach().norm())
    assert err < {"c4": 0.13, "c3": 0.23, "c2": 0.42}[bits]
    m2 = Q.QLinear(lin, bits, 128)
    m2.load_state_dict(m.state_dict())
    assert torch.equal(m2(x), m(x)) and "cb" in m.state_dict()
    y = m(x.requires_grad_())                              # frozen codes, gradient to the input
    y.sum().backward()
    assert x.grad is not None and x.grad.shape == x.shape


def test_scales_are_fitted_not_absmax():
    """An outlier must not stretch the grid of its whole block (the old formats' absmax)."""
    torch.manual_seed(0)
    w = torch.randn(4, 128) * 0.02
    w[0, 5] = 0.15                                         # 7.5 sigma
    q, s, pad, cb = Q.quantize_codebook(w, 3, 128)
    wq = Q.dequantize_rows(q, s, pad, "c3", 128, cb=cb)
    assert float(s[0, 0]) * float(cb.abs().max()) < 0.15   # the outlier is clipped ...
    absmax = w[0].abs().max() / cb.abs().max()             # ... because that costs less:
    grid = cb[Q.nearest_code(w[0] / absmax, cb).long()] * absmax
    assert float(((wq[0] - w[0]) ** 2).sum()) < float(((grid - w[0]) ** 2).sum())


def test_lowrank_slot_adds_to_the_weight():
    torch.manual_seed(0)
    lin = nn.Linear(64, 32, bias=False)
    m = Q.QLinear(lin, "c2", 64)
    r = lin.weight.data - m.dequantize()
    U, Sv, V = torch.linalg.svd(r, full_matrices=False)
    before = float((m.dequantize() - lin.weight).norm())
    m.set_lowrank((U[:, :4] * Sv[:4]).half(), V[:4].half())
    x = torch.randn(3, 64)
    assert float((m.dequantize() - lin.weight).norm()) < before
    assert torch.allclose(m(x), x @ m.dequantize().T, atol=1e-4)
    sd = m.state_dict()
    assert "lr_a" in sd and "lr_b" in sd
    with pytest.raises(ValueError):
        m.set_lowrank(torch.zeros(31, 4), torch.zeros(4, 64))
    m.set_lowrank(None, None)
    assert "lr_a" not in m.state_dict()


def test_quantize_model_per_module_formats():
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(128, 128), nn.Linear(128, 128), nn.Linear(128, 128))
    Q.quantize_model(net, bits="c3", min_numel=0,
                     bits_for=lambda name, kind, w: {"0": "c2", "1": ("c4", 64), "2": None}[name])
    assert net[0].bits == "c2" and (net[1].bits, net[1].block) == ("c4", 64)
    assert isinstance(net[2], nn.Linear) and not isinstance(net[2], Q.QBase)


def test_old_formats_are_unchanged():
    torch.manual_seed(0)
    w = torch.randn(8, 128)
    for bits, block in ((8, 128), (4, 64), ("nf4", 64)):
        q, s, pad = Q.quantize_rows(w, bits, block)
        assert q.shape == ((8, 1, 128) if bits == 8 else (8, 64))
        m = Q.QLinear(nn.Linear(128, 8, bias=False), bits, block)
        assert "cb" not in m.state_dict() and m.code_bits == (8 if bits == 8 else 4)


# ------------------------------------------------------------------ GPTQ
def _problem(seed=0, d_in=192, d_out=64, n=3000):
    g = torch.Generator().manual_seed(seed)
    basis = torch.randn(24, d_in, generator=g)
    mk = lambda m: torch.randn(m, 24, generator=g) @ basis + 0.3 * torch.randn(m, d_in, generator=g)  # noqa: E731
    X, Xt = mk(n), mk(1500)
    W = torch.randn(d_out, d_in, generator=g) * 0.05
    acc = Hessian(d_in)
    acc.add(X)
    return W, acc.H, Xt


@pytest.mark.parametrize("k", [4, 3, 2])
def test_gptq_beats_rounding_on_held_out_inputs(k):
    W, H, Xt = _problem()
    held = lambda Wq: float(((Xt @ (W - Wq).T) ** 2).sum() / ((Xt @ W.T) ** 2).sum())  # noqa: E731
    q, s, pad, cb = Q.quantize_codebook(W, k, 64)
    rtn = Q.dequantize_rows(q, s, pad, f"c{k}", 64, cb=cb)
    out = gptq(W, H, k, 64)
    assert held(out["wq"]) < 0.5 * held(rtn)
    assert out["err"] == pytest.approx(out_error(W, out["wq"], H), rel=1e-6)
    # the packed codes are exactly the quantized weight
    back = Q.dequantize_rows(out["q"], out["s"], out["pad"], f"c{k}", 64, cb=out["cb"])
    assert torch.equal(back, out["wq"])
    no_fb = gptq(W, H, k, 64, compensate=False)
    assert held(out["wq"]) < held(no_fb["wq"])


def test_gptq_handles_unseen_inputs_and_singular_hessians():
    W, H, _ = _problem(d_in=64, n=20)                      # rank 20 < 64
    H[:, 5] = 0
    H[5, :] = 0                                            # an input that was always zero
    out = gptq(W, H, 3, 64)
    assert torch.isfinite(out["wq"]).all() and out["damp"] >= 0.01
    assert float((out["wq"][:, 5] - W[:, 5]).abs().max()) < float(W.abs().max())


def test_fit_codebook_lowers_the_error_of_heavy_tails():
    torch.manual_seed(0)
    W = torch.distributions.StudentT(3.0).sample((64, 256)) * 0.02
    def err(cb):
        q, s, pad, cb = Q.quantize_codebook(W, 3, 128, cb=cb)
        return float((Q.dequantize_rows(q, s, pad, "c3", 128, cb=cb) - W).norm())
    cb = fit_codebook(W, 3, 128)
    assert torch.equal(cb, torch.sort(cb).values) and err(cb) < err(None)


def test_lowrank_correction_is_activation_aware():
    W, H, Xt = _problem(d_in=96, d_out=48)
    Wq = gptq(W, H, 2, 96)["wq"]
    A, B = lowrank_correction(W, Wq, H, 8)
    U, Sv, V = torch.linalg.svd(W - Wq, full_matrices=False)
    plain = (U[:, :8] * Sv[:8]) @ V[:8]
    left = lambda C: float(((Xt @ (W - Wq - C).T) ** 2).sum())  # noqa: E731
    assert left(A @ B) < left(plain) < left(torch.zeros_like(W))


# ------------------------------------------------------------------ models
V = 211


def tiny(kind):
    from transformers import (GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM,
                              MixtralConfig, MixtralForCausalLM)
    torch.manual_seed(0)
    if kind == "llama":
        return LlamaForCausalLM(LlamaConfig(
            vocab_size=V, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)).eval()
    if kind == "gpt2":
        return GPT2LMHeadModel(GPT2Config(vocab_size=V, n_embd=64, n_layer=2, n_head=4, n_positions=64,
                                          bos_token_id=0, eos_token_id=0)).eval()
    return MixtralForCausalLM(MixtralConfig(
        vocab_size=V, hidden_size=64, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4,
        num_key_value_heads=2, num_local_experts=6, num_experts_per_tok=2,
        max_position_embeddings=64)).eval()


@pytest.fixture(scope="module")
def batches():
    g = torch.Generator().manual_seed(1)
    return [torch.randint(0, V, (4, 24), generator=g) for _ in range(5)]


@pytest.mark.parametrize("kind", ["llama", "gpt2", "mixtral"])
def test_pipeline_realize_and_stream_agree(kind, batches, tmp_path):
    x = torch.randint(0, V, (2, 20), generator=torch.Generator().manual_seed(2))
    m = tiny(kind)
    ref = m(input_ids=x).logits
    m.save_pretrained(tmp_path / "src")
    spec = P.Spec(bits=4, min_numel=1024)
    state = P.compress(m, batches, spec, log=None)
    fake = m(input_ids=x).logits
    assert 0 < float((fake - ref).norm() / ref.norm()) < 0.5
    bits, n = P.state_bits(state)
    assert 4.0 < bits / n < 4.6
    P.realize(m, state)
    _, blocks = P.find_blocks(m)
    assert all(not isinstance(c, nn.Linear) or isinstance(c, Q.QBase) or c.weight.numel() < 1024
               for c in blocks.modules())
    assert torch.equal(m(input_ids=x).logits, fake)        # the packed layers are the fake ones
    man = S.stream_compress(str(tmp_path / "src"), str(tmp_path / "out"), P.Spec(bits=4, min_numel=1024),
                            batches, log=None, embed_bits=None)
    assert S.is_compressed(str(tmp_path / "out")) and man["bits_per_weight"] == pytest.approx(bits / n)
    loaded = S.load_compressed(str(tmp_path / "out"))
    assert torch.equal(loaded(input_ids=x).logits, fake)   # one block at a time == in memory
    assert json.load(open(tmp_path / "out" / S.MANIFEST))["format"] == S.FORMAT
    out = loaded.generate(x[:1, :5], max_new_tokens=4, do_sample=False)
    assert out.shape == (1, 9)


def test_calibration_helps_on_a_trained_like_model(batches):
    """GPTQ must beat rounding with fitted scales on the model's own activations."""
    x = torch.cat(batches)[:8]
    errs = {}
    for method in ("rtn", "gptq"):
        m = tiny("llama")
        ref = m(input_ids=x).logits
        P.compress(m, batches, P.Spec(bits=2, method=method, min_numel=1024), log=None)
        errs[method] = float((m(input_ids=x).logits - ref).norm() / ref.norm())
    assert errs["gptq"] < errs["rtn"]


def test_rules_keep_layers_in_float_or_change_their_bits(batches):
    m = tiny("llama")
    spec = P.Spec(bits=4, min_numel=1024, rules=[(r"q_proj|k_proj", None), (r"mlp", 2)])
    state = P.compress(m, batches, spec, log=None)
    assert not any("q_proj" in n or "k_proj" in n for n in state)
    assert {e["bits"] for n, e in state.items() if ".mlp." in n} == {"c2"}
    assert {e["bits"] for n, e in state.items() if "v_proj" in n} == {"c4"}


def test_lowrank_and_embeddings_survive_the_directory(batches, tmp_path):
    x = torch.randint(0, V, (2, 20), generator=torch.Generator().manual_seed(3))
    m = tiny("llama")
    m.save_pretrained(tmp_path / "src")
    spec = P.Spec(bits=2, rank=4, min_numel=1024)
    man = S.stream_compress(str(tmp_path / "src"), str(tmp_path / "out"), spec, batches, log=None,
                            embed_bits=8)
    assert all(e["rank"] == 4 for n, e in man["modules"].items() if ".layers." in n)
    assert man["modules"]["model.embed_tokens"]["bits"] == 8
    a = S.load_compressed(str(tmp_path / "out"))
    assert any(isinstance(c, Q.QEmbedding) for c in a.modules())
    ya = a(input_ids=x).logits
    b = S.load_compressed(str(tmp_path / "out"))
    assert torch.equal(b(input_ids=x).logits, ya) and torch.isfinite(ya).all()
    no_rank = tiny("llama")
    ref = no_rank(input_ids=x).logits
    P.compress(no_rank, batches, P.Spec(bits=2, min_numel=1024), log=None)
    with_rank = tiny("llama")
    P.compress(with_rank, batches, spec, log=None)
    e0 = float((no_rank(input_ids=x).logits - ref).norm())
    e1 = float((with_rank(input_ids=x).logits - ref).norm())
    assert e1 < e0


def test_recovery_lowers_the_block_error(batches):
    m = tiny("llama")
    msgs = []
    spec = P.Spec(bits=2, min_numel=1024, recover=30, recover_lr=3e-3)
    P.compress(m, batches, spec, log=msgs.append,
               recover_fn=lambda *a, **k: msgs.append(recover_block(*a, **k)))
    pairs = [t for t in msgs if isinstance(t, tuple)]
    assert len(pairs) == 3 and all(last <= first for first, last in pairs)
    assert any(last < 0.98 * first for first, last in pairs)


def test_the_token_loss_counts_every_position_the_same(batches):
    """"token": a position's squared error over its own squared norm, so one position with
    a residual 100 times the others' does not make up the whole loss as it does in a
    plain mean squared error; and the recovery step runs on it."""
    from bantamtrain.compress.recover import output_error
    torch.manual_seed(0)
    ref = torch.randn(2, 6, 16)
    ref[0, 0] *= 100.0                                   # one massive position
    out = ref * 1.01                                     # 1 % off everywhere
    assert float(output_error(out, ref, "token")) == pytest.approx(1e-4, rel=1e-3)
    scale = float((ref ** 2).mean())
    assert float(output_error(out, ref, "mse", scale)) == pytest.approx(1e-4, rel=1e-3)
    out = ref.clone()
    out[0, 0] *= 1.01                                    # only the massive position is off: nearly all of the mse,
    assert float(output_error(out, ref, "mse", scale)) > 0.9e-4
    assert float(output_error(out, ref, "token")) == pytest.approx(1e-4 / 12, rel=1e-3)    # one position of twelve
    out = ref.clone()
    out[1] *= 1.1                                        # six ordinary positions 10 % off: invisible to the mse
    assert float(output_error(out, ref, "mse", scale)) < 2e-5
    assert float(output_error(out, ref, "token")) == pytest.approx(0.01 / 2, rel=1e-3)
    m = tiny("llama")
    msgs = []
    spec = P.Spec(bits=2, min_numel=1024, recover=30, recover_lr=3e-3, recover_loss="token")
    P.compress(m, batches, spec, log=msgs.append,
               recover_fn=lambda *a, **k: msgs.append(recover_block(*a, **k)))
    pairs = [t for t in msgs if isinstance(t, tuple)]
    assert len(pairs) == 3 and all(last <= first for first, last in pairs)
    assert any(last < 0.98 * first for first, last in pairs)


# ------------------------------------------------------------------ MXFP4
def test_mxfp4_round_trip_and_bits():
    torch.manual_seed(0)
    w = torch.randn(6, 96) * 0.03
    packed, scale = mxfp4.encode(w)
    assert packed.shape == (6, 48) and scale.shape == (6, 3) and packed.dtype == scale.dtype == torch.uint8
    d = mxfp4.decode(packed, scale)
    p2, s2 = mxfp4.encode(d)
    assert torch.equal(mxfp4.decode(p2, s2), d)            # idempotent on MXFP4 data
    assert mxfp4.bits_per_weight() == 4.25
    assert float((d - w).norm() / w.norm()) < 0.16
    # every value is level * 2^e with level in the E2M1 table
    lv = (d.view(6, 3, 32) / torch.pow(2.0, scale.float() - 127)[..., None]).abs().unique()
    assert set(lv.tolist()) <= set(mxfp4.E2M1.tolist())
    with pytest.raises(ValueError):
        mxfp4.encode(torch.zeros(2, 30))
