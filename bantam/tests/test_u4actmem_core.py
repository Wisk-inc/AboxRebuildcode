"""bantamtrain.actmem: activation codes, saved-tensor regions, exactness of the default and
pass-through paths, dedup, shared-storage elision, exception safety (tiny CPU models)."""
import copy
import os
import sys
import warnings

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bantamtrain import actmem  # noqa: E402
from bantamtrain.models import ZoomGPT  # noqa: E402
from bantamtrain.models.gpt import apply_rope  # noqa: E402


# ----------------------------------------------------------------------------- codes
@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(3, 5, 64), (7, 33), (1000,)])     # 7x33, 1000: padded tail
def test_round_trip_error_is_within_half_a_step(bits, dtype, shape):
    torch.manual_seed(0)
    x = (torch.randn(shape) * torch.rand(shape[:-1] + (1,)) * 10).to(dtype)
    p = actmem.quantize(x, bits, 64)
    y = actmem.dequantize(p)
    assert y.shape == x.shape and y.dtype == dtype
    step = p.step.float().repeat_interleave(64)[:x.numel()].view(shape)
    err = (y.float() - x.float()).abs()
    slack = 0.0 if dtype == torch.float32 else x.float().abs() * 2 ** -8   # bf16 output rounding
    assert (err <= step / 2 * (1 + 1e-5) + 1e-7 + slack).all()


@pytest.mark.parametrize("bits", [8, 4])
def test_stochastic_rounding_is_unbiased_and_within_one_step(bits):
    torch.manual_seed(0)
    x = torch.randn(4, 64)
    g = torch.Generator().manual_seed(1)
    ys = torch.stack([actmem.dequantize(actmem.quantize(x, bits, 64, True, g)) for _ in range(400)])
    step = actmem.quantize(x, bits, 64).step.float().repeat_interleave(64).view(4, 64)
    assert ((ys - x).abs() <= step * (1 + 1e-5) + 1e-7).all()
    rtn = (actmem.dequantize(actmem.quantize(x, bits, 64)) - x).abs().mean()
    assert (ys.mean(0) - x).abs().mean() < rtn / 4 + 1e-7   # the mean converges, RTN keeps its bias


def test_codes_bytes_and_exact_values():
    x = torch.randn(10, 128)
    for bits in (8, 4):
        p = actmem.quantize(x, bits, 64)
        assert p.nbytes() == x.numel() * actmem.bytes_per_element(bits, 64)
    assert actmem.bytes_per_element(8) == 1.0625 and actmem.bytes_per_element(4) == 0.5625
    for v in (torch.zeros(3, 64), torch.full((2, 64), 0.375), torch.full((2, 64), -3.0)):
        assert torch.equal(actmem.dequantize(actmem.quantize(v, 4, 64)), v)   # one-value blocks
    m = torch.tensor([[1.0, -2.0] * 32])
    p = actmem.quantize(m, 8, 64)
    y = actmem.dequantize(p)                  # the minimum is exact; the step is rounded up
    assert (y[0, 1::2] == -2).all() and ((y[0, 0::2] - 1).abs() <= p.step.float() / 2).all()
    with pytest.raises(ValueError):
        actmem.quantize(x, 3)
    with pytest.raises(ValueError):
        actmem.ActMem(bits=2)


# ----------------------------------------------------------------------------- models
def _gpt(seed=0, **kw):
    torch.manual_seed(seed)
    return ZoomGPT(64, d=32, n_layer=2, n_head=2, **kw)


def _grads(m, x):
    m.zero_grad(set_to_none=True)
    loss = m(x[:, :-1], x[:, 1:])
    loss.backward()
    return loss.detach(), {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}


X = torch.randint(0, 64, (3, 33), generator=torch.Generator().manual_seed(0))


def test_block_forward_is_the_pre_0_4_formula():
    """The default path is untouched: Block.forward still equals the 0.3 code, bit for bit."""
    m = _gpt()
    b, x = m.blocks[0], torch.randn(2, 8, 32)
    cos, sin = m._rope(8, 1)
    B, T, D = x.shape
    q, k, v = b.qkv(b.ln1(x)).split(D, dim=-1)
    q, k, v = (t.view(B, T, b.n_head, -1).transpose(1, 2) for t in (q, k, v))
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    ref = x + b.proj(y.transpose(1, 2).reshape(B, T, D))
    ref = ref + b.fc_out(F.gelu(b.fc(b.ln2(ref))))
    assert torch.equal(b(x, cos, sin), ref)


def test_pass_through_and_disable_are_bit_identical():
    m = _gpt()
    l0, g0 = _grads(m, X)
    am = actmem.enable(m, bits=0, min_numel=0)               # regions on, nothing compressed
    l1, g1 = _grads(m, X)
    assert am.stats["packed"] == 10 and am.stats["packed_bytes"] > 0
    actmem.disable(m)
    assert not m._forward_hooks and not m._forward_pre_hooks
    assert all(not b.fc._forward_pre_hooks and not b.fc_out._forward_hooks for b in m.blocks)
    l2, g2 = _grads(m, X)
    assert torch.equal(l0, l1) and torch.equal(l0, l2)
    for n in g0:
        assert torch.equal(g0[n], g1[n]) and torch.equal(g0[n], g2[n]), n


@pytest.mark.parametrize("bits,cos_min", [(8, 0.9999), (4, 0.99)])
def test_forward_exact_gradient_close(bits, cos_min):
    m = _gpt()
    l0, g0 = _grads(m, X)
    am = actmem.enable(m, bits=bits, min_numel=0)
    l1, g1 = _grads(m, X)
    assert torch.equal(l0, l1)                                # the forward pass is exact
    for n in g0:
        assert F.cosine_similarity(g1[n].flatten(), g0[n].flatten(), dim=0) > cos_min, n
    d = am.describe()
    assert d["regions"] == 6 and d["stats"]["shared"] == 2   # both proj inputs: SDPA's output
    # per layer qkv input (32) + fc input (32) + h, gelu(h) (2 x 128) packed, 3 x 32 positions
    assert d["stats"]["packed_bytes"] == 2 * 3 * 32 * 320 * actmem.bytes_per_element(bits)


def test_zoom_levels_and_relu2_are_covered():
    m = _gpt(zoom_ks=(2,), mlp="relu2")
    am = actmem.enable(m, bits=8, min_numel=0)
    m(X[:, :32], X[:, 1:33], k=2).backward()
    assert am.stats["packed"] == 10 and am.stats["kept"] == 0


def test_parameters_and_weight_casts_are_never_packed():
    class Net(nn.Module):                                      # one "mlp" region
        def __init__(self):
            super().__init__()
            self.mlp = nn.Sequential(nn.Linear(16, 24), nn.GELU(), nn.Linear(24, 16))

        def forward(self, x):
            return self.mlp(x)
    net = Net()
    seen = []
    am = actmem.enable(net, bits=8, min_numel=0)
    am.on_save = lambda t, p: seen.append((tuple(t.shape), p is not None))
    x = torch.randn(4, 5, 16, requires_grad=True)
    net(x).sum().backward()
    assert all(not packed for shape, packed in seen if shape in ((24, 16), (16, 24)))
    assert sum(packed for _, packed in seen) == 3              # x, pre-GELU, post-GELU
    seen.clear()
    with torch.autocast("cpu", dtype=torch.bfloat16):          # bf16 casts of the fp32 weights
        net(x).float().sum().backward()
    casts = [packed for shape, packed in seen if shape in ((24, 16), (16, 24))]
    assert casts and not any(casts) and sum(p for _, p in seen) == 3


@pytest.mark.parametrize("shape", [(4, 4, 16), (4, 6, 16), (16, 16), (24, 16)])
def test_weight_casts_are_not_packed_when_the_token_count_equals_a_weight_dim(shape):
    """16 or 24 tokens: a bf16 W^T cast has the token count as its first dim. It stays exact;
    with a (B, T, d) input the flattened (tokens, features) activations, one of them shaped
    like a weight, are still packed (with a 2-D input such an activation is kept exact)."""
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(16, 24), nn.GELU(), nn.Linear(24, 16))
    wrap = nn.Module()
    wrap.mlp = net
    wrap.forward = lambda x: wrap.mlp(x)
    x = torch.randn(*shape, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        net(x).float().sum().backward()
    g0 = [p.grad.clone() for p in net.parameters()]
    net.zero_grad()
    am = actmem.enable(wrap, bits=4, stochastic=False, min_numel=0)
    seen = []
    am.on_save = lambda t, p: seen.append((tuple(t.shape), t._base is not None and t._base.dim() > 2,
                                           p is not None))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        wrap(x).float().sum().backward()
    casts = [packed for sh, view3d, packed in seen if sh in ((16, 24), (24, 16)) and not view3d]
    assert casts and not any(casts)
    if len(shape) == 3:
        assert sum(packed for *_, packed in seen) == 3             # x, pre-GELU, post-GELU
    for a, b in zip(net.parameters(), g0):
        assert F.cosine_similarity(a.grad.flatten(), b.flatten(), dim=0) > 0.98


def test_shared_storage_is_not_packed_twice():
    """A region input that something outside the region also saves (here exp's output) is
    referred to, not copied: its gradient is exact."""
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Linear(16, 16)

        def forward(self, x):
            return self.mlp(x.exp()).sum()
    torch.manual_seed(0)
    net, x = Net(), torch.randn(8, 16, requires_grad=True)
    net(x).backward()
    g0 = net.mlp.weight.grad.clone()
    net.zero_grad()
    am = actmem.enable(net, bits=4, min_numel=0)
    net(x).backward()
    assert am.stats["packed"] == 1 and am.stats["shared"] == 1 and am.stats["packed_bytes"] == 0
    assert torch.equal(net.mlp.weight.grad, g0)


def test_hf_regions_dedup_and_gradients():
    from test_finetune_fixtures import tiny_llama
    from bantamtrain.lora import LoRALinear, apply_lora
    m = tiny_llama(100, 64, 128, 4, 2).train()
    apply_lora(m, r=4, alpha=8, targets="all-linear")
    names = {id(mod): n for n, mod in m.named_modules()}
    spans = actmem.regions(m)
    got = sorted(names[id(a)] for a, b in spans)
    want = sorted(f"model.layers.{i}.{s}" for i in range(2) for s in
                  ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                   "mlp"))
    assert got == want and all(a is b for a, b in spans)
    assert isinstance(spans[0][0], LoRALinear)
    x = torch.randint(0, 100, (2, 24))

    def grads():
        m.zero_grad(set_to_none=True)
        m(input_ids=x, labels=x).loss.backward()
        return {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    g0 = grads()
    am = actmem.enable(m, bits=8, min_numel=0)
    g1 = grads()
    st = am.stats
    assert st["dedup"] == 2 * 3        # q/k/v share their input, gate/up theirs
    for n in g0:
        if g0[n].norm() > 0:
            assert F.cosine_similarity(g1[n].flatten(), g0[n].flatten(), dim=0) > 0.999, n


def test_gpt2_regions():
    from transformers import GPT2Config, GPT2LMHeadModel
    m = GPT2LMHeadModel(GPT2Config(vocab_size=50, n_embd=32, n_layer=2, n_head=2, n_positions=32))
    names = {id(mod): n for n, mod in m.named_modules()}
    got = sorted(names[id(a)] for a, _ in actmem.regions(m))
    assert got == sorted(f"transformer.h.{i}.{s}" for i in range(2)
                         for s in ("attn.c_attn", "attn.c_proj", "mlp"))
    with pytest.raises(ValueError):
        actmem.enable(nn.Linear(4, 4))


def test_exception_inside_a_region_leaves_no_hook_behind(monkeypatch):
    m = _gpt()
    am = actmem.enable(m, bits=8, min_numel=0)

    def boom(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(m.blocks[0].fc_out, "forward", boom)
    with pytest.raises(RuntimeError):
        m(X[:, :-1], X[:, 1:])
    assert am._open == []
    seen = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: seen.append(t) or t, lambda t: t):
        a = torch.randn(2048, requires_grad=True)
        (a * a).sum()
    assert len(seen) == 2                                     # the outer hook sees them again


def test_deepcopy_and_eval_under_no_grad():
    m = _gpt()
    am = actmem.enable(m, bits=8, min_numel=0)
    c = copy.deepcopy(m)
    with torch.no_grad():
        assert torch.equal(c(X[:, :-1], X[:, 1:]), m(X[:, :-1], X[:, 1:]))
    assert am.stats["packed"] == 0
    with pytest.raises(RuntimeError):
        actmem.enable(m)
    with pytest.raises(RuntimeError):
        actmem.enable(_gpt(grad_ckpt=True))


def test_offload_on_cpu_is_exact():
    m = _gpt()
    l0, g0 = _grads(m, X)
    actmem.enable(m, bits=0, offload=True, min_numel=0)
    l1, g1 = _grads(m, X)
    assert torch.equal(l0, l1) and all(torch.equal(g0[n], g1[n]) for n in g0)


def test_from_args_is_off_by_default():
    from bantamtrain.cli.pretrain import build_parser
    a = build_parser().parse_args(["--data", "d", "--budget", "1", "--name", "n"])
    assert a.act_bits == 0 and a.act_offload == 0
    m = _gpt()
    assert actmem.from_args(m, a) is None and not m._forward_pre_hooks
    assert a.act_scope == "mlp_attn"
    a.act_bits = 4
    am = actmem.from_args(m, a)
    assert am.bits == 4 and am.stochastic and not am.offload and am.scope == "mlp_attn"


@pytest.mark.gpu
def test_offload_moves_packs_to_pinned_cpu_memory():
    m = _gpt().cuda()
    x = X.cuda()
    l0, g0 = _grads(m, x)
    am = actmem.enable(m, bits=8, offload=True, min_numel=0)
    kept = []
    am.on_save = lambda t, p: kept.append(p)
    l1, g1 = _grads(m, x)
    packs = [p for p in kept if p is not None and p.nbytes()]
    assert packs and all(p.q.device.type == "cpu" and p.q.is_pinned() for p in packs)
    assert torch.equal(l0, l1)
    assert all(F.cosine_similarity(g1[n].flatten(), g0[n].flatten(), dim=0) > 0.9999 for n in g0)


def test_block_scope_packs_the_norm_inputs_but_not_attention_internals():
    m = _gpt()
    l0, g0 = _grads(m, X)
    assert [a for a, _ in actmem.regions(m, "block")] == list(m.blocks)
    seen = []
    am = actmem.enable(m, bits=8, min_numel=0, scope="block")
    am.on_save = lambda t, p: seen.append((tuple(t.shape), p is not None))
    l1, g1 = _grads(m, X)
    assert torch.equal(l0, l1)
    # per block: x, x*rstd, norm output (twice: attention and MLP), proj input (shared with
    # SDPA's output), h, gelu(h)
    assert am.stats["packed"] == 2 * 9 and am.stats["shared"] == 2
    assert not any(p for shape, p in seen if shape[-1] == 1)               # rstd stays exact
    assert not any(p for shape, p in seen if len(shape) == 4)              # (B, H, T, .) too
    for n in g0:
        assert F.cosine_similarity(g1[n].flatten(), g0[n].flatten(), dim=0) > 0.999, n
    assert am.describe()["scope"] == "block"
    with pytest.raises(ValueError):
        actmem.regions(m, "all")


def test_block_scope_on_hf_models():
    from test_finetune_fixtures import tiny_llama
    m = tiny_llama(100, 64, 128, 4, 2).train()
    assert [a for a, _ in actmem.regions(m, "block")] == list(m.model.layers)
    x = torch.randint(0, 100, (2, 24))
    am = actmem.enable(m, bits=8, min_numel=0, scope="block")
    m(input_ids=x, labels=x).loss.backward()
    assert am.stats["packed"] > 0 and am.stats["kept"] > 0


@pytest.mark.parametrize("scope", ["mlp_attn", "block"])
def test_training_steps_leave_no_graph_behind(scope):
    import gc

    def graph_tensors():
        gc.collect()
        with warnings.catch_warnings():      # scanning gc objects touches deprecated aliases
            warnings.simplefilter("ignore")
            return {id(o) for o in gc.get_objects() if torch.is_tensor(o) and o.grad_fn is not None}
    before = graph_tensors()                 # whatever earlier tests left alive
    m = _gpt()
    actmem.enable(m, bits=8, min_numel=0, scope=scope)
    for _ in range(3):
        _grads(m, X)
    assert not graph_tensors() - before


def test_decoder_called_on_its_own_still_runs_the_root_hooks():
    """finetune's chunked loss calls the CausalLM's decoder (model.model) directly: the
    forward is still counted once, the attention output is not packed twice, and nothing
    accumulates across steps; through the CausalLM itself it is counted once, not twice."""
    from test_finetune_fixtures import tiny_llama
    from bantamtrain import finetune as ft
    from bantamtrain.lora import apply_lora
    m = tiny_llama(100, 64, 128, 4, 2).train()
    apply_lora(m, r=4, alpha=8, targets="all-linear")
    assert actmem._roots(m, actmem.regions(m)) == [m, m.model]
    z = _gpt()
    assert actmem._roots(z, actmem.regions(z)) == [z]
    x = torch.randint(0, 100, (2, 25))
    am = actmem.enable(m, bits=8, min_numel=0)
    got = {}
    for path in ("causal_lm", "chunked"):
        am.stats = {k: 0 for k in am.stats}
        for _ in range(3):
            m.zero_grad(set_to_none=True)
            if path == "chunked":
                s, n = ft.lm_loss_sum(m, x[:, :-1], x[:, 1:], 2048)
                (s / n).backward()
            else:
                m(input_ids=x[:, :-1], labels=x[:, :-1]).loss.backward()
            assert am._live == [] and am._owner is None
        got[path] = dict(am.stats)
    for st in got.values():
        assert st["forwards"] == 3 and st["shared"] == 3 * 2     # one o_proj input per layer
    assert got["chunked"]["packed_bytes"] == got["causal_lm"]["packed_bytes"]
    actmem.disable(m)
    assert not m._forward_hooks and not m.model._forward_hooks and not m.model._forward_pre_hooks


def test_stochastic_rounding_leaves_the_global_rng_alone():
    m = _gpt()
    am = actmem.enable(m, bits=4, min_numel=0)
    assert am.stochastic
    torch.manual_seed(123)
    _grads(m, X)
    after = torch.rand(4)
    torch.manual_seed(123)
    assert torch.equal(after, torch.rand(4)) and am.stats["packed"] > 0


def test_parameters_are_skipped_and_modified_tensors_are_packed_again():
    """A token-major (1, T, d) parameter (saved by mul) is never packed; the dedup cache is
    keyed on the version counter, so a tensor changed in place is packed again."""
    pos = nn.Parameter(torch.randn(1, 8, 16))
    am = actmem.ActMem(bits=8, min_numel=0)
    ptr = pos.untyped_storage().data_ptr()
    am._skip = {ptr}                                         # what the root pre-hook sets
    seen = []
    am.on_save = lambda t, p: seen.append((t.untyped_storage().data_ptr() == ptr, p is not None))
    x = torch.randn(1, 8, 16, requires_grad=True)
    with am.hooks((1, 8)):
        y = (x * pos).sum()
    assert sorted(seen) == [(False, True), (True, False)]
    y.backward()
    assert torch.equal(x.grad, pos.detach()) and torch.allclose(pos.grad, x.detach(), atol=0.05)
    t = torch.randn(4, 64)
    p1 = am.pack(t, (4,), 4)
    assert am.pack(t, (4,), 4) is p1
    t.add_(1)
    p2 = am.pack(t, (4,), 4)
    assert p2 is not p1 and torch.allclose(actmem.dequantize(p2), t, atol=0.05)
