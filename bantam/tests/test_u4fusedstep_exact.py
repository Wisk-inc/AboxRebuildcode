"""bantamtrain.fused_step: the optimizer step inside backward gives the same parameters as
backward + clip + opt.step() (bit-identical without clipping and with --fused_clip global),
frees every gradient as it steps, and refuses what it cannot do exactly."""
import copy
import os
import sys

import pytest
import torch
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bantamtrain.fused_step import FusedStep  # noqa: E402
from bantamtrain.models import ZoomGPT  # noqa: E402
from bantamtrain.optim import AdamWLowMem, Muon, build_optimizer  # noqa: E402

V = 64


def make(optim="muon", bits=32, dtype=torch.float32, seed=0):
    torch.manual_seed(seed)
    m = ZoomGPT(V, d=32, n_layer=2, n_head=2, zoom_ks=[2]).to(dtype)
    opt = build_optimizer(m, optim, 1e-2, 0.1, state_bits=bits,
                          lr_scale=lambda n, p: 2.0 if "ln" in n else 1.0)
    return m, opt


def batches(steps, accum, seed=1, ks=None):
    g = torch.Generator().manual_seed(seed)
    out = []
    for s in range(steps):
        out.append([(torch.randint(0, V, (3, 18), generator=g),
                     ks[s][a] if ks else (2 if s % 2 else 1)) for a in range(accum)])
    return out


def lr_at(step):
    return 1e-2 * (1 - step / 10)


def train(m, opt, data, fused=None, clip=None, start=0, per_param_clip=None):
    """The normal step (clip=None: none) or the fused one; the LR changes every step."""
    params = list(m.parameters())
    for i, mbs in enumerate(data):
        for g in opt.param_groups:
            g["lr"] = lr_at(start + i) * g["lr_scale"]
        opt.zero_grad(set_to_none=True)
        for a, (x, k) in enumerate(mbs):
            loss = m(x[:, :16], x[:, k:16 + k], k=k) / len(mbs)
            if fused is not None:
                fused.backward(loss, last=a == len(mbs) - 1)
            else:
                loss.backward()
        if fused is not None:
            fused.finish()
            continue
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(params, clip)
        if per_param_clip is not None:
            for p in params:
                if p.grad is not None:
                    torch.nn.utils.clip_grad_norm_([p], per_param_clip)
        opt.step()


def same(a, b):
    return all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


def max_diff(a, b):
    return max((p.float() - q.float()).abs().max().item() for p, q in zip(a.parameters(), b.parameters()))


CONFIGS = [("adamw", 32, torch.float32), ("adamw", 8, torch.float32), ("adamw", 8, torch.bfloat16),
           ("muon", 32, torch.float32), ("muon", 8, torch.float32), ("muon", 32, torch.bfloat16),
           ("muon", 8, torch.bfloat16)]


@pytest.mark.parametrize("optim,bits,dtype", CONFIGS)
@pytest.mark.parametrize("accum", [1, 3])
def test_fused_equals_normal_step_without_clipping(optim, bits, dtype, accum):
    """AdamW (torch, 8-bit), Muon (32/8-bit), bf16 weights with stochastic rounding, lr_scale
    groups and a changing LR: bit-identical parameters and optimizer state after 4 steps."""
    data = batches(4, accum)
    a, oa = make(optim, bits, dtype)
    train(a, oa, data)
    b, ob = make(optim, bits, dtype)
    fs = FusedStep(ob, list(b.parameters()), clip_mode="none")
    train(b, ob, data, fs)
    assert same(a, b), max_diff(a, b)
    sa, sb = oa.state_dict(), ob.state_dict()
    assert sa["state"].keys() == sb["state"].keys()
    for i in sa["state"]:
        for k, v in sa["state"][i].items():
            assert torch.equal(torch.as_tensor(v), torch.as_tensor(sb["state"][i][k])), (i, k)
    assert all(p.grad is None for p in b.parameters())
    assert fs.stats["steps"] == 4


@pytest.mark.parametrize("optim,bits,dtype", [("adamw", 32, torch.float32), ("muon", 8, torch.float32),
                                              ("muon", 32, torch.bfloat16)])
@pytest.mark.parametrize("accum", [1, 2])
def test_global_clip_equals_clip_grad_norm(optim, bits, dtype, accum):
    """clip_mode global: two backward passes (accum 1) or the normal path on the last micro-batch
    (accum > 1) give clip_grad_norm_ + step exactly, with a clip that acts on every step."""
    data = batches(4, accum)
    a, oa = make(optim, bits, dtype)
    train(a, oa, data, clip=0.05)
    b, ob = make(optim, bits, dtype)
    fs = FusedStep(ob, list(b.parameters()), clip=0.05, clip_mode="global")
    train(b, ob, data, fs)
    assert same(a, b), max_diff(a, b)
    assert fs.stats["global_over_clip"] == 4
    assert fs.stats["two_pass_steps" if accum == 1 else "fallback_steps"] == 4


def test_global_clip_returns_the_norm_clip_grad_norm_returns():
    m, opt = make("muon")
    x = torch.randint(0, V, (3, 17), generator=torch.Generator().manual_seed(3))
    ref = copy.deepcopy(m)
    ref(x[:, :16], x[:, 1:]).backward()
    want = torch.nn.utils.clip_grad_norm_(list(ref.parameters()), 1.0)
    fs = FusedStep(opt, list(m.parameters()), clip=1.0, clip_mode="global")
    fs.backward(m(x[:, :16], x[:, 1:]))
    assert torch.equal(fs.finish(), want)


@pytest.mark.parametrize("optim", ["adamw", "muon"])
def test_param_clip(optim):
    """clip_mode param: the normal step when global clipping does not act (huge clip), and
    clip_grad_norm_ applied to each parameter on its own when it does."""
    data = batches(4, 1)
    a, oa = make(optim)
    train(a, oa, data, clip=1e6)
    b, ob = make(optim)
    fs = FusedStep(ob, list(b.parameters()), clip=1e6, clip_mode="param")
    train(b, ob, data, fs)
    assert same(a, b) and fs.stats["global_over_clip"] == 0 and fs.stats["params_clipped"] == 0
    c, oc = make(optim)
    train(c, oc, data, per_param_clip=0.05)
    d, od = make(optim)
    fs = FusedStep(od, list(d.parameters()), clip=0.05, clip_mode="param")
    train(d, od, data, fs)
    assert same(c, d), max_diff(c, d)
    assert fs.stats["global_over_clip"] == 4 and fs.stats["params_clipped"] > 4
    e, oe = make(optim)
    train(e, oe, data, clip=0.05)
    assert not same(d, e)              # per-parameter clipping is not global clipping


def test_parameter_without_a_gradient_in_the_last_micro_batch_steps_in_finish():
    """accum 2, first micro-batch at k=2 (merge gates get a gradient), last at k=1 (they do
    not): finish() steps them with the accumulated gradient, as opt.step() would."""
    ks = [[2, 1], [1, 2], [2, 1]]
    data = batches(3, 2, ks=ks)
    a, oa = make("muon", 8)
    train(a, oa, data)
    b, ob = make("muon", 8)
    fs = FusedStep(ob, list(b.parameters()), clip_mode="none")
    train(b, ob, data, fs)
    assert same(a, b), max_diff(a, b)


def test_only_one_gradient_is_alive_at_a_time():
    """With accum 1 each gradient is freed right after its step: the largest number of gradient
    bytes alive at once is one parameter's (the normal step holds all of them)."""
    m, opt = make("muon")
    params = list(m.parameters())
    fs = FusedStep(opt, params, clip_mode="param")
    alive, orig = [], fs._step

    def spy(p):
        alive.append(sum(q.grad.numel() * q.grad.element_size() for q in params if q.grad is not None))
        orig(p)
    fs._step = spy
    x = torch.randint(0, V, (3, 17), generator=torch.Generator().manual_seed(3))
    fs.backward(m(x[:, :16], x[:, 1:]))
    fs.finish()
    largest = max(p.numel() * p.element_size() for p in params)
    total = sum(p.numel() * p.element_size() for p in params)
    assert len(alive) > 10 and max(alive) <= largest < total / 4
    assert all(p.grad is None for p in params)


def test_checkpoints_move_between_fused_and_normal_runs():
    """3 fused steps, then the state_dicts go into a fresh model + optimizer that continues with
    the normal step (and the reverse): the same as 5 uninterrupted steps either way. The
    hooks read the group dicts that load_state_dict puts in place."""
    data = batches(5, 1)
    a, oa = make("muon", 8)
    train(a, oa, data)
    for first_fused in (True, False):
        b, ob = make("muon", 8)
        fb = FusedStep(ob, list(b.parameters()), clip_mode="none") if first_fused else None
        train(b, ob, data[:3], fb)
        c, oc = make("muon", 8, seed=5)
        fc = None if first_fused else FusedStep(oc, list(c.parameters()), clip_mode="none")
        c.load_state_dict(b.state_dict())
        oc.load_state_dict(ob.state_dict())
        train(c, oc, data[3:], fc, start=3)
        assert same(a, c), (first_fused, max_diff(a, c))


def test_generic_torch_optimizer():
    torch.manual_seed(0)
    a = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 4))
    b = copy.deepcopy(a)
    oa = torch.optim.SGD(a.parameters(), lr=0.1, momentum=0.9, weight_decay=0.01)
    ob = torch.optim.SGD(b.parameters(), lr=0.1, momentum=0.9, weight_decay=0.01)
    fs = FusedStep(ob, clip_mode="none")
    for i in range(3):
        x = torch.randn(5, 8, generator=torch.Generator().manual_seed(i))
        oa.zero_grad()
        a(x).square().mean().backward()
        oa.step()
        fs.backward(b(x).square().mean())
        fs.finish()
    assert same(a, b)


@pytest.mark.parametrize("cls,kw", [(Muon, {"state_bits": 8}), (AdamWLowMem, {"state_bits": 8})])
def test_step_only_matches_a_full_step(cls, kw):
    """step(only=p) for every p == step(): the rounding noise of bf16 weights is seeded by the
    parameter's index in the full parameter list, not by its position in a one-parameter call."""
    torch.manual_seed(0)
    ws = [torch.nn.Parameter(torch.randn(24, 16).bfloat16()) for _ in range(3)]
    vs = [torch.nn.Parameter(w.detach().clone()) for w in ws]
    oa = cls([{"params": ws[:2]}, {"params": ws[2:], "lr": 3e-3}], lr=1e-2, **kw)
    ob = cls([{"params": vs[:2]}, {"params": vs[2:], "lr": 3e-3}], lr=1e-2, **kw)
    for i in range(3):
        g = [torch.randn(24, 16, generator=torch.Generator().manual_seed(10 * i + j)).bfloat16()
             for j in range(3)]
        for w, v, gj in zip(ws, vs, g):
            w.grad, v.grad = gj.clone(), gj.clone()
        oa.step()
        for v in reversed(vs):
            ob.step(only=v)
    assert all(torch.equal(w, v) for w, v in zip(ws, vs))


def test_hooks_are_inert_outside_fused_backward_and_remove_restores_the_normal_step():
    m, opt = make("adamw")
    before = [p.detach().clone() for p in m.parameters()]
    fs = FusedStep(opt, clip_mode="param")
    x = torch.randint(0, V, (2, 17), generator=torch.Generator().manual_seed(0))
    m(x[:, :16], x[:, 1:]).backward()                    # plain backward: nothing steps
    assert all(torch.equal(p, q) for p, q in zip(m.parameters(), before))
    assert any(p.grad is not None for p in m.parameters())
    fs.remove()
    assert not fs.attached
    opt.zero_grad()
    fs2 = FusedStep(opt, clip_mode="none")             # allowed once the first is removed
    fs2.backward(m(x[:, :16], x[:, 1:]))
    fs2.finish()
    assert not all(torch.equal(p, q) for p, q in zip(m.parameters(), before))


def test_refusals():
    m, opt = make("muon")
    fs = FusedStep(opt)
    with pytest.raises(RuntimeError, match="already has an attached FusedStep"):
        FusedStep(opt)
    x = torch.randint(0, V, (2, 17))
    with pytest.raises(RuntimeError, match="GradScaler"):
        fs.backward(m(x[:, :16], x[:, 1:]), scaler=object())
    with pytest.raises(ValueError, match="clip_mode"):
        FusedStep(torch.optim.SGD([torch.nn.Parameter(torch.zeros(2))], lr=1), clip_mode="max")
    copy.deepcopy(m)                                     # the marker is a weakref: no deep copy of fs


def test_a_gradient_after_the_fused_step_raises():
    """Reentrant checkpointing runs a nested backward: a weight used inside and outside it
    gets two gradients in one backward; the second would update it twice, so it raises."""
    w = torch.nn.Parameter(torch.randn(8, 8))
    fs = FusedStep(torch.optim.SGD([w], lr=0.1), clip_mode="none")
    x = torch.randn(4, 8, requires_grad=True)
    y = checkpoint(lambda t: torch.tanh(t @ w), x, use_reentrant=True)
    with pytest.raises(RuntimeError, match="two autograd graphs"):
        fs.backward((y @ w).sum())


def test_non_reentrant_checkpointing_is_exact():
    data = batches(3, 1)
    a, oa = make("muon")
    a.grad_ckpt = True
    train(a, oa, data)
    b, ob = make("muon")
    b.grad_ckpt = True
    train(b, ob, data, FusedStep(ob, list(b.parameters()), clip_mode="none"))
    assert same(a, b)


def test_finish_after_only_accumulating_backwards_is_the_normal_step():
    """backward(last=False) on every micro-batch, then finish(): the global mode clips and
    steps as clip_grad_norm_ + step, the other modes step every accumulated gradient."""
    data = batches(2, 2)
    for mode, clip in (("global", 0.05), ("none", None)):
        a, oa = make("muon")
        train(a, oa, data, clip=clip)
        b, ob = make("muon")
        fs = FusedStep(ob, list(b.parameters()), clip=clip or 0, clip_mode=mode)
        for i, mbs in enumerate(data):
            for g in ob.param_groups:
                g["lr"] = lr_at(i) * g["lr_scale"]
            for x, k in mbs:
                fs.backward(b(x[:, :16], x[:, k:16 + k], k=k) / len(mbs), last=False)
            fs.finish()
        assert same(a, b), (mode, max_diff(a, b))
