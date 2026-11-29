"""Progressive depth growth (bantamtrain.grow): schedule, stacking map, the ZoomGPT depth hook,
exact function preservation of --grow_init zero, optimizer-state handling and FLOP counts."""
import copy

import pytest
import torch

from bantamtrain.grow import GrowSchedule, Grower, grow, idle_frozen, stack_map
from bantamtrain.models import ZoomGPT
from bantamtrain.optim import build_optimizer, optimizer_flops
from bantamtrain.lowmem import QState

V, T = 64, 16


def _model(L=4, seed=0, **kw):
    torch.manual_seed(seed)
    return ZoomGPT(V, d=32, n_layer=L, n_head=2, **kw)


def _batch(seed=1, B=3):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, V, (B, T + 1), generator=g)
    return x[:, :-1], x[:, 1:]


def _train(model, opt, steps=3, seed=1):
    for s in range(steps):
        x, y = _batch(seed + s)
        opt.zero_grad(set_to_none=True)
        model(x, y).backward()
        opt.step()


# ------------------------------------------------------------------ schedule and map
def test_schedule_parse_and_depth_at():
    s = GrowSchedule.parse("3:0.25,6:0.75")
    assert s.stages == [(3, 0.25), (6, 0.75)] and s.final == 6 and repr(s) == "3:0.25,6:0.75"
    assert [s.depth_at(f) for f in (0.0, 0.2499, 0.25, 0.9, 1.0, 1.5)] == [3, 3, 6, 6, 6, 6]
    s = GrowSchedule.parse("2:0.2, 4:0, 6:0.8")          # a stage of zero share is skipped
    assert [s.depth_at(f) for f in (0.0, 0.2, 0.5)] == [2, 6, 6]
    assert GrowSchedule.parse(repr(s)).stages == s.stages


@pytest.mark.parametrize("spec", ["", "3", "3:0.5,2:0.5", "3:0.5,3:0.5", "3:0.3,6:0.3",
                                  "0:0.5,6:0.5", "3:0.5,6:-0.5,6:1", "3:1,6:0", "a:0.5,6:0.5",
                                  "2.5:0.5,6:0.5"])
def test_schedule_rejects_bad_specs(spec):
    with pytest.raises(ValueError):
        GrowSchedule.parse(spec)


def test_stack_map():
    assert stack_map(3, 6) == [0, 1, 2, 0, 1, 2]          # G_stack: the whole stack twice
    assert stack_map(2, 6) == [0, 1, 0, 1, 0, 1]
    assert stack_map(4, 6) == [0, 1, 2, 3, 2, 3]          # not a multiple: the top once more
    assert stack_map(2, 5) == [0, 1, 0, 1, 1]
    assert stack_map(1, 3) == [0, 0, 0] and stack_map(3, 3) == [0, 1, 2]
    with pytest.raises(ValueError):
        stack_map(4, 3)


# ------------------------------------------------------------------ the depth hook
def _reference_forward(model, idx, blocks):
    """ZoomGPT.forward at k=1 as written before the depth hook, over the given blocks."""
    x = model.emb(idx)
    cos, sin = model._rope(x.shape[1], 1)
    for b in blocks:
        x = b(x, cos, sin)
    return model.logits(model.ln_f(x))


def test_default_depth_is_bit_identical_to_running_every_block():
    m = _model(seed=3)
    x, y = _batch()
    assert m.depth == m.n_layer == 4
    assert torch.equal(m(x), _reference_forward(m, x, m.blocks))
    d, L, V_ = m.d, m.n_layer, m.vocab                       # the pre-hook budget formula
    n = T
    assert m.flops_per_step(2, T, 1) == 3 * 2 * n * (L * (24 * d * d + 2 * n * d) + 2 * d * V_)
    m2 = _model(seed=3)
    assert torch.equal(m.generate(x[:, :4], 5, temperature=0), m2.generate(x[:, :4], 5, temperature=0))


def test_shallow_phase_equals_a_shallow_model():
    big, small = _model(L=4, seed=0), _model(L=2, seed=5)
    small.load_state_dict({k: v for k, v in big.state_dict().items()
                           if not k.startswith(("blocks.2.", "blocks.3."))})
    big.depth = 2
    x, y = _batch()
    assert torch.equal(big(x), small(x)) and torch.equal(big(x, y), small(x, y))
    assert torch.equal(big.generate(x[:, :3], 6, temperature=0),
                       small.generate(x[:, :3], 6, temperature=0))
    for exact in (False, True):
        assert big.flops_per_step(4, T, 1, exact=exact) == small.flops_per_step(4, T, 1, exact=exact)


def test_idle_blocks_get_no_grad_no_state_and_do_not_move():
    m = _model()
    opt = build_optimizer(m, "muon", 1e-2, 0.1)
    m.depth = 2
    idle0 = {n: p.detach().clone() for n, p in m.named_parameters() if n.startswith("blocks.2.")
             or n.startswith("blocks.3.")}
    _train(m, opt)
    for n, p in m.named_parameters():
        if n in idle0:
            assert p.grad is None and torch.equal(p, idle0[n]) and p not in opt.state
    assert all(p in opt.state for p in m.blocks[0].parameters())
    # optimizer FLOPs at depth 2 == those of a 2-layer model's optimizer
    with idle_frozen(m):
        assert all(not p.requires_grad for p in m.blocks[3].parameters())
        got = optimizer_flops(opt)
    assert all(p.requires_grad for p in m.parameters())
    assert got == optimizer_flops(build_optimizer(_model(L=2), "muon", 1e-2, 0.1))


# ------------------------------------------------------------------ growing
def test_copy_init_stacks_the_trained_blocks():
    m = _model()
    opt = build_optimizer(m, "muon", 1e-2, 0.1)
    m.depth = 2
    _train(m, opt)
    assert grow(m, opt) == [0, 1, 0, 1] and m.depth == 4
    sd = m.state_dict()
    for j, i in ((2, 0), (3, 1)):
        for k in m.blocks[0].state_dict():
            assert torch.equal(sd[f"blocks.{j}.{k}"], sd[f"blocks.{i}.{k}"])
            assert sd[f"blocks.{j}.{k}"].data_ptr() != sd[f"blocks.{i}.{k}"].data_ptr()
    x, _ = _batch()
    assert torch.equal(m(x), _reference_forward(m, x, [m.blocks[i] for i in (0, 1, 0, 1)]))
    _train(m, opt, steps=1, seed=9)                       # every block trains after growth
    assert all(p.grad is not None for p in m.parameters() if p.dim() == 2 and p is not m.emb.weight)
    assert not torch.equal(m.blocks[2].qkv.weight, m.blocks[0].qkv.weight)


@pytest.mark.parametrize("qk_norm", [False, True])
def test_zero_init_is_exactly_function_preserving(qk_norm):
    m = _model(L=6, qk_norm=qk_norm)
    opt = build_optimizer(m, "muon", 1e-2, 0.1)
    m.depth = 3
    _train(m, opt)
    x, y = _batch(seed=7)
    before, loss_before = m(x), m(x, y)
    grow(m, opt, init="zero")
    assert torch.equal(m(x), before) and torch.equal(m(x, y), loss_before)
    assert torch.equal(m.blocks[3].qkv.weight, m.blocks[0].qkv.weight)
    assert not m.blocks[4].proj.weight.any() and not m.blocks[5].fc_out.weight.any()
    _train(m, opt, steps=2, seed=11)                      # the zeroed projections start to move
    assert m.blocks[3].proj.weight.any() and m.blocks[3].fc_out.weight.any()


def test_grow_in_two_stages_and_partial_depth():
    m = _model(L=6)
    m.depth = 2
    assert grow(m, None, 4) == [0, 1, 0, 1] and m.depth == 4
    assert grow(m, None) == [0, 1, 2, 3, 2, 3] and m.depth == 6
    with pytest.raises(ValueError):
        grow(m, None, 5)                                  # cannot shrink
    with pytest.raises(ValueError):
        grow(m, None, init="noise")


def _state_tensors(st):
    out = {}
    for k, v in st.items():
        if isinstance(v, QState):
            out.update({f"{k}.{n}": t for n, t in v.tensors().items()})
        elif torch.is_tensor(v):
            out[k] = v
        else:
            out[k] = torch.tensor(v)
    return out


@pytest.mark.parametrize("optim,bits", [("muon", 32), ("muon", 8), ("adamw", 32)])
@pytest.mark.parametrize("mode", ["keep", "copy", "reset"])
def test_optimizer_state_modes(optim, bits, mode):
    m = _model()
    opt = build_optimizer(m, optim, 1e-2, 0.1, state_bits=bits)
    m.depth = 2
    _train(m, opt)
    old = {p: copy.deepcopy(opt.state[p]) for p in m.parameters() if p in opt.state}
    grow(m, opt, state=mode)
    new = {(j, n): p for j in (2, 3) for n, p in m.blocks[j].named_parameters()}
    src = dict(m.blocks[0].named_parameters()), dict(m.blocks[1].named_parameters())
    for (j, n), p in new.items():
        if mode == "copy":
            a, b = _state_tensors(opt.state[p]), _state_tensors(opt.state[src[j - 2][n]])
            assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
            assert all(a[k].data_ptr() != b[k].data_ptr() for k in a if a[k].numel() > 1)
        else:
            assert p not in opt.state or not opt.state[p]
    for p, st in old.items():                             # the old parameters
        if mode == "reset":
            assert p not in opt.state or not opt.state[p]
        else:
            a, b = _state_tensors(opt.state[p]), _state_tensors(st)
            assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    _train(m, opt, steps=2, seed=20)                      # and training goes on
    assert all(p in opt.state for p in m.parameters())
    sd = opt.state_dict()                                 # a checkpoint round trip still works
    opt2 = build_optimizer(m, optim, 1e-2, 0.1, state_bits=bits)
    opt2.load_state_dict(sd)


def test_grower_logs_the_growth_step():
    m = _model()
    opt = build_optimizer(m, "muon", 1e-2, 0.1)
    log, evals = {}, []

    def ev():
        evals.append(m.depth)
        with torch.no_grad():
            return float(m(*_batch(seed=99)))
    with pytest.raises(ValueError, match="last depth"):
        Grower("2:0.5,3:0.5", m, opt, {}, ev)
    g = Grower("2:0.5,4:0.5", m, opt, log, ev)
    g.start()
    assert m.depth == 2 and log["grow"]["events"] == []
    for step in range(1, 31):
        frac = step / 30
        g.maybe_grow(frac, step)
        g.record(step, float(step))
    e = log["grow"]["events"][0]
    assert (e["step"], e["from"], e["to"], e["map"]) == (15, 2, 4, [0, 1, 0, 1])
    assert e["train_before"] == [float(s) for s in range(1, 15)]
    assert e["train_after"] == [float(s) for s in range(15, 31)]
    assert evals == [2, 4] and "val_after_window" not in e     # window of 50 not reached
    assert "recent_train" not in log["grow"]                  # dropped once fully grown
    g2 = Grower("2:0.5,4:0.5", m, opt, log, ev)               # resume: state is in the log
    g2.start(4)
    assert m.depth == 4 and not g2.maybe_grow(0.9, 31)


def test_weights_saved_before_the_growth_step_are_the_shallow_model(tmp_path):
    """A model exported mid --grow (depth < n_layer) used to be saved with its idle,
    untrained top blocks and came back as a full-depth model that ran them."""
    import json
    from bantamtrain.models.gpt import running_blocks
    torch.manual_seed(0)
    m = ZoomGPT(50, 32, 4, 2)
    m.depth = 2
    x = torch.randint(0, 50, (2, 16))
    want = m.eval()(x)
    d = m.save_pretrained(str(tmp_path / "shallow"))
    assert json.load(open(tmp_path / "shallow" / "config.json"))["n_layer"] == 2
    back = ZoomGPT.from_pretrained(d)
    assert len(back.blocks) == 2 and torch.equal(back(x), want)
    sd = running_blocks(m.state_dict(), m.depth)
    assert not any(k.startswith(("blocks.2.", "blocks.3.")) for k in sd)
    with pytest.raises(RuntimeError, match="Missing key"):       # a full-depth loader fails loudly
        ZoomGPT(50, 32, 4, 2).load_state_dict(sd)
    m.depth = 4                                                  # full depth: nothing changes
    assert running_blocks(m.state_dict(), 4).keys() == m.state_dict().keys()
