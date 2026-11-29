"""4-bit optimizer state (state_bits=4): maps, packing, error bounds, chunk invariance,
weights_only checkpoints, exact resume, and the 8/32-bit paths left as they were."""
import io
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bantamtrain import lowmem  # noqa: E402
from bantamtrain.lowmem import DE4, LINEAR4, MIN_4BIT, QState, QState4, new_state  # noqa: E402
from bantamtrain.models import ZoomGPT  # noqa: E402
from bantamtrain.optim import AdamWLowMem, Muon, _ChunkedOptimizer, _seed, build_optimizer  # noqa: E402


def _roundtrip(obj):
    buf = io.BytesIO()
    torch.save(obj, buf)
    buf.seek(0)
    return torch.load(buf, weights_only=True)


def test_maps_match_bitsandbytes_dynamic_map_and_linear_has_no_zero():
    # bitsandbytes / torchao create_dynamic_map(signed=True, max_exponent_bits=3, total_bits=4)
    pos = [0.0055, 0.0325, 0.0775, 0.2125, 0.4375, 0.6625, 0.8875]
    want = sorted([0.0, 1.0] + pos + [-x for x in pos])
    assert torch.allclose(DE4, torch.tensor(want), atol=1e-7, rtol=0)
    assert DE4.numel() == 16 and bool((DE4[1:] > DE4[:-1]).all())
    assert LINEAR4.min().item() == 1 / 16 and LINEAR4.max().item() == 1.0 and LINEAR4.numel() == 16


def test_pack4_roundtrip_two_codes_per_byte():
    codes = torch.randint(0, 16, (5, 128), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    packed = lowmem.pack4(codes)
    assert packed.shape == (5, 64) and packed.dtype == torch.uint8
    assert torch.equal(lowmem.unpack4(packed), codes)
    assert packed[0, 0].item() == (codes[0, 0].item() << 4) | codes[0, 1].item()


def test_quantize_to_map_nearest_and_unbiased_stochastic():
    x = torch.rand(4096) * 2 - 1
    q = lowmem.quantize_to_map(x, DE4).long()
    nearest = (x[:, None] - DE4[None, :]).abs().argmin(dim=1)
    assert torch.allclose(DE4[q], DE4[nearest])               # ties may pick either neighbour
    t = torch.full((200_000,), 0.3)                            # between 0.2125 and 0.4375
    y = DE4[lowmem.quantize_to_map(t, DE4, True, torch.Generator().manual_seed(0)).long()]
    assert set(y.unique().tolist()) == {DE4[11].item(), DE4[12].item()}
    assert abs(y.mean().item() - 0.3) < 2e-3


def test_signed_error_bound_zeros_and_bytes():
    torch.manual_seed(0)
    x = torch.randn(300, 70) * torch.rand(300, 70)
    x[0, :50] = 0
    st = QState4(x, "signed")
    st.set(x)
    y = st.get()
    assert y.shape == x.shape and not st.rank1
    gap = (DE4[1:] - DE4[:-1]).max().item() / 2               # worst half-gap of the map
    assert gap == pytest.approx(1 - 0.8875)                    # = the -absmax error (no -1)
    s = st.s.repeat_interleave(128)[:x.numel()].view_as(x)
    assert ((y - x).abs() <= gap * s * (1 + 1e-5)).all()
    assert bool((y[0, :50] == 0).all())
    nb = -(-x.numel() // 128)
    assert st.nbytes() == nb * 64 + 4 * nb                     # codes + fp32 absmax per block
    assert st.nbytes() / x.numel() < 0.54


def test_unsigned_rank1_never_decodes_positive_to_zero():
    torch.manual_seed(0)
    v = (torch.randn(512, 300) * torch.rand(512, 1) * torch.rand(1, 300)) ** 2
    v[3] = 0                                                   # an all-zero row stays exact
    v[7, 5] = 1e-20                                            # tiny but positive
    st = QState4(v, "unsigned")
    st.set(v)
    y = st.get()
    assert st.rank1 and st.r.shape == (512,) and st.c.shape == (300,)
    assert bool((y[v > 0] > 0).all()) and bool((y[3] == 0).all())
    scale = torch.minimum(st.r[:, None], st.c[None, :])
    big = v >= scale / 16
    assert ((y - v).abs()[big] <= scale[big] / 32 * 1.0001).all()
    assert bool((y[~big] >= v[~big]).all())                    # no zero: small v rounds up
    assert st.nbytes() == -(-v.numel() // 128) * 64 + 4 * (512 + 300)


def test_rank1_only_when_its_stats_are_no_bigger_than_block_scales():
    assert QState4(torch.zeros(256, 256), "unsigned").rank1            # 512 stats = 512 blocks
    assert not QState4(torch.zeros(128, 256), "unsigned").rank1
    assert not QState4(torch.zeros(65536), "unsigned").rank1           # 1-D: block max
    assert not QState4(torch.zeros(512, 512), "signed").rank1
    assert isinstance(new_state(torch.zeros(MIN_4BIT), 4, "signed"), QState4)
    small = new_state(torch.zeros(MIN_4BIT - 1), 4, "log")
    assert type(small) is QState and small.kind == "log"               # 8-bit below MIN_4BIT


@pytest.mark.parametrize("shape,kind", [((512, 300), "unsigned"), ((40, 257), "unsigned"),
                                        ((1000, 13), "signed"), ((70001,), "unsigned")])
def test_chunked_writes_equal_one_write(shape, kind):
    torch.manual_seed(1)
    x = torch.randn(shape).abs() if kind == "unsigned" else torch.randn(shape)
    whole = QState4(x, kind)
    whole.set(x)
    part = QState4(x, kind)
    flat, C = x.reshape(-1), 256 * 7
    if part.rank1:
        for s in range(0, flat.numel(), C):
            part.observe(flat[s:s + C], s)
    for s in range(0, flat.numel(), C):
        part.set(flat[s:s + C], s)
    if part.rank1:
        part.commit()
    assert all(torch.equal(a, b) for a, b in zip(whole.tensors().values(), part.tensors().values()))
    assert torch.equal(whole.get(C, 3 * C), whole.get().reshape(-1)[C:3 * C])


@pytest.mark.parametrize("shape,kind", [((512, 300), "unsigned"), ((300, 70), "unsigned"),
                                        ((300, 70), "signed")])
def test_tensors_roundtrip_weights_only(shape, kind):
    x = torch.rand(shape)
    st = QState4(x, kind)
    st.set(x)
    d = _roundtrip(st.tensors())
    back = QState.from_tensors(shape, d, "meta")                       # device move
    assert type(back) is QState4 and back.q.device.type == "meta"
    back = QState.from_tensors(shape, d)
    assert (back.kind, back.rank1, back.block) == (st.kind, st.rank1, st.block)
    assert torch.equal(back.get(), st.get())


def _quadratic(cls, lr, bits, steps=300, **kw):
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(256, 256))
    target = torch.randn(256, 256)
    opt = cls([w], lr=lr, state_bits=bits, **kw)
    for _ in range(steps):
        loss = ((w - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return loss.item(), opt


def test_4bit_optimizers_converge_on_quadratic():
    l32, _ = _quadratic(AdamWLowMem, 3e-2, 32)
    l4, opt = _quadratic(AdamWLowMem, 3e-2, 4)
    assert l32 < 0.05 and l4 < l32 + 0.05
    st = opt.state[opt.param_groups[0]["params"][0]]
    assert isinstance(st["m"], QState4) and st["v"].rank1
    # Muon at a constant LR: round-to-nearest momentum codes freeze once 0.05 * (g - m) is
    # under half a code step and the iterate stalls far above the 32-bit loss; stochastic
    # rounding keeps the momentum unbiased and gets close
    m32, _ = _quadratic(Muon, 5e-2, 32)
    near, _ = _quadratic(Muon, 5e-2, 4, state_rounding="nearest")
    sr, _ = _quadratic(Muon, 5e-2, 4, state_rounding="stochastic")
    assert m32 < 0.01 and sr < m32 + 0.01 and 0.05 < near < 0.5


@pytest.mark.parametrize("cls", [AdamWLowMem, Muon])
def test_4bit_step_is_independent_of_the_chunk_size(cls):
    """Rank-1 statistics cover the whole tensor whatever the chunking (two-pass update)."""
    def run(chunk):
        torch.manual_seed(0)
        w = torch.nn.Parameter(torch.randn(512, 300))
        opt = cls([w], lr=1e-2, state_bits=4, chunk=chunk)
        for i in range(4):
            w.grad = torch.randn(512, 300, generator=torch.Generator().manual_seed(i))
            opt.step()
        return w.detach().clone(), opt
    (a, oa), (b, ob) = run(1 << 22), run(256 * 9)
    assert torch.equal(a, b)
    for x, y in zip(oa.state_dict()["state"][0].values(), ob.state_dict()["state"][0].values()):
        assert torch.equal(torch.as_tensor(x), torch.as_tensor(y))


BATCHES = [torch.randint(0, 512, (2, 18), generator=torch.Generator().manual_seed(i))
           for i in range(6)]


def _make(optim, dtype, bits=4):
    torch.manual_seed(0)
    m = ZoomGPT(512, 256, 1, 2, zoom_ks=[2]).to(dtype)      # 512x256 embedding: rank-1 v
    return m, build_optimizer(m, optim, 1e-2, 0.1, state_bits=bits, fused=False)


def _train(m, opt, batches, start=0):
    for i, x in enumerate(batches, start):
        k = 2 if i % 2 == 0 else 1                 # merge params idle (grad None) at k=1
        loss = m(x[:, :16], x[:, k:16 + k], k=k)
        opt.zero_grad(set_to_none=True)
        loss.float().backward()
        opt.step()


@pytest.mark.parametrize("optim,dtype", [("muon", torch.float32), ("adamw", torch.float32),
                                         ("adamw", torch.bfloat16), ("muon", torch.bfloat16)])
def test_resume_is_exact_with_weights_only_checkpoint(optim, dtype):
    m1, o1 = _make(optim, dtype)
    _train(m1, o1, BATCHES)
    m2, o2 = _make(optim, dtype)
    _train(m2, o2, BATCHES[:3])
    sd = o2.state_dict()
    keys = {k for st in sd["state"].values() for k in st}
    assert "m.q4" in keys and "v.r" in keys and "v.c" in keys      # 4-bit, rank-1 v
    ck = _roundtrip({"model": m2.state_dict(), "opt": sd})
    m3, o3 = _make(optim, dtype)
    m3.load_state_dict(ck["model"])
    o3.load_state_dict(ck["opt"])
    torch.manual_seed(1234)
    _train(m3, o3, BATCHES[3:], 3)
    for a, b in zip(m1.parameters(), m3.parameters()):
        assert torch.equal(a, b)


def test_state_bytes_are_about_half_a_byte_per_param():
    m, opt = _make("adamw", torch.float32)
    _train(m, opt, BATCHES[:2])
    quant = sum(p.numel() for p in m.parameters() if p.numel() >= MIN_4BIT)
    small = sum(p.numel() for p in m.parameters() if p.numel() < MIN_4BIT)
    b = lowmem.state_bytes(opt)
    assert b < 2 * 0.535 * quant + 2.04 * small + 1024
    m8, opt8 = _make("adamw", torch.float32, 8)
    _train(m8, opt8, BATCHES[:2])
    assert b < 0.55 * lowmem.state_bytes(opt8)


def test_changed_state_bits_raise_clear_errors():
    m, opt = _make("muon", torch.float32, 4)
    _train(m, opt, BATCHES[:1])
    _, other = _make("muon", torch.float32, 8)
    with pytest.raises(ValueError, match="state_bits"):
        other.load_state_dict(opt.state_dict())


def test_8_and_32_bit_paths_unchanged():
    """state_bits 8 / 32 build the same buffers as before, and stream 0 of the rounding
    generator draws the seed of 0.3 (so 8-bit and bf16 runs reproduce bit for bit)."""
    p = torch.zeros(300, 70)
    a, b = new_state(p, 8, "log"), QState(p, "log")
    assert type(a) is QState and all(torch.equal(x, y) for x, y in zip(a.tensors().values(),
                                                                         b.tensors().values()))
    z = new_state(p, 32, "signed")
    assert z.dtype == torch.float32 and torch.equal(z, torch.zeros(300, 70))
    opt = AdamWLowMem([torch.nn.Parameter(p.clone())], state_bits=8, sr_seed=7)
    g = opt._rng(opt.param_groups[0], p, 3, 5, 2)
    want = torch.Generator().manual_seed(_seed(7, AdamWLowMem._TAG, 3, 5, 2))
    assert torch.equal(torch.rand(8, generator=g), torch.rand(8, generator=want))
    g1 = opt._rng(opt.param_groups[0], p, 3, 5, 2, stream=1)
    assert not torch.equal(torch.rand(8, generator=g1), torch.rand(8, generator=want))
    assert _ChunkedOptimizer._new_buf(p, 8, "signed").vmap == "sqrt"


def test_memory_scoreboard_4bit_row_is_opt_in(capsys):
    from bantamtrain import memory
    base, extra = memory.scoreboard(), memory.scoreboard(opt4bit=True)
    assert len(base["rows"]) == 5 and extra["rows"][:5] == base["rows"]
    r5, r6 = extra["rows"][4], extra["rows"][5]
    hf = 12 * base["layers"] * base["d"] ** 2 / base["params"]
    assert r6["bytes_per_param"] == pytest.approx(4 + (hf + 2 * (1 - hf)) * 68 / 128)
    assert r6["static_gb"] < r5["static_gb"] and r6["days"] == r5["days"]
    assert "4-bit" in r6["config"] and "lost" in r6["note"]
    assert memory.main(["--opt4bit"]) == 0
    assert "6. + 4-bit optimizer state" in capsys.readouterr().out
    memory.main([])
    assert "4-bit optimizer" not in capsys.readouterr().out


def test_fast_code_paths_equal_bucketize():
    t = torch.cat([torch.rand(100_000), torch.arange(33.0) / 32, torch.tensor([0.0, 1e-30])])
    ref = torch.bucketize(t, (LINEAR4[1:] + LINEAR4[:-1]) / 2).to(torch.uint8)
    assert torch.equal(lowmem.linear4_codes(t), ref)                    # ties included
    g1, g2 = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
    assert torch.equal(lowmem.linear4_codes(t, True, g1),
                       lowmem.quantize_to_map(t, LINEAR4, True, g2))
    x = torch.cat([torch.rand(100_000) * 2 - 1, (DE4[1:] + DE4[:-1]) / 2, DE4])
    assert torch.equal(lowmem.quantize_to_map(x, DE4),
                       torch.bucketize(x, (DE4[1:] + DE4[:-1]) / 2).to(torch.uint8))


def _fixed_grad_states(cls, bits, chunk=1 << 22, **kw):
    """State after 12 steps of fixed gradients at lr 0 (it depends on the gradients only)."""
    w = torch.nn.Parameter(torch.zeros(512, 300))
    opt = cls([w], lr=0.0, state_bits=bits, chunk=chunk, **kw)
    g = torch.Generator().manual_seed(0)
    rows, cols = torch.rand(512, 1, generator=g) + 0.1, torch.rand(1, 300, generator=g) + 0.1
    for _ in range(12):
        w.grad = torch.randn(512, 300, generator=g) * rows * cols
        opt.step()
    return {k: (v.get() if isinstance(v, QState) else v).clone()
            for k, v in opt.state[w].items() if k != "step"}


@pytest.mark.parametrize("chunk", [1 << 22, 256 * 9])
def test_4bit_state_tracks_the_fp32_state(chunk):
    """The stored 4-bit moments follow the fp32 recurrences (within the 4-bit error; m and
    the momentum lag because nearest codes freeze), with one chunk or many."""
    def rel(a, b):
        return ((a - b).norm() / b.norm()).item()
    a, b = _fixed_grad_states(AdamWLowMem, 32), _fixed_grad_states(AdamWLowMem, 4, chunk)
    assert rel(b["v"], a["v"]) < 0.2 and 0.9 < (b["v"] / a["v"]).median().item() < 1.2
    assert rel(b["m"], a["m"]) < 0.45
    a, b = _fixed_grad_states(Muon, 32), _fixed_grad_states(Muon, 4, chunk)
    assert rel(b["buf"], a["buf"]) < 0.5


@pytest.mark.parametrize("cls", [AdamWLowMem, Muon])
def test_stochastic_state_codes_draw_from_their_own_seeded_stream(cls):
    """state_rounding="stochastic" leaves the global RNG alone, and the weights' rounding
    noise (bf16) is the same as with nearest codes: one step from the same state gives the
    same weights (the update uses the fp32 state before it is stored)."""
    def step(rounding):
        w0 = torch.randn(512, 300, generator=torch.Generator().manual_seed(0))
        w = torch.nn.Parameter(w0.to(torch.bfloat16))
        opt = cls([w], lr=1e-2, state_bits=4, state_rounding=rounding)
        w.grad = torch.randn(512, 300, generator=torch.Generator().manual_seed(1)).bfloat16()
        torch.manual_seed(5)
        before = torch.get_rng_state()
        opt.step()
        assert torch.equal(torch.get_rng_state(), before)
        return w.detach().clone(), opt.state[w]["m" if cls is AdamWLowMem else "buf"].get()
    (wn, sn), (ws, ss), (ws2, ss2) = step("nearest"), step("stochastic"), step("stochastic")
    assert torch.equal(wn, ws) and not torch.equal(sn, ss)
    assert torch.equal(ws, ws2) and torch.equal(ss, ss2)


def test_decode_tables_are_cached_per_device():
    assert lowmem._table("de", torch.device("cpu")) is lowmem._table("de", torch.device("cpu"))
    assert torch.equal(lowmem._table("linear", torch.device("cpu")), lowmem.byte_table(LINEAR4))
