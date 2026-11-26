"""floatzip: bit-exact round trips for every dtype and both coders, the Huffman coder, the
documented plane split, object trees, XOR deltas and validated loading."""
import collections
import io
import os
import struct
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bantamtrain import floatzip as fz  # noqa: E402

DTYPES = [torch.float32, torch.bfloat16, torch.float16, torch.float64, torch.complex64,
          torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64, torch.bool] + \
    [getattr(torch, n) for n in ("float8_e4m3fn", "uint16", "uint32") if hasattr(torch, n)]


def _sample(dt, shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, generator=g) * 3
    if dt == torch.bool:
        return x > 0
    if dt.is_floating_point or dt.is_complex:
        return x.to(dt)
    lo = 0 if dt in (torch.uint8,) or "uint" in str(dt) else -100
    return (x * 30).round().clamp(lo, 100).to(torch.int64).to(dt)


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(fz._bits(a), fz._bits(b))


def _roundtrip(t, **kw):
    buf = io.BytesIO()

    def write(b):
        off = buf.tell()
        buf.write(b)
        return off
    d = fz.encode(t, write, **kw)
    data = buf.getvalue()
    return fz.decode(d, lambda o, n: data[o:o + n], kw.get("ref")), d, len(data)


@pytest.mark.parametrize("coder", fz.CODERS)
@pytest.mark.parametrize("dt", DTYPES, ids=str)
def test_every_dtype_and_shape_is_bit_exact(dt, coder):
    for shape in ((), (0,), (0, 3), (5,), (64, 129)):
        t = _sample(dt, shape)
        back, _, _ = _roundtrip(t, coder=coder)
        assert _same(back, t), (dt, shape)
    t = _sample(dt, (48, 80)).t()                       # non-contiguous input
    assert _same(_roundtrip(t, coder=coder)[0], t.contiguous())


@pytest.mark.parametrize("coder", fz.CODERS)
def test_special_float_values_keep_their_bits(coder):
    bits = torch.tensor([0x7FC00001, 0xFFC12345, 0x80000000, 0x00000001, 0x7F800000, 0xFF800000,
                         0x007FFFFF, 0x3F800000], dtype=torch.int64).to(torch.int32)
    t = bits.view(torch.float32).repeat(500)           # NaN payloads, -0, denormals, +-inf
    back, _, _ = _roundtrip(t, coder=coder)
    assert torch.equal(back.view(torch.int32), t.view(torch.int32))
    h = torch.tensor([0x7E01, 0x8000, 0x0001, 0xFC00], dtype=torch.int32).to(torch.int16).repeat(300)
    for dt in (torch.float16, torch.bfloat16):
        back, _, _ = _roundtrip(h.view(dt), coder=coder)
        assert torch.equal(back.view(torch.int16), h)


def test_planes_are_exponent_then_sign_and_mantissa():
    t = (torch.randn(1000) * 0.02).to(torch.bfloat16)
    u = t.view(torch.int16).numpy().view(np.uint16)
    exp, sm = fz._split(u, fz._layout(t.dtype)[2])
    assert np.array_equal(exp, (u >> 7) & 0xFF)
    assert np.array_equal(sm, ((u >> 15) << 7) | (u & 0x7F))
    f = torch.randn(1000)
    planes = fz._split(fz._bits(f), fz._layout(f.dtype)[2])
    assert len(planes) == 4 and all(p.dtype == np.uint8 and len(p) == 1000 for p in planes)
    assert np.array_equal(planes[0], (fz._bits(f) >> 23) & 0xFF)


def test_exponents_shrink_and_random_mantissas_are_stored_raw():
    w = torch.randn(512, 512) * 0.02                   # weight-like: few exponents
    _, d, n = _roundtrip(w)
    methods = [p["m"] for p in d["segs"][0]]
    assert methods[0] in ("zstd", "huff") and methods[1:] == ["raw"] * 3
    assert d["segs"][0][0]["c"] < 0.45 * w.numel()       # ~3 of 8 exponent bits
    assert n < 0.9 * w.numel() * 4
    # an fp32 tensor that holds bf16 values: the two zero mantissa bytes cost ~nothing
    _, d, n = _roundtrip(w.to(torch.bfloat16).float())
    assert n < 0.4 * w.numel() * 4


def test_huffman_round_trip_length_limit_and_near_entropy():
    rng = np.random.default_rng(0)
    p = 0.5 ** np.arange(1, 257)
    p /= p.sum()                                        # geometric: forces the 12-bit limit
    for n in (1, 7, fz.LANE, fz.LANE + 1, 3 * fz.LANE - 5, 100_003, 4_500_001):   # lanes 256..4096
        x = rng.choice(256, n, p=p).astype(np.uint8)
        assert np.array_equal(fz.huff_decode(fz.huff_encode(x)), x)
    lens = fz._huff_lengths(np.round(p * 1e9).astype(np.int64) + 1)
    assert lens.max() == fz.LMAX and (2.0 ** -lens.astype(float)).sum() <= 1
    x = np.full(5000, 7, np.uint8)                      # one symbol
    assert np.array_equal(fz.huff_decode(fz.huff_encode(x)), x)
    assert len(fz.huff_decode(fz.huff_encode(np.empty(0, np.uint8)))) == 0
    q = np.r_[np.full(8, 0.1), np.full(40, 0.02 / 4)]
    q /= q.sum()
    x = rng.choice(len(q), 400_000, p=q).astype(np.uint8)
    h = -(q * np.log2(q)).sum()
    bits = 8 * len(fz.huff_encode(x)) / len(x)
    assert h <= bits < h * 1.05


def test_huffman_coder_beats_zstd_on_exponent_planes():
    w = torch.randn(1 << 20) * 0.02
    sizes = {c: _roundtrip(w, coder=c)[1]["segs"][0][0]["c"] for c in fz.CODERS}
    assert sizes["huff"] < sizes["zstd"]


def test_segments(monkeypatch):
    monkeypatch.setattr(fz, "SEG", 1000)
    for dt in (torch.float32, torch.int64):
        t = _sample(dt, (37, 101))
        back, d, _ = _roundtrip(t)
        assert len(d["segs"]) == 4 and _same(back, t)


def test_object_tree_round_trip(tmp_path):
    od = collections.OrderedDict(w=torch.randn(4, 4), b=torch.zeros(4))
    od._metadata = collections.OrderedDict({"": {"version": 1}})
    obj = {"model": od, "tied": od["w"], "opt": {"state": {0: {"m.q": torch.ones(2, 256, dtype=torch.int8)}},
                                                  "param_groups": [{"params": [0], "betas": (0.9, 0.95)}]},
           "rng": torch.get_rng_state(), "mix": {"state": {"state": 2 ** 127 + 5, "inc": 3}},
           "log": {"loss": [float("nan"), -0.0, 1e-310, float("inf")], "s": "a\0bé", "n": None,
                   "ok": True}, "raw": b"\x00\xff", "dtype": torch.bfloat16, "dev": torch.device("cpu"),
           "\0tag": 1, (1, "x"): [()], "nested": [[], {}, ((1,),)]}
    path = tmp_path / "c.fz"
    fz.save(path, obj)
    assert fz.is_floatzip(path)
    back = fz.load(path)
    assert type(back["model"]) is collections.OrderedDict and back["model"]._metadata == od._metadata
    assert back["tied"] is back["model"]["w"]                         # shared storage stays shared
    assert torch.equal(back["model"]["w"], od["w"]) and torch.equal(back["rng"], obj["rng"])
    assert back["opt"]["param_groups"][0]["betas"] == (0.9, 0.95)
    assert list(back["opt"]["state"]) == [0] and back["opt"]["state"][0]["m.q"].dtype == torch.int8
    assert back["mix"] == obj["mix"] and back["raw"] == obj["raw"] and back["dtype"] == torch.bfloat16
    assert back["dev"] == torch.device("cpu") and back["\0tag"] == 1 and back[(1, "x")] == [()]
    assert back["nested"] == [[], {}, ((1,),)]
    loss = back["log"]["loss"]
    assert loss[0] != loss[0] and str(loss[1]) == "-0.0" and loss[2:] == [1e-310, float("inf")]
    assert {k: v for k, v in back["log"].items() if k != "loss"} == \
        {k: v for k, v in obj["log"].items() if k != "loss"}
    with pytest.raises(TypeError, match="ndarray"):
        fz.save(tmp_path / "x.fz", {"a": np.zeros(3)})


def test_delta_against_a_previous_checkpoint(tmp_path):
    g = torch.Generator().manual_seed(0)
    w = torch.randn(256, 512, generator=g) * 0.02
    a = {"w": w, "codes": torch.randint(-127, 127, (64, 256), generator=g).to(torch.int8),
         "other": torch.randn(10), "step": 1}
    b = {"w": w + 1e-6 * torch.randn(w.shape, generator=g), "codes": a["codes"].clone(),
         "other": torch.randn(11), "step": 2}               # "other" changed shape: stored plain
    fz.save(tmp_path / "a.fz", a)
    full = fz.save(tmp_path / "full.fz", b)
    n = fz.save(tmp_path / "b.fz", b, ref=tmp_path / "a.fz")
    assert n < 0.6 * full
    st = fz.stats(tmp_path / "b.fz")
    assert st["delta_tensors"] == 2 and st["tensors"] == 3
    back = fz.load(tmp_path / "b.fz")                         # finds a.fz next to it
    assert all(torch.equal(back[k], b[k]) for k in ("w", "codes", "other")) and back["step"] == 2
    os.replace(tmp_path / "a.fz", tmp_path / "moved.fz")
    with pytest.raises(FileNotFoundError, match="a.fz"):
        fz.load(tmp_path / "b.fz")
    assert torch.equal(fz.load(tmp_path / "b.fz", ref=tmp_path / "moved.fz")["w"], b["w"])
    fz.save(tmp_path / "a.fz", a)                             # same content, a different file
    with pytest.raises(ValueError, match="not the file it was written against"):
        fz.load(tmp_path / "b.fz")
    with pytest.raises(ValueError, match="own reference"):
        fz.save(tmp_path / "a.fz", b, ref=tmp_path / "a.fz")
    # a delta that does not pay is not used
    c = {"w": torch.randn(256, 512, generator=g) * 0.02}
    fz.save(tmp_path / "c.fz", c, ref=tmp_path / "moved.fz")
    assert fz.stats(tmp_path / "c.fz")["delta_tensors"] == 0


def test_delta_against_a_base_models_safetensors(tmp_path):
    from safetensors.torch import save_file
    g = torch.Generator().manual_seed(0)
    base = {"model.w": torch.randn(128, 256, generator=g) * 0.02, "h.0.b": torch.randn(4096, generator=g),
            "n": torch.arange(10)}
    save_file(base, str(tmp_path / "model.safetensors"))
    ref = fz.SafetensorsRef([tmp_path / "model.safetensors"], prefix="/trainable/")
    tuned = {"model.w": base["model.w"] + 1e-6 * torch.randn(128, 256, generator=g),   # fp32 vs fp32
             "transformer.h.0.b": (base["h.0.b"] + 1e-3).to(torch.bfloat16),           # prefix, cast
             "n": torch.arange(10), "new": torch.randn(64)}
    ck = {"trainable": tuned, "step": 3, "opt": {"m": torch.randn(64)}}
    full = fz.save(tmp_path / "full.fz", ck)
    n = fz.save(tmp_path / "d.fz", ck, ref=ref)
    st = fz.stats(tmp_path / "d.fz")
    assert st["delta_tensors"] == 2 and n < 0.7 * full
    keys = {e["path"]: e.get("ref_key") for e in fz.Reader(tmp_path / "d.fz").header["tensors"]}
    assert keys["/trainable/transformer.h.0.b"] == "h.0.b" and keys["/trainable/new"] is None
    back = fz.load(tmp_path / "d.fz")                     # the base found where it was
    assert all(torch.equal(back["trainable"][k], v) for k, v in tuned.items())
    # same names and shapes, other values: the per-tensor checksum catches it
    save_file({**base, "model.w": base["model.w"] + 1}, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="does not match its reference"):
        fz.load(tmp_path / "d.fz")
    os.remove(tmp_path / "model.safetensors")
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        fz.load(tmp_path / "d.fz")
    save_file(base, str(tmp_path / "moved.safetensors"))
    back = fz.load(tmp_path / "d.fz", ref=[tmp_path / "moved.safetensors"])
    assert torch.equal(back["trainable"]["model.w"], tuned["model.w"])
    save_file({"model.w": base["model.w"]}, str(tmp_path / "other.safetensors"))
    with pytest.raises(ValueError, match="not the file it was written against"):
        fz.load(tmp_path / "d.fz", ref=[tmp_path / "other.safetensors"])


def test_corrupt_files_raise(tmp_path):
    path = tmp_path / "c.fz"
    fz.save(path, {"w": torch.randn(64, 64), "i": torch.arange(100)}, coder="huff")
    good = bytearray(path.read_bytes())
    for pos in (10, 2000, len(good) - 30):
        bad = bytearray(good)
        bad[pos] ^= 0x40
        path.write_bytes(bytes(bad))
        with pytest.raises(ValueError, match="corrupt"):
            fz.load(path)
    path.write_bytes(bytes(good[:-5]))
    with pytest.raises(ValueError, match="corrupt"):
        fz.load(path)
    path.write_bytes(b"BTFZ1\0" + bytes(10))
    with pytest.raises(ValueError, match="corrupt"):
        fz.load(path)
    # a header that points a plane outside the data
    path.write_bytes(bytes(good))
    r = fz.Reader(path)
    r.header["tensors"][0]["segs"][0][0]["off"] = 10 ** 9
    with pytest.raises(ValueError, match="stream offset"):
        r.load()
    assert not fz.is_floatzip(tmp_path / "missing") and struct.calcsize("<QII") == fz.TRAILER.size
