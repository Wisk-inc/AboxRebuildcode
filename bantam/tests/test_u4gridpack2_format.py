"""GridPack v2: lossless integer coding (so v2 decodes bit-identically to v1), the exact
error bound, random access, the wider integer range, and an unchanged v1 default path."""
import hashlib
import json
import os
import pickle
import sys
import threading

import numpy as np
import pytest
import zstandard as zstd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bantamtrain.data import gridpack, gridpack2  # noqa: E402


def _walk(T, C, H, W, base, step, seed=0):
    rng = np.random.default_rng(seed)
    base = np.asarray(base, np.float64).reshape(1, C, 1, 1)
    step = np.asarray(step, np.float64).reshape(1, C, 1, 1)
    x = (base + np.cumsum(rng.standard_normal((T, C, H, W)), 0) * step).astype(np.float32)
    return x, np.diff(x, axis=0).std(axis=(0, 2, 3)).astype(np.float32)


def _advected(T=96, H=12, W=24, seed=0):
    """Smooth random fields drifting east (AR(1) with advection): what lpc is for."""
    rng = np.random.default_rng(seed)

    def smooth(a):
        for _ in range(2):
            a = (a + np.roll(a, 1, -1) + np.roll(a, -1, -1)) / 3
            a = (a + np.roll(a, 1, -2) + np.roll(a, -1, -2)) / 3
        return a
    f = np.zeros((T, 2, H, W))
    f[0] = smooth(rng.standard_normal((2, H, W)))
    for t in range(1, T):
        f[t] = (0.7 * f[t - 1] + 0.3 * np.roll(f[t - 1], 1, -1)
                + 0.1 * smooth(rng.standard_normal((2, H, W))))
    a = (np.array([5.4e4, 1e5]).reshape(1, 2, 1, 1)
         + np.array([3e3, 1e3]).reshape(1, 2, 1, 1) * f).astype(np.float32)
    return a, np.diff(a.astype(np.float64), axis=0).std(axis=(0, 2, 3))


def _v1_digest(path):
    """sha256 of the header and the decompressed chunks: independent of the zstd build."""
    gp = gridpack.GridPack(path, verify=False)
    h = hashlib.sha256(bytes(gp.mm[:gp.data_start - 8 * (gp.h["n_chunks"] + 1)]))
    dz = zstd.ZstdDecompressor()
    for i in range(gp.h["n_chunks"]):
        a, b = gp.data_start + int(gp.offsets[i]), gp.data_start + int(gp.offsets[i + 1])
        h.update(dz.decompress(gp.mm[a:b].tobytes()))
    return h.hexdigest()


def test_v1_default_path_unchanged(tmp_path):
    """Default write() is still format v1, byte for byte as at 93e1fcd (before v2)."""
    i = np.arange(37 * 3 * 6 * 10, dtype=np.int64).reshape(37, 3, 6, 10)
    noise = ((i * 2654435761 + 12345) % 2 ** 32).astype(np.float64) / 2 ** 32 - 0.5
    x = (np.array([1.0e5, 5.4e4, 280.0]).reshape(1, 3, 1, 1) + np.cumsum(noise, axis=0)
         * np.array([750.0, 690.0, 3.0]).reshape(1, 3, 1, 1)).astype(np.float32)
    d = np.diff(x.astype(np.float64), axis=0).std(axis=(0, 2, 3))
    want = ["6c43f2a325724f05f550806da4ff42954df0bb27a686ace4f5b25ff7f81740df",
            "684b5ecf705038010d2af4bb4388f9e3645324247b91b52eb41e51120b3f5407",
            "5dbc7a8f58bbb3ce104b4f9e3d0b529ca10a2f1589c81f865b8260fa1247bf7f"]
    for (ef, ch), w in zip(((0.05, 8), (0.02, 37), (0.1, 5)), want):
        gridpack.write(tmp_path / "g.gp", x, d, ef, chunk=ch)
        assert open(tmp_path / "g.gp", "rb").read(6) == gridpack.MAGIC
        assert _v1_digest(tmp_path / "g.gp") == w
        assert gridpack.GridPack(tmp_path / "g.gp").version == 1


@pytest.mark.parametrize("predictor", gridpack2.PREDICTORS)
def test_v2_decodes_bit_identical_to_v1_and_bound_holds(tmp_path, predictor):
    for seed, (ef, chunk) in enumerate(((0.05, 64), (0.02, 7), (0.1, 1), (0.05, 2), (0.05, 3))):
        x, dstd = _walk(40, 3, 6, 8, [1.0e5, 5.4e4, -9.0e4], [250.0, 230.0, 10.0], seed)
        _, e1 = gridpack.write(tmp_path / "a.gp", x, dstd, ef, chunk=chunk)
        _, e2 = gridpack.write(tmp_path / "b.gp", x, dstd, ef, chunk=chunk, version=2,
                               predictor=predictor, level=3)
        g1, g2 = gridpack.GridPack(tmp_path / "a.gp"), gridpack.GridPack(tmp_path / "b.gp")
        assert g2.version == 2 and g2.h["predictor"] == predictor
        y1, y2 = g1.read_all(), g2.read_all()
        assert np.array_equal(y1, y2) and np.array_equal(e1, e2)
        err = np.abs(y2.astype(np.float64) - x.astype(np.float64)).max(axis=(0, 2, 3))
        assert (err <= ef * dstd.astype(np.float64)).all()


def test_v2_smaller_on_smooth_advected_fields(tmp_path):
    x, d = _advected()
    n1, _ = gridpack.write(tmp_path / "a.gp", x, d, 0.05, chunk=48)
    n2, _ = gridpack.write(tmp_path / "b.gp", x, d, 0.05, chunk=48, version=2, level=19)
    n3, _ = gridpack.write(tmp_path / "c.gp", x, d, 0.05, chunk=48, version=2, level=19,
                           predictor="delta")
    assert n2 < 0.75 * n1 and n2 < 0.85 * n3 and n3 < n1, (n1, n2, n3)   # measured 0.67, 0.80
    assert np.array_equal(gridpack.GridPack(tmp_path / "a.gp").read_all(),
                          gridpack.GridPack(tmp_path / "b.gp").read_all())


def test_integer_coding_is_lossless_at_the_extremes():
    rng = np.random.default_rng(1)
    dz, cz = zstd.ZstdDecompressor(), gridpack2.compressor(3)
    for n, C, H, W in ((1, 1, 1, 1), (2, 2, 1, 5), (3, 1, 4, 1), (9, 2, 5, 7), (20, 1, 3, 4)):
        for kind in ("small", "wild", "edge"):
            if kind == "small":
                q = np.cumsum(rng.integers(-40, 41, (n, C, H, W)), 0)
            elif kind == "wild":
                q = rng.integers(-gridpack2.QMAX, gridpack2.QMAX + 1, (n, C, H, W))
            else:
                q = np.where(rng.random((n, C, H, W)) < 0.5, -gridpack2.QMAX, gridpack2.QMAX)
            # weights at the clip limits make the prediction overshoot: the clip path
            w = rng.choice([-1, 1], (C, H, gridpack2.N_FEAT)) * (8 << gridpack2.WSHIFT)
            for pred, sw in (("lpc", gridpack2.stencil(w)), ("delta", None)):
                p = gridpack2.encode_chunk(q.astype(np.int64), pred, sw, cz)
                back = gridpack2.decode_chunk(p, n, (C, H, W), pred, sw, dz)
                assert np.array_equal(back, q), (n, C, H, W, kind, pred)
                with pytest.raises(ValueError, match="corrupt"):
                    gridpack2.decode_chunk(p + b"x", n, (C, H, W), pred, sw, dz)


def test_integer_coding_width_boundaries():
    """Streams whose largest zigzag value sits at a byte-width edge (255/256, 65535/65536)."""
    dz, cz = zstd.ZstdDecompressor(), gridpack2.compressor(3)
    for top in (255, 256, 65535, 65536, 2 ** 27 - 1):
        e = -(top + 1) // 2 if top % 2 else top // 2          # zigzag(e) == top
        q = np.zeros((3, 1, 1, 4), np.int64)
        q[1, 0, 0] = [e, 0, -1, 1]                            # step 1: delta residual
        q[2] = q[1]
        for pred, sw in (("delta", None),
                         ("lpc", gridpack2.stencil(np.zeros((1, 1, gridpack2.N_FEAT), int)))):
            p = gridpack2.encode_chunk(q, pred, sw, cz)
            back = gridpack2.decode_chunk(p, 3, (1, 1, 4), pred, sw, dz)
            assert np.array_equal(back, q), (top, pred)


def test_stencil_equals_feature_sum():
    rng = np.random.default_rng(2)
    C, H, W = 3, 5, 7
    lags = tuple(rng.integers(-2 ** 24, 2 ** 24, (C, H, W)) for _ in range(5))
    w = rng.integers(-(8 << 14), (8 << 14) + 1, (C, H, gridpack2.N_FEAT))
    acc = sum(f * w[:, :, k, None] for k, f in enumerate(gridpack2.features(*lags)))
    want = np.clip(lags[0] + ((acc + (1 << 13)) >> 14), -gridpack2.QMAX, gridpack2.QMAX)
    assert np.array_equal(gridpack2._predict(lags, gridpack2.stencil(w)), want)
    a = rng.integers(-400, 400, (4, C, H, W)) * rng.integers(0, 3, (4, C, H, W)) ** 4
    def shift(b, i, j):
        b = gridpack2._sx(b, i) if i else b
        return gridpack2._sy(b, j) if j else b
    box = sum(shift(np.abs(a), i, j) for i in (-1, 0, 1) for j in (-1, 0, 1))   # 3x3 sum
    assert np.array_equal(gridpack2._volatility(a),
                          np.searchsorted(gridpack2.THRESHOLDS, box, side="right"))


def test_v2_reaches_err_fracs_beyond_int16(tmp_path):
    x, dstd = _walk(30, 2, 4, 8, [1.0e5, 280.0], [250.0, 1.0])
    with pytest.raises(ValueError, match="int16"):
        gridpack.write(tmp_path / "a.gp", x, dstd, err_frac=1e-4)
    _, me = gridpack.write(tmp_path / "b.gp", x, dstd, err_frac=1e-4, version=2, chunk=8)
    y = gridpack.GridPack(tmp_path / "b.gp").read_all()
    err = np.abs(y.astype(np.float64) - x.astype(np.float64)).max(axis=(0, 2, 3))
    assert (err <= 1e-4 * dstd.astype(np.float64)).all() and np.allclose(err, me)
    h = gridpack.GridPack(tmp_path / "b.gp").h
    steps = np.abs(x[:, 0].astype(np.float64) - h["means"][0]).max() / h["scales"][0]
    assert steps > 32767                                      # integers beyond int16


def test_v2_constant_channels_nonfinite_and_bad_args(tmp_path):
    x, dstd = _walk(20, 3, 4, 8, [1.0e5, 0.0, 0.0], [250.0, 1.0, 1.0])
    x[:, 1] = 7.25
    x[:, 2] = np.linspace(0, 1, 32, dtype=np.float32).reshape(4, 8)
    dstd[1:] = 0
    _, me = gridpack.write(tmp_path / "f.gp", x, dstd, version=2)
    gp = gridpack.GridPack(tmp_path / "f.gp")
    y = gp.read_all()
    assert np.array_equal(y[:, 1], x[:, 1]) and me[1] == 0
    assert np.abs(y[:, 2] - x[:, 2]).max() <= gp.h["bounds"][2] < 1e-4
    y = x.copy()
    y[3, 0, 1, 1] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        gridpack.write(tmp_path / "g.gp", y, dstd, version=2)
    with pytest.raises(ValueError, match="version"):
        gridpack.write(tmp_path / "g.gp", x, dstd, version=3)
    with pytest.raises(ValueError, match="predictor"):
        gridpack.write(tmp_path / "g.gp", x, dstd, version=2, predictor="cubic")
    with pytest.raises(ValueError, match="at most 2184 channels"):     # int16 stream keys
        gridpack.write(tmp_path / "g.gp", np.zeros((2, 2185, 1, 1), np.float32),
                       np.ones(2185), version=2)
    assert not (tmp_path / "g.gp").exists()


def test_v2_random_access_threads_pickle_and_header_checks(tmp_path):
    x, dstd = _walk(100, 2, 8, 16, [280.0, 1.0e5], [1.0, 200.0])
    gridpack.write(tmp_path / "f.gp", x, dstd, chunk=16, version=2, level=1)
    gp = gridpack.GridPack(tmp_path / "f.gp")
    y = gp.read_all()
    for s, n in ((0, 1), (15, 2), (31, 40), (99, 1), (3, 97)):
        assert np.array_equal(gp.read(s, n), y[s:s + n])
    with pytest.raises(IndexError):
        gp.read(90, 11)
    with pytest.raises(IndexError):
        gp.read_chunk(7)
    ref = [gp.read_chunk(i) for i in range(7)]
    bad = [0]

    def job(seed):
        r = np.random.default_rng(seed)
        for _ in range(40):
            i = int(r.integers(0, 7))
            bad[0] += not np.array_equal(gp.read_chunk(i), ref[i])

    ts = [threading.Thread(target=job, args=(i,)) for i in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert bad[0] == 0
    assert np.array_equal(pickle.loads(pickle.dumps(gp)).read(10, 30), y[10:40])
    raw = open(tmp_path / "f.gp", "rb").read()
    hlen = int.from_bytes(raw[6:10], "little")
    h = json.loads(raw[10:10 + hlen])
    h["thresholds"] = h["thresholds"][:-1] + [10 ** 6]
    hb = json.dumps(h).encode()
    open(tmp_path / "t.gp", "wb").write(raw[:6] + len(hb).to_bytes(4, "little") + hb
                                        + raw[10 + hlen:])
    with pytest.raises(ValueError, match="unsupported"):
        gridpack.GridPack(tmp_path / "t.gp")


def test_v2_stale_pack_detected(tmp_path):
    x, dstd = _walk(40, 2, 4, 8, [280.0, 0.0], [1.0, 1.0])
    gridpack.write(tmp_path / "fields.gridpack", x, dstd, version=2,
                   extra={"source": {"prep_id": "a"}})
    json.dump({"channels": ["a", "b"], "n_total": 40, "prep_id": "b"},
              open(tmp_path / "meta.json", "w"))
    with pytest.raises(gridpack.StalePackError, match="prep_id"):
        gridpack.GridPack(tmp_path / "fields.gridpack")
