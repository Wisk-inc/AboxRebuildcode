"""Review fixes for TokPack v3: a segment longer than a chunk is stored (and read) as one
chunk long, and a deserialized context model does not pin its whole decoded value buffer."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bantamtrain.data import tokpack  # noqa: E402
from bantamtrain.data.ctx_codec import ContextModel  # noqa: E402


def _chain(n, vocab, seed=0):
    """Order-1 chain with 3 successors per token and 10 % noise."""
    rng = np.random.default_rng(seed)
    nxt = rng.integers(0, vocab, size=(vocab, 3))
    pick, noise = rng.integers(0, 3, n), rng.integers(0, vocab, n)
    u = rng.random(n)
    t = np.zeros(n, np.int64)
    for i in range(1, n):
        t[i] = noise[i] if u[i] < 0.1 else nxt[t[i - 1], pick[i]]
    return t.astype(np.uint16)


def _lane_widths(tp):
    """Wrap tp.model.decode_lanes to record the width of every lane batch it decodes."""
    widths, orig = [], tp.model.decode_lanes

    def spy(lanes):
        widths.append(np.asarray(lanes).shape[1])
        return orig(lanes)
    tp.model.decode_lanes = spy
    return widths


def test_v3_segment_longer_than_chunk_is_stored_as_chunk(tmp_path):
    t = _chain(9_000, 300)
    pa, pb = tmp_path / "a.tokpack", tmp_path / "b.tokpack"
    tokpack.write(pa, t, 300, chunk=1000, level=3, version=3, segment=1000)
    tokpack.write(pb, t, 300, chunk=1000, level=3, version=3, segment=1 << 16)
    assert pa.read_bytes() == pb.read_bytes()            # same codes: restarts at every chunk
    tp = tokpack.TokPack(pb)
    assert tp.h["segment"] == 1000 and tp.segment == 1000
    widths = _lane_widths(tp)
    assert np.array_equal(tp[:], t)
    assert np.array_equal(tp.read_many([5, 7_000, 8_000], 900),
                          np.stack([t[5:905], t[7_000:7_900], t[8_000:8_900]]))
    assert widths and max(widths) <= 1000


def test_v3_reader_clamps_a_header_segment_longer_than_chunk(tmp_path):
    # a pack whose header says segment > chunk (as the first v3 writer could store) decodes
    # exactly, with lanes no wider than a chunk
    t = _chain(5_000, 200, seed=1)
    p = tmp_path / "x.tokpack"
    tokpack.write(p, t, 200, chunk=1000, level=3, version=3, segment=1000)
    raw = p.read_bytes()
    assert raw.count(b'"segment": 1000') == 1
    p.write_bytes(raw.replace(b'"segment": 1000', b'"segment": 9999'))
    tp = tokpack.TokPack(p)
    assert tp.h["segment"] == 9999 and tp.segment == 1000
    widths = _lane_widths(tp)
    assert np.array_equal(tp[:], t)
    assert np.array_equal(tp.read_many([0, 3_500], 1200), np.stack([t[:1200], t[3_500:4_700]]))
    assert max(widths) <= 1000


def test_v3_deserialized_model_owns_its_arrays():
    t = _chain(30_000, 400, seed=2)
    r2t = np.argsort(-np.bincount(t, minlength=400), kind="stable")
    m = ContextModel.build(t, r2t, segment=64, min_ctx=2)
    assert len(m.ctx_a) > 10
    m2 = ContextModel.from_bytes(m.to_bytes(level=1), r2t, 64)
    for k in ("len1", "succ1", "ctx_a", "ctx_b", "len2", "succ2"):
        a = getattr(m2, k)
        assert np.array_equal(a, getattr(m, k)), k
        assert a.base is None or a.base.nbytes <= a.nbytes, k    # not a view of all values
