"""TokPack v3 (context-rank transform): exact round trips of the codec and of v3 packs,
model serialization, batched reads (read_many, long reads, stream), pack-text --format 3,
and that v1/v2 packs and the default (v2) writer are unchanged."""
import hashlib
import json
import os
import pickle
import struct
import sys
import threading

import numpy as np
import pytest
import zstandard as zstd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bantamtrain.data import tokpack  # noqa: E402
from bantamtrain.data.ctx_codec import ContextModel  # noqa: E402


def _markov(n, vocab, seed=0, eos=None, doc=150):
    """Order-2 Markov tokens with sparse transitions, so the context model has work to do."""
    rng = np.random.default_rng(seed)
    nxt = rng.integers(0, vocab, size=(vocab, 4))
    t = np.empty(n, np.int64)
    t[:2] = rng.integers(0, vocab, 2)
    u = rng.random(n)
    pick = rng.integers(0, 4, n)
    noise = rng.integers(0, vocab, n)
    for i in range(2, n):
        t[i] = noise[i] if u[i] < 0.1 else nxt[(t[i - 1] * 7 + t[i - 2]) % vocab, pick[i] % (1 + t[i - 1] % 4)]
    if eos is not None:
        t[t == eos] = (eos + 1) % vocab
        t[doc - 1::doc] = eos
    return t.astype(np.uint16 if vocab <= 65536 else np.uint32)


def _ranks(t, vocab):
    return np.argsort(-np.bincount(np.asarray(t, np.int64), minlength=vocab), kind="stable")


@pytest.fixture(scope="module")
def corpus():
    return _markov(60_000, 500, eos=0)


@pytest.fixture(scope="module")
def v3pack(tmp_path_factory, corpus):
    path = tmp_path_factory.mktemp("v3") / "x.tokpack"
    tokpack.write(path, corpus, 500, chunk=4096, level=3, version=3, segment=48, eos_id=0)
    return path


# ---------------------------------------------------------------- codec
@pytest.mark.parametrize("segment", [1, 2, 3, 48, 4096])
def test_ctx_codec_encode_decode_exact(corpus, segment):
    m = ContextModel.build(corpus[:30_000], _ranks(corpus, 500), segment=segment)
    for lo, n in ((0, 4096), (30_000, 4096), (100, 1000), (7, 1), (0, 0)):
        t = corpus[lo:lo + n]
        c = m.encode(t)
        assert c.min(initial=0) >= 0 and c.max(initial=0) <= m.max_code
        assert np.array_equal(m.decode(c), t)


def test_ctx_codec_model_bytes_round_trip(corpus):
    r2t = _ranks(corpus, 500)
    m = ContextModel.build(corpus, r2t, segment=64, min_ctx=2, min_count2=1, min_count1=1)
    assert len(m.ctx_a) > 100 and len(m.succ2) > len(m.ctx_a)
    m2 = ContextModel.from_bytes(m.to_bytes(level=3), r2t, 64)
    for k in ("len1", "succ1", "ctx_a", "ctx_b", "len2", "succ2"):
        assert np.array_equal(getattr(m, k), getattr(m2, k)), k
    t = corpus[5000:9096]
    assert np.array_equal(m.encode(t), m2.encode(t))
    with pytest.raises(ValueError):
        ContextModel.from_bytes(m.to_bytes(), r2t[:-1], 64)


def test_ctx_codec_lanes_from_any_segments(corpus):
    m = ContextModel.build(corpus, _ranks(corpus, 500), segment=32)
    c = m.encode(corpus[:3200]).reshape(100, 32)
    pick = [7, 3, 99, 3, 0]
    assert np.array_equal(m.decode_lanes(c[pick]), corpus[:3200].reshape(100, 32)[pick])
    assert np.array_equal(m.decode_lanes(c[pick, :5]), corpus[:3200].reshape(100, 32)[pick, :5])
    bad = c[:2].copy()
    bad[1, 4] = m.max_code + 1
    with pytest.raises(ValueError):
        m.decode_lanes(bad)


def test_ctx_codec_order2_contexts_use_their_lists(corpus):
    # a deterministic stream: after the first two tokens of a segment every code is 0
    t = np.tile(np.arange(10, dtype=np.uint16), 400)
    m = ContextModel.build(t, _ranks(t, 10), segment=50)
    c = m.encode(t[:500]).reshape(10, 50)
    assert (c[:, 2:] == 0).all() and np.array_equal(m.decode(c.reshape(-1)), t[:500])
    assert len(m.ctx_a) == 10 and (m.len2 == 1).all()


def test_ctx_codec_hash_collisions_are_resolved():
    # many contexts in few buckets: build must keep at most one context per bucket
    rng = np.random.default_rng(3)
    t = rng.integers(0, 64, 40_000).astype(np.uint16)
    m = ContextModel.build(t, _ranks(t, 64), segment=4096, min_ctx=2, min_count2=1)
    assert len(np.unique(m.bucket)) == len(m.bucket)
    c = m.encode(t[:4096])
    assert np.array_equal(m.decode(c), t[:4096])


def test_ctx_codec_empty_and_degenerate_samples():
    r2t = np.arange(7)
    m = ContextModel.build(np.zeros(0, np.uint16), r2t, segment=8)
    t = np.array([3, 1, 4, 1, 5, 6, 2, 0, 0, 1], np.uint16)
    assert np.array_equal(m.decode(m.encode(t)), t)
    m1 = ContextModel.build(np.array([5], np.uint16), r2t, segment=8)
    assert np.array_equal(m1.decode(m1.encode(t)), t)


# ---------------------------------------------------------------- v3 packs
def test_tokpack_v3_round_trip_and_reads(v3pack, corpus):
    tp = tokpack.TokPack(v3pack, cache_chunks=3)
    assert tp.version == 3 and tp.h["segment"] == 48 and len(tp) == len(corpus)
    assert np.array_equal(tp[:], corpus)
    rng = np.random.default_rng(0)
    for _ in range(50):
        s = int(rng.integers(0, len(corpus) - 9000))
        n = int(rng.integers(1, 9000))
        assert np.array_equal(tp.read(s, n), corpus[s:s + n])
    assert tp[-1] == corpus[-1] and np.array_equal(tp[10:5000:7], corpus[10:5000:7])
    a = tp.read(100, 10)
    with pytest.raises(ValueError):
        a[0] = 1
    assert tp.compressed_bytes == tp.offsets[-1] + tp.dict_bytes + tp.model_bytes
    assert tp.model is not None and tp.h["model"]["contexts"] == len(tp.model.ctx_a)


def test_tokpack_v3_read_many_matches_read(v3pack, corpus):
    tp = tokpack.TokPack(v3pack, cache_chunks=4)
    rng = np.random.default_rng(1)
    for length in (1, 47, 48, 49, 300, 4096, 9000):
        starts = rng.integers(0, len(corpus) - length, size=21)
        starts[:3] = [0, len(corpus) - length, 4096]
        tp.cache.clear()
        tp.read(int(starts[4]), 1)                       # one chunk cached, the rest not
        got = tp.read_many(starts, length)
        assert got.dtype == np.uint16 and got.flags.writeable
        assert np.array_equal(got, np.stack([corpus[s:s + length] for s in starts]))
    assert tp.read_many([], 5).shape == (0, 5) and tp.read_many([3], 0).shape == (1, 0)
    with pytest.raises(IndexError):
        tp.read_many([len(corpus) - 2], 5)
    # v2 packs offer the same API
    p2 = os.path.join(os.path.dirname(v3pack), "v2.tokpack")
    tokpack.write(p2, corpus, 500, chunk=4096, level=3)
    st = rng.integers(0, len(corpus) - 300, size=9)
    assert np.array_equal(tokpack.TokPack(p2).read_many(st, 300),
                          np.stack([corpus[s:s + 300] for s in st]))


@pytest.mark.parametrize("seq", [64, 100, 5000])
def test_tokpack_v3_stream_covers_every_full_window(v3pack, corpus, seq):
    tp = tokpack.TokPack(v3pack, cache_chunks=4)
    got = sorted(w.tobytes() for w in tp.stream(seq, seed=2))
    want = sorted(corpus[g * seq:(g + 1) * seq].tobytes() for g in range(len(corpus) // seq))
    assert got == want


def test_tokpack_v3_threadsafe_picklable_and_doc_index(v3pack, corpus):
    tp = tokpack.TokPack(v3pack, cache_chunks=2)
    bad, errors = [0], []

    def job(seed):
        r = np.random.default_rng(seed)
        for _ in range(60):
            s = int(r.integers(0, len(corpus) - 5000))
            try:
                bad[0] += not np.array_equal(tp[s:s + 5000], corpus[s:s + 5000])
                st = r.integers(0, len(corpus) - 200, 4)
                bad[0] += not np.array_equal(tp.read_many(st, 200),
                                             np.stack([corpus[x:x + 200] for x in st]))
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))

    ts = [threading.Thread(target=job, args=(i,)) for i in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert bad[0] == 0 and not errors
    tp2 = pickle.loads(pickle.dumps(tp))
    assert np.array_equal(tp2[1000:9000], corpus[1000:9000])
    assert tp.n_docs == len(corpus) // 150 and np.array_equal(tp.doc(3), corpus[450:600])


def test_tokpack_v3_writer_streams_and_is_deterministic(tmp_path, corpus):
    counts = tokpack.count_tokens(corpus, 500)
    p1, p2 = tmp_path / "a.tokpack", tmp_path / "b.tokpack"
    with tokpack.TokPackWriter(p1, 500, counts, chunk=1000, level=3, version=3, segment=40,
                               model_tokens=7_000, dict_sample_tokens=5_000) as w:
        for s in range(0, len(corpus), 777):
            w.append(corpus[s:s + 777])
    tokpack.write(p2, corpus, 500, chunk=1000, level=3, version=3, segment=40,
                  model_tokens=7_000, dict_sample_tokens=5_000)
    assert p1.read_bytes() == p2.read_bytes()
    tp = tokpack.TokPack(p1)
    assert tp.h["model"]["sample_tokens"] == 7_000 and np.array_equal(tp[:], corpus)


def test_tokpack_v3_writer_does_not_alias_appended_buffers(tmp_path, corpus):
    buf = np.empty(1000, np.uint16)
    with tokpack.TokPackWriter(tmp_path / "a.tokpack", 500, tokpack.count_tokens(corpus, 500),
                               chunk=4096, level=1, version=3) as w:
        for s in range(0, len(corpus), 1000):          # one reused buffer, as a reader might
            buf[:] = corpus[s:s + 1000]
            w.append(buf)
    assert np.array_equal(tokpack.TokPack(tmp_path / "a.tokpack")[:], corpus)


@pytest.mark.parametrize("n", [0, 1, 5, 4097])
def test_tokpack_v3_tiny_and_empty(tmp_path, n):
    t = _markov(max(n, 3), 50)[:n]
    p = tmp_path / "t.tokpack"
    tokpack.write(p, t, 50, chunk=4096, level=3, version=3)
    tp = tokpack.TokPack(p)
    assert len(tp) == n and np.array_equal(tp[:], t)
    if n:
        assert np.array_equal(tp.read_many([0, n - 1], 1), t[[0, n - 1]][:, None])


def test_tokpack_v3_uint32_vocab(tmp_path):
    rng = np.random.default_rng(4)
    t = (_markov(20_000, 300).astype(np.uint32) * 331) % 70_000
    t[::97] = rng.integers(0, 70_000, len(t[::97]))
    p = tmp_path / "u.tokpack"
    tokpack.write(p, t, 70_000, chunk=2048, level=3, version=3, segment=64)
    tp = tokpack.TokPack(p)
    assert tp[:].dtype == np.uint32 and np.array_equal(tp[:], t)
    assert np.array_equal(tp.read_many([5, 9000], 3000), np.stack([t[5:3005], t[9000:12000]]))


def test_tokpack_v3_smaller_than_v2_on_context_rich_data(tmp_path):
    # order-1 chain: 4 skewed successors per token, 10 % noise (~2.6 bits/token of entropy)
    rng = np.random.default_rng(8)
    n, V = 200_000, 1000
    nxt = rng.integers(0, V, size=(V, 4))
    pick = rng.choice(4, size=n, p=[0.6, 0.2, 0.15, 0.05])
    noise = np.where(rng.random(n) < 0.1, rng.integers(0, V, n), -1)
    t = np.empty(n, np.int64)
    t[0] = 0
    for i in range(1, n):
        t[i] = noise[i] if noise[i] >= 0 else nxt[t[i - 1], pick[i]]
    t = t.astype(np.uint16)
    b2 = tokpack.write(tmp_path / "2.tokpack", t, V, level=3)
    b3 = tokpack.write(tmp_path / "3.tokpack", t, V, level=3, version=3)
    assert b3 < 0.75 * b2
    assert np.array_equal(tokpack.TokPack(tmp_path / "3.tokpack")[:], t)


def test_tokpack_v3_rejects_bad_options(tmp_path):
    with pytest.raises(ValueError):
        tokpack.TokPackWriter(tmp_path / "x", 10, np.ones(10), version=4)
    with pytest.raises(ValueError):
        tokpack.TokPackWriter(tmp_path / "x", 10, np.ones(10), version=3, segment=0)
    with pytest.raises(ValueError):
        tokpack.write(tmp_path / "x", np.arange(5), 10, extra={"segment": 1})


# ---------------------------------------------------------------- old formats, defaults
def test_tokpack_v1_files_still_load(tmp_path):
    t = _markov(10_000, 300)
    r2t = _ranks(t, 300).astype(np.uint16)
    t2r = np.empty(300, np.uint16)
    t2r[r2t] = np.arange(300)
    chunk, z, offs, pay = 4096, zstd.ZstdCompressor(level=3), [0], b""
    for s in range(0, len(t), chunk):
        r = t2r[t[s:s + chunk]]
        p = z.compress(np.ascontiguousarray(r.view(np.uint8).reshape(-1, 2).T).tobytes())
        pay += p
        offs.append(offs[-1] + len(p))
    h = json.dumps({"version": 1, "n_tokens": len(t), "vocab": 300, "chunk": chunk,
                    "n_chunks": len(offs) - 1, "remap": True}).encode()
    p = tmp_path / "v1.tokpack"
    p.write_bytes(tokpack.MAGIC_V1 + struct.pack("<I", len(h)) + h +
                  np.asarray(offs, np.uint64).tobytes() + r2t.tobytes() + pay)
    tp = tokpack.TokPack(p)
    assert tp.version == 1 and np.array_equal(tp[:], t) and tp.model is None
    assert np.array_equal(tp.read_many([0, 5000], 3000), np.stack([t[:3000], t[5000:8000]]))


# sha256 of v2 packs written by bantamtrain 0.3.0 (commit 93e1fcd) with zstandard 0.25.0 /
# libzstd 1.5.7: the default writer must stay byte-identical
GOLDEN_V2 = [({"chunk": 4096, "level": 3},
              "c6b83b64ccbe11eb15c49df1ddbc1a5e6177c4f13b586de7f9dbf7fa3fec29d8"),
             ({"chunk": 4096, "level": 3, "eos_id": 0, "dict_sample_tokens": 50_000,
               "dict_size": 1 << 16},
              "7b6495e6a8976f90184496742968c35d3298286d37df270abcb0081369b9db7a")]


@pytest.mark.skipif(zstd.__version__ != "0.25.0" or tuple(zstd.ZSTD_VERSION) != (1, 5, 7),
                    reason="golden bytes were recorded with zstandard 0.25.0 / libzstd 1.5.7")
def test_tokpack_default_writer_is_byte_identical_to_0_3_0(tmp_path):
    rng = np.random.default_rng(123)
    p = 1.0 / np.arange(1, 1001)
    t = rng.choice(1000, size=120_000, p=p / p.sum()).astype(np.uint16)
    t[t == 0] = 1
    t[199::200] = 0
    for kw, want in GOLDEN_V2:
        f = tmp_path / "g.tokpack"
        tokpack.write(f, t, 1000, **kw)
        assert hashlib.sha256(f.read_bytes()).hexdigest() == want, kw
        assert tokpack.TokPack(f).version == 2


def test_chunkstream_reads_v3_and_v2_packs_like_the_raw_array(tmp_path, corpus):
    torch = pytest.importorskip("torch")
    from bantamtrain.cli import pretrain
    p2, p3 = tmp_path / "2.tokpack", tmp_path / "3.tokpack"
    tokpack.write(p2, corpus, 500, chunk=4096, level=3)
    tokpack.write(p3, corpus, 500, chunk=4096, level=3, version=3, segment=64)
    raw = np.asarray(corpus)
    streams = [pretrain.ChunkStream(x, 100, 7) for x in (raw, tokpack.TokPack(p2),
                                                         tokpack.TokPack(p3))]
    for _ in range(12):
        a, b, c = (s.next(16) for s in streams)
        assert a.dtype == torch.int64 and torch.equal(a, b) and torch.equal(a, c)


def test_pack_text_format_3(tmp_path):
    out = tmp_path / "d"
    out.mkdir()
    rng = np.random.default_rng(6)
    tr = _markov(50_000, 400, seed=1, eos=0, doc=97)
    va = _markov(6_000, 400, seed=2, eos=0, doc=89)
    tr.tofile(out / "train.bin")
    va.tofile(out / "val.bin")
    json.dump({"vocab_size": 400, "eos_id": 0, "train_tokens": len(tr), "val_tokens": len(va)},
              open(out / "meta.json", "w"))
    from bantamtrain.cli import pack_text
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        pack_text.main(["--data", str(out), "--level", "1", "--dedup", "0", "--format", "3",
                        "--segment", "64", "--chunk", "4096"])
    st = json.load(open(out / "pack_stats.json"))
    assert st["train"]["format"] == 3 and st["train"]["model_bytes"] > 0
    for split, a in (("train", tr), ("val", va)):
        tp = tokpack.TokPack(out / f"{split}.tokpack")
        assert tp.version == 3 and tp.h["segment"] == 64
        assert tp.h["doc_index"]["n_docs"] == st[split]["docs"]
    vp = tokpack.TokPack(out / "val.tokpack")
    assert np.array_equal(vp[:], va)
    with contextlib.redirect_stdout(io.StringIO()):
        pack_text.main(["--data", str(out), "--level", "1", "--dedup", "0"])
    st = json.load(open(out / "pack_stats.json"))
    assert "format" not in st["train"] and tokpack.TokPack(out / "train.tokpack").version == 2
    del rng
