"""Independent checks of a v3 pack against the stream it was written from (review of 8f88cc8):

    python3 experiments/tokpack3_verify.py PACK SRC.npy OUT.json

1. size from the file itself (bytes on disk, and header pieces);
2. every chunk decoded ONE AT A TIME (non-batched path) == the decoded-v2 copy;
3. a spec-level scalar decoder (own LEB128, own hash, dict lists, pure Python) on 12 chunks;
4. read_many on random windows of random lengths (crossing chunk / segment borders)."""
import sys, os, json, time
import numpy as np
import zstandard as zstd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bantamtrain.data import tokpack
P, SRC, OUT = sys.argv[1:4]
src = np.load(SRC, mmap_mode="r")
tp = tokpack.TokPack(P, verify=False)
n = len(tp)
res = {"pack": P, "tokens": n, "file_bytes": os.path.getsize(P),
       "file_bits_per_token": 8 * os.path.getsize(P) / n,
       "payload_bits_per_token": 8 * tp.compressed_bytes / n,
       "uint16_ratio_file": 2 * n / os.path.getsize(P)}
assert n == len(src)
# 2. one chunk at a time
t0 = time.time(); bad = 0
for i in range(tp.h["n_chunks"]):
    tp.cache.clear()
    a = tp._chunk(i)
    bad += not np.array_equal(a, src[i * tp.chunk:i * tp.chunk + len(a)])
res["chunks_mismatched_single_path"] = int(bad); res["single_path_seconds"] = time.time() - t0
# 3. spec-level scalar decoder
m = tp.model
V, seg = m.vocab, tp.h["segment"]
hb = m.hbits
HA = [((a * 0x9E3779B1) & 0xFFFFFFFF) >> (32 - hb) for a in range(V)]
L1, o = {}, 0
for b in range(V):
    L1[b] = [int(x) for x in m.succ1[o:o + m.len1[b]]]; o += int(m.len1[b])
L2, o = {}, 0
for a, b, l in zip(m.ctx_a.tolist(), m.ctx_b.tolist(), m.len2.tolist()):
    k = HA[a] ^ b
    assert k not in L2
    L2[k] = [int(x) for x in m.succ2[o:o + l]]; o += l
r2t = [int(x) for x in tp.rank_to_tok]
def leb(raw):
    out, v, sh = [], 0, 0
    for byte in raw:
        v |= (byte & 0x7F) << sh; sh += 7
        if byte < 128:
            out.append(v); v, sh = 0, 0
    return out
dctx = zstd.ZstdDecompressor(dict_data=zstd.ZstdCompressionDict(tp._dict) if tp._dict else None)
rng = np.random.default_rng(7)
ids = sorted(set([0, 1, tp.h["n_chunks"] - 1] + rng.choice(tp.h["n_chunks"], min(9, tp.h["n_chunks"]), replace=False).tolist()))
bad = 0; hits2 = esc1 = escg = 0
for i in ids:
    a0 = tp.data_start + int(tp.offsets[i]); a1 = tp.data_start + int(tp.offsets[i + 1])
    codes = leb(dctx.decompress(bytes(tp.mm[a0:a1])))
    out = []
    for j, c in enumerate(codes):
        p = j % seg
        if p == 0:
            x = r2t[c]; escg += 1
        else:
            b = out[-1]
            l2 = L2.get(HA[out[-2]] ^ b, []) if p >= 2 else []
            if c < len(l2):
                x = l2[c]; hits2 += 1
            else:
                c -= len(l2)
                if c < len(L1[b]):
                    x = L1[b][c]; esc1 += 1
                else:
                    x = r2t[c - len(L1[b])]; escg += 1
        out.append(x)
    bad += not np.array_equal(np.array(out), src[i * tp.chunk:i * tp.chunk + len(out)])
res["scalar_ref_chunks"] = ids; res["scalar_ref_mismatched"] = int(bad)
tot = hits2 + esc1 + escg
res["scalar_ref_code_mix"] = {"order2_hit": hits2 / tot, "order1_hit": esc1 / tot, "global": escg / tot}
# 4. read_many random windows
bad = 0
for _ in range(40):
    L = int(rng.choice([1, 127, 128, 129, 257, 1000, 16384, 20000, 40000]))
    st = rng.integers(0, n - L, size=int(rng.integers(1, 33)))
    st[0] = int(rng.integers(0, n // tp.chunk)) * tp.chunk - (L // 2 if L > 1 else 0)
    st = np.clip(st, 0, n - L)
    if rng.random() < 0.5:
        tp.read(int(st[0]), 1)           # some chunks cached
    bad += not np.array_equal(tp.read_many(st, L), np.stack([src[s:s + L] for s in st]))
bad += not np.array_equal(tp.read_many([n - 300], 300)[0], src[n - 300:])
res["read_many_mismatched_batches"] = int(bad)
print(json.dumps(res, indent=1))
json.dump(res, open(OUT, "w"), indent=1)
