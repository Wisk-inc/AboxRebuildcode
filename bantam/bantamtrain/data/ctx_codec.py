"""Context-rank transform for TokPack v3: a static order-2 / order-1 model turns each token
into a small integer (its rank in a successor list), which LEB128 + zstd then store.

Model (built from a sample of the corpus, stored in the pack):
    order 1: for every token b, the tokens seen after b at least `min_count1` times,
             by count (ties by global rank);
    order 2: for every context (a, b) seen at least `min_ctx` times, the tokens seen after
             it at least `min_count2` times, by count (ties by their order-1 code).
Code of token x after context (a, b) (nested, like PPM's escape chain):
    position of x in L2(a, b)                         if x is there,
    else len(L2(a, b)) + position of x in L1(b)        if x is there,
    else len(L2(a, b)) + len(L1(b)) + global_rank(x).
Contexts without a list contribute length 0. The transform restarts every `segment`
tokens (the first token of a segment is coded by global rank, the second with order 1
only), so a chunk decodes as chunk / segment independent lanes, one numpy step per
position: decode cost is ~segment numpy calls per chunk, not one per token. The order-2
lists sit in a hash table indexed by hash(a) ^ b; the writer drops the rarer of two
contexts that would share a bucket, and any context that falls in a kept context's bucket
uses that list (encoder and decoder agree, so no key check is needed when decoding).

The interleaved-segment layout follows the order-1 rANS codec of CRAM 3.1 (htscodecs
rANS Nx16: each of N states owns a contiguous slice and its own previous-symbol context).
"""
import struct

import numpy as np
import zstandard as zstd

_GOLD = 0x9E3779B1
_BLOCK = 1 << 22
MODEL_MAGIC = b"TPCM1"


def _hash_a(vocab, hbits):
    """hash(a) = top hbits bits of a * 0x9E3779B1 mod 2^32 (Knuth); bucket = hash(a) ^ b."""
    a = np.arange(vocab, dtype=np.uint64)
    return (((a * np.uint64(_GOLD)) & np.uint64(0xFFFFFFFF)) >> np.uint64(32 - hbits)).astype(np.int64)


def _hbits_for(vocab, n_ctx):
    """Buckets: at least the vocabulary (so b alone never collides), load factor <= 1/8."""
    need = max(int(vocab - 1).bit_length(), int(max(n_ctx, 1) - 1).bit_length() + 3, 8)
    if need > 30:
        raise ValueError(f"order-2 hash table would need 2^{need} buckets")
    return need


def _merge_counts(keys, counts):
    keys = np.concatenate(keys)
    counts = np.concatenate(counts)
    o = np.argsort(keys, kind="stable")
    keys, counts = keys[o], counts[o]
    if len(keys) == 0:
        return keys, counts
    st = np.flatnonzero(np.concatenate([[True], keys[1:] != keys[:-1]]))
    return keys[st], np.add.reduceat(counts, st)


def _count_ngrams(tokens, vocab, order, block=_BLOCK):
    """Unique keys (context * vocab + next token, context = the `order` previous tokens in
    base vocab) and their counts, counted block by block (memory O(distinct n-grams))."""
    keys, counts = [], []
    n = len(tokens)
    for s in range(0, max(n - order, 0), block):
        e = min(s + block, n - order)
        k = np.zeros(e - s, np.int64)
        for i in range(order + 1):
            k = k * vocab + np.asarray(tokens[s + i:e + i], dtype=np.int64)
        u, c = np.unique(k, return_counts=True)
        keys.append(u)
        counts.append(c.astype(np.int64))
        if len(keys) >= 8:                          # bound the number of partial tables
            k, c = _merge_counts(keys, counts)
            keys, counts = [k], [c]
    if not keys:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return _merge_counts(keys, counts)


def _group_starts(sorted_ctx):
    if len(sorted_ctx) == 0:
        return np.zeros(0, np.int64)
    return np.flatnonzero(np.concatenate([[True], sorted_ctx[1:] != sorted_ctx[:-1]]))


def _rank_in_group(sorted_ctx):
    st = np.concatenate([[True], sorted_ctx[1:] != sorted_ctx[:-1]]) if len(sorted_ctx) else \
        np.zeros(0, bool)
    first = np.flatnonzero(st)
    return np.arange(len(sorted_ctx)) - first[np.cumsum(st) - 1]


class ContextModel:
    """Static order-2 / order-1 successor lists (see module docstring).

    Canonical form: len1[vocab], succ1 (order-1 successors of b = 0, 1, ... concatenated),
    ctx_a/ctx_b (kept order-2 contexts sorted by (b, a)), len2[n_ctx], succ2 (their
    successors concatenated). Lists hold token ids.
    """

    def __init__(self, rank_to_tok, len1, succ1, ctx_a, ctx_b, len2, succ2, segment):
        self.rank_to_tok = np.asarray(rank_to_tok, np.int64)
        self.r2t32 = self.rank_to_tok.astype(np.int32)
        self.vocab = V = len(self.rank_to_tok)
        self.len1, self.succ1 = np.asarray(len1, np.int64), np.asarray(succ1, np.int64)
        self.ctx_a, self.ctx_b = np.asarray(ctx_a, np.int64), np.asarray(ctx_b, np.int64)
        self.len2, self.succ2 = np.asarray(len2, np.int64), np.asarray(succ2, np.int64)
        self.segment = int(segment)
        if self.segment < 1:
            raise ValueError(f"segment must be >= 1, got {segment}")
        if len(self.len1) != V or self.len1.sum() != len(self.succ1) or \
                self.len2.sum() != len(self.succ2) or len(self.ctx_a) != len(self.len2):
            raise ValueError("inconsistent context model")
        self.tok_to_rank = np.empty(V, np.int64)
        self.tok_to_rank[self.rank_to_tok] = np.arange(V)
        self.hbits = _hbits_for(V, len(self.ctx_a))
        self.HA = _hash_a(V, self.hbits)
        self.off1 = np.cumsum(self.len1) - self.len1
        off2 = np.cumsum(self.len2) - self.len2
        bucket = self.HA[self.ctx_a] ^ self.ctx_b
        if len(np.unique(bucket)) != len(bucket):
            raise ValueError("context model has two order-2 contexts in one bucket")
        self.bucket, self.off2 = bucket, off2
        n2, n1 = len(self.succ2), len(self.succ1)
        # decode tables, all 1-D int32 (np.take on 1-D is ~3x cheaper than 2-D row gathers):
        # FLAT = [order-2 lists | order-1 lists | rank -> token]
        i32 = np.int32
        self.FLAT = np.concatenate([self.succ2, self.succ1, self.rank_to_tok]).astype(i32)
        self.OFF2 = np.zeros(1 << self.hbits, i32)                  # bucket -> L2 offset
        self.LEN2 = np.zeros(1 << self.hbits, i32)                  # bucket -> len(L2), 0 = none
        self.OFF2[bucket], self.LEN2[bucket] = off2, self.len2
        self.HA32 = self.HA.astype(i32)
        self.OFF1 = (n2 + self.off1).astype(i32)                    # b -> L1 offset in FLAT
        self.LEN1 = self.len1.astype(i32)
        self.G1 = (n2 + n1 - self.len1).astype(i32)                 # b -> global base - len1
        self.max_code = int(self.len2.max(initial=0) + self.len1.max(initial=0) + V - 1)
        self._enc = None

    @property
    def decode_table_bytes(self):
        """RAM held by the decode tables (what a reader keeps per open v3 pack)."""
        return sum(a.nbytes for a in (self.FLAT, self.OFF2, self.LEN2, self.HA32, self.OFF1,
                                      self.LEN1, self.G1, self.r2t32))

    def _enc_tables(self):
        """Encoder lookups, built on first use (readers never need them): sorted
        (context, token) keys -> position in list, for order 1 and order 2."""
        if self._enc is None:
            V = self.vocab
            p1 = _rank_in_group(np.repeat(np.arange(V), self.len1))
            k1 = np.repeat(np.arange(V), self.len1) * V + self.succ1
            o1 = np.argsort(k1, kind="stable")
            k2 = np.repeat(self.bucket, self.len2) * V + self.succ2
            p2 = np.arange(len(self.succ2)) - np.repeat(self.off2, self.len2)
            o2 = np.argsort(k2, kind="stable")
            self._enc = (k1[o1], p1[o1], k2[o2], p2[o2])
        return self._enc

    # ------------------------------------------------------------ building
    @classmethod
    def build(cls, tokens, rank_to_tok, segment=128, min_count1=2, min_count2=2, min_ctx=8,
              max_list=None):
        """Model from a token sample (array-like of ids < vocab = len(rank_to_tok))."""
        rank_to_tok = np.asarray(rank_to_tok, np.int64)
        V = len(rank_to_tok)
        g = np.empty(V, np.int64)
        g[rank_to_tok] = np.arange(V)
        # lists may not push codes past the LEB128 range (2^21): len2 + len1 + vocab
        cap = max_list if max_list is not None else (1 << 21) - V
        cap = max(0, min(cap, ((1 << 21) - V) // 2))
        # ---- order 1
        k, c = _count_ngrams(tokens, V, 1)
        b, x = k // V, k % V
        keep = c >= min_count1
        b, x, c = b[keep], x[keep], c[keep]
        o = np.lexsort((g[x], -c, b))
        b, x = b[o], x[o]
        r = _rank_in_group(b)
        b, x = b[r < cap], x[r < cap]
        len1 = np.bincount(b, minlength=V)
        succ1 = x
        # order-1 code of (b, x) for every (b, x): position in L1(b), else len1[b] + g[x]
        k1sorted = b * V + x
        o1 = np.argsort(k1sorted, kind="stable")
        k1s, p1s = k1sorted[o1], _rank_in_group(b)[o1]

        def r1_code(bb, xx):
            q = bb * V + xx
            j = np.minimum(np.searchsorted(k1s, q), max(len(k1s) - 1, 0))
            hit = (k1s[j] == q) if len(k1s) else np.zeros(len(q), bool)
            return np.where(hit, p1s[j] if len(k1s) else 0, len1[bb] + g[xx])

        # ---- order 2
        k, c = _count_ngrams(tokens, V, 2)
        ctx, x = k // V, k % V
        st = _group_starts(ctx)
        tot = np.add.reduceat(c, st) if len(st) else np.zeros(0, np.int64)
        tot_e = np.repeat(tot, np.diff(np.append(st, len(ctx))))
        keep = (tot_e >= min_ctx) & (c >= min_count2)
        ctx, x, c, tot_e = ctx[keep], x[keep], c[keep], tot_e[keep]
        a2, b2 = ctx // V, ctx % V
        # one context per hash bucket: the most frequent context wins
        uctx, ui = np.unique(ctx, return_index=True)
        ua, ub, utot = uctx // V, uctx % V, tot_e[ui]
        hbits = _hbits_for(V, len(uctx))
        bucket = _hash_a(V, hbits)[ua] ^ ub
        o = np.lexsort((uctx, -utot, bucket))
        first = np.concatenate([[True], bucket[o][1:] != bucket[o][:-1]]) if len(o) else \
            np.zeros(0, bool)
        win = np.zeros(len(uctx), bool)
        win[o[first]] = True
        if not win.all():
            # dropping contexts can lower the bucket count; the hash width stays a function of
            # the stored contexts only, so recompute until stable (shrinks by at most 1 bit)
            while True:
                n_win = int(win.sum())
                hb = _hbits_for(V, n_win)
                if hb == hbits:
                    break
                hbits = hb
                bucket = _hash_a(V, hbits)[ua] ^ ub
                cand = np.flatnonzero(win)
                o = cand[np.lexsort((uctx[cand], -utot[cand], bucket[cand]))]
                first = np.concatenate([[True], bucket[o][1:] != bucket[o][:-1]])
                win = np.zeros(len(uctx), bool)
                win[o[first]] = True
        keepc = win[np.searchsorted(uctx, ctx)]
        a2, b2, x, c = a2[keepc], b2[keepc], x[keepc], c[keepc]
        r1 = r1_code(b2, x)
        o = np.lexsort((r1, -c, a2, b2))                 # contexts by (b, a); entries by count
        a2, b2, x = a2[o], b2[o], x[o]
        r = _rank_in_group(b2 * V + a2)
        sel = r < cap
        a2, b2, x = a2[sel], b2[sel], x[sel]
        st = _group_starts(b2 * V + a2)
        len2 = np.diff(np.append(st, len(x)))
        return cls(rank_to_tok, len1, succ1, a2[st], b2[st], len2, x, segment)

    # ------------------------------------------------------------ serialization
    def to_bytes(self, level=19):
        """Compact form: LEB128 of [len1 | order-1 successors as global ranks | contexts per b |
        a deltas within b | len2 | order-2 successors as order-1 codes], zstd-compressed."""
        from .tokpack import leb128_encode
        V = self.vocab
        g = self.tok_to_rank
        nb = np.bincount(self.ctx_b, minlength=V)
        st = np.concatenate([[0], np.cumsum(nb)[:-1]])
        da = self.ctx_a.copy()
        if len(da):
            prev = np.concatenate([[0], self.ctx_a[:-1]])
            first = np.zeros(len(da), bool)
            first[st[nb > 0]] = True
            da = np.where(first, self.ctx_a, self.ctx_a - prev)
        r1 = self._r1(np.repeat(self.ctx_b, self.len2), self.succ2)
        parts = [self.len1, g[self.succ1], nb, da, self.len2, r1]
        body = leb128_encode(np.concatenate(parts).astype(np.uint32)).tobytes()
        head = struct.pack("<5sIIIIQ", MODEL_MAGIC, V, len(self.succ1), len(self.ctx_a),
                           len(self.succ2), len(body))
        return head + zstd.ZstdCompressor(level=level).compress(body)

    @classmethod
    def from_bytes(cls, buf, rank_to_tok, segment):
        from .tokpack import leb128_decode
        hs = struct.calcsize("<5sIIIIQ")
        magic, V, n1, nctx, n2, blen = struct.unpack("<5sIIIIQ", bytes(buf[:hs]))
        if magic != MODEL_MAGIC or V != len(rank_to_tok):
            raise ValueError("not a TokPack v3 context model (or wrong vocabulary)")
        body = zstd.ZstdDecompressor().decompress(bytes(buf[hs:]), max_output_size=blen)
        vals = leb128_decode(body, V + n1 + V + nctx + nctx + n2).astype(np.int64)
        rank_to_tok = np.asarray(rank_to_tok, np.int64)
        len1, gs1 = vals[:V].copy(), vals[V:V + n1]     # copies: views would keep all of vals
        p = V + n1
        nb, da, len2, r1 = vals[p:p + V], vals[p + V:p + V + nctx], \
            vals[p + V + nctx:p + V + 2 * nctx].copy(), vals[p + V + 2 * nctx:]
        ctx_b = np.repeat(np.arange(V), nb)
        st = np.concatenate([[0], np.cumsum(nb)[:-1]])
        grp = np.repeat(st, nb)
        cs = np.cumsum(da)
        ctx_a = cs - (cs[grp] - da[grp]) if nctx else da   # cumulative within each b group
        succ1 = rank_to_tok[gs1]
        m = cls(rank_to_tok, len1, succ1, np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0),
                segment)
        succ2 = m._r1_inverse(np.repeat(ctx_b, len2), r1)
        return cls(rank_to_tok, len1, succ1, ctx_a, ctx_b, len2, succ2, segment)

    def _r1(self, b, x):
        k1, p1 = self._enc_tables()[:2]
        q = b * self.vocab + x
        j = np.minimum(np.searchsorted(k1, q), max(len(k1) - 1, 0))
        hit = (k1[j] == q) if len(k1) else np.zeros(len(q), bool)
        return np.where(hit, p1[j] if len(k1) else 0,
                        self.len1[b] + self.tok_to_rank[x])

    def _r1_inverse(self, b, r1):
        inl = r1 < self.len1[b]
        idx = np.where(inl, self.off1[b] + np.minimum(r1, np.maximum(self.len1[b] - 1, 0)), 0)
        glob = np.clip(r1 - self.len1[b], 0, self.vocab - 1)
        return np.where(inl, self.succ1[idx] if len(self.succ1) else 0, self.rank_to_tok[glob])

    # ------------------------------------------------------------ coding
    def encode(self, t):
        """Codes (int64) of one chunk of token ids; segments restart every `segment` tokens."""
        t = np.asarray(t, np.int64).reshape(-1)
        n, V, m = len(t), self.vocab, self.segment
        if n == 0:
            return np.zeros(0, np.int64)
        pos = np.arange(n) % m
        b = np.concatenate([[0], t[:-1]])
        a = np.concatenate([[0, 0], t[:-2]])[:n]
        r1 = np.where(pos >= 1, self._r1(b, t), self.tok_to_rank[t])
        h = self.HA[a] ^ b
        k2 = np.where(pos >= 2, self.LEN2[h], 0).astype(np.int64)
        q = h * V + t
        k2s, p2s = self._enc_tables()[2:]
        j = np.minimum(np.searchsorted(k2s, q), max(len(k2s) - 1, 0))
        hit = (k2s[j] == q) & (pos >= 2) if len(k2s) else np.zeros(n, bool)
        return np.where(hit, p2s[j] if len(k2s) else 0, k2 + r1)

    def decode(self, codes):
        """Inverse of encode for one chunk (all its segments decoded together)."""
        codes = np.asarray(codes)
        n, m = len(codes), self.segment
        if n == 0:
            return np.zeros(0, np.int32)
        S = -(-n // m)
        c = np.zeros(S * m, np.int32)
        c[:n] = codes
        return self.decode_lanes(c.reshape(S, m)).reshape(-1)[:n]

    def decode_lanes(self, lanes):
        """Tokens of independent segments: lanes is (L, m') codes, each row one segment from
        its start (m' <= segment; rows may come from different chunks). Returns (L, m') int32.
        One numpy step per segment position for all rows at once."""
        lanes = np.asarray(lanes)
        L, m = lanes.shape
        if L == 0 or m == 0:
            return np.zeros((L, m), np.int32)
        if int(lanes.max()) > self.max_code or int(lanes.min()) < 0:
            raise ValueError("corrupt TokPack v3 chunk: code out of range")
        c = np.ascontiguousarray(lanes.T, dtype=np.int32)          # c[s] = position s of every lane
        out = np.empty((m, L), np.int32)
        FLAT, OFF1, LEN1, G1, HA = self.FLAT, self.OFF1, self.LEN1, self.G1, self.HA32
        OFF2, LEN2, where = self.OFF2, self.LEN2, np.where
        self.r2t32.take(c[0], out=out[0])
        if m > 1:
            b, r = out[0], c[1]
            idx = where(r < LEN1.take(b), OFF1.take(b), G1.take(b))
            idx += r
            FLAT.take(idx, out=out[1])
            ha = HA.take(b)
            for s in range(2, m):
                b, r = out[s - 1], c[s]
                h = ha ^ b
                ha = HA.take(b)
                k2 = LEN2.take(h)
                r1 = r - k2
                idx = where(r1 < LEN1.take(b), OFF1.take(b), G1.take(b))
                idx += r1
                FLAT.take(where(r < k2, OFF2.take(h) + r, idx), out=out[s])
        return out.T
