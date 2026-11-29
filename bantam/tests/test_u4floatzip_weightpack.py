"""WeightPack version 3 (codec="floatzip"): lossless bits=32, the same decoded tensors as
version 2 at every bits setting, validated loading; the default codec still writes the same
version-2 bytes as bantamtrain 0.3.0."""
import json
import os
import struct
import sys
import zlib

import numpy as np
import pytest
import torch
import zstandard as zstd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bantamtrain import floatzip, qweights, weightpack  # noqa: E402
from bantamtrain.models import ZoomGPT  # noqa: E402
from bantamtrain.weightpack import (BLOCK, BLOCK4, MAGIC, VERSION, _DTYPES, _flat_blocks,  # noqa: E402
                                    _le_bytes, _storage_key, qweights_scales, quantize_rows)

DTYPES = (torch.bool, torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64,
          torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.complex64)


def _save_030(path, state_dict, bits=8, level=10):
    """weightpack.save of bantamtrain 0.3.0 (93e1fcd), verbatim."""
    if bits not in (4, 8, 16, 32):
        raise ValueError(f"bits must be 4, 8, 16 or 32, got {bits}")
    meta, blobs, first, keep = [], [], {}, qweights_scales(state_dict)
    for name, t in state_dict.items():
        t = t.detach()
        key = _storage_key(t)
        if key is not None and key in first:                 # tied / shared tensor: store once
            meta.append({"name": name, "enc": "alias", "alias": first[key]})
            continue
        if key is not None:
            first[key] = name
        t = t.cpu()
        dt = str(t.dtype).split(".")[-1]
        if dt not in _DTYPES:
            raise TypeError(f"{name}: unsupported dtype {t.dtype}")
        entry = {"name": name, "shape": list(t.shape), "dtype": dt}
        quant = (t.is_floating_point() and t.dim() >= 2 and t.numel() >= 4096 and bits in (4, 8)
                 and name not in keep)
        if quant:
            blk = BLOCK if bits == 8 else BLOCK4
            x, pad = _flat_blocks(t, blk)
            q, s, _ = quantize_rows(x, bits, blk)
            entry.update(enc=f"int{bits}", pad=pad, block=blk, scale=str(s.dtype).split(".")[-1])
            parts = [_le_bytes(q), _le_bytes(s)]
        elif bits == 16 and t.dtype in (torch.float32, torch.float64) and name not in keep:
            entry["enc"] = "bf16"
            parts = [_le_bytes(t.to(torch.bfloat16))]
        else:
            entry["enc"] = "raw"
            parts = [_le_bytes(t)]
        entry["sizes"] = [len(p) for p in parts]
        blobs += parts
        meta.append(entry)
    raw = b"".join(blobs)
    # byte-shuffle (2-byte stride helps bf16/fp16 data and scales; int8 codes are unaffected)
    arr = np.frombuffer(raw, dtype=np.uint8)
    if len(arr) % 2:
        arr = np.concatenate([arr, np.zeros(1, np.uint8)])
    shuffled = np.ascontiguousarray(arr.reshape(-1, 2).T).tobytes()
    del raw, arr
    payload = zstd.ZstdCompressor(level=level, write_checksum=True).compress(shuffled)
    header = json.dumps({"version": VERSION, "byteorder": "little", "bits": bits, "tensors": meta,
                         "raw_len": sum(sum(e.get("sizes", ())) for e in meta)}).encode()
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<II", len(header), zlib.crc32(header)))
        f.write(header)
        f.write(payload)
    return len(MAGIC) + 8 + len(header) + len(payload)



def _sample(dt, shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    if dt == torch.bool:
        return torch.rand(shape, generator=g) > 0.5
    if dt.is_floating_point or dt.is_complex:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * 3).to(dt)
    return torch.randint(-100 if dt != torch.uint8 else 0, 100, shape, generator=g).to(dt)


def _state_dict():
    sd = {}
    for dt in DTYPES:
        name = str(dt).split(".")[-1]
        sd[f"{name}.vec"] = _sample(dt, (7,))
        sd[f"{name}.scalar"] = _sample(dt, ())
        sd[f"{name}.empty"] = _sample(dt, (0, 3))
        sd[f"{name}.mat"] = _sample(dt, (64, 96))
    sd["tied"] = sd["float32.mat"]
    torch.manual_seed(0)
    m = ZoomGPT(512, 64, 2, 2).eval()
    qweights.quantize_model(m, 8)
    sd.update({f"q.{k}": v for k, v in m.state_dict().items()})
    return sd


@pytest.mark.parametrize("bits", [32, 16, 8, 4])
def test_default_codec_writes_the_030_bytes(tmp_path, bits):
    sd = _state_dict()
    n_new = weightpack.save(tmp_path / "new.zwpk", sd, bits)
    n_old = _save_030(tmp_path / "old.zwpk", sd, bits)
    assert n_new == n_old
    assert (tmp_path / "new.zwpk").read_bytes() == (tmp_path / "old.zwpk").read_bytes()


@pytest.mark.parametrize("codec", ["floatzip", "floatzip-huff"])
@pytest.mark.parametrize("bits", [32, 16, 8, 4])
def test_version3_decodes_to_the_same_tensors_as_version2(tmp_path, bits, codec):
    sd = _state_dict()
    weightpack.save(tmp_path / "v2.zwpk", sd, bits)
    weightpack.save(tmp_path / "v3.zwpk", sd, bits, codec=codec)
    assert floatzip.is_floatzip(tmp_path / "v3.zwpk")
    a, b = weightpack.load(tmp_path / "v2.zwpk"), weightpack.load(tmp_path / "v3.zwpk")
    assert list(a) == list(b) == list(sd)
    assert b["tied"] is b["float32.mat"]
    for k in sd:
        assert a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]), k
    if bits == 32:                                      # lossless, bit for bit
        for k, v in sd.items():
            assert torch.equal(b[k].view(torch.uint8) if v.dtype == torch.bool else b[k], v), k


def test_version3_is_smaller_than_version2_on_weight_like_tensors(tmp_path):
    g = torch.Generator().manual_seed(0)
    for dt in (torch.float32, torch.bfloat16):
        sd = {f"w{i}": (torch.randn(256, 256, generator=g) * 0.02).to(dt) for i in range(4)}
        v2 = weightpack.save(tmp_path / "v2.zwpk", sd, 32)
        v3 = weightpack.save(tmp_path / "v3.zwpk", sd, 32, codec="floatzip-huff")
        # bf16: version 2's 2-byte shuffle already groups exponent bytes, so the gain is small
        assert v3 < (0.97 if dt == torch.float32 else 1.0) * v2, dt
        raw = 4 * 256 * 256 * dt.itemsize
        assert v3 < (0.86 if dt == torch.float32 else 0.70) * raw


def test_version3_corruption_raises(tmp_path):
    path = tmp_path / "w.zwpk"
    weightpack.save(path, {"w": torch.randn(64, 64), "b": torch.zeros(3)}, 32, codec="floatzip")
    good = path.read_bytes()
    for pos in (8, 60, len(good) - 100, len(good) - 1):
        bad = bytearray(good)
        bad[pos] ^= 0x20
        path.write_bytes(bytes(bad))
        with pytest.raises(ValueError):
            weightpack.load(path)
    path.write_bytes(good[:-10])
    with pytest.raises(ValueError):
        weightpack.load(path)
    with pytest.raises(ValueError, match="codec"):
        weightpack.save(path, {"w": torch.zeros(2)}, 32, codec="lz4")
