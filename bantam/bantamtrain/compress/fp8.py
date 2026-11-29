"""Block-scaled FP8: the format DeepSeek-V3's weights are released in.

A weight matrix (out, in) is stored as two tensors (config quantization_config:
quant_method "fp8", fmt "e4m3", weight_block_size [128, 128]):

    weight            F8_E4M3 (out, in)                       one byte per weight
    weight_scale_inv  F32 (ceil(out/128), ceil(in/128))       one scale per 128 x 128 block

and the weight is  W = fp8(weight) * weight_scale_inv[row // 128, col // 128]
(DeepSeek-V3's inference/kernel.py, weight_dequant). `decode` does that from the raw
bytes with a 256-entry table, so it does not depend on PyTorch's support for float8
tensors. `bantam quantize` reads such checkpoints through it.

E4M3 (IEEE-like, no infinities): sign, 4 exponent bits (bias 7), 3 mantissa bits;
exponent 0 is subnormal; 0x7F / 0xFF are NaN.
"""
import torch

BLOCK = 128


def e4m3_table():
    """float32 value of each of the 256 byte codes."""
    b = torch.arange(256)
    sign = torch.where(b >= 128, -1.0, 1.0)
    e = (b >> 3) & 15
    m = (b & 7).float()
    normal = torch.pow(2.0, e.float() - 7) * (1 + m / 8)
    sub = 2.0 ** -6 * (m / 8)
    v = sign * torch.where(e == 0, sub, normal)
    v[127] = v[255] = float("nan")
    return v


_TABLE = {}


def e4m3_to_float(raw):
    """uint8 tensor of E4M3 codes -> float32 values."""
    t = _TABLE.get(raw.device)
    if t is None:
        t = _TABLE[raw.device] = e4m3_table().to(raw.device)
    return t[raw.long()]


def decode(raw, scale, block=BLOCK, dtype=torch.float32):
    """(out, in) uint8 E4M3 codes + per-block scales -> (out, in) weights."""
    w = e4m3_to_float(raw)
    M, N = w.shape
    s = scale.float().repeat_interleave(block, 0)[:M].repeat_interleave(block, 1)[:, :N]
    return (w * s).to(dtype)
