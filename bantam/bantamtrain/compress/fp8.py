"""Block-scaled FP8: the format DeepSeek's weights are released in.

A weight matrix (out, in) is stored as two tensors (config quantization_config:
quant_method "fp8", fmt "e4m3", weight_block_size [128, 128]):

    DeepSeek-V3, R1, V3.2, Kimi K2
    weight            F8_E4M3 (out, in)                       one byte per weight
    weight_scale_inv  F32 (ceil(out/128), ceil(in/128))       one scale per 128 x 128 block

    DeepSeek-V4 (scale_fmt "ue8m0")
    weight            F8_E4M3 (out, in)
    scale             F8_E8M0 (out/128, in/128)               one power of two per block: 2^(e - 127)

and the weight is  W = fp8(weight) * scale[row // 128, col // 128]
(DeepSeek-V3's inference/kernel.py, weight_dequant; transformers' Fp8Dequantize).
`decode` does that from the raw bytes with a 256-entry table, so it does not depend on
PyTorch's support for float8 tensors. `bantam quantize` reads such checkpoints through
it. DeepSeek-V4's routed experts are FP4 instead (two E2M1 codes per int8 byte with one
E8M0 scale per 32 weights): that is MXFP4 under other tensor names, see mxfp4.decode.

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


def e8m0_to_float(raw):
    """uint8 tensor of E8M0 codes (an unsigned exponent, no mantissa) -> 2^(e - 127)."""
    return torch.pow(2.0, raw.to(torch.float32) - 127.0)


def decode(raw, scale, block=BLOCK, dtype=torch.float32):
    """(out, in) uint8 E4M3 codes + per-block scales -> (out, in) weights. scale: float
    multipliers, or uint8 E8M0 exponents. The block size is read off the scale grid when
    it divides the matrix, else `block`."""
    w = e4m3_to_float(raw)
    M, N = w.shape
    s = e8m0_to_float(scale) if scale.dtype == torch.uint8 else scale.float()
    s = s.reshape(-1, s.shape[-1]) if s.dim() > 1 else s.reshape(1, -1)
    bm = M // s.shape[0] if M % s.shape[0] == 0 else block
    bn = N // s.shape[1] if N % s.shape[1] == 0 else block
    s = s.repeat_interleave(bm, 0)[:M].repeat_interleave(bn, 1)[:, :N]
    return (w * s).to(dtype)
