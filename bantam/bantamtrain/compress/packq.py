"""compressed-tensors integer formats: what llm-compressor writes (W4A16, W8A8, ...) and
Kimi-K2-Thinking's routed experts are released in.

"pack-quantized" (config quantization_config.format):

    weight_packed      I32 (out, ceil(in * bits / 32))   bits-bit codes; element i of a row
                                                         sits at bit i * bits (little endian)
    weight_scale       float (out, in / group_size), (out, 1) or (1,)   group / channel / tensor
    weight_zero_point  optional, on the scale's grid (asymmetric schemes)
    weight_shape       I32 (2,)   the unpacked shape

"int-quantized": the same without packing, `weight` as int8.

    W = (code - 2^(bits - 1) - zero_point) * scale        (packed codes are offset to unsigned)

`decode` gives the float weights; bantam quantize reads such checkpoints through it, so a
model somebody already quantized to 4 bits can be re-quantized to 3 or 2, or paged.
The layout follows compressed_tensors.compressors.pack_quantized.helpers 0.20
(pack_to_int32 / unpack_from_int32), read as documentation.
"""
import torch


def unpack(packed, bits, cols):
    """int32 (rows, words) -> int8 (rows, cols) signed codes. bits: 2, 4 or 8."""
    if bits not in (2, 4, 8):
        raise NotImplementedError(f"pack-quantized with {bits}-bit codes (2, 4 and 8 are read)")
    b = packed.contiguous().view(torch.uint8).view(packed.shape[0], -1)       # little-endian bytes
    if bits == 8:
        codes = b
    else:
        mask = (1 << bits) - 1
        codes = torch.stack([(b >> (bits * i)) & mask for i in range(8 // bits)], dim=-1).view(b.shape[0], -1)
    if codes.shape[1] < cols:
        raise ValueError(f"{packed.shape[1]} packed words hold {codes.shape[1]} codes, fewer than {cols}")
    return codes[:, :cols].to(torch.int16).sub_(1 << (bits - 1)).to(torch.int8)


def pack(codes, bits):
    """Inverse of unpack: int8 signed codes (rows, cols) -> int32 words."""
    if bits not in (2, 4, 8):
        raise NotImplementedError(f"pack-quantized with {bits}-bit codes")
    rows, cols = codes.shape
    u = (codes.to(torch.int16) + (1 << (bits - 1))).to(torch.uint8)
    u = torch.nn.functional.pad(u, (0, (-cols) % (32 // bits))).view(rows, -1, 8 // bits)
    by = torch.zeros(u.shape[:2], dtype=torch.uint8)
    for i in range(8 // bits):
        by |= u[..., i] << (bits * i)
    return by.contiguous().view(torch.int32).view(rows, -1)


def _grid(t, cols):
    """A scale / zero-point tensor as (rows or 1, cols or 1)."""
    t = t.float()
    if t.numel() == 1:
        return t.reshape(1, 1)
    t = t.reshape(t.shape[0], -1)
    if t.shape[1] in (1, cols):
        return t
    if cols % t.shape[1]:
        raise ValueError(f"scale grid {tuple(t.shape)} does not divide {cols} columns")
    return t.repeat_interleave(cols // t.shape[1], dim=1)


def dequantize(codes, scale, zero_point=None, dtype=torch.float32):
    """Signed integer codes (rows, cols) + scales (+ zero points) -> float weights."""
    w = codes.float()
    if zero_point is not None:
        w = w - _grid(zero_point, codes.shape[1])
    return (w * _grid(scale, codes.shape[1])).to(dtype)


def decode(packed, scale, bits=4, cols=None, zero_point=None, dtype=torch.float32):
    """pack-quantized tensors -> the (out, in) float weight. cols: the unpacked width
    (weight_shape[1]); by default everything the words hold."""
    cols = packed.shape[1] * 32 // bits if cols is None else int(cols)
    return dequantize(unpack(packed, bits, cols), scale, zero_point, dtype)


def config_bits(config):
    """num_bits of the weights in a config's compressed-tensors quantization_config
    (a dict, or a transformers config object); 4 when it does not say."""
    qc = config if isinstance(config, dict) else getattr(config, "quantization_config", None) or {}
    if not isinstance(qc, dict):
        qc = qc.to_dict() if hasattr(qc, "to_dict") else {}
    qc = qc.get("quantization_config", qc) or {}
    for group in (qc.get("config_groups") or {}).values():
        w = (group or {}).get("weights") or {}
        if w.get("num_bits"):
            return int(w["num_bits"])
    return 4
