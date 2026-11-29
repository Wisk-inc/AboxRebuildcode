"""MXFP4: the 4-bit microscaling format Kimi K3's routed experts are released in.

A weight matrix (out, in) is stored as two tensors (compressed-tensors' "mxfp4-pack-
quantized", OCP Microscaling Formats v1.0):

    weight_packed  uint8 (out, in / 2)    two 4-bit FP4 E2M1 codes per byte (low nibble first)
    weight_scale   uint8 (out, in / 32)   one power-of-two scale per 32 weights: 2^(e - 127)

A code is a sign bit (8) and an index into [0, 0.5, 1, 1.5, 2, 3, 4, 6]; the weight is
level * scale. That is 4.25 bits per weight. `decode` and `encode` are exact inverses on
MXFP4 data; `codebook` is the 16 levels as a Bantam "c4" codebook, so MXFP4 weights can
be re-encoded into Bantam's layout or re-quantized to fewer bits.

    w = decode(packed, scale)                 # float32 (out, in)
    packed2, scale2 = encode(w)               # bit-identical for MXFP4 weights

Reference: compressed_tensors.compressors.{nvfp4.helpers, mx_utils} 0.20.
"""
import torch

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
GROUP = 32
BIAS = 127


def levels(device=None):
    """The 16 signed values by 4-bit code (code 8 is -0)."""
    v = torch.cat([E2M1, -E2M1])
    return v.to(device) if device is not None else v


def decode(packed, scale, dtype=torch.float32, group=GROUP):
    """(out, in/2) uint8 codes + (out, in/group) uint8 exponents -> (out, in) weights."""
    R = packed.shape[0]
    b = packed.reshape(R, -1).to(torch.int64)
    codes = torch.stack((b & 15, b >> 4), dim=-1).reshape(R, -1)
    w = levels(packed.device)[codes].view(R, -1, group)
    s = torch.pow(2.0, scale.reshape(R, -1).to(torch.float32) - BIAS)
    return (w * s[..., None]).view(R, -1).to(dtype)


def codes_of(packed):
    """(out, in) int64 4-bit codes."""
    R = packed.shape[0]
    b = packed.reshape(R, -1).to(torch.int64)
    return torch.stack((b & 15, b >> 4), dim=-1).reshape(R, -1)


def encode(w, group=GROUP):
    """Nearest MXFP4 representation of w (out, in), in a multiple of `group` columns: per
    group the power-of-two scale with the least squared error among the two exponents
    around absmax / 6. Returns (packed uint8 (out, in/2), scale uint8 (out, in/group))."""
    R, C = w.shape
    if C % group:
        raise ValueError(f"MXFP4 needs a multiple of {group} columns, got {C}")
    x = w.float().view(R, -1, group)
    amax = x.abs().amax(-1).clamp_min(2.0 ** -120)
    e0 = torch.floor(torch.log2(amax / 6.0))
    pos = E2M1.to(w.device)
    mids = (pos[1:] + pos[:-1]) / 2
    best = None
    for e in (e0, e0 + 1):
        s = torch.pow(2.0, e)[..., None]
        idx = torch.bucketize((x.abs() / s).clamp_max(6.0), mids)
        err = ((pos[idx] * s - x.abs()) ** 2).sum(-1)
        if best is None:
            best = (err, idx, e)
        else:
            take = err < best[0]
            best = (torch.where(take, err, best[0]), torch.where(take[..., None], idx, best[1]),
                    torch.where(take, e, best[2]))
    _, idx, e = best
    code = (idx | (torch.signbit(x).to(idx.dtype) << 3)).view(R, -1, 2)
    packed = (code[..., 0] | (code[..., 1] << 4)).to(torch.uint8)
    return packed, (e + BIAS).clamp(0, 255).to(torch.uint8)


def bits_per_weight(group=GROUP):
    return 4 + 8 / group
