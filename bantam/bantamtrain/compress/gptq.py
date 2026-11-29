"""Calibrated low-bit quantization of one weight matrix.

GPTQ (Frantar et al. 2022, https://arxiv.org/abs/2210.17323) quantizes the columns of a
layer's weight W (out, in) one at a time and, after each, shifts the columns not yet
quantized to cancel the error it caused on the layer's outputs, using the inverse of
H = sum_x x x^T over the calibration inputs x. Here every block of `block` consecutive
input columns of a row has its own scale and the codes index a per-tensor codebook
(bantamtrain.qweights "cK" layout), so the result drops into a QLinear unchanged:

    acc = Hessian(d_in); acc.add(x) ...                  # calibration inputs of the layer
    out = gptq(W, acc.H, k=3, block=128)                 # codes, scales, codebook, error
    qlinear.set_codes(out["q"], out["s"], out["cb"])

The scale of a block is fitted when GPTQ reaches it, on the error-compensated weights,
with each column weighted by how much its error costs (1 / U_jj^2). fit_codebook adapts
the 2^k levels to the tensor (Lloyd's algorithm on the scale-normalized weights).
"""
import torch
import torch.nn.functional as F

from ..qweights import (FP16_MAX, FP16_MIN, fit_scales, gauss_codebook, nearest_code,
                        pack_codes)


class Hessian:
    """Running sum of x^T x over a layer's calibration inputs x (..., d), in float64."""

    def __init__(self, d, device="cpu"):
        self.H = torch.zeros(d, d, dtype=torch.float64, device=device)
        self.n = 0

    @torch.no_grad()
    def add(self, x):
        x = x.detach().reshape(-1, x.shape[-1])
        if self.n == 0 and self.H.device != x.device:
            self.H = self.H.to(x.device)               # the sums live where the activations are
        x = x.to(self.H.device, torch.float32)
        self.H.add_((x.T @ x).double())
        self.n += x.shape[0]


def out_error(W, Wq, H):
    """tr((W - Wq) H (W - Wq)^T) / tr(W H W^T): the layer's squared output error on the
    calibration inputs, relative to its output energy."""
    H = H.double()
    E = (W - Wq).double()
    W = W.double()
    return float(((E @ H) * E).sum() / ((W @ H) * W).sum().clamp_min(1e-300))


@torch.no_grad()
def fit_codebook(W, k, block, cb=None, iters=5, weight=None, max_rows=512):
    """Lloyd's algorithm for the 2^k levels on W's scale-normalized entries: alternate the
    least-squares block scales and the level = weighted mean of the entries it encodes.
    Runs on at most max_rows evenly spaced rows (the levels are a tensor-wide statistic)."""
    if W.shape[0] > max_rows:
        W = W[torch.linspace(0, W.shape[0] - 1, max_rows).long()]
    R, C = W.shape
    pad = (-C) % block
    x = F.pad(W.float(), (0, pad)).view(R, -1, block)
    cb = gauss_codebook(k, W.device) if cb is None else cb.clone().float()
    wt = None if weight is None else F.pad(weight.float(), (0, pad)).view(1, -1, block)
    for _ in range(iters):
        s, _ = fit_scales(x, cb, wt)
        inv = s.reciprocal().nan_to_num_(0.0, 0.0, 0.0)[..., None]
        n = x * inv
        c = nearest_code(n, cb).long()
        # minimizing sum w s^2 (n - cb[c])^2: each level is the s^2-weighted mean of its entries
        w2 = (s * s)[..., None].expand_as(n) if wt is None else (s * s)[..., None] * wt
        num = torch.zeros(1 << k, dtype=torch.float64).index_add_(0, c.reshape(-1), (n * w2).double().reshape(-1))
        den = torch.zeros(1 << k, dtype=torch.float64).index_add_(0, c.reshape(-1), w2.double().reshape(-1))
        new = torch.where(den > 0, num / den.clamp_min(1e-300), cb.double()).float()
        cb = torch.sort(new).values
    return cb


def _chol_inv_upper(H, percdamp):
    """Upper Cholesky factor U of (H + damp I)^-1, raising the damping tenfold until H is
    numerically positive definite. H is damped in place (and restored on a retry); the
    intermediates are released one by one, so the peak is two (in, in) float64 matrices
    beside H."""
    mean = float(torch.diagonal(H).mean())
    added = 0.0
    for t in range(6):
        damp = percdamp * (10 ** t) * mean
        H.diagonal().add_(damp - added)
        added = damp
        try:
            L = torch.linalg.cholesky(H)
        except RuntimeError:
            continue
        Hinv = torch.cholesky_inverse(L)
        del L
        U = torch.linalg.cholesky(Hinv, upper=True)
        del Hinv
        H.diagonal().sub_(added)
        return U, percdamp * 10 ** t
    raise RuntimeError("Hessian is not positive definite even with heavy damping")


@torch.no_grad()
def gptq(W, H, k, block, cb=None, percdamp=0.01, compensate=True, order="natural"):
    """Quantize W (out, in) to k-bit codes with one scale per (row, `block` columns).
    H: (in, in) sum of x x^T (any positive multiple). compensate=False keeps the fitted,
    error-weighted scales but skips the error feedback (activation-aware rounding).
    order="act" quantizes the columns in order of decreasing input energy (GPTQ's
    act_order: the most important columns first, while the most columns are left to
    absorb their error); the block scales are then fitted beforehand on the original
    weights, because a storage block no longer is a contiguous run of the processing order.
    Returns {"q": packed uint8 codes, "s": scales, "cb", "pad", "wq": the quantized
    weight (float32), "err": out_error, "damp": the damping fraction used}."""
    R, C = W.shape
    dev = W.device
    pad = (-C) % block
    nb = (C + pad) // block
    cb = gauss_codebook(k, dev) if cb is None else cb.to(dev, torch.float32)
    H = H.to(dev, torch.float64).clone()
    dead = torch.diagonal(H) <= 0
    H[dead, dead] = 1.0                      # inputs never seen: plain rounding for them
    Wf = W.float()
    codes = torch.zeros(R, C + pad, dtype=torch.uint8, device=dev)
    Wq = torch.empty_like(Wf)

    def stored(s):                           # codes are chosen against the stored scale
        nz = s[s > 0]
        if nz.numel() and (float(nz.min()) < FP16_MIN or float(nz.max()) > FP16_MAX):
            return s, False
        return s.half().float(), True

    if order == "act":
        hd = torch.diagonal(H).float()
        x = F.pad(Wf, (0, pad)).view(R, nb, block)
        S, fp16 = stored(fit_scales(x, cb, F.pad(hd, (0, pad)).view(1, nb, block))[0])
        scol = S.repeat_interleave(block, dim=1)[:, :C]
        perm = torch.argsort(hd, descending=True)
        U, damp = _chol_inv_upper(H[perm][:, perm], percdamp)
        U = U.float()
        Wc = Wf[:, perm].clone()
        sp = scol[:, perm]
        inv = sp.reciprocal().nan_to_num_(0.0, 0.0, 0.0)
        step = 128
        for b0 in range(0, C, step):
            b1 = min(b0 + step, C)
            Wb = Wc[:, b0:b1].clone()
            Ub = U[b0:b1, b0:b1]
            d = torch.diagonal(Ub)
            Err = torch.zeros_like(Wb)
            for j in range(b1 - b0):
                w = Wb[:, j]
                c = nearest_code(w * inv[:, b0 + j], cb)
                qv = cb[c.long()] * sp[:, b0 + j]
                codes[:, perm[b0 + j]] = c.to(torch.uint8)
                Wq[:, perm[b0 + j]] = qv
                if compensate:
                    e = (w - qv) / d[j]
                    Wb[:, j + 1:] -= e[:, None] * Ub[j, j + 1:][None, :]
                    Err[:, j] = e
            if compensate and b1 < C:
                Wc[:, b1:] -= Err @ U[b0:b1, b1:]
        return {"q": pack_codes(codes, k), "s": S.half() if fp16 else S, "cb": cb, "pad": pad,
                "wq": Wq, "err": out_error(Wf, Wq, H), "damp": damp}

    Wc = Wf.clone()
    U, damp = _chol_inv_upper(H, percdamp)
    U = U.float()
    S = torch.zeros(R, nb, dtype=torch.float32, device=dev)
    fp16 = True
    for bi in range(nb):
        b0, b1 = bi * block, min((bi + 1) * block, C)
        Wb = Wc[:, b0:b1].clone()
        Ub = U[b0:b1, b0:b1]
        d = torch.diagonal(Ub)
        s, ok = stored(fit_scales(Wb.unsqueeze(1), cb, (1.0 / (d * d)).view(1, 1, -1))[0][:, 0])
        fp16 = fp16 and ok
        S[:, bi] = s
        inv = s.reciprocal().nan_to_num_(0.0, 0.0, 0.0)
        Err = torch.zeros_like(Wb)
        for j in range(b1 - b0):
            w = Wb[:, j]
            c = nearest_code(w * inv, cb)
            qv = cb[c.long()] * s
            codes[:, b0 + j] = c.to(torch.uint8)
            Wq[:, b0 + j] = qv
            if compensate:
                e = (w - qv) / d[j]
                Wb[:, j + 1:] -= e[:, None] * Ub[j, j + 1:][None, :]
                Err[:, j] = e
        if compensate and b1 < C:
            Wc[:, b1:] -= Err @ U[b0:b1, b1:]
    if not fp16:
        pass                                  # scales outside the fp16 range stay fp32
    return {"q": pack_codes(codes, k), "s": S.half() if fp16 else S, "cb": cb, "pad": pad,
            "wq": Wq, "err": out_error(Wf, Wq, H), "damp": damp}


@torch.no_grad()
def lowrank_correction(W, Wq, H, rank, percdamp=0.01):
    """Rank-`rank` A (out, r), B (r, in) minimizing ||(W - Wq - A B) X|| on the calibration
    inputs: with H = S S^T, the top singular triplets of (W - Wq) S mapped back through
    S^-1 (the exact activation-aware solution; QERA, Zhang et al. 2024,
    https://arxiv.org/abs/2410.06040). Returns (A, B) in float32."""
    H = H.double().clone()
    H.diagonal().add_(percdamp * float(torch.diagonal(H).mean()))
    L = torch.linalg.cholesky(H)                       # H = L L^T
    E = (W - Wq).double()
    Uu, Sv, Vh = torch.linalg.svd(E @ L, full_matrices=False)
    r = min(rank, Sv.numel())
    A = Uu[:, :r] * Sv[:r]
    B = torch.linalg.solve_triangular(L.T, Vh[:r].T, upper=True).T    # V_r L^-1
    return A.float(), B.float()

