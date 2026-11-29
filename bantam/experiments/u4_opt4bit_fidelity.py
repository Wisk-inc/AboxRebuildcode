"""Open-loop fidelity of 4-bit optimizer state on real gradients (upgrade opt4bit).

Trains the protocol ZoomGPT (d=256, 6 layers, seq 256, batch 16) with 32-bit state for
--steps steps on TinyStories and, along the way, runs the state recurrences of every
candidate quantizer on the same gradients: the momentum (Muon) or the moments (AdamW)
are stored after each step through the candidate's round trip, and the update it
would produce is compared with the fp32 one. Metric: relative L2 error of the update
(Muon: of the orthogonalized update NS(G); AdamW: of m_hat / (sqrt(v_hat) + eps)),
numel-weighted over tensors, averaged over steps. Open loop: the gradients come from
the fp32 trajectory, so this measures state fidelity, not training loss.

    python3 experiments/u4_opt4bit_fidelity.py --optim muon --lr 1.6e-2 --out results/upgrades04/opt4bit_fidelity_muon.json
    python3 experiments/u4_opt4bit_fidelity.py --optim adamw --lr 1e-3 --out results/upgrades04/opt4bit_fidelity_adamw.json
"""
import argparse
import json
import math
import os
import platform
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bantamtrain import lowmem  # noqa: E402
from bantamtrain.cli.pretrain import ChunkStream, build_model, open_tokens  # noqa: E402
from bantamtrain.optim import build_optimizer, newton_schulz  # noqa: E402
from bantamtrain.zoom import lr_at  # noqa: E402

SQRT4 = torch.tensor(sorted({math.copysign((k / 7) ** 2, k) for k in range(-7, 8)}))
LIN4S = torch.arange(-7, 8, dtype=torch.float32) / 7


def rt_block(x, qmap, block, signed, stochastic=False, gen=None):
    """Round trip through a blockwise map (absmax / max scale per block)."""
    b, _ = lowmem._blocks(x.float(), block)
    s = (b.abs().amax(1) if signed else b.amax(1)).clamp_min(1e-30)[:, None]
    codes = lowmem.quantize_to_map(b / s, qmap, stochastic, gen).long()
    return (qmap[codes] * s).reshape(-1)[:x.numel()].view(x.shape)


def rt_log4(x, block=128):
    """Bantam's 8-bit log map at 4 bits: code 0 = 0, codes 1..15 over [log min, log max]."""
    b, _ = lowmem._blocks(x.float(), block)
    zero = b <= 0
    lv = b.masked_fill(zero, math.inf).log()
    hi, lo = b.amax(1).clamp_min(1e-38).log(), lv.amin(1)
    lo = torch.where(torch.isfinite(lo), lo, hi)
    span = (hi - lo).clamp_min(1e-12)[:, None]
    t = ((lv - lo[:, None]) / span * 14).clamp(0, 14).round()
    y = (t / 14 * span + lo[:, None]).exp().masked_fill(zero, 0.0)
    return y.reshape(-1)[:x.numel()].view(x.shape)


def rt_qstate(x, bits, kind, stochastic=False, gen=None, force_block=False):
    """Round trip through the library's QState (8-bit) / QState4 (4-bit)."""
    if bits == 8:
        st = lowmem.QState(x, kind)
        st.set(x, stochastic=stochastic, generator=gen)
        return st.get()
    st = lowmem.QState4(x, "signed" if kind == "signed" else "unsigned")
    if force_block:
        st.rank1 = False
        st.s = torch.zeros(st.q.shape[0])
    st.set(x, stochastic=stochastic, generator=gen)
    return st.get()


def signed_candidates():
    g = torch.Generator().manual_seed(1)
    return {
        "8bit_sqrt (Bantam 8-bit)": lambda x: rt_qstate(x, 8, "signed"),
        "4bit_de_b128 (paper, torchao)": lambda x: rt_qstate(x, 4, "signed"),
        "4bit_de_b128_sr": lambda x: rt_qstate(x, 4, "signed", True, g),
        "4bit_de_b64": lambda x: rt_block(x, lowmem.DE4, 64, True),
        "4bit_de_b256": lambda x: rt_block(x, lowmem.DE4, 256, True),
        "4bit_sqrt_b128": lambda x: rt_block(x, SQRT4, 128, True),
        "4bit_sqrt_b128_sr": lambda x: rt_block(x, SQRT4, 128, True, True, g),
        "4bit_linear_b128": lambda x: rt_block(x, LIN4S, 128, True),
    }


def adam_candidates():
    g = torch.Generator().manual_seed(2)
    m_de = lambda x: rt_qstate(x, 4, "signed")  # noqa: E731
    return {
        "8bit (sqrt m, log v)": (lambda x: rt_qstate(x, 8, "signed"),
                                 lambda x: rt_qstate(x, 8, "log")),
        "4bit m DE-B128, v rank-1 linear (paper)": (m_de, lambda x: rt_qstate(x, 4, "log")),
        "4bit m DE-B128, v B128 linear (torchao)": (
            m_de, lambda x: rt_qstate(x, 4, "log", force_block=True)),
        "4bit m DE-B128, v B128 log4": (m_de, rt_log4),
        "4bit m DE-B128 SR, v rank-1 linear": (
            lambda x: rt_qstate(x, 4, "signed", True, g), lambda x: rt_qstate(x, 4, "log")),
        "4bit m DE-B128, v rank-1 linear SR": (
            m_de, lambda x: rt_qstate(x, 4, "log", True, g)),
        "4bit m DE-B128, v fp32": (m_de, lambda x: x.clone()),
        "fp32 m, v rank-1 linear": (lambda x: x.clone(), lambda x: rt_qstate(x, 4, "log")),
    }


def rel(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/user/data/tinystories/tok4k")
    ap.add_argument("--optim", default="muon", choices=["muon", "adamw"])
    ap.add_argument("--lr", type=float, default=1.6e-2)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--ns_every", type=int, default=4, help="Muon: NS metric every N steps")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    meta = json.load(open(os.path.join(a.data, "meta.json")))
    args = {"d": 256, "layers": 6, "heads": 4, "seq": 256, "zoom": "1"}
    model = build_model(args, meta["vocab_size"])
    opt = build_optimizer(model, a.optim, a.lr, 0.1, state_bits=32, fused=False)
    stream = ChunkStream(open_tokens(a.data, "train"), 256, 0)
    t0 = time.time()
    if a.optim == "muon":
        muon = opt.optimizers[1]
        tracked = [(p, muon._blocks(p)) for g in muon.param_groups for p in g["params"]]
        cands = signed_candidates()
        ref = {id(p): torch.zeros(p.shape) for p, _ in tracked}
        qst = {(n, id(p)): torch.zeros(p.shape) for n in cands for p, _ in tracked}
    else:
        names = {id(p): n for n, p in model.named_parameters()}
        tracked = [p for p in model.parameters() if p.numel() >= lowmem.MIN_4BIT]
        cands = adam_candidates()
        ref = {id(p): (torch.zeros(p.shape), torch.zeros(p.shape)) for p in tracked}
        qst = {(n, id(p)): (torch.zeros(p.shape), torch.zeros(p.shape))
               for n in cands for p in tracked}
    err = {n: [] for n in cands}           # per step: numel-weighted mean relative error
    st_err = {n: [] for n in cands}        # Muon: momentum state error; AdamW: v ratio median
    losses = []
    for step in range(1, a.steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at((step - 1) / a.steps, a.lr) * g.get("lr_scale", 1.0)
        c = stream.next(16)
        loss = model(c[:, :256], c[:, 1:257], k=1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        losses.append(loss.item())
        with torch.no_grad():
            if a.optim == "muon":
                do_ns = step % a.ns_every == 0
                acc = {n: [0.0, 0.0, 0] for n in cands}
                for p, (split, tr, rows, cols) in tracked:
                    gr = p.grad.float()
                    m = ref[id(p)].lerp_(gr, 0.05)
                    G = torch.lerp(gr, m, 0.95)
                    U = newton_schulz(G.view(G.shape[0], -1).reshape(split, rows, cols)) \
                        if do_ns else None
                    for n, q in cands.items():
                        mq = qst[(n, id(p))].lerp_(gr, 0.05)
                        if do_ns:
                            Gq = torch.lerp(gr, mq, 0.95)
                            Uq = newton_schulz(Gq.view(G.shape[0], -1).reshape(split, rows, cols))
                            acc[n][0] += rel(Uq, U) * p.numel()
                        stored = q(mq)
                        acc[n][1] += rel(stored, m) * p.numel()
                        acc[n][2] += p.numel()
                        qst[(n, id(p))] = stored
                for n, (e_u, e_s, w) in acc.items():
                    if do_ns:
                        err[n].append(e_u / w)
                    st_err[n].append(e_s / w)
            else:
                b1, b2, eps = 0.9, 0.95, 1e-8
                bc1, bc2 = 1 - b1 ** step, 1 - b2 ** step
                acc = {n: [0.0, 0.0, 0] for n in cands}
                for p in tracked:
                    gr = p.grad.float()
                    m, v = ref[id(p)]
                    m.lerp_(gr, 1 - b1)
                    v.mul_(b2).addcmul_(gr, gr, value=1 - b2)
                    u = (m / bc1) / ((v / bc2).sqrt() + eps)
                    for n, (qm, qv) in cands.items():
                        mq, vq = qst[(n, id(p))]
                        mq = mq.lerp(gr, 1 - b1)
                        vq = vq.mul(b2).addcmul_(gr, gr, value=1 - b2)
                        uq = (mq / bc1) / ((vq / bc2).sqrt() + eps)
                        acc[n][0] += rel(uq, u) * p.numel()
                        sv = qv(vq)
                        pos = v > 0
                        acc[n][1] += (sv[pos] / v[pos]).median().item() * p.numel()
                        acc[n][2] += p.numel()
                        qst[(n, id(p))] = (qm(mq), sv)
                for n, (e_u, e_v, w) in acc.items():
                    err[n].append(e_u / w)
                    st_err[n].append(e_v / w)
        opt.step()
        if step % 10 == 0:
            print(f"step {step} loss {losses[-1]:.3f} {time.time() - t0:.0f}s", flush=True)

    def mean(xs, skip=0):
        xs = xs[skip:]
        return sum(xs) / max(len(xs), 1)
    summary = {n: {"update_rel_err_mean": mean(err[n]),
                   "update_rel_err_last_half": mean(err[n], len(err[n]) // 2),
                   ("momentum_rel_err_mean" if a.optim == "muon" else "v_over_v32_median_mean"):
                       mean(st_err[n])} for n in cands}
    out = {"what": "open-loop state fidelity on real gradients (see module docstring)",
           "command": "python3 " + " ".join(sys.argv), "optim": a.optim, "lr": a.lr,
           "steps": a.steps, "torch": torch.__version__, "python": platform.python_version(),
           "threads": a.threads, "seconds": time.time() - t0,
           "tracked_params": sum((t if a.optim == "adamw" else t[0]).numel() for t in tracked),
           "summary": summary, "per_step_update_rel_err": err, "losses": losses}
    if a.optim == "adamw":
        out["tracked"] = [names[id(p)] for p in tracked]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    for n, s in summary.items():
        print(f"{n:45s} " + " ".join(f"{k}={v:.4f}" for k, v in s.items()))


if __name__ == "__main__":
    main()
