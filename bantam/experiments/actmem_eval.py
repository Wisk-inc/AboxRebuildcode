"""Measurements for bantamtrain.actmem (compressed saved activations).

    OMP_NUM_THREADS=1 python experiments/actmem_eval.py bytes   # saved bytes per token per layer
    OMP_NUM_THREADS=1 python experiments/actmem_eval.py grads [--ckpt trained.pt]
    OMP_NUM_THREADS=1 python experiments/actmem_eval.py rss     # peak RSS of one fwd+bwd
    OMP_NUM_THREADS=1 python experiments/actmem_eval.py time    # ZoomGPT step time
    OMP_NUM_THREADS=1 python experiments/actmem_eval.py heap    # bytes again, via the heap

Bytes are counted through saved_tensors_hooks: the distinct storages autograd keeps
(parameters and buffers excluded) plus the packed codes and scales, split into what the
transformer blocks save and the rest (embedding, head, loss). Writes
results/upgrades04/actmem_<what>.json.
"""
import argparse
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.autograd.graph import saved_tensors_hooks

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bantamtrain import actmem  # noqa: E402
from bantamtrain.models import ZoomGPT  # noqa: E402

DATA = "/home/user/data/tinystories/tok4k"
OUT = os.path.join(ROOT, "results", "upgrades04")
SMOL = "HuggingFaceTB/SmolLM2-135M"
VARIANTS = [(8, False, "mlp_attn"), (8, True, "mlp_attn"), (4, False, "mlp_attn"),
            (4, True, "mlp_attn"), (8, False, "block"), (4, True, "block")]
MODES = [(0, "mlp_attn"), (8, "mlp_attn"), (4, "mlp_attn"), (8, "block"), (4, "block")]


def versions():
    import transformers
    return {"torch": torch.__version__, "transformers": transformers.__version__,
            "python": platform.python_version(), "threads": torch.get_num_threads(),
            "machine": platform.machine()}


def save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    obj = {"command": " ".join([sys.executable.split("/")[-1]] + sys.argv), "versions": versions(),
           **obj}
    path = os.path.join(OUT, f"actmem_{name}.json")
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
    print("wrote", path)


def tok4k_batch(batch, seq, split="val", offset=0):
    raw = np.memmap(os.path.join(DATA, f"{split}.bin"), dtype=np.uint16, mode="r")
    rows = [raw[offset + i * seq: offset + i * seq + seq + 1] for i in range(batch)]
    return torch.from_numpy(np.stack(rows).astype(np.int64))


def smol_batch(tok, batch, seq, offset=0):
    """SmolLM2 token ids from TinyStories val text (decoded from the tok4k stream)."""
    from tokenizers import Tokenizer
    t4 = Tokenizer.from_file(os.path.join(DATA, "tokenizer.json"))
    raw = np.memmap(os.path.join(DATA, "val.bin"), dtype=np.uint16, mode="r")
    text = t4.decode(raw[offset:offset + 40 * seq * batch].tolist())
    ids = tok(text)["input_ids"]
    need = batch * (seq + 1)
    assert len(ids) >= need, len(ids)
    return torch.tensor(ids[:need]).view(batch, seq + 1)


def zoom_model(seed=0, ckpt=None):
    torch.manual_seed(seed)
    m = ZoomGPT(4096, 256, 6, 4)
    if ckpt:
        m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    return m.train()


def smol_model(mode, dtype=torch.float32):
    from transformers import AutoModelForCausalLM
    from bantamtrain.lora import apply_lora
    m = AutoModelForCausalLM.from_pretrained(SMOL, dtype=dtype)
    if mode == "lora":
        apply_lora(m, r=16, alpha=32, targets="all-linear")
    else:
        for p in m.parameters():
            p.requires_grad_(True)
    return m.train()


def zoom_loss(m, c):
    return m(c[:, :-1], c[:, 1:])


def hf_loss(m, c):
    logits = m(input_ids=c[:, :-1]).logits.float()
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), c[:, 1:].reshape(-1))


def layers_of(m):
    return list(m.blocks) if hasattr(m, "blocks") else list(m.model.layers)


# ----------------------------------------------------------------------------- bytes
def saved_bytes(m, loss_fn, c, am=None):
    """Bytes autograd keeps after one forward: {"blocks", "other", "packed", "raw_in_regions"}.
    Exact tensors (alive, held by the graph) are counted once per storage, packs once per
    object; raw_in_regions = the bytes the packed tensors had; shared = packs that ended up
    referring to a storage saved exactly elsewhere."""
    skip = {t.untyped_storage().data_ptr() for t in list(m.parameters()) + list(m.buffers())}
    exact, packed, raw = {}, {}, {}
    where = {"in": False}
    hooks = []
    for blk in layers_of(m):
        hooks.append(blk.register_forward_pre_hook(lambda *_: where.update({"in": True})))
        hooks.append(blk.register_forward_hook(lambda *_: where.update({"in": False})))

    def rec(t):
        st = t.untyped_storage()
        if st.data_ptr() not in skip:
            exact.setdefault(st.data_ptr(), (st.nbytes(), "blocks" if where["in"] else "other"))
        return t

    def on_save(t, p):
        if p is None:
            rec(t)
        else:
            packed[id(p)] = ("blocks" if where["in"] else "other", p)
            raw[id(p)] = t.numel() * t.element_size()   # (a freed original's address is reused)

    if am is not None:
        am.on_save = on_save
    with saved_tensors_hooks(rec, lambda t: t):
        loss = loss_fn(m, c)
    for h in hooks:
        h.remove()
    if am is not None:
        am.on_save = None
    out = {"blocks": 0, "other": 0, "packed": 0, "raw_in_regions": 0, "shared": 0}
    sizes = {k: p.nbytes() for k, (_, p) in packed.items()}
    for nb, w in exact.values():
        out[w] += nb
    for k, (w, p) in packed.items():      # after the forward: shared packs hold 0 bytes
        nb = sizes[k]
        out[w] += nb
        out["packed"] += nb
        if nb:
            out["raw_in_regions"] += raw[k]
        else:
            out["shared"] += 1
    # backward frees the graph: a saved output kept as is (rsqrt, SDPA) refers to its own
    # grad_fn, a cycle that only backward breaks
    packed.clear()
    loss.backward()
    m.zero_grad(set_to_none=True)
    return out


def cmd_bytes(args):
    res = []
    setups = [("zoomgpt_d256_L6", "fp32", 16, 256), ("zoomgpt_d256_L6", "fp32", 8, 512),
              ("smollm2_135m_lora", "fp32", 1, 512), ("smollm2_135m_lora", "bf16", 1, 512),
              ("smollm2_135m_full", "bf16", 1, 512)]
    tok = None
    setups = [x for x in setups if args.only in f"{x[0]}_{x[1]}"]
    for name, dt, batch, seq in setups:
        dtype = torch.bfloat16 if dt == "bf16" else torch.float32
        if name.startswith("zoom"):
            m, c, lf = zoom_model().to(dtype), tok4k_batch(batch, seq), zoom_loss
            d = 256
        else:
            from transformers import AutoTokenizer
            tok = tok or AutoTokenizer.from_pretrained(SMOL)
            m, c, lf = smol_model(name.split("_")[-1], dtype), smol_batch(tok, batch, seq), hf_loss
            d = m.config.hidden_size
        L, ntok = len(layers_of(m)), batch * seq
        row = {"model": name, "dtype": dt, "batch": batch, "seq": seq, "d_model": d, "layers": L}
        for bits, scope in MODES:
            am = actmem.enable(m, bits=bits, scope=scope) if bits else None
            b = saved_bytes(m, lf, c, am)
            if am is not None:
                actmem.disable(m)
            per = b["blocks"] / (ntok * L)
            key = "bits0" if not bits else f"bits{bits}" + ("_block" if scope == "block" else "")
            row[key] = {**b, "block_bytes_per_token_per_layer": per,
                        "block_bytes_per_token_per_layer_per_d": per / d,
                        "total_bytes_per_token": (b["blocks"] + b["other"]) / ntok}
            print(name, dt, batch, seq, key, f"{per:.0f} B/tok/layer ({per / d:.1f}/d)",
                  f"total {(b['blocks'] + b['other']) / 2**20:.1f} MiB", "maxrss "
                  f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GiB", flush=True)
            if bits:
                row[key]["block_ratio_vs_exact"] = row["bits0"]["blocks"] / row[key]["blocks"]
                row[key]["total_ratio_vs_exact"] = ((row["bits0"]["blocks"] + row["bits0"]["other"])
                                                    / (row[key]["blocks"] + row[key]["other"]))
        res.append(row)
        del m
    save("bytes" + (f"_{args.only}" if args.only else ""), {"what": "bytes autograd saves for backward after one forward (distinct "
                           "storages, parameters and buffers excluded; packs: codes + scales), "
                           "counted through saved_tensors_hooks; block_* = saved inside the "
                           "transformer blocks / decoder layers, other = embedding, head, loss",
                   "block": actmem.BLOCK, "min_numel": actmem.MIN_NUMEL, "rows": res})


# ----------------------------------------------------------------------------- grads
def grads(m, lf, c):
    m.zero_grad(set_to_none=True)
    loss = lf(m, c)
    loss.backward()
    return loss.item(), {n: p.grad.detach().float().clone() for n, p in m.named_parameters()
                         if p.grad is not None}


def compare(g, g0):
    per = {}
    for n in g0:
        a, b = g[n].flatten(), g0[n].flatten()
        if b.norm() == 0:
            continue
        per[n] = {"cos": F.cosine_similarity(a, b, dim=0).item(),
                  "rel": ((a - b).norm() / b.norm()).item()}
    cs, rs = [v["cos"] for v in per.values()], [v["rel"] for v in per.values()]
    whole = torch.cat([g[n].flatten() for n in per]), torch.cat([g0[n].flatten() for n in per])
    return {"min_cos": min(cs), "median_cos": statistics.median(cs), "max_rel": max(rs),
            "median_rel": statistics.median(rs),
            "global_cos": F.cosine_similarity(*whole, dim=0).item(),
            "global_rel": ((whole[0] - whole[1]).norm() / whole[1].norm()).item(),
            "worst_param": min(per, key=lambda n: per[n]["cos"]), "per_param": per}


def grad_study(name, m, lf, c, c2, sr_mean=0):
    loss0, g0 = grads(m, lf, c)
    _, g_other = grads(m, lf, c2)
    row = {"model": name, "batch": list(c.shape), "loss": loss0,
           "other_batch_vs_exact": {k: v for k, v in compare(g_other, g0).items() if k != "per_param"}}
    print(name, "other batch: global rel", round(row["other_batch_vs_exact"]["global_rel"], 4), flush=True)
    for bits, sr, scope in VARIANTS:
        am = actmem.enable(m, bits=bits, stochastic=sr, scope=scope)
        loss, g = grads(m, lf, c)
        r = compare(g, g0)
        r["loss_equal"] = loss == loss0
        r["stats"] = am.describe()["stats"]
        if sr and sr_mean:                # SR is unbiased: the mean over draws approaches exact
            acc = {n: v.clone() for n, v in g.items()}
            for _ in range(sr_mean - 1):
                acc = {n: acc[n] + v for n, v in grads(m, lf, c)[1].items()}
            r[f"mean_of_{sr_mean}"] = {k: v for k, v in compare(
                {n: v / sr_mean for n, v in acc.items()}, g0).items() if k != "per_param"}
        actmem.disable(m)
        row[f"bits{bits}_{'sr' if sr else 'rtn'}" + ("_block" if scope == "block" else "")] = r
        print(name, bits, "sr" if sr else "rtn", scope, "min cos", round(r["min_cos"], 6), "global rel",
              round(r["global_rel"], 5), "max rel", round(r["max_rel"], 5), r["worst_param"],
              flush=True)
    return row


def cmd_grads(args):
    torch.manual_seed(0)
    rows = []
    c, c2 = tok4k_batch(16, 256), tok4k_batch(16, 256, offset=16 * 257)
    rows.append(grad_study("zoomgpt_init", zoom_model(), zoom_loss, c, c2, sr_mean=8))
    if args.ckpt:
        rows.append(grad_study("zoomgpt_trained", zoom_model(ckpt=args.ckpt), zoom_loss, c, c2,
                               sr_mean=8))
    if not args.no_hf:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(SMOL)
        cs = smol_batch(tok, 1, 512)
        cs2 = smol_batch(tok, 1, 512, offset=60000)
        rows.append(grad_study("smollm2_135m_lora_r16_fp32", smol_model("lora"), hf_loss, cs, cs2))
    save("grads", {"what": "gradient with compressed saved activations vs the exact gradient on "
                           "the same batch (per parameter cosine / relative L2 error); "
                           "other_batch_vs_exact = the exact gradient of a different batch, for "
                           "scale (SGD noise)", "ckpt": args.ckpt, "rows": rows})


# ----------------------------------------------------------------------------- rss
def rss_child(kind, bits, batch, seq, scope="mlp_attn"):
    """One fwd+bwd in this process; prints the peak RSS (ru_maxrss, KiB on Linux)."""
    torch.manual_seed(0)
    if kind == "zoomgpt":
        m, c, lf = zoom_model(), tok4k_batch(batch, seq), zoom_loss
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(SMOL)
        m, c, lf = smol_model("lora", torch.bfloat16), smol_batch(tok, batch, seq), hf_loss
    if bits:
        actmem.enable(m, bits=bits, scope=scope)
    base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    lf(m, c).backward()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps({"before_fwd_kib": base, "peak_kib": peak}))


def cmd_rss(args):
    rows = []
    modes = [(0, "mlp_attn"), (8, "mlp_attn"), (4, "mlp_attn"), (8, "block")]
    for kind, batch, seq in (("zoomgpt", 4, 1024), ("smollm2_lora_bf16", 1, 512)):
        for rep in range(args.repeats):
            for bits, scope in modes:
                out = subprocess.run([sys.executable, os.path.abspath(__file__), "rss_child", kind,
                                      str(bits), str(batch), str(seq), scope], capture_output=True,
                                     text=True, env={**os.environ, "OMP_NUM_THREADS": "1"})
                r = json.loads(out.stdout.strip().splitlines()[-1])
                rows.append({"model": kind, "batch": batch, "seq": seq, "bits": bits,
                             "scope": scope, "rep": rep, **r})
                print(rows[-1], flush=True)
    summary = {}
    for kind in {r["model"] for r in rows}:
        for bits, scope in modes:
            rs = [r for r in rows if r["model"] == kind and r["bits"] == bits and r["scope"] == scope]
            pk = [r["peak_kib"] / 2**20 for r in rs]
            ac = [(r["peak_kib"] - r["before_fwd_kib"]) / 2**20 for r in rs]
            key = f"{kind}_bits{bits}" + ("_block" if scope == "block" else "")
            summary[key] = {"peak_gib": [min(pk), max(pk)],
                            "peak_minus_before_fwd_gib": [min(ac), max(ac)]}
    save("rss", {"what": "peak RSS (ru_maxrss) of a fresh process doing one fwd+bwd; "
                         "peak_minus_before_fwd = the growth during fwd+bwd (activations, "
                         "gradients, transient buffers); [min, max] over repeats",
                 "rows": rows, "summary": summary})


# ----------------------------------------------------------------------------- time
def cmd_time(args):
    from bantamtrain.optim import build_optimizer
    torch.set_num_threads(1)
    c = tok4k_batch(16, 256, split="train")
    out = {}
    models = {}
    for bits in (0, 8, 4):
        m = zoom_model()
        if bits:
            actmem.enable(m, bits=bits)
        models[bits] = (m, build_optimizer(m, "muon", 1.6e-2, 0.1))
    times = {b: [] for b in models}
    for rep in range(args.repeats):          # interleaved, so drifting load hits every mode
        for bits, (m, o) in models.items():
            for i in range(args.steps + 1):
                t0 = time.perf_counter()
                o.zero_grad(set_to_none=True)
                zoom_loss(m, c).backward()
                o.step()
                if i:                        # first step: warm-up (lazy state)
                    times[bits].append(time.perf_counter() - t0)
    for bits, ts in times.items():
        reps = [statistics.median(ts[r * args.steps:(r + 1) * args.steps]) for r in range(args.repeats)]
        out[f"bits{bits}"] = {"median_step_s": statistics.median(ts), "per_repeat_median_s": reps,
                              "min_s": min(ts), "max_s": max(ts)}
        print(bits, out[f"bits{bits}"], flush=True)
    for bits in (8, 4):
        out[f"bits{bits}"]["slowdown_vs_exact"] = (out[f"bits{bits}"]["median_step_s"]
                                                   / out["bits0"]["median_step_s"])
    save("time", {"what": "wall time of one ZoomGPT training step (batch 16 x 256, Muon, 1 thread) "
                          "on the shared 4-core machine; interleaved repeats",
                  "steps_per_repeat": args.steps, "repeats": args.repeats, "results": out})


# ----------------------------------------------------------------------------- heap
def heap_bytes():
    """glibc heap in use (mallinfo2: arena + mmapped); torch's CPU tensors live there."""
    import ctypes
    import gc

    class MI2(ctypes.Structure):
        _fields_ = [(n, ctypes.c_size_t) for n in ("arena", "ordblks", "smblks", "hblks", "hblkhd",
                                                   "usmblks", "fsmblks", "uordblks", "fordblks",
                                                   "keepcost")]
    libc = ctypes.CDLL("libc.so.6")
    libc.mallinfo2.restype = MI2
    gc.collect()
    m = libc.mallinfo2()
    return m.uordblks + m.hblkhd


def held_after_forward(m, lf, c):
    """Heap bytes a forward leaves alive (what backward will read, plus the loss), after a
    warm-up step for lazy caches: an independent check of the hook count of cmd_bytes."""
    for warm in (True, False):
        m.zero_grad(set_to_none=True)
        h0 = heap_bytes()
        loss = lf(m, c)
        h1 = heap_bytes()
        loss.backward()
        del loss
    m.zero_grad(set_to_none=True)
    return h1 - h0


def cmd_heap(args):
    from bantamtrain import finetune as ft
    rows = []
    modes = [("exact", 0, "mlp_attn"), ("bits8", 8, "mlp_attn"), ("bits4", 4, "mlp_attn"),
             ("bits8_block", 8, "block")]
    chunked = (lambda m, c: (lambda s: s[0] / s[1])(ft.lm_loss_sum(m, c[:, :-1], c[:, 1:], 2048)))
    setups = [("zoomgpt_d256_L6_fp32_16x256", zoom_model, lambda: tok4k_batch(16, 256),
               {"model_forward": zoom_loss})]
    if not args.no_hf:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(SMOL)
        setups.append(("smollm2_135m_lora_bf16_1x512", lambda: smol_model("lora", torch.bfloat16),
                       lambda: smol_batch(tok, 1, 512),
                       {"model_forward": hf_loss, "finetune_chunked_loss": chunked}))
    for name, mk, batch, paths in setups:
        m, c = mk(), batch()
        for path, lf in paths.items():
            for key, bits, scope in modes + ([("grad_ckpt", 0, "")] if name.startswith("zoom") else []):
                if key == "grad_ckpt":
                    m.grad_ckpt = True
                am = actmem.enable(m, bits=bits, scope=scope) if bits else None
                b = held_after_forward(m, lf, c)
                st = am.describe()["stats"] if am is not None else {}
                if am is not None:
                    actmem.disable(m)
                m.grad_ckpt = False
                rows.append({"setup": name, "path": path, "mode": key, "heap_bytes": b,
                             "shared": st.get("shared"), "forwards": st.get("forwards")})
                print(name, path, key, f"{b / 2**20:.1f} MiB", flush=True)
        del m
    save("heap", {"what": "heap bytes (glibc mallinfo2) a forward leaves alive for backward, "
                          "after a warm-up step: an independent check of the hook count in "
                          "actmem_bytes.json; finetune_chunked_loss = finetune.lm_loss_sum, which "
                          "calls the decoder directly; grad_ckpt = ZoomGPT's --grad_ckpt",
                  "rows": rows})


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "rss_child":
        torch.set_num_threads(1)
        rss_child(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6])
        sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["bytes", "grads", "rss", "time", "heap"])
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--no_hf", action="store_true")
    ap.add_argument("--only", default="", help="bytes: only setups whose name contains this")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--steps", type=int, default=5)
    a = ap.parse_args()
    torch.set_num_threads(1)
    {"bytes": cmd_bytes, "grads": cmd_grads, "rss": cmd_rss, "time": cmd_time,
     "heap": cmd_heap}[a.what](a)
