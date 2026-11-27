"""Mini-sequence MLP (--mlp_chunk): peak training memory and step time vs sequence length.

    OMP_NUM_THREADS=1 python experiments/minichunk_bench.py memory --model zoom \
        --out results/upgrades04/minichunk_memory_zoom.json
    OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python experiments/minichunk_bench.py memory --model smollm2 \
        --out results/upgrades04/minichunk_memory_smollm2.json
    OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python experiments/minichunk_bench.py memory --model smollm2 \
        --hf_ce 128 --hf_seqs0 none --hf_seqs1 2048,4096 \
        --out results/upgrades04/minichunk_memory_smollm2_ce128.json
    OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python experiments/minichunk_bench.py time \
        --out results/upgrades04/minichunk_time.json
    python experiments/minichunk_bench.py refit --out results/upgrades04/minichunk_memory_zoom.json

(The zoom JSON's two 16,384-token rows were run afterwards with `_one`, see their "note", and
the fits recomputed with `refit`.) Every (model, config, seq) point runs in its own
subprocess, one micro-batch of one sequence: for zoom a warm-up step (allocates the
gradients; for smollm2 the RSS step does, 19 MB of LoRA gradients), then
  peak_bytes   torch.profiler memory events over one forward+backward: the highest total
               size of live CPU tensors above the state before the step (minichunk.measure_peak_bytes)
  saved_bytes  what autograd keeps for backward after the forward (memory.measure_saved_bytes)
  rss_peak     the process's peak RSS during one plain step minus its RSS before it (VmHWM after
               resetting it through /proc/self/clear_refs), with MALLOC_MMAP_THRESHOLD_=65536
               so freed blocks go back to the OS; a cross-check that includes allocator slack
zoom: ZoomGPT d=256, 6 layers, 4 heads, vocab 4096 (the protocol model), fp32.
smollm2: HuggingFaceTB/SmolLM2-135M, LoRA r=16 alpha=32 dropout 0.05 on all linear layers (the
bantam finetune defaults), fp32, the loss of bantamtrain.finetune.lm_loss (chunked CE), one
unpacked example per row (no attention mask: SDPA's flash kernel, O(T) memory).
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

ZOOM_SEQS = (256, 512, 1024, 2048, 4096, 8192)
# smollm2 without grad_ckpt only up to 384 tokens (~2 GB RSS beyond), so its chunk is 64 there
HF_SEQS = {0: (128, 256, 384), 1: (512, 1024, 2048, 3072, 4096)}


def _rss():
    with open("/proc/self/status") as f:
        st = dict(line.split(":", 1) for line in f)
    return int(st["VmRSS"].split()[0]) * 1024, int(st["VmHWM"].split()[0]) * 1024


def _reset_hwm():
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
        return True
    except OSError:
        return False


def build(model, seq, mlp_chunk, ce_chunk, grad_ckpt, layers=0, batch=1):
    """-> (step function doing one forward+backward, forward-only loss function, model)."""
    import torch
    torch.manual_seed(0)
    if model == "zoom":
        from bantamtrain.models import ZoomGPT
        m = ZoomGPT(4096, 256, layers or 6, 4, block_size=seq, grad_ckpt=bool(grad_ckpt),
                    ce_chunk=ce_chunk, mlp_chunk=mlp_chunk)
        x = torch.randint(0, 4096, (batch, seq + 1))

        def loss():
            return m(x[:, :seq], x[:, 1:])
    else:
        from transformers import AutoConfig, AutoModelForCausalLM
        from bantamtrain import finetune as ft
        from bantamtrain.lora import apply_lora
        from bantamtrain.minichunk import enable_mlp_chunk
        name = "HuggingFaceTB/SmolLM2-135M"
        if layers:
            cfg = AutoConfig.from_pretrained(name)
            cfg.num_hidden_layers = layers
            m = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
        else:
            m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
        apply_lora(m, 16, 32, 0.05, "all-linear")
        if grad_ckpt:
            ft.enable_grad_ckpt(m)
        if mlp_chunk:
            enable_mlp_chunk(m, mlp_chunk)
        m.train()
        vocab = m.config.vocab_size
        x = torch.randint(0, vocab, (batch, seq + 1))

        def loss():
            return ft.lm_loss(m, x[:, :seq], x[:, 1:], ce_chunk)

    def step():
        loss().backward()
    return step, loss, m


def measure_one(a):
    """One point (runs in the child process); prints one JSON line."""
    import torch
    from bantamtrain.memory import measure_saved_bytes
    from bantamtrain.minichunk import measure_peak_bytes
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    step, loss, m = build(a.model, a.seq, a.mlp_chunk, a.ce_chunk, a.grad_ckpt, a.layers)
    params = list(m.parameters())
    if a.model == "zoom":
        step()                                        # warm-up: gradients now exist
    rss0, _ = _rss()                                  # smollm2: the RSS step also allocates the
    # LoRA gradients (19 MB); the profiled step runs after it
    ok = _reset_hwm()
    t0 = time.perf_counter()
    step()
    dt = time.perf_counter() - t0
    _, hwm = _rss()
    _, peak = measure_peak_bytes(step)
    saved, _ = measure_saved_bytes(loss, params)
    print(json.dumps({"model": a.model, "layers": a.layers or None, "seq": a.seq,
                      "mlp_chunk": a.mlp_chunk, "ce_chunk": a.ce_chunk,
                      "grad_ckpt": a.grad_ckpt, "peak_bytes": peak, "saved_bytes": saved,
                      "rss_before": rss0, "rss_peak_delta": (hwm - rss0) if ok else None,
                      "step_seconds": dt}))


HF_CE = 512                # --hf_ce: smollm2's chunked-CE size (0: the full logits)
HF_CHUNKS = (64, 1024)     # --hf_chunks: smollm2's mlp_chunk without / with grad_ckpt


def configs(model):
    if model == "zoom":
        return [dict(mlp_chunk=mc, ce_chunk=ce, grad_ckpt=ck) for ck in (0, 1) for ce in (0, 1024)
                for mc in (0, 1024)]
    return [dict(mlp_chunk=mc, ce_chunk=HF_CE, grad_ckpt=ck) for ck, c in enumerate(HF_CHUNKS)
            for mc in (0, c)]


def run_child(model, seq, cfg, layers=0, timeout=1800):
    cmd = [sys.executable, os.path.abspath(__file__), "_one", "--model", model, "--seq", str(seq),
           "--layers", str(layers)] + [f"--{k}={v}" for k, v in cfg.items()]
    # a fixed mmap threshold: glibc returns every freed block >= 64 KiB to the OS at once, so
    # the RSS high-water mark of a step tracks its live tensors (else it is reused heap)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "HF_HUB_OFFLINE": "1",
           "MALLOC_MMAP_THRESHOLD_": "65536"}
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    if r.returncode:
        return {"model": model, "seq": seq, **cfg, "error": r.stderr[-800:]}
    return json.loads(r.stdout.strip().splitlines()[-1])


def fit_max_seq(points, budgets):
    """Least-squares peak = a + b*T per config; T_max = (budget - a) / b for each budget."""
    ts = [p["seq"] for p in points]
    ys = [p["peak_bytes"] for p in points]
    n, mt, my = len(ts), sum(ts) / len(ts), sum(ys) / len(ys)
    b = sum((t - mt) * (y - my) for t, y in zip(ts, ys)) / sum((t - mt) ** 2 for t in ts)
    a = my - b * mt
    worst = max(abs(a + b * t - y) / y for t, y in zip(ts, ys))
    return {"bytes_per_token": b, "intercept_bytes": a, "max_rel_residual": worst, "points": n,
            "max_seq": {f"{g:g}GiB": int((g * 2 ** 30 - a) // b) for g in budgets}}


def versions():
    import numpy
    import torch
    out = {"python": platform.python_version(), "torch": torch.__version__,
           "numpy": numpy.__version__, "cpu_count": os.cpu_count(), "machine": platform.machine()}
    try:
        import transformers
        out["transformers"] = transformers.__version__
    except ImportError:
        pass
    return out


FIT_NOTE = ("peak = a + b*T through the two longest sequences of each config (the marginal "
            "bytes per token at the long end; the peak is not linear where a fixed loss-chunk "
            "or one-chunk regime sets it at short T); max_seq = (budget - a) / b, an extrapolation")


def fits_of(model, rows, budgets):
    """Linear fit per config through its two longest sequences."""
    fits = {}
    for cfg in configs(model):
        pts = sorted((r for r in rows if "error" not in r and all(r[k] == v for k, v in cfg.items())),
                     key=lambda r: r["seq"])[-2:]
        if len(pts) >= 2:
            fits["mc{mlp_chunk}_ce{ce_chunk}_ck{grad_ckpt}".format(**cfg)] = fit_max_seq(pts, budgets)
    return fits


def cmd_memory(a):
    global HF_CE, HF_CHUNKS
    HF_CE, HF_CHUNKS = a.hf_ce, tuple(int(c) for c in a.hf_chunks.split(","))
    hf_seqs = {ck: () if v == "none" else tuple(int(t) for t in v.split(",")) if v else HF_SEQS[ck]
               for ck, v in enumerate((a.hf_seqs0, a.hf_seqs1))}
    rows = []
    for cfg in configs(a.model):
        seqs = ([int(s) for s in a.seqs.split(",")] if a.seqs else
                ZOOM_SEQS if a.model == "zoom" else hf_seqs[cfg["grad_ckpt"]])
        for seq in seqs:
            r = run_child(a.model, seq, cfg, a.layers)
            print(json.dumps(r), flush=True)
            rows.append(r)
    fits = fits_of(a.model, rows, a.budgets)
    out = {"what": "peak training memory vs sequence length, one sequence per micro-batch",
           "command": " ".join([os.path.basename(sys.executable)] + sys.argv),
           "model": a.model, "layers": a.layers or None, "versions": versions(),
           "conditions": "CPU, 1 thread, fp32, batch 1; each point in a fresh subprocess; "
                         "peak_bytes = torch.profiler live-tensor high-water mark of one "
                         "forward+backward above the state before it (weights, grads exist)",
           "rows": rows, "fits": fits,
           "fits_note": FIT_NOTE}
    json.dump(out, open(a.out, "w"), indent=1)


def cmd_refit(a):
    global HF_CE
    d = json.load(open(a.out))
    HF_CE = d["rows"][0]["ce_chunk"]
    d.pop("fits_seq_ge_1024", None)
    d["fits"] = fits_of(d["model"], d["rows"], a.budgets)
    d["fits_note"] = FIT_NOTE
    json.dump(d, open(a.out, "w"), indent=1)


def cmd_time(a):
    """Step time with and without --mlp_chunk, interleaved repeats in one process per point."""
    import statistics
    rows = []
    points = [("zoom", 256, 16, 1024, 5, dict(ce_chunk=0, grad_ckpt=0)),   # the pretraining protocol
              ("zoom", 4096, 1, 1024, 5, dict(ce_chunk=1024, grad_ckpt=0)),
              ("zoom", 4096, 1, 1024, 5, dict(ce_chunk=1024, grad_ckpt=1)),
              ("smollm2", 384, 1, 64, 3, dict(ce_chunk=512, grad_ckpt=0)),
              ("smollm2", 1024, 1, 256, 3, dict(ce_chunk=512, grad_ckpt=1))]
    for model, seq, batch, mc, reps, cfg in points:
        cmd = [sys.executable, os.path.abspath(__file__), "_time", "--model", model, "--seq",
               str(seq), "--batch", str(batch), "--repeats", str(reps), "--mlp_chunk", str(mc)
               ] + [f"--{k}={v}" for k, v in cfg.items()]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600,
                           env={**os.environ, "OMP_NUM_THREADS": "1", "HF_HUB_OFFLINE": "1"})
        res = (json.loads(r.stdout.strip().splitlines()[-1]) if not r.returncode
               else {"error": r.stderr[-800:]})
        for k in ("base", "chunked"):
            if k in res:
                v = res[k]
                res[k + "_summary"] = {"median": statistics.median(v), "min": min(v), "max": max(v)}
        if "base" in res:
            ratios = [c / b for b, c in zip(res["base"], res["chunked"])]
            res["ratio_median"] = statistics.median(ratios)
            res["ratio_min"], res["ratio_max"] = min(ratios), max(ratios)
        res.update(model=model, seq=seq, batch=batch, mlp_chunk=mc, repeats=reps, **cfg)
        print(json.dumps(res), flush=True)
        rows.append(res)
    json.dump({"what": "wall time of one training step (forward+backward+zero_grad) with and "
                       "without --mlp_chunk on one model whose chunking is toggled between steps "
                       "(A/B, then B/A, ...; the first round is warm-up). zoom: ZoomGPT d=256 L=6; "
                       "smollm2: SmolLM2-135M + LoRA r=16 (as in the memory runs)",
               "command": " ".join([os.path.basename(sys.executable)] + sys.argv),
               "versions": versions(),
               "conditions": "CPU, 1 thread (OMP_NUM_THREADS=1), shared 4-core machine with other "
                             "jobs running: wall times are noisy; ratio = chunked/base per pair",
               "rows": rows}, open(a.out, "w"), indent=1)


def time_one(a):
    import torch
    from bantamtrain.minichunk import enable_mlp_chunk
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    step, _, m = build(a.model, a.seq, 0, a.ce_chunk, a.grad_ckpt, batch=a.batch)
    arms = (("base", 0), ("chunked", a.mlp_chunk))
    out = {k: [] for k, _ in arms}
    for i in range(a.repeats + 1):
        for k, mc in (arms if i % 2 == 0 else arms[::-1]):
            enable_mlp_chunk(m, mc)
            t0 = time.perf_counter()
            step()
            m.zero_grad(set_to_none=True)
            if i:                                    # the first round is warm-up
                out[k].append(time.perf_counter() - t0)
    print(json.dumps(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["memory", "time", "refit", "_one", "_time"])
    ap.add_argument("--model", default="zoom", choices=["zoom", "smollm2"])
    ap.add_argument("--layers", type=int, default=0, help="0: the model's own depth")
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--seqs", default="")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--mlp_chunk", type=int, default=1024)
    ap.add_argument("--ce_chunk", type=int, default=0)
    ap.add_argument("--grad_ckpt", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--budgets", type=float, nargs="+", default=[1.0, 4.0])
    ap.add_argument("--hf_ce", type=int, default=HF_CE)
    ap.add_argument("--hf_chunks", default=",".join(map(str, HF_CHUNKS)))
    ap.add_argument("--hf_seqs0", default="", help="smollm2 seqs without grad_ckpt (none: skip)")
    ap.add_argument("--hf_seqs1", default="", help="smollm2 seqs with grad_ckpt")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    {"memory": cmd_memory, "time": cmd_time, "refit": cmd_refit, "_one": measure_one,
     "_time": time_one}[a.mode](a)


if __name__ == "__main__":
    main()
