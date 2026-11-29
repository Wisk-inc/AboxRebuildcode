"""One expert at a time, straight from the hub: `bantam quantize --lazy_experts on
--remote 1` against the ordinary run on a real mixture-of-experts model.

    python experiments/lazy_remote.py --out results/compress/lazy_remote.json

Runs of the same quantization (same calibration text and seed), each in its own process
so the peak memory is its own:

    eager        local files, each block's experts held whole (--lazy_experts off)
    lazy         local files, one expert at a time (not run by default)
    lazy_remote  the hub by ranged requests, one expert at a time: no shard is downloaded

and then the directories are compared: stored tensors, perplexity on WikiText-2.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bantamtrain.cli.eval import perplexity, read_text  # noqa: E402
from bantamtrain.compress.store import LocalCheckpoint, load_compressed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ibm-granite/granite-3.1-1b-a400m-base")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--nsamples", type=int, default=16)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--windows", type=int, default=16)
    ap.add_argument("--dir", required=True, help="where the three output directories go")
    ap.add_argument("--runs", default="eager,lazy_remote", help="comma list of eager, lazy, lazy_remote")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    known = {"eager": ["--lazy_experts", "off"], "lazy": ["--lazy_experts", "on"],
             "lazy_remote": ["--lazy_experts", "on", "--remote", "1"]}
    runs = {k: known[k] for k in args.runs.split(",")}
    res = {"model": args.model, "bits": args.bits, "calibration": [args.nsamples, args.seq], "runs": {}}
    for name, extra in runs.items():
        out = os.path.join(args.dir, name)
        if not os.path.exists(os.path.join(out, "bantam_compress.json")):
            t0 = time.time()
            subprocess.run([sys.executable, "-m", "bantamtrain", "quantize", "--model", args.model, "--out", out,
                            "--bits", str(args.bits), "--nsamples", str(args.nsamples), "--seq", str(args.seq),
                            "--threads", str(args.threads), *extra], check=True)
            print(f"{name}: {time.time() - t0:.0f}s", flush=True)
        man = json.load(open(os.path.join(out, "bantam_compress.json")))
        res["runs"][name] = {k: man.get(k) for k in ("seconds", "peak_rss_gb", "bits_per_weight", "quantized_weights",
                                                       "bytes", "lazy_expert_modules", "remote")}
        res["runs"][name]["shards"] = len(man["shards"])
    # how the experts were calibrated, and where the runs' codes part ways
    first = next(iter(runs))
    man0 = json.load(open(os.path.join(args.dir, first, "bantam_compress.json")))
    ck0 = LocalCheckpoint(os.path.join(args.dir, first))
    toks = sorted(m["tokens"] for n, m in man0["modules"].items() if n.endswith(".gate_up"))
    width = max(ck0.where[n + ".s"][2][1] * m["block"] for n, m in man0["modules"].items() if n.endswith(".gate_up"))
    res["expert_calibration"] = {"experts": len(toks), "min_tokens": toks[0], "median_tokens": toks[len(toks) // 2],
                                 "max_tokens": toks[-1], "width": width,
                                 "underdetermined": sum(1 for t in toks if t < width)}
    res["code_bytes_that_differ"] = {}
    for name in list(runs)[1:]:
        ck = LocalCheckpoint(os.path.join(args.dir, name))
        per = {}
        for layer in (0, 1, 2, 12, 23):
            cnt = {"attention": [0, 0], "experts": [0, 0]}
            for k in ck0.where:
                if f".layers.{layer}." in k and k.endswith(".q"):
                    x, y = ck0.tensor(k), ck.tensor(k)
                    c = cnt["experts" if ".items." in k else "attention"]
                    c[0] += int((x != y).sum())
                    c[1] += x.numel()
            per[f"layer_{layer}"] = {g: c[0] / max(c[1], 1) for g, c in cnt.items()}
        res["code_bytes_that_differ"][f"{first}_vs_{name}"] = per
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    ids = tok(read_text("wikitext", "test"), return_tensors="pt").input_ids[0]
    torch.set_num_threads(args.threads)
    ref = LocalCheckpoint(os.path.join(args.dir, next(iter(runs))))
    for name in runs:
        ck = LocalCheckpoint(os.path.join(args.dir, name))
        same = sum(1 for k in ref.where if k in ck.where and torch.equal(ref.tensor(k), ck.tensor(k)))
        m = load_compressed(os.path.join(args.dir, name))
        for mod in m.modules():
            if hasattr(mod, "set_dense"):
                mod.set_dense(True)
        ppl, nats, n = perplexity(m, ids, args.seq, args.windows)
        res["runs"][name].update(perplexity=ppl, eval_tokens=n, tensors=len(ck.where),
                                 tensors_identical_to_eager=same)
        print(name, res["runs"][name], flush=True)
        del m
        json.dump(res, open(args.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
