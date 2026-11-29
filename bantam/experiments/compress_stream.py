"""Streaming quantization of a model larger than is comfortable for the machine.

Runs `bantam quantize` in a subprocess (so its peak RSS is its own), then scores the
float model and the compressed directory on the same WikiText-2 test windows.

    python experiments/compress_stream.py --model Qwen/Qwen2.5-1.5B --bits 3 \\
        --out results/compress/stream_qwen25_15b.json

Reported: the float model's size in fp32 and as released, the compressed size, the
quantizer's peak RSS and time, and both perplexities.
"""
import argparse
import json
import math
import os
import resource
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dir", default="")
    ap.add_argument("--bits", type=int, default=3)
    ap.add_argument("--nsamples", type=int, default=32)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--eval_windows", type=int, default=20)
    ap.add_argument("--eval_seq", type=int, default=512)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--extra", default="", help="more bantam quantize arguments")
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from compress_eval import perplexity, wikitext
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from bantamtrain.compress.store import is_compressed, load_compressed
    res = json.load(open(args.out)) if os.path.exists(args.out) else {"model": args.model, "bits": args.bits}
    cdir = args.dir or os.path.splitext(args.out)[0] + "_model"
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if not is_compressed(cdir):
        cmd = [sys.executable, "-m", "bantamtrain", "quantize", "--model", args.model, "--out", cdir,
               "--bits", str(args.bits), "--nsamples", str(args.nsamples), "--seq", str(args.seq),
               "--threads", str(args.threads)] + args.extra.split()
        t0 = time.time()
        subprocess.run(cmd, check=True, cwd=root)
        peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024 ** 2
        man = json.load(open(os.path.join(cdir, "bantam_compress.json")))
        res["quantize"] = {"command": " ".join(cmd), "seconds": time.time() - t0, "peak_rss_gib": peak,
                           "bits_per_weight": man["bits_per_weight"], "bytes": man["bytes"],
                           "quantized_weights": man["quantized_weights"]}
        json.dump(res, open(args.out, "w"), indent=1)
    tok = AutoTokenizer.from_pretrained(args.model)
    test = wikitext(tok, "test")
    if "compressed_ppl" not in res:
        m = load_compressed(cdir, dense="trunk")
        ppl, nll, cnt = perplexity(m, test, args.eval_seq, args.eval_windows, 2)
        res.update(compressed_ppl=ppl, eval_tokens=cnt)
        del m
        json.dump(res, open(args.out, "w"), indent=1)
    if "float_ppl" not in res:
        m = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()
        n = sum(p.numel() for p in m.parameters())
        ppl, nll, cnt = perplexity(m, test, args.eval_seq, args.eval_windows, 2)
        res.update(float_ppl=ppl, params=n, float32_bytes=4 * n)
        json.dump(res, open(args.out, "w"), indent=1)
    q = res["quantize"]
    print(f"{args.model}: {res['params'] / 1e9:.2f}B parameters, {res['float32_bytes'] / 2 ** 30:.2f} GiB in fp32\\n"
          f"  quantized to {q['bits_per_weight']:.3f} bits/weight in {q['seconds'] / 60:.1f} min, "
          f"peak RSS {q['peak_rss_gib']:.2f} GiB, {q['bytes'] / 2 ** 30:.2f} GiB on disk\\n"
          f"  WikiText-2 perplexity: float {res['float_ppl']:.3f}, compressed {res['compressed_ppl']:.3f} "
          f"({res['eval_tokens']} tokens)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
