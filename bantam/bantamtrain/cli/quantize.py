"""bantam quantize: calibrated low-bit quantization of a Hugging Face causal LM.

    bantam quantize --model Qwen/Qwen2.5-0.5B --out q3 --bits 3
    bantam quantize --model DIR --out q --bits 4 --rules 'experts=2' --expert_stats shared
    bantam chat --model q3 --prompt "Hello"            # the result loads like any model

The model is processed one decoder block at a time (the float model is never built):
each block's linear layers are quantized with GPTQ against calibration text and the
next block is calibrated on the quantized prefix's outputs. Peak memory is about one
float block plus the calibration activations. The output directory holds the packed
codes (2, 3 or 4 bits per weight plus one scale per 128 weights), the tokenizer and a
manifest; see docs/METHOD.md, "Compressing large models".

--rules sets the width per layer by regular expression on the module name, first match
first: 'experts=2,self_attn=4' gives the routed experts 2 bits and attention 4, 'lm_head=fp'
keeps a layer in float. Mixture-of-experts layers are calibrated per expert on the
tokens routed to each one.
"""
import argparse
import json
import os
import random
import resource
import sys
import time

import torch


def read_calibration(tok, source, n, seq, batch, seed):
    """n windows of seq tokens as (batch, seq) id tensors, drawn at random from the text."""
    if source == "wikitext":
        from datasets import load_dataset
        text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"])
    elif source.endswith(".jsonl"):
        rows = [json.loads(line) for line in open(source) if line.strip()]
        text = "\n\n".join(str(r.get("text") or " ".join(str(v) for v in r.values())) for r in rows)
    else:
        text = open(source, encoding="utf-8").read()
    ids = tok(text, return_tensors="pt").input_ids[0]
    if len(ids) <= seq + 1:
        raise SystemExit(f"bantam quantize: error: the calibration text has only {len(ids)} tokens; "
                         f"--seq {seq} needs more")
    rng = random.Random(seed)
    rows = [ids[s:s + seq] for s in (rng.randrange(0, len(ids) - seq - 1) for _ in range(n))]
    return [torch.stack(rows[i:i + batch]) for i in range(0, n, batch)]


def parse_rules(text):
    rules = []
    for part in [p for p in text.split(",") if p.strip()]:
        pat, _, b = part.rpartition("=")
        if not pat or b not in ("2", "3", "4", "fp"):
            raise ValueError(f"bad rule {part!r}: expected REGEX=2|3|4|fp")
        rules.append((pat, None if b == "fp" else int(b)))
    return rules


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bantam quantize", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="hub id or local directory with .safetensors weights")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--bits", type=int, default=4, choices=[2, 3, 4], help="code width of the block linears")
    ap.add_argument("--rules", default="", help="per-layer widths: 'REGEX=2|3|4|fp,...', first match wins")
    ap.add_argument("--method", default="gptq", choices=["gptq", "aware", "rtn"],
                    help="gptq (error feedback), aware (error-weighted scales only), rtn (no data)")
    ap.add_argument("--order", default="act", choices=["act", "natural"],
                    help="column order of GPTQ: by input energy (act) or as stored")
    ap.add_argument("--block", type=int, default=128, help="weights per scale")
    ap.add_argument("--rank", type=int, default=0, help="rank of the low-rank correction (0 = off)")
    ap.add_argument("--recover", type=int, default=0,
                    help="block-wise distillation steps after each block (0 = off)")
    ap.add_argument("--recover_lr", type=float, default=1e-3)
    ap.add_argument("--percdamp", type=float, default=0.01)
    ap.add_argument("--fit_codebook", type=int, default=1, help="1: fit the 2^bits levels to each tensor")
    ap.add_argument("--expert_stats", default="full", choices=["full", "shared"],
                    help="MoE calibration: a Hessian per expert, or one per layer + diagonals (less memory)")
    ap.add_argument("--embed_bits", default="8", choices=["8", "c4", "none"],
                    help="embedding table / untied head format (none: float)")
    ap.add_argument("--calib", default="wikitext", help="'wikitext' (WikiText-2 train), a .txt or a .jsonl file")
    ap.add_argument("--nsamples", type=int, default=64)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0: torch's default)")
    ap.add_argument("--min_numel", type=int, default=4096, help="smaller layers stay in float")
    args = ap.parse_args(argv)
    try:
        rules = parse_rules(args.rules)
    except ValueError as e:
        ap.error(str(e))
    if args.nsamples < 1 or args.seq < 8 or args.batch < 1:
        ap.error("--nsamples and --batch must be >= 1, --seq >= 8")
    if os.path.exists(os.path.join(args.out, "bantam_compress.json")):
        ap.error(f"{args.out} already holds a compressed model")
    from transformers import AutoTokenizer

    from ..compress.pipeline import Spec
    from ..compress.recover import recover_block
    from ..compress.store import stream_compress
    if args.threads:
        torch.set_num_threads(args.threads)
    tok = AutoTokenizer.from_pretrained(args.model)
    batches = read_calibration(tok, args.calib, args.nsamples, args.seq, args.batch, args.seed)
    spec = Spec(bits=args.bits, block=args.block, method=args.method, percdamp=args.percdamp,
                fit_cb=bool(args.fit_codebook), rank=args.rank, order=args.order,
                expert_stats=args.expert_stats, recover=args.recover, recover_lr=args.recover_lr,
                min_numel=args.min_numel, rules=rules)
    t0 = time.time()
    print(f"[quantize] {args.model} -> {args.out}: {args.bits}-bit {args.method}"
          + (f", rules {args.rules}" if rules else "")
          + f", {args.nsamples} x {args.seq} calibration tokens", flush=True)
    man = stream_compress(args.model, args.out, spec, batches,
                          embed_bits={"8": 8, "c4": "c4", "none": None}[args.embed_bits],
                          recover_fn=recover_block)
    tok.save_pretrained(args.out)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    man.update(seconds=time.time() - t0, peak_rss_gb=peak, calibration={
        "source": args.calib, "nsamples": args.nsamples, "seq": args.seq, "seed": args.seed})
    json.dump(man, open(os.path.join(args.out, "bantam_compress.json"), "w"), indent=1)
    print(f"[quantize] done in {man['seconds']:.0f}s: {man['quantized_weights'] / 1e6:.1f}M weights at "
          f"{man['bits_per_weight']:.3f} bits each, {man['bytes'] / 1e6:.1f} MB on disk, "
          f"peak RSS {peak:.2f} GiB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
