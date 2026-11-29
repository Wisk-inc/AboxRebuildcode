"""bantam eval: perplexity of Hugging Face causal LMs on held-out text.

    bantam eval --model Qwen/Qwen2.5-0.5B                    # the float model
    bantam eval --model Qwen/Qwen2.5-0.5B --quant nf4        # quantized on load
    bantam eval --model q3                                   # a `bantam quantize` directory
    bantam eval --model q4 q3 q2 --data my.txt               # compare several, one table
    bantam eval --model moe_q4 --expert_budget_gb 2          # with expert paging

Each model is scored the same way: the text is tokenized as one stream and cut into
non-overlapping windows of --seq tokens (the first --windows of them); the loss is the
mean next-token cross-entropy over every position but the first of each window, and the
perplexity its exponential. --data: 'wikitext' (the WikiText-2 test split, the protocol
of the GPTQ / AWQ papers), a .txt file, or a .jsonl file with a "text" field. The table
also gives the bytes the weights take in memory, so sizes and quality are side by side.
"""
import argparse
import json
import math
import sys
import time

import torch


def read_text(source, split="test"):
    if source == "wikitext":
        from datasets import load_dataset
        return "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)["text"])
    if source.endswith(".jsonl"):
        rows = [json.loads(line) for line in open(source) if line.strip()]
        return "\n\n".join(str(r.get("text") or " ".join(str(v) for v in r.values())) for r in rows)
    return open(source, encoding="utf-8").read()


@torch.no_grad()
def perplexity(model, ids, seq, windows, batch=4, device=None):
    """(perplexity, nats per token, tokens scored) over the first `windows` windows."""
    rows = [ids[i * seq:(i + 1) * seq] for i in range(min(windows, len(ids) // seq))]
    if not rows:
        raise ValueError(f"the text has {len(ids)} tokens: fewer than one window of {seq}")
    nll = cnt = 0
    for i in range(0, len(rows), batch):
        x = torch.stack(rows[i:i + batch])
        x = x if device is None else x.to(device)
        logits = model(input_ids=x).logits.float()
        nll += torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                                                 x[:, 1:].reshape(-1), reduction="sum").item()
        cnt += x[:, 1:].numel()
    return math.exp(nll / cnt), nll / cnt, cnt


def evaluate(name, args):
    from ..qweights import model_bytes
    from .chat import load_model, load_tokenizer
    one = argparse.Namespace(**{**vars(args), "model": name})
    tok = load_tokenizer(name, args.adapter)
    t0 = time.time()
    model = load_model(one)
    loaded = time.time() - t0
    ids = tok(read_text(args.data, args.split), return_tensors="pt").input_ids[0]
    dev = next((p.device for p in model.parameters() if not p.is_meta), torch.device("cpu"))
    t0 = time.time()
    ppl, nats, n = perplexity(model, ids, args.seq, args.windows, args.batch, dev)
    dt = time.time() - t0
    man = getattr(model, "compress_manifest", None)
    row = {"model": name, "perplexity": ppl, "nats_per_token": nats, "tokens": n, "seq": args.seq,
           "seconds": dt, "tokens_per_s": n / max(dt, 1e-9), "load_seconds": loaded,
           "weight_bytes": model_bytes(model),
           "format": (f"{man['bits_per_weight']:.3f} bits/weight" if man else
                      {"0": "float", None: "float"}.get(args.quant, f"--quant {args.quant}"))}
    pager = getattr(model, "expert_pager", None)
    if pager is not None:
        row["paging"] = pager.summary()
    return row


def main(argv=None):
    from .chat import EMBED_QUANTS, QUANTS
    ap = argparse.ArgumentParser(prog="bantam eval", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, nargs="+",
                    help="one or more HF model ids, local model dirs or `bantam quantize` directories")
    ap.add_argument("--data", default="wikitext", help="'wikitext' (WikiText-2), a .txt or a .jsonl file")
    ap.add_argument("--split", default="test", help="split of --data wikitext")
    ap.add_argument("--seq", type=int, default=512, help="window length in tokens")
    ap.add_argument("--windows", type=int, default=40, help="number of windows scored")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--adapter", default="", help="a fine-tuned adapter to attach (as in bantam chat)")
    ap.add_argument("--quant", default=None, choices=QUANTS, help="quantize a float model on load")
    ap.add_argument("--embed_quant", default=None, choices=EMBED_QUANTS)
    ap.add_argument("--expert_budget_gb", type=float, default=None,
                    help="compressed MoE directories: page the routed experts within this many GiB")
    ap.add_argument("--cache_bias", type=float, default=0.0,
                    help="with --expert_budget_gb: prefer experts already in memory (changes the outputs)")
    ap.add_argument("--dense_cache", type=int, default=-1,
                    help="keep dequantized copies of compressed layers (default: on a CPU)")
    ap.add_argument("--lora_alpha", type=float, default=None)
    ap.add_argument("--rslora", type=int, default=-1)
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp32", "bf16"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0: torch's default)")
    ap.add_argument("--json", default="", help="also write the rows to this file")
    args = ap.parse_args(argv)
    if args.seq < 2 or args.windows < 1 or args.batch < 1:
        ap.error("--seq must be >= 2, --windows and --batch >= 1")
    if args.threads:
        torch.set_num_threads(args.threads)
    from ..compress.catalog import resolve
    rows = []
    for name in map(resolve, args.model):
        try:
            rows.append(evaluate(name, args))
        except ValueError as e:
            ap.error(str(e))
        r = rows[-1]
        print(f"[eval] {name}: perplexity {r['perplexity']:.3f} ({r['nats_per_token']:.4f} nats/token over "
              f"{r['tokens']:,} tokens), {r['format']}, weights {r['weight_bytes'] / 2 ** 20:,.1f} MiB, "
              f"{r['tokens_per_s']:,.0f} tokens/s"
              + (f", expert hit rate {100 * r['paging']['hit_rate']:.0f}%" if "paging" in r else ""), flush=True)
    if len(rows) > 1:
        w = max(len(r["model"]) for r in rows)
        print(f"\n{'model':{w}s}  {'format':>18s}  {'weights':>11s}  {'perplexity':>10s}  {'vs first':>8s}")
        for r in rows:
            print(f"{r['model']:{w}s}  {r['format']:>18s}  {r['weight_bytes'] / 2 ** 20:>7,.1f} MiB  "
                  f"{r['perplexity']:>10.3f}  {r['perplexity'] / rows[0]['perplexity']:>7.3f}x")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"data": args.data, "split": args.split, "seq": args.seq, "windows": args.windows,
                       "rows": rows}, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
