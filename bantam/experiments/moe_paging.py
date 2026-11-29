"""Expert paging on a real mixture-of-experts model.

Quantizes a small MoE (default ibm-granite/granite-3.1-1b-a400m-base: 24 layers x 32
experts, 8 per token) with `bantam quantize`'s pipeline, then decodes text one token at
a time while only part of the routed experts may be in memory, and measures what the
planner can only assume: how often a token's experts are already resident (the hit
rate), how many bytes are read per token, and what the output loses when the router is
allowed to prefer resident experts (--cache_bias).

    python experiments/moe_paging.py --out results/compress/moe_paging.json

Scoring is teacher-forced and incremental (KV cache), so the pager sees exactly the
access pattern of generation. Perplexities are over the same tokens for every setting.
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bantamtrain.compress.pipeline import Spec  # noqa: E402
from bantamtrain.compress.store import is_compressed, load_compressed, stream_compress  # noqa: E402


def wikitext(tok, split):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    return tok("\n\n".join(ds["text"]), return_tensors="pt").input_ids[0]


@torch.no_grad()
def stream_nll(model, ids):
    """Sum of next-token NLL feeding ids (T,) one token at a time with the KV cache."""
    past, nll = None, 0.0
    for t in range(len(ids) - 1):
        out = model(input_ids=ids[t:t + 1][None], past_key_values=past, use_cache=True)
        past = out.past_key_values
        nll -= float(torch.log_softmax(out.logits[0, -1].float(), -1)[ids[t + 1]])
    return nll


@torch.no_grad()
def batch_nll(model, rows):
    nll = cnt = 0
    for x in rows:
        lg = model(input_ids=x[None]).logits[0].float()
        nll += float(torch.nn.functional.cross_entropy(lg[:-1], x[1:], reduction="sum"))
        cnt += len(x) - 1
    return nll, cnt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="ibm-granite/granite-3.1-1b-a400m-base")
    ap.add_argument("--dir", default="", help="compressed directory (made if missing)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--expert_bits", type=int, default=0, help="routed experts' width (0: --bits)")
    ap.add_argument("--nsamples", type=int, default=16)
    ap.add_argument("--calib_seq", type=int, default=256)
    ap.add_argument("--passages", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=128, help="tokens per passage (incremental decoding)")
    ap.add_argument("--fractions", default="1.0,0.5,0.25,0.125")
    ap.add_argument("--biases", default="0,0.5,1,2")
    ap.add_argument("--bias_fraction", type=float, default=0.25, help="cache size for the --biases runs")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--float_ref", type=int, default=1)
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from compress_eval import calib_batches
    tok = AutoTokenizer.from_pretrained(args.model)
    test = wikitext(tok, "test")
    rows = [test[i * args.tokens:(i + 1) * args.tokens] for i in range(args.passages)]
    res = json.load(open(args.out)) if os.path.exists(args.out) else {}
    res.update(model=args.model, passages=args.passages, tokens=args.tokens, torch=torch.__version__)
    res.setdefault("runs", {})

    def save():
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(res, open(args.out, "w"), indent=1)

    cdir = args.dir or os.path.splitext(args.out)[0] + "_model"
    if not is_compressed(cdir):
        train = wikitext(tok, "train")
        batches = calib_batches(train, args.nsamples, args.calib_seq, 4, 0)
        rules = [(r"\.experts", args.expert_bits)] if args.expert_bits else []
        t0 = time.time()
        man = stream_compress(args.model, cdir, Spec(bits=args.bits, rules=rules, order="act"), batches,
                              embed_bits=8)
        res["quantize"] = {"seconds": time.time() - t0, "bits_per_weight": man["bits_per_weight"],
                           "bytes": man["bytes"], "bits": args.bits, "expert_bits": args.expert_bits or args.bits}
        save()
    if args.float_ref and "float" not in res["runs"]:
        fm = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()
        nll, cnt = batch_nll(fm, rows)
        res["runs"]["float"] = {"ppl": math.exp(nll / cnt), "tokens": cnt}
        del fm
        save()
        print("float:", res["runs"]["float"], flush=True)
    full = load_compressed(cdir, dense="trunk")
    expert_bytes = sum(ex.nbytes() for m in full.modules() if hasattr(m, "items") and hasattr(m, "pager")
                       for ex in m.items)
    n_experts = sum(len(m.items) for m in full.modules() if hasattr(m, "items") and hasattr(m, "pager"))
    res["expert_bytes"], res["experts"] = expert_bytes, n_experts
    if "resident_batch" not in res["runs"]:
        nll, cnt = batch_nll(full, rows)
        res["runs"]["resident_batch"] = {"ppl": math.exp(nll / cnt), "tokens": cnt}
        save()
        print("quantized, all resident:", res["runs"]["resident_batch"], flush=True)
    del full

    def run(key, frac, bias):
        if key in res["runs"]:
            return
        m = load_compressed(cdir, expert_budget=int(frac * expert_bytes), cache_bias=bias, dense="all")
        t0 = time.time()
        nll = sum(stream_nll(m, r) for r in rows)
        cnt = sum(len(r) - 1 for r in rows)
        st = m.expert_pager.summary()
        res["runs"][key] = {"cache_fraction": frac, "cache_bias": bias, "ppl": math.exp(nll / cnt),
                            "tokens": cnt, "hit_rate": st["hit_rate"], "misses": st.get("misses", 0),
                            "touches": st["touches"], "evictions": st.get("evictions", 0),
                            "bytes_read_per_token": st.get("bytes_read", 0) / cnt,
                            "expert_uses_per_token": st["touches"] / cnt, "seconds": time.time() - t0}
        save()
        r = res["runs"][key]
        print(f"{key}: ppl {r['ppl']:.3f} hit rate {r['hit_rate']:.3f} "
              f"{r['bytes_read_per_token'] / 1e6:.2f} MB read/token ({r['seconds']:.0f}s)", flush=True)

    for f in [float(x) for x in args.fractions.split(",")]:
        run(f"cache_{f:g}", f, 0.0)
    for b in [float(x) for x in args.biases.split(",")]:
        if b > 0:
            run(f"cache_{args.bias_fraction:g}_bias_{b:g}", args.bias_fraction, b)
    return 0


if __name__ == "__main__":
    sys.exit(main())
