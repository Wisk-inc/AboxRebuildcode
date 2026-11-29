"""Measure post-training compression on a Hugging Face causal LM: WikiText-2 perplexity
of the float model, of round-to-nearest formats and of bantamtrain.compress settings.

    python experiments/compress_eval.py --model HuggingFaceTB/SmolLM2-135M \\
        --configs fp,nf4,rtn4,gptq4,gptq3,gptq2 --out results/compress/smollm2.json

Protocol (the one of the GPTQ / AWQ papers): only the linear layers inside the decoder
blocks are quantized; embeddings and the output head stay in float. Calibration: random
windows of the WikiText-2 train split. Perplexity: the WikiText-2 test split joined with
blank lines, cut into non-overlapping windows of --seq tokens (the first --eval_windows).
Evaluation runs on the dequantized weights ("fake quantization"); --check also builds
the packed QLinear model and reports the largest logit difference against it.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bantamtrain import qweights as Q  # noqa: E402
from bantamtrain.compress import pipeline as P  # noqa: E402
from bantamtrain.compress.recover import recover_block  # noqa: E402


def wikitext(tok, split):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    return tok("\n\n".join(ds["text"]), return_tensors="pt").input_ids[0]


def calib_batches(ids, n, seq, batch, seed):
    rng = random.Random(seed)
    rows = [ids[s:s + seq] for s in (rng.randrange(0, len(ids) - seq - 1) for _ in range(n))]
    return [torch.stack(rows[i:i + batch]) for i in range(0, n, batch)]


@torch.no_grad()
def perplexity(model, ids, seq, windows, batch=4):
    nll = cnt = 0
    rows = [ids[i * seq:(i + 1) * seq] for i in range(min(windows, len(ids) // seq))]
    for i in range(0, len(rows), batch):
        x = torch.stack(rows[i:i + batch])
        logits = model(input_ids=x).logits.float()
        nll += torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                                                 x[:, 1:].reshape(-1), reduction="sum").item()
        cnt += x[:, 1:].numel()
    return math.exp(nll / cnt), nll / cnt, cnt


def legacy_rtn(model, bits, block):
    """Bantam 0.3's round-to-nearest formats (absmax scales) on the block linears."""
    bname, blocks = P.find_blocks(model)
    nbits = n = 0
    for i, blk in enumerate(blocks):
        for name, m in blk.named_modules():
            if (isinstance(m, torch.nn.Linear) or Q.is_conv1d(m)) and m.weight.numel() >= 4096:
                W = P._weight(m).float()
                b = Q._pick_block(W.shape[1], block, bits)
                q, s, pad = Q.quantize_rows(W, bits, b)
                P._set_weight(m, Q.dequantize_rows(q, s, pad, bits, b))
                nbits += (q.numel() * q.element_size() + s.numel() * s.element_size()) * 8
                n += W.numel()
    return nbits, n


CONFIGS = {  # name -> Spec kwargs (bits, method, ...)
    "rtn4": dict(bits=4, method="rtn"), "rtn3": dict(bits=3, method="rtn"), "rtn2": dict(bits=2, method="rtn"),
    "aware4": dict(bits=4, method="aware"), "aware3": dict(bits=3, method="aware"),
    "aware2": dict(bits=2, method="aware"),
    "gptq4": dict(bits=4), "gptq3": dict(bits=3), "gptq2": dict(bits=2),
    "gptq4_gauss": dict(bits=4, fit_cb=False), "gptq3_gauss": dict(bits=3, fit_cb=False),
    "gptq2_gauss": dict(bits=2, fit_cb=False),
    "gptq3_r8": dict(bits=3, rank=8), "gptq2_r8": dict(bits=2, rank=8), "gptq2_r16": dict(bits=2, rank=16),
    "gptq2_r32": dict(bits=2, rank=32),
    "gptq3_rec": dict(bits=3, recover=60), "gptq2_rec": dict(bits=2, recover=60),
    "gptq2_r16_rec": dict(bits=2, rank=16, recover=60),
    "gptq3_b64": dict(bits=3, block=64), "gptq2_b64": dict(bits=2, block=64),
    "gptq3_d10": dict(bits=3, percdamp=0.1), "gptq3_d003": dict(bits=3, percdamp=0.003),
    "gptq4_d10": dict(bits=4, percdamp=0.1),
    "gptq4_act": dict(bits=4, order="act"), "gptq3_act": dict(bits=3, order="act"),
    "gptq2_act": dict(bits=2, order="act"),
    "gptq3_rec200": dict(bits=3, recover=200), "gptq3_act_rec": dict(bits=3, order="act", recover=60),
    "gptq3_r8_rec": dict(bits=3, rank=8, recover=60),
    "gptq2_act_rec": dict(bits=2, order="act", recover=60),
    "gptq4_act_rec": dict(bits=4, order="act", recover=60),
    "gptq3_act_tok": dict(bits=3, order="act", recover=60, recover_loss="token"),
    "gptq4_act_tok": dict(bits=4, order="act", recover=60, recover_loss="token"),
    "gptq2_act_tok": dict(bits=2, order="act", recover=60, recover_loss="token"),
    "gptq3_act_tok200": dict(bits=3, order="act", recover=200, recover_loss="token"),
    "gptq3_act_rec40": dict(bits=3, order="act", recover=40),
    "gptq2_act_rec40": dict(bits=2, order="act", recover=40),
    "gptq3_act_r8": dict(bits=3, order="act", rank=8), "gptq2_act_r16": dict(bits=2, order="act", rank=16),
    "gptq2_act_r16_rec": dict(bits=2, order="act", rank=16, recover=60),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--configs", default="fp,nf4,rtn4,gptq4,gptq3,gptq2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--nsamples", type=int, default=64)
    ap.add_argument("--calib_seq", type=int, default=512)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--eval_windows", type=int, default=80)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--check", type=int, default=1)
    ap.add_argument("--rules", default="", help="regex=bits,... overrides, e.g. 'mlp=2,attn=4'")
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    test = wikitext(tok, "test")
    train = wikitext(tok, "train")
    batches = calib_batches(train, args.nsamples, args.calib_seq, args.batch, args.seed)
    res = json.load(open(args.out)) if os.path.exists(args.out) else {}
    res.setdefault("meta", {"model": args.model, "nsamples": args.nsamples, "calib_seq": args.calib_seq,
                            "seq": args.seq, "eval_windows": args.eval_windows, "seed": args.seed,
                            "torch": torch.__version__, "eval_tokens": None})
    res.setdefault("runs", {})
    rules = [(p.split("=")[0], None if p.split("=")[1] == "fp" else int(p.split("=")[1]))
             for p in args.rules.split(",") if p]
    for name in args.configs.split(","):
        key = name + ("" if not rules else "|" + args.rules)
        if key in res["runs"]:
            print(f"{key}: done, skipped", flush=True)
            continue
        t0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()
        n_total = sum(p.numel() for p in model.parameters())
        entry = {"params": n_total}
        if name == "fp":
            pass
        elif name in ("nf4", "int4", "int8"):
            bits = {"nf4": "nf4", "int4": 4, "int8": 8}[name]
            nb, n = legacy_rtn(model, bits, 128 if bits == 8 else 64)
            entry.update(bits_per_weight=nb / n, quantized_weights=n)
        else:
            spec = P.Spec(**CONFIGS[name], rules=rules)
            state = P.compress(model, batches, spec, recover_fn=recover_block)
            nb, n = P.state_bits(state)
            errs = [e["err"] for e in state.values() if e["err"] is not None]
            entry.update(bits_per_weight=nb / n, quantized_weights=n, spec=CONFIGS[name],
                         mean_layer_err=sum(errs) / max(len(errs), 1), quantize_s=time.time() - t0,
                         calib={"nsamples": args.nsamples, "seq": args.calib_seq, "seed": args.seed})
        ppl, nll, cnt = perplexity(model, test, args.seq, args.eval_windows, args.batch)
        entry.update(ppl=ppl, nll=nll, wall_s=time.time() - t0)
        res["meta"]["eval_tokens"] = cnt
        if args.check and name in CONFIGS:
            x = test[:64][None]
            a = model(input_ids=x).logits
            P.realize(model, state)
            b = model(input_ids=x).logits
            entry["packed_max_logit_diff"] = float((a - b).abs().max())
            entry["packed_bytes"] = sum(m.nbytes() for m in model.modules() if isinstance(m, Q.QBase))
        res["runs"][key] = entry
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(res, open(args.out, "w"), indent=1)
        print(f"{key}: ppl {ppl:.3f}  bits/weight {entry.get('bits_per_weight', 32):.3f}  "
              f"({entry['wall_s']:.0f}s)", flush=True)
        del model
    return 0


if __name__ == "__main__":
    sys.exit(main())
