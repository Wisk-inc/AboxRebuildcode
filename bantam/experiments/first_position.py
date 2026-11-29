"""Where a quantized model's error sits along the sequence: the first position against
the others, block by block.

    python experiments/first_position.py --model HuggingFaceTB/SmolLM2-135M \\
        --out results/compress/first_position_smollm2_135m.json

Many language models write a very large vector into the residual stream of the first
position at some block and carry it to the end ("massive activations", Sun et al. 2024,
https://arxiv.org/abs/2402.17762). This script measures, on windows of WikiText-2
train text, (a) the share of each block output's squared norm that the first positions
hold in the float model, and (b) after quantizing the model with bantamtrain.compress,
the share of the squared error they hold and the relative error of the first position
and of the others. It explains two things in the logs of `bantam quantize`: the relative
error of a block's output drops abruptly at the block that writes the large vector
(the denominator grows), and `--recover_loss token` has little to gain when the first
position's error is made once and carried along.
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bantamtrain.compress import pipeline as P  # noqa: E402
from compress_eval import calib_batches, wikitext  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bits", type=int, default=3)
    ap.add_argument("--windows", type=int, default=8, help="windows the shares are measured on")
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--nsamples", type=int, default=32, help="calibration windows")
    ap.add_argument("--calib_seq", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    train = wikitext(tok, "train")
    x = torch.cat(calib_batches(train, args.windows, args.seq, 4, args.seed + 1))
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()
    with torch.no_grad():
        hs = [h.float() for h in model(input_ids=x, output_hidden_states=True).hidden_states]
    P.compress(model, calib_batches(train, args.nsamples, args.calib_seq, 4, args.seed),
               P.Spec(bits=args.bits, order="act"), log=None)
    with torch.no_grad():
        hq = [h.float() for h in model(input_ids=x, output_hidden_states=True).hidden_states]
    rows = []
    for i in range(1, len(hs) - 1):                # hidden_states[i]: the output of block i (1-based);
        sq = hs[i].pow(2).sum(-1)                  # the last entry is after the final norm: left out
        err = (hq[i] - hs[i]).pow(2).sum(-1)
        rows.append({
            "block": i,
            "median_norm": float(sq.sqrt().median()), "first_norm": float(sq[:, 0].sqrt().mean()),
            "first_share_of_norm": float(sq[:, 0].sum() / sq.sum()),
            "first_share_of_error": float(err[:, 0].sum() / err.sum()),
            "relative_error_first": float((err[:, 0] / sq[:, 0]).mean().sqrt()),
            "relative_error_others": float((err[:, 1:] / sq[:, 1:]).mean().sqrt()),
            "relative_error_global": float((err.sum() / sq.sum()).sqrt())})
        r = rows[-1]
        print(f"block {i:2d}: first position norm {r['first_norm']:9.1f} (median {r['median_norm']:7.1f}), "
              f"{100 * r['first_share_of_norm']:5.1f}% of the squared norm, "
              f"{100 * r['first_share_of_error']:5.1f}% of the squared error; relative error first "
              f"{r['relative_error_first']:.4f}, others {r['relative_error_others']:.4f}", flush=True)
    res = {"model": args.model, "bits": args.bits, "windows": args.windows, "seq": args.seq,
           "positions": int(x.numel()), "first_positions": int(x.shape[0]),
           "calibration": [args.nsamples, args.calib_seq], "seed": args.seed, "torch": torch.__version__,
           "blocks": rows}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
