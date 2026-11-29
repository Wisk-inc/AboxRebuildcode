"""bantam fit: what a model needs on one GPU, from its checkpoint headers alone.

    bantam fit --model moonshotai/Kimi-K3 --vram_gb 96 --ram_gb 128 --sweep
    bantam fit --model meta-llama/Llama-3.3-70B-Instruct --bits 4.125
    bantam fit --model DIR --expert_bits 2.125 --trunk_bits 4.125 --hit_rate 0.6

Parameters are counted exactly from the safetensors headers (hub models are not
downloaded: a few small range requests per shard). For a mixture-of-experts model the
routed experts are separated from the trunk that every token uses, and the plan says
what fits in VRAM, how much of the experts a GPU and RAM cache can hold, and how fast
paging alone would let the model run. The speed lines are estimates under a stated
assumption about expert popularity; pass --hit_rate when you have measured one.
Sizes are GiB (enter a 96 GB card as 96). See docs/METHOD.md, "Compressing large models".
"""
import argparse
import json
import os
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bantam fit", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="hub id, local directory, or a saved --describe_out file")
    ap.add_argument("--vram_gb", type=float, default=96.0)
    ap.add_argument("--ram_gb", type=float, default=64.0)
    ap.add_argument("--bits", type=float, default=None, help="one width for the whole model")
    ap.add_argument("--trunk_bits", type=float, default=4.25, help="bits/weight of everything but routed experts")
    ap.add_argument("--expert_bits", type=float, default=4.25, help="bits/weight of the routed experts in memory")
    ap.add_argument("--disk_bits", type=float, default=None, help="bits/weight of the experts on disk")
    ap.add_argument("--reserve_gb", type=float, default=6.0, help="VRAM kept for KV cache, activations, CUDA")
    ap.add_argument("--nvme_gbps", type=float, default=7.0, help="disk read speed, GiB/s")
    ap.add_argument("--ram_to_gpu_gbps", type=float, default=20.0, help="host-to-GPU copy speed, GiB/s")
    ap.add_argument("--hit_rate", type=float, default=None, help="measured share of expert uses found on the GPU")
    ap.add_argument("--sweep", action="store_true", help="also plan the experts at 3.125 and 2.125 bits")
    ap.add_argument("--describe_out", default="", help="save the parameter counts here (reusable as --model)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    from ..compress import plan as P
    if os.path.isfile(args.model):
        desc = json.load(open(args.model))
    else:
        try:
            desc = P.describe(args.model)
        except Exception as e:                      # noqa: BLE001 - network / repository errors
            print(f"bantam fit: error: could not read {args.model}: {e}", file=sys.stderr)
            return 2
    if args.describe_out:
        json.dump(desc, open(args.describe_out, "w"), indent=1)
    kw = dict(vram_gb=args.vram_gb, ram_gb=args.ram_gb, trunk_bits=args.trunk_bits,
              disk_bits=args.disk_bits, reserve_gb=args.reserve_gb, nvme_gbps=args.nvme_gbps,
              ram_to_gpu_gbps=args.ram_to_gpu_gbps, hit_rate=args.hit_rate, bits=args.bits)
    widths = [args.expert_bits] + ([3.125, 2.125] if args.sweep and desc["routed_params"] else [])
    plans = [P.plan(desc, expert_bits=b, **kw) for b in dict.fromkeys(widths)]
    if args.json:
        print(json.dumps({"describe": desc, "plans": plans}, indent=1))
        return 0
    stored = desc["stored_bytes"] / P.GIB
    print(f"{desc['name']}: {desc['tensors']:,} tensors, {stored:,.1f} GiB as released"
          + (f" (routed experts stored at {desc['routed_stored_bits']:.2f} bits/weight)"
             if desc.get("routed_stored_bits") else ""))
    for p in plans:
        print()
        print(P.format_plan(p))
    return 0


if __name__ == "__main__":
    sys.exit(main())
