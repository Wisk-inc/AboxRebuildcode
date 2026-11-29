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
--check 1 adds a dry run of the loader on the same headers: whether `bantam quantize`
would find a stored tensor for every parameter of the architecture.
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
    ap.add_argument("--check", type=int, default=0,
                    help="1: also dry-run Bantam's loader on the headers: is every parameter of the "
                         "architecture covered by a stored tensor (no weights are downloaded)")
    ap.add_argument("--describe_out", default="", help="save the parameter counts here (reusable as --model)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    from ..compress import plan as P
    from ..compress.catalog import resolve
    args.model = resolve(args.model)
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
    check = None
    if args.check and not os.path.isfile(args.model):
        from ..compress.store import check_source
        try:
            check = check_source(args.model)
            desc = P.refine(desc, check)            # the architecture's own trunk / experts split
            if args.describe_out:
                json.dump(desc, open(args.describe_out, "w"), indent=1)
        except Exception as e:                      # noqa: BLE001 - no class for it, remote code, ...
            check = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
    kw = dict(vram_gb=args.vram_gb, ram_gb=args.ram_gb, trunk_bits=args.trunk_bits,
              disk_bits=args.disk_bits, reserve_gb=args.reserve_gb, nvme_gbps=args.nvme_gbps,
              ram_to_gpu_gbps=args.ram_to_gpu_gbps, hit_rate=args.hit_rate, bits=args.bits)
    widths = [args.expert_bits] + ([3.125, 2.125] if args.sweep and desc["routed_params"] else [])
    plans = [P.plan(desc, expert_bits=b, **kw) for b in dict.fromkeys(widths)]
    if args.json:
        sg = P.suggest(desc, args.vram_gb, args.ram_gb, args.reserve_gb)
        print(json.dumps({"describe": desc, "plans": plans, "suggestion": sg,
                          **({"check": check} if check else {})}, indent=1))
        return 0
    stored = desc["stored_bytes"] / P.GIB
    print(f"{desc['name']}: {desc['tensors']:,} tensors, {stored:,.1f} GiB as released"
          + (f" (routed experts stored at {desc['routed_stored_bits']:.2f} bits/weight)"
             if desc.get("routed_stored_bits") else ""))
    for p in plans:
        print()
        print(P.format_plan(p))
    print()
    mt = desc.get("model_type")
    runnable = True
    if mt:                                          # a hub model or a directory with a config
        from ..compress.catalog import _native
        from ..compress.store import ALIASES
        runnable = _native(mt, ALIASES) or os.path.exists(os.path.join(args.model, "bantam_compress.json"))
    print(P.format_suggestion(P.suggest(desc, args.vram_gb, args.ram_gb, args.reserve_gb,
                                        nvme_gbps=args.nvme_gbps, ram_to_gpu_gbps=args.ram_to_gpu_gbps), runnable))
    if check is not None:
        print()
        print(format_check(check))
    return 0


def format_check(c):
    if c.get("error"):
        return f"loader check: not possible ({c['error']})"
    lines = [f"loader check ({c['model_class']}, {c['blocks']} blocks): "
             + (f"OK, all {c['parameters']:,} parameters are covered by the checkpoint's {c['tensors']:,} tensors"
                if c["ok"] else f"FAILED: {len(c['missing'])} parameters have no stored tensor, "
                                f"{len(c['mismatched'])} have one of another size")]
    for name in c["missing"][:4]:
        lines.append(f"  missing: {name}")
    for name, want, have in c["mismatched"][:4]:
        lines.append(f"  {name}: the architecture has {want:,} weights, the checkpoint {have:,}")
    if c["unused"]:
        lines.append(f"  {len(c['unused']):,} stored tensors ({c['unused_params']:,} weights) have no place in the "
                     f"architecture and are ignored, e.g. {c['unused'][0]}")
    if c["experts"]:
        lines.append(f"  {c['experts']:,} routed experts in {c['expert_modules']} layers; reading them one at a "
                     f"time (--lazy_experts): {'possible' if c['lazy'] else 'not possible with this layout'}")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
