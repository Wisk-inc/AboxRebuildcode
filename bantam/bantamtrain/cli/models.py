"""bantam models: choose a model for your machine.

    bantam models                                 # every catalog model on a 96 GiB GPU
    bantam models --vram_gb 24 --ram_gb 64 --family qwen
    bantam models --add some-org/some-model --vram_gb 96
    bantam models --json

Catalog models can be named without their organization in `bantam fit`, `quantize`,
`eval`, `chat` and `finetune`: `bantam fit --model deepseek-v3`,
`bantam quantize --model qwen3-8b --out q`. The last three load a model whole: given a
catalog model larger than this machine's memory they say so before downloading
anything and print the `bantam quantize` command to run first.

Lists released models with their exact parameter counts (from checkpoint headers), the
format they are released in, what one 96 GiB GPU (or yours) can do with each (fit whole
at 8, 4, 3 or 2 bits per weight, or page the routed experts of a mixture-of-experts
model), and how Bantam supports it. "full" models go through `bantam quantize`, then
`bantam chat` / `bantam finetune` on the result; "plan only" models can be counted and
planned (`bantam fit`) but not run. Paged speeds are estimates between two stated
assumptions (see `bantam fit --help`), and nothing here was measured on these models.
"""
import argparse
import json
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bantam models", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vram_gb", type=float, default=96.0)
    ap.add_argument("--ram_gb", type=float, default=64.0)
    ap.add_argument("--bits", type=float, default=3.125, help="expert width for the paged estimate")
    ap.add_argument("--family", default="", help="only models whose id contains this text")
    ap.add_argument("--add", default="", help="comma-separated hub ids to count now and include")
    ap.add_argument("--only", default="", choices=["", "full", "fits"], help="filter the table")
    ap.add_argument("--resolve", default="", help="print the hub id of a short name (deepseek-v3) and exit")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    from ..compress import catalog as C
    entries = C.load()
    if args.resolve:
        print(C.resolve(args.resolve, quiet=True))
        return 0
    known = {e["id"] for e in entries}
    for repo in [r for r in args.add.split(",") if r]:
        if repo in known:
            continue
        try:
            entries.append(C.entry(repo))
        except Exception as e:                      # noqa: BLE001 - network / repository errors
            print(f"bantam models: error: could not read {repo}: {e}", file=sys.stderr)
            return 2
    rs = C.rows(entries, args.vram_gb, args.ram_gb, args.bits, args.family)
    if args.only == "full":
        rs = [r for r in rs if r["support"] == "full"]
    elif args.only == "fits":
        rs = [r for r in rs if r.get("fits_at")]
    if args.json:
        print(json.dumps(rs, indent=1))
        return 0
    print(f"GPU {args.vram_gb:g} GiB (6 kept for KV cache and activations), RAM {args.ram_gb:g} GiB\n")
    print(C.format_rows(rs, args.bits))
    print("\nNext: bantam fit --model ID (details) | bantam quantize --model ID --out DIR --bits N | "
          "bantam chat --model DIR | bantam finetune --model DIR ...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
