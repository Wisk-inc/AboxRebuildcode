"""What fits on one 96 GiB GPU: `bantam fit` over several released models.

Parameter counts come from each repository's safetensors headers (no weights are
downloaded). Everything else is the arithmetic of bantamtrain.compress.plan; the speed
ranges of paged models are estimates under the assumptions named there.

    python experiments/fit_table.py --out results/compress/fit_table.json
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bantamtrain.compress import plan as P  # noqa: E402

MODELS = ["Qwen/Qwen2.5-72B-Instruct", "openai/gpt-oss-120b", "Qwen/Qwen3-235B-A22B",
          "deepseek-ai/DeepSeek-V4-Flash", "MiniMaxAI/MiniMax-M2.7", "baidu/ERNIE-4.5-300B-A47B-PT",
          "zai-org/GLM-4.6", "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16", "deepseek-ai/DeepSeek-V3",
          "zai-org/GLM-5.3", "moonshotai/Kimi-K2-Instruct", "moonshotai/Kimi-K2-Thinking",
          "deepseek-ai/DeepSeek-V4-Pro", "moonshotai/Kimi-K3"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--vram_gb", type=float, default=96.0)
    ap.add_argument("--ram_gb", type=float, default=128.0)
    args = ap.parse_args(argv)
    res = json.load(open(args.out)) if os.path.exists(args.out) else {}
    res.update(vram_gb=args.vram_gb, ram_gb=args.ram_gb)
    res.setdefault("models", {})
    for name in args.models.split(","):
        if name not in res["models"]:
            cache = os.path.join(os.path.dirname(os.path.abspath(args.out)),
                                 "describe_" + name.split("/")[-1].lower().replace("-", "_") + ".json")
            try:
                desc = json.load(open(cache)) if os.path.exists(cache) else P.describe(name)
            except Exception as e:                    # noqa: BLE001 - gated or missing repositories
                print(f"{name}: skipped ({type(e).__name__}: {str(e)[:100]})", flush=True)
                continue
            json.dump(desc, open(cache, "w"), indent=1)
            res["models"][name] = {"describe": desc}
        desc = res["models"][name]["describe"]
        kw = dict(vram_gb=args.vram_gb, ram_gb=args.ram_gb)
        budget = args.vram_gb - 6.0
        whole = 8 * budget * P.GIB / (desc["trunk_params"] + desc["routed_params"])
        plans = {}
        if desc["routed_params"]:
            for tb, eb in ((4.125, 4.125), (4.125, 3.125), (4.125, 2.125)):
                plans[f"trunk{tb}_experts{eb}"] = P.plan(desc, trunk_bits=tb, expert_bits=eb, **kw)
        else:
            for b in (4.125, 3.125, 2.125):
                plans[f"bits{b}"] = P.plan(desc, bits=b, **kw)
        sg = P.suggest(desc, args.vram_gb, args.ram_gb)
        res["models"][name].update(bits_per_weight_to_fit_whole=whole, plans=plans,
                                   suggestion={k: v for k, v in sg.items() if k != "plan"})
        json.dump(res, open(args.out, "w"), indent=1)
        fits = [k for k, p in plans.items() if p["fits"]]
        print(f"{name}: {desc['params'] / 1e9:,.1f}B params ({desc['active_params'] / 1e9:,.1f}B per token), "
              f"whole model fits at <= {whole:.2f} bits/weight; fits entirely: {fits or 'none'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
