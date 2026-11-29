"""Build bantamtrain/compress/catalog.json: count a list of hub models from their headers.

    python experiments/build_catalog.py            # resumes: models already counted are kept
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bantamtrain.compress import catalog as C  # noqa: E402

MODELS = """
deepseek-ai/DeepSeek-V4-Pro deepseek-ai/DeepSeek-V4-Flash deepseek-ai/DeepSeek-V3.2 deepseek-ai/DeepSeek-V3
deepseek-ai/DeepSeek-R1 deepseek-ai/DeepSeek-R1-Distill-Qwen-32B deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
moonshotai/Kimi-K3 moonshotai/Kimi-K2-Instruct moonshotai/Kimi-K2-Thinking
moonshotai/Kimi-Linear-48B-A3B-Instruct moonshotai/Moonlight-16B-A3B-Instruct
Qwen/Qwen3-235B-A22B Qwen/Qwen3-Coder-30B-A3B-Instruct Qwen/Qwen3-30B-A3B Qwen/Qwen3-32B Qwen/Qwen3-14B Qwen/Qwen3-8B
Qwen/Qwen3-Next-80B-A3B-Instruct Qwen/Qwen2.5-72B-Instruct Qwen/Qwen2.5-1.5B Qwen/Qwen2.5-0.5B
openai/gpt-oss-120b openai/gpt-oss-20b
zai-org/GLM-5.3 zai-org/GLM-4.6 zai-org/GLM-4.5 zai-org/GLM-4.5-Air
nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16
MiniMaxAI/MiniMax-M2.7 MiniMaxAI/MiniMax-M2 tencent/Hunyuan-A13B-Instruct baidu/ERNIE-4.5-300B-A47B-PT
ibm-granite/granite-4.2-30b ibm-granite/granite-3.1-1b-a400m-base ibm-granite/granite-3.1-3b-a800m-base
microsoft/phi-4 microsoft/Phi-4-mini-instruct microsoft/Phi-3.5-MoE-instruct
allenai/OLMoE-1B-7B-0924 allenai/Olmo-3-1125-32B
HuggingFaceTB/SmolLM3-3B HuggingFaceTB/SmolLM2-1.7B HuggingFaceTB/SmolLM2-135M
meta-llama/Llama-3.3-70B-Instruct unsloth/Llama-3.3-70B-Instruct
mistralai/Mistral-7B-Instruct-v0.2 mistralai/Mixtral-8x7B-Instruct-v0.1 mistralai/Mistral-Large-Instruct-2411
google/gemma-3-27b-it unsloth/gemma-3-27b-it unsloth/gemma-2-9b-it
LGAI-EXAONE/EXAONE-4.0-32B upstage/solar-pro-preview-instruct
""".split()


def main():
    have = {e["id"]: e for e in (C.load() if os.path.exists(C.PATH) else [])}
    seed = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "compress")
    for repo in MODELS:
        if repo in have and ("describe" in have[repo] or have[repo].get("gated")):
            continue
        try:
            have[repo] = C.entry(repo)
        except Exception as e:                      # noqa: BLE001
            print(f"{repo}: skipped ({type(e).__name__}: {str(e)[:120]})", flush=True)
            continue
        d, c = have[repo].get("describe"), have[repo].get("check")
        print(repo, "gated" if not d else f"{d['params'] / 1e9:,.1f}B ({d['active_params'] / 1e9:,.1f}B per token) "
              f"{have[repo]['model_type']} {have[repo]['format']} -> {C.support(have[repo])}"
              + (f" check: {c}" if c and not c.get("ok") else ""), flush=True)
        json.dump([have[m] for m in MODELS if m in have], open(C.PATH, "w"), indent=1)
    del seed
    return 0


if __name__ == "__main__":
    sys.exit(main())
