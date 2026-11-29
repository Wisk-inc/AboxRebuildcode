"""A catalog of released models, and what Bantam can do with each on a given machine.

    bantam models --vram_gb 96 --ram_gb 128                 # the whole list, planned
    bantam models --family deepseek --bits 3
    bantam models --add some-org/some-model                 # count a repository now

catalog.json (shipped with the package) holds, per model, the parameter counts taken
from its safetensors headers by compress.plan.describe, its transformers model_type and
the format its weights are released in. `rows` turns that into a table for a machine:
whether the model fits in VRAM and at how many bits, whether its routed experts would be
paged, and how Bantam supports it:

    full        the architecture is one of transformers' own classes (or an alias of one,
                store.ALIASES) and the weight format is one Bantam reads (float,
                block-scaled FP8 with float or E8M0 scales, MXFP4 / FP4): bantam quantize,
                chat, eval and finetune apply. "tested family" marks families with a
                tiny-model test of the whole path; "checkpoint checked" means the released
                checkpoint's headers were matched against the class, tensor by tensor
                (store.check_source), without downloading it.
    plan only   custom (remote-code) architecture or a weight format Bantam does not
                read yet: bantam fit / models count and plan it, nothing more.

Nothing in the table has been run on these models; the sizes are exact, the rest is the
arithmetic of compress.plan.
"""
import json
import os

from . import plan as P

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "catalog.json")
# model families with a tiny-model test of quantize -> load -> generate -> page -> LoRA
# (tests/test_compress_families.py: the explicit FAMILIES, the generic SWEEP and SPECIAL)
TESTED = set("""
afmoe apertus apertus1p5_text arcee aria_text axk1 axk2 beam biogpt bitnet bloom cohere cohere2
cohere2_moe cwm deepseek_v2 deepseek_v3 deepseek_v32 deepseek_v4 diffllama doge dory dots1 ernie4_5
ernie4_5_moe exaone exaone4 exaone_moe falcon falcon_h1 falcon_mamba flex_olmo flint gemma gemma2
gemma3_text glm glm4 glm4_moe glm4_moe_lite glm_moe_dsa gpt2 gpt_neox gpt_neox_japanese gpt_oss
granite granite_swa granitemoe granitemoe_swa granitemoehybrid granitemoeshared helium
hunyuan_v1_dense hunyuan_v1_moe hy_v3 hyperclovax inkling_text internlm3 iquestcoder jais2 jamba
kimi_linear kolibri1 laguna lara_mini lfm2 lfm2_moe llama llama4_text mamba mellum
mimo_v2_flash minicpm3 minimax minimax_m2 minimax_m3_vl_text ministral ministral3 mistral mixtral
modernbert-decoder nanochat nemotron nemotron_h olmo2 olmo3 olmoe opt persimmon phi phi3 phimoe
qwen2 qwen2_moe qwen3 qwen3_5_moe_text qwen3_5_text qwen3_moe qwen3_next recurrent_gemma rwkv
sarvam_mla sarvam_moe seed_oss smollm3 solar_open stablelm starcoder2 vaultgemma youtu
""".split())
READABLE = {"float", "fp8-block", "fp8+fp4", "mxfp4", "pack-quantized", "int-quantized"}


def load():
    with open(PATH) as f:
        return json.load(f)


def resolve(name, quiet=False):
    """A short name of a catalog model -> its hub id: `deepseek-v3`, `kimi-k2-thinking`,
    `qwen3-235b-a22b` (the part after the organization, any case; or a fragment that
    only one catalog id contains). Local paths and `org/name` ids are returned as given."""
    if not isinstance(name, str) or "/" in name or os.path.exists(name):
        return name
    try:
        ids = [e["id"] for e in load()]
    except (OSError, ValueError):
        return name
    low = name.lower()
    hits = [i for i in ids if i.split("/")[-1].lower() == low] or [i for i in ids if low in i.lower()]
    if len(hits) == 1:
        if not quiet:
            import sys
            print(f"[models] {name} -> {hits[0]}", file=sys.stderr, flush=True)
        return hits[0]
    if len(hits) > 1:
        raise SystemExit(f"bantam: error: '{name}' matches several catalog models: {', '.join(hits[:6])}")
    return name


def weight_format(config, desc):
    """How the weights are stored, from config.quantization_config and the stored bits."""
    text = config.get("text_config", config)
    qc = text.get("quantization_config") or config.get("quantization_config") or {}
    fmt = str(qc.get("format") or qc.get("quant_method") or "").lower()
    if "mxfp4" in fmt:
        return "mxfp4"
    if "nvfp4" in fmt:
        return "nvfp4"
    if fmt == "fp8" and qc.get("weight_block_size"):
        # DeepSeek-V4: FP8 trunk, routed experts as packed FP4 (config.expert_dtype)
        return "fp8+fp4" if str(text.get("expert_dtype", "")).lower() == "fp4" else "fp8-block"
    if fmt:
        return fmt
    bits = desc.get("routed_stored_bits") or desc.get("trunk_stored_bits") or 16
    return "mxfp4" if 4.0 < bits < 4.5 else "float"


def entry(repo, token=None, check=True):
    """Count one hub repository (header reads only) and describe how it is supported.
    check: also dry-run Bantam's loader against the headers (store.check_source) when the
    architecture is one transformers has a class for: "full" support then means every
    parameter of that class is covered by the checkpoint's tensors."""
    from huggingface_hub import HfApi, hf_hub_download
    from .remote import RemoteCheckpoint
    from .store import ALIASES, check_source
    info = HfApi().model_info(repo, token=token)
    if info.gated and token is None:
        return {"id": repo, "gated": True}
    config = json.load(open(hf_hub_download(repo, "config.json", token=token)))
    ck = RemoteCheckpoint(repo, token=token)
    desc = P.describe(repo, token=token, ck=ck)
    text = config.get("text_config", config)
    e = {"id": repo, "gated": bool(info.gated), "model_type": config.get("model_type"),
         "text_model_type": text.get("model_type"), "remote_code": bool(config.get("auto_map")),
         "format": weight_format(config, desc), "describe": desc}
    if check and _native(e["model_type"], ALIASES):
        try:
            r = check_source(repo, ck=ck, token=token)
            e["describe"] = desc = P.refine(desc, r)
            e["check"] = {"ok": r["ok"], "parameters": r["parameters"], "missing": len(r["missing"]),
                          "mismatched": len(r["mismatched"]), "unused_tensors": len(r["unused"]),
                          "unused_params": r["unused_params"], "blocks": r["blocks"], "experts": r["experts"],
                          "lazy": r["lazy"], "model_class": r["model_class"],
                          "examples": [str(x) for x in (r["missing"] + r["mismatched"])[:3]]}
        except Exception as err:                    # noqa: BLE001 - recorded, shown by `bantam models`
            e["check"] = {"ok": False, "error": f"{type(err).__name__}: {str(err)[:200]}"}
    return e


def _native(model_type, aliases):
    try:
        from transformers import CONFIG_MAPPING
    except Exception:                               # noqa: BLE001 - transformers missing
        return False
    return model_type in CONFIG_MAPPING or model_type in aliases


def support(e):
    """("full" | "plan only", reason) with the installed transformers."""
    from .store import ALIASES
    if "describe" not in e:
        return "plan only", "gated: count it with a token"
    try:
        import transformers  # noqa: F401
    except Exception:                               # noqa: BLE001 - transformers missing
        return "plan only", "transformers is not installed"
    mt = e.get("model_type")
    if not _native(mt, ALIASES):
        return "plan only", f"custom architecture ({mt})"
    if e.get("format") not in READABLE:
        return "plan only", f"weights stored as {e.get('format')}"
    c = e.get("check")
    if c is not None and not c.get("ok"):
        why = c.get("error") or f"{c.get('missing', 0)} parameters without a stored tensor, " \
                                f"{c.get('mismatched', 0)} of another size"
        return "plan only", f"checkpoint does not load into {c.get('model_class', 'the class')}: {why}"[:110]
    family = ALIASES.get(mt, mt)
    why = ("tested family" if family in TESTED else "native class") + (f" (as {family})" if family != mt else "")
    return "full", why + (", checkpoint checked" if c else "")


def rows(entries, vram_gb=96.0, ram_gb=64.0, bits=3.125, family=""):
    """One summary dict per catalog entry for this machine. `bits`: the expert width of
    the paged estimate when a model does not fit whole."""
    out = []
    for e in entries:
        if family and family.lower() not in e["id"].lower():
            continue
        level, why = support(e)
        r = {"id": e["id"], "support": level, "why": why}
        d = e.get("describe")
        if d:
            budget = vram_gb - 6.0
            sg = P.suggest(d, vram_gb, ram_gb)
            r.update(params=d["params"], active=d["active_params"], moe=bool(d["routed_params"]),
                     format=e.get("format"), kind=sg["kind"], trunk_bits=sg["trunk_bits"],
                     expert_bits=sg["expert_bits"], how=sg["how"],
                     max_bits=8 * budget * P.GIB / max(d["trunk_params"] + d["routed_params"], 1))
            r["fits_at"] = sg["expert_bits"] if sg["kind"] == "whole" else None
            if sg["kind"] == "paged":
                p = sg["plan"] if bits == 3.125 else P.plan(d, vram_gb=vram_gb, ram_gb=ram_gb,
                                                           trunk_bits=sg["trunk_bits"], expert_bits=bits)
                r.update(trunk_fits=p["trunk_fits"], per_token_gb=p["per_token_gb"], gpu_frac=p["gpu_frac"],
                         paged=(p["paging"]["uniform"]["tokens_per_s"], p["paging"]["zipf"]["tokens_per_s"]),
                         disk_gb=p["disk_gb"])
        out.append(r)
    return out


def format_rows(rs, bits=3.125):
    lines = [f"{'model':46s} {'params':>9s} {'per token':>9s}  {'released as':14s} {'on this GPU':44s} support",
             "-" * 150]
    for r in rs:
        if "params" not in r:
            lines.append(f"{r['id']:46s} {'?':>9s} {'?':>9s}  {'':14s} {'':44s} {r['support']} ({r['why']})")
            continue
        if r["kind"] == "whole":
            w = "16 bits (float)" if r["fits_at"] >= 16 else (
                f"{r['fits_at']:g} bits" if not r["moe"] or r["trunk_bits"] == r["expert_bits"]
                else f"trunk {r['trunk_bits']:g} + experts {r['expert_bits']:g} bits")
            where = f"fits whole: {w}"
        elif r["kind"] == "paged":
            lo, hi = r["paged"]
            where = f"experts paged at {bits:g} bits, {100 * r['gpu_frac']:.0f}% on GPU: {lo:.1f}-{hi:.1f} tok/s"
        else:
            where = f"does not fit (would need {r['max_bits']:.2f} bits/weight)"
        lines.append(f"{r['id']:46s} {r['params'] / 1e9:8.1f}B {r['active'] / 1e9:8.1f}B  {r['format']:14s} "
                     f"{where:44s} {r['support']} ({r['why']})")
    return "\n".join(lines)
