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
# model families with a tiny-model test of quantize -> load -> page / fine-tune
TESTED = {"llama", "qwen2", "qwen3", "mistral", "gemma2", "gemma3_text", "phi3", "gpt2", "mixtral", "qwen2_moe",
          "qwen3_moe", "deepseek_v2", "deepseek_v3", "deepseek_v4", "gpt_oss", "granitemoe", "olmoe",
          "glm4_moe"}
READABLE = {"float", "fp8-block", "fp8+fp4", "mxfp4", "pack-quantized", "int-quantized"}


def load():
    with open(PATH) as f:
        return json.load(f)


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


def rows(entries, vram_gb=96.0, ram_gb=64.0, bits=4.125, family=""):
    """One summary dict per catalog entry for this machine."""
    out = []
    for e in entries:
        if family and family.lower() not in e["id"].lower():
            continue
        level, why = support(e)
        r = {"id": e["id"], "support": level, "why": why}
        d = e.get("describe")
        if d:
            budget = vram_gb - 6.0
            r.update(params=d["params"], active=d["active_params"], moe=bool(d["routed_params"]),
                     format=e.get("format"),
                     max_bits=8 * budget * P.GIB / max(d["trunk_params"] + d["routed_params"], 1))
            fit = next((b for b in (8.125, 4.125, 3.125, 2.125)
                        if P.plan(d, vram_gb=vram_gb, ram_gb=ram_gb, bits=b)["fits"]), None)
            r["fits_at"] = fit
            if fit is None and d["routed_params"]:
                p = P.plan(d, vram_gb=vram_gb, ram_gb=ram_gb, trunk_bits=4.125, expert_bits=bits)
                r.update(trunk_fits=p["trunk_fits"], per_token_gb=p["per_token_gb"],
                         paged=(p["paging"]["uniform"]["tokens_per_s"], p["paging"]["zipf"]["tokens_per_s"]),
                         disk_gb=p["disk_gb"])
        out.append(r)
    return out


def format_rows(rs, bits=4.125):
    lines = [f"{'model':44s} {'params':>9s} {'per token':>9s}  {'released as':11s} {'on this GPU':34s} support",
             "-" * 128]
    for r in rs:
        if "params" not in r:
            lines.append(f"{r['id']:44s} {'?':>9s} {'?':>9s}  {'':11s} {'':34s} {r['support']} ({r['why']})")
            continue
        if r["fits_at"]:
            where = f"fits whole at {r['fits_at']:g} bits/weight"
        elif r.get("paged"):
            lo, hi = r["paged"]
            where = (f"paged at {bits:g} bits: {lo:.1f}-{hi:.1f} tok/s est." if r["trunk_fits"]
                     else "trunk does not fit")
        else:
            where = f"does not fit (needs <= {r['max_bits']:.2f} bits)"
        lines.append(f"{r['id']:44s} {r['params'] / 1e9:8.1f}B {r['active'] / 1e9:8.1f}B  {r['format']:11s} "
                     f"{where:34s} {r['support']} ({r['why']})")
    return "\n".join(lines)
