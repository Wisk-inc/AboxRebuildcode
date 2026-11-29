"""What fits where: sizes, placement and paging estimates for a model on one GPU.

`describe` counts a checkpoint's parameters exactly from its safetensors headers (hub
models: a few small range requests, see remote.RemoteCheckpoint) and separates the
routed experts of a mixture-of-experts model from the trunk every token uses. `plan`
turns that into a placement for a given GPU, RAM and disk:

    desc = describe("moonshotai/Kimi-K3")
    print(format_plan(plan(desc, vram_gb=96, ram_gb=128, expert_bits=2.125)))

Everything here is arithmetic on parameter counts. The byte counts are exact; the speed
of a paged model depends on how often a token's experts are already in memory, which
this module cannot know. It reports a range: routing spread evenly over the experts (the
worst case for a cache) and a Zipf-distributed popularity (hit rate of the most popular
experts). Use a measured hit rate (moe.Pager.stats) when there is one.
"""
import json
import math
import os
import re

GIB = 1 << 30
_DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1,
                "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1}
_BUFFER_DTYPES = {"I64", "I32", "I16", "BOOL"}      # index tables and masks, not weights
_EXPERT = re.compile(r"\.experts\.(?:items\.)?(\d+)\.")
_LAYER = re.compile(r"(?:^|\.)(layers|h|blocks|mtp)\.(\d+)\.")
_SIDE = ("weight_scale", "weight_scale_inv", "weight_zero_point", "weight_global_scale", "weight_shape")


def _numel(shape):
    n = 1
    for s in shape:
        n *= s
    return n


def tensor_params(key, dt, shape, shapes, bantam_modules=None, pack_bits=4):
    """How many model weights the stored tensor `key` stands for (0 for the scales and
    other side tensors of a packed weight, and for integer buffers).

    Layouts understood: plain float tensors; block-scaled FP8 (`weight` F8_E4M3 next to
    `weight_scale_inv`, or next to `scale` in E8M0: DeepSeek-V3 / V4); MXFP4 as
    `weight_packed` + `weight_scale` (compressed-tensors, Kimi K3), as stacked `*_blocks` +
    `*_scales` (gpt-oss) and as an int8 `weight` + E8M0 `scale` (DeepSeek-V4's FP4 experts):
    two 4-bit codes per byte; compressed-tensors' integer "pack-quantized" (`weight_packed`
    as int32 words of pack_bits-bit codes: llm-compressor models, Kimi-K2-Thinking); and
    Bantam's own directories (one scale per block)."""
    n = _numel(shape)
    mod, _, leaf = key.rpartition(".")
    if key.endswith(_SIDE) or (key.endswith("_scales") and dt == "U8"):
        return 0
    if leaf == "scale" and (dt == "F8_E8M0" or shapes.get(mod + ".weight", ("",))[0] in ("I8", "F8_E4M3")):
        return 0
    if key.endswith("weight_packed") and dt == "I32":
        return n * 32 // pack_bits                 # exact when the width is a multiple of 32 / pack_bits
    if key.endswith("weight_packed") or (key.endswith("_blocks") and dt == "U8"):
        return 2 * n
    if leaf == "weight" and dt in ("I8", "U8") and mod + ".scale" in shapes:
        return 2 * n
    bm = bantam_modules or {}
    if mod in bm:                                  # Bantam layout: one scale per block of weights
        return n * bm[mod]["block"] if leaf == "s" else 0
    if dt in _BUFFER_DTYPES:
        return 0
    return n


def describe_shapes(shapes, config=None, name="", bantam_modules=None):
    """shapes: {tensor name: (safetensors dtype, shape)}. Returns the description dict.
    bantam_modules: the "modules" of a bantam_compress.json manifest, for a directory
    written by `bantam quantize` (its codes are counted as the weights they encode).

    trunk_params: used by every token. routed_params: the routed experts of a
    mixture-of-experts model. aux_params: modules a decoder does not run (multi-token
    prediction heads, `mtp.N.`: training-time extras that ship with DeepSeek's
    checkpoints); they are counted in `params` and left out of everything else."""
    trunk = routed = aux = stored = routed_stored = aux_stored = 0
    experts = {}                                   # (layer, expert) -> params
    from .packq import config_bits
    cfg0 = config or {}
    depth = cfg0.get("text_config", cfg0).get("num_hidden_layers")
    pack_bits = config_bits(cfg0.get("text_config", cfg0)) if cfg0 else 4
    if cfg0.get("quantization_config"):
        pack_bits = config_bits(cfg0)
    for key, (dt, shape) in shapes.items():
        n = _numel(shape)
        nbytes = n * _DTYPE_BYTES.get(dt, 4)
        stored += nbytes
        params = tensor_params(key, dt, shape, shapes, bantam_modules, pack_bits)
        lay = _LAYER.search(key)
        # multi-token-prediction modules: `mtp.N.` (DeepSeek-V4), or stored as layers past
        # the model's depth (DeepSeek-V3 keeps its one as model.layers.61 of a 61-layer model)
        if lay and (lay.group(1) == "mtp" or (lay.group(1) == "layers" and depth and int(lay.group(2)) >= depth)):
            aux += params
            aux_stored += nbytes
            continue
        ex = _EXPERT.search(key)
        if ex and lay:
            k = (int(lay.group(2)), int(ex.group(1)))
            experts[k] = experts.get(k, 0) + params
            routed += params
            routed_stored += nbytes
        elif ".experts." in key and len(shape) >= 2 and lay:      # stacked (E, ...) layout
            for e in range(shape[0]):
                k = (int(lay.group(2)), e)
                experts[k] = experts.get(k, 0) + params // shape[0]
            routed += params
            routed_stored += nbytes
        else:
            trunk += params
    text = cfg0.get("text_config", cfg0)
    top_k = next((text[k] for k in ("num_experts_per_token", "num_experts_per_tok", "experts_per_token",
                                    "num_experts_per_topk", "moe_topk", "moe_k") if text.get(k)), 0)
    if isinstance(top_k, (list, tuple)):           # one value per layer (Hunyuan): they are equal
        top_k = max(top_k)
    layers = sorted({k[0] for k in experts})
    per_layer = max((sum(1 for k in experts if k[0] == lay) for lay in layers), default=0)
    return {"name": name, "model_type": cfg0.get("model_type"),
            "params": trunk + routed + aux, "trunk_params": trunk, "routed_params": routed,
            "aux_params": aux,
            "moe_layers": len(layers), "experts_per_layer": per_layer,
            "expert_params": (routed / len(experts)) if experts else 0, "top_k": int(top_k),
            "active_params": trunk + (routed / len(experts) * top_k * len(layers) if experts else 0),
            "stored_bytes": stored,
            "routed_stored_bits": 8 * routed_stored / routed if routed else None,
            "trunk_stored_bits": 8 * (stored - routed_stored - aux_stored) / trunk if trunk else None,
            "tensors": len(shapes)}


def refine(desc, check):
    """`desc` with the trunk / routed-experts split of the architecture itself (a passed
    store.check_source result) where it differs from the one read off tensor names:
    checkpoints in an older naming do not show their experts, and tensors the class
    ignores are not part of the model. Returns desc unchanged when there is nothing to fix."""
    if not check or not check.get("ok") or "routed_params" not in check:
        return desc
    routed, total = check["routed_params"], check["parameters"]
    same = abs(desc["routed_params"] - routed) <= 1e-3 * max(routed, 1) and \
        abs(desc["trunk_params"] + desc["routed_params"] - total) <= 1e-3 * total
    if same:
        return desc
    d = dict(desc)
    d.update(trunk_params=total - routed, routed_params=routed, aux_params=desc["params"] - total,
             moe_layers=check["moe_layers"], experts_per_layer=check["experts_per_layer"],
             expert_params=check["expert_params"], split_from="architecture")
    d["active_params"] = d["trunk_params"] + d["expert_params"] * d["top_k"] * d["moe_layers"]
    if not routed:
        d["routed_stored_bits"] = None
    return d


def describe(model, token=None, ck=None):
    """Description of a hub repository or a local directory of .safetensors shards.
    ck: an open remote.RemoteCheckpoint of the repository (its headers are then reused)."""
    if os.path.isdir(model):
        from .store import LocalCheckpoint
        ck = LocalCheckpoint(model)
        shapes = {k: (v[1], v[2]) for k, v in ck.where.items()}
        cfg_path = os.path.join(model, "config.json")
        cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
        man = os.path.join(model, "bantam_compress.json")
        if os.path.exists(man):
            return describe_shapes(shapes, cfg, model, json.load(open(man))["modules"])
    else:
        from huggingface_hub import hf_hub_download
        from .remote import RemoteCheckpoint
        shapes = (ck or RemoteCheckpoint(model, token=token)).shapes()
        cfg = json.load(open(hf_hub_download(model, "config.json", token=token)))
    return describe_shapes(shapes, cfg, model)


def zipf_hit(cached_frac, n, s=1.0):
    """Share of accesses that go to the most popular cached_frac of n items when item
    popularity follows Zipf's law with exponent s."""
    m = max(0, min(n, int(round(cached_frac * n))))
    if n <= 0 or m <= 0:
        return 0.0
    if s == 1.0 and n > 10000:                     # harmonic numbers, asymptotically
        return (math.log(m) + 0.5772) / (math.log(n) + 0.5772)
    hm = sum(1.0 / (i ** s) for i in range(1, m + 1))
    hn = sum(1.0 / (i ** s) for i in range(1, n + 1))
    return hm / hn


def plan(desc, vram_gb=96.0, ram_gb=64.0, trunk_bits=4.25, expert_bits=4.25, disk_bits=None,
         reserve_gb=6.0, ram_reserve_gb=8.0, nvme_gbps=7.0, ram_to_gpu_gbps=20.0, hit_rate=None,
         bits=None):
    """Placement of `desc` on one GPU. Sizes in GiB (a 96 GB card is entered as 96, as
    nvidia-smi and `bantam memory` do). trunk_bits / expert_bits: stored bits per weight
    in memory (codes + scales); disk_bits: bits per weight of the experts on disk when
    they are also entropy-coded there (default: expert_bits). reserve_gb: KV cache,
    activations, CUDA context. hit_rate: measured share of expert uses already on the GPU
    (default: report the uniform and Zipf estimates). bits: one width for a dense model."""
    if bits is not None:
        trunk_bits = expert_bits = bits
    disk_bits = disk_bits or expert_bits
    trunk = desc["trunk_params"] * trunk_bits / 8 / GIB
    out = {"name": desc["name"], "vram_gb": vram_gb, "ram_gb": ram_gb, "trunk_bits": trunk_bits,
           "expert_bits": expert_bits, "trunk_gb": trunk, "reserve_gb": reserve_gb,
           "params": desc["params"], "active_params": desc["active_params"],
           "aux_params": desc.get("aux_params", 0)}
    budget = vram_gb - reserve_gb
    if not desc["routed_params"]:
        out.update(kind="dense", total_gb=trunk, fits=trunk <= budget,
                   max_bits=8 * budget * GIB / max(desc["trunk_params"], 1))
        return out
    n = desc["moe_layers"] * desc["experts_per_layer"]
    expert_gb = desc["expert_params"] * expert_bits / 8 / GIB
    routed_gb = n * expert_gb
    uses = desc["top_k"] * desc["moe_layers"]
    per_token_gb = uses * expert_gb
    gpu_cache = max(0.0, budget - trunk)
    gpu_frac = min(1.0, gpu_cache / routed_gb) if routed_gb else 1.0
    ram_cache = max(0.0, ram_gb - ram_reserve_gb)
    ram_frac = min(1.0 - gpu_frac, ram_cache / routed_gb)
    out.update(kind="moe", experts=n, expert_gb=expert_gb, routed_gb=routed_gb,
               disk_gb=n * desc["expert_params"] * disk_bits / 8 / GIB + trunk,
               expert_uses_per_token=uses, per_token_gb=per_token_gb,
               gpu_cache_gb=gpu_cache, gpu_frac=gpu_frac, ram_frac=ram_frac,
               trunk_fits=trunk <= budget,
               fits=trunk + routed_gb <= budget,
               active_fits=trunk + per_token_gb <= budget,
               min_gpu_frac_for_one_token=uses / n)

    def speed(h_gpu, h_ram):
        """Tokens per second allowed by paging alone (compute not counted)."""
        from_ram = per_token_gb * max(0.0, h_ram - h_gpu)
        from_disk = per_token_gb * max(0.0, 1.0 - h_ram) * disk_bits / expert_bits
        t = from_ram / ram_to_gpu_gbps + from_disk / nvme_gbps
        return {"gpu_hit": h_gpu, "ram_or_gpu_hit": h_ram, "gb_from_ram": from_ram,
                "gb_from_disk": from_disk, "tokens_per_s": (1.0 / t) if t > 0 else float("inf")}

    scen = {"uniform": speed(gpu_frac, gpu_frac + ram_frac),
            "zipf": speed(zipf_hit(gpu_frac, n), zipf_hit(gpu_frac + ram_frac, n))}
    if hit_rate is not None:
        scen["measured"] = speed(hit_rate, max(hit_rate, zipf_hit(gpu_frac + ram_frac, n)))
    out["paging"] = scen
    return out


WIDTHS = (16.0, 8.125, 4.125, 3.125, 2.125)     # bf16, int8, and Bantam's 4-, 3- and 2-bit formats


def suggest(desc, vram_gb=96.0, ram_gb=64.0, reserve_gb=6.0, **kw):
    """The highest-precision way to run `desc` on one GPU.

    Dense model: the widest of WIDTHS at which it fits whole. Mixture-of-experts: the
    trunk stays at 4.125 bits or more (it is a few percent of the weights and every token
    uses all of it) and the routed experts take the widest width at which everything
    fits; when nothing fits whole, the experts are paged at 3.125 bits. Returns
    {"kind": "whole" | "paged" | "none", "trunk_bits", "expert_bits", "plan", "how"}:
    `how` is the command line that produces it."""
    moe = bool(desc["routed_params"])
    args = dict(vram_gb=vram_gb, ram_gb=ram_gb, reserve_gb=reserve_gb, **kw)
    name = desc.get("name") or "MODEL"

    def how(tb, eb):
        if tb >= 16:
            return f"bantam chat --model {name}        # fits in 16-bit floats: nothing to compress"
        if tb >= 8:
            return f"bantam chat --model {name} --quant 8"
        rules = f" --rules 'experts={int(eb)}'" if moe and int(eb) != int(tb) else ""
        return f"bantam quantize --model {name} --out DIR --bits {int(tb)}{rules}"

    for b in WIDTHS:
        tb = b if not moe else max(b, 4.125) if b < 8 else b
        p = plan(desc, trunk_bits=tb, expert_bits=b, **args)
        if p["fits"]:
            return {"kind": "whole", "trunk_bits": tb, "expert_bits": b, "plan": p, "how": how(tb, b)}
    if moe:
        for tb in (4.125, 3.125, 2.125):
            p = plan(desc, trunk_bits=tb, expert_bits=3.125, **args)
            if p["trunk_fits"] and p["active_fits"]:
                return {"kind": "paged", "trunk_bits": tb, "expert_bits": 3.125, "plan": p,
                        "how": how(tb, 3.125) + "; then --expert_budget_gb "
                               f"{max(1, int(p['gpu_cache_gb']))} to bantam chat / eval / finetune"}
    return {"kind": "none", "trunk_bits": None, "expert_bits": None, "how": "",
            "plan": plan(desc, trunk_bits=2.125, expert_bits=2.125, **args)}


def format_suggestion(sg, runnable=True):
    """runnable=False: Bantam has no class for the architecture; the command is left out."""
    if not runnable:
        sg = {**sg, "how": "(Bantam cannot load this architecture: it can be counted and planned, not run)"}
    p = sg["plan"]
    if sg["kind"] == "whole":
        used = p.get("total_gb", p["trunk_gb"] + p.get("routed_gb", 0.0))
        what = (f"{sg['trunk_bits']:g} bits/weight" if sg["trunk_bits"] == sg["expert_bits"] or p["kind"] == "dense"
                else f"trunk {sg['trunk_bits']:g}, routed experts {sg['expert_bits']:g} bits/weight")
        return (f"suggested: the whole model in VRAM at {what} ({used:,.1f} of "
                f"{p['vram_gb'] - p['reserve_gb']:g} GiB)\n  {sg['how']}")
    if sg["kind"] == "paged":
        lo, hi = p["paging"]["uniform"]["tokens_per_s"], p["paging"]["zipf"]["tokens_per_s"]
        return (f"suggested: trunk in VRAM at {sg['trunk_bits']:g} bits/weight, routed experts paged at "
                f"{sg['expert_bits']:g} ({100 * p['gpu_frac']:.0f}% of them fit on the GPU, "
                f"{100 * p['ram_frac']:.0f}% more in RAM; paging alone allows {lo:.1f} to {hi:.1f} tokens/s "
                f"under the two assumptions above)\n  {sg['how']}")
    return ("suggested: nothing. Even at 2.125 bits/weight what one token needs "
            f"({p.get('trunk_gb', 0) + p.get('per_token_gb', 0):,.1f} GiB) does not fit this GPU")


def format_plan(p):
    g = lambda x: f"{x:,.1f} GiB"                               # noqa: E731
    lines = [f"{p['name']}: {p['params'] / 1e9:,.1f}B parameters, {p['active_params'] / 1e9:,.1f}B used per token",
             f"  GPU {p['vram_gb']:g} GiB, {p['reserve_gb']:g} GiB kept for the KV cache, activations and CUDA"]
    if p.get("aux_params"):
        lines.insert(1, f"  ({p['aux_params'] / 1e9:,.1f}B of them in multi-token-prediction modules a decoder "
                        "does not run: not placed)")
    if p["kind"] == "dense":
        lines.append(f"  whole model at {p['trunk_bits']:g} bits/weight: {g(p['total_gb'])} -> "
                     + ("fits" if p["fits"] else "does NOT fit")
                     + f" (the budget allows up to {p['max_bits']:.2f} bits/weight)")
        return "\n".join(lines)
    lines += [
        f"  trunk (every token) at {p['trunk_bits']:g} bits/weight: {g(p['trunk_gb'])}"
        + ("" if p["trunk_fits"] else "  <- does NOT fit: lower --trunk_bits"),
        f"  routed experts: {p['experts']:,} x {p['expert_gb'] * 1024:,.1f} MiB at {p['expert_bits']:g} "
        f"bits/weight = {g(p['routed_gb'])}; on disk {g(p['disk_gb'])} with the trunk",
        f"  one token uses {p['expert_uses_per_token']:,} experts = {g(p['per_token_gb'])} of expert weights",
        f"  GPU expert cache: {g(p['gpu_cache_gb'])} = {100 * p['gpu_frac']:.1f}% of the experts; "
        f"RAM {p['ram_gb']:g} GiB holds another {100 * p['ram_frac']:.1f}%"]
    if p["fits"]:
        lines.append("  -> everything fits in VRAM: no paging")
    else:
        lines.append("  -> experts are paged; speed limit from paging alone (compute not counted):")
        for name, s in p["paging"].items():
            what = {"uniform": "routing spread evenly (worst case)",
                    "zipf": "Zipf-distributed expert popularity (assumption)",
                    "measured": "with the given hit rate"}[name]
            lines.append(f"       {what}: GPU hit rate {100 * s['gpu_hit']:.0f}%, "
                         f"{s['gb_from_ram']:.2f} GiB from RAM + {s['gb_from_disk']:.2f} GiB from disk "
                         f"per token -> {s['tokens_per_s']:.2f} tokens/s at most")
    return "\n".join(lines)
