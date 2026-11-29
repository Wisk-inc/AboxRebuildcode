"""Compressed model directories: write them block by block, load them without floats.

    DIR/config.json, generation_config.json, tokenizer files     (copied from the source)
    DIR/bantam_compress.json    manifest: format, source, spec, every quantized module
    DIR/block_00000.safetensors ...   one shard per decoder block: codes (q), scales (s),
                                      codebook (cb), optional low-rank factors, float rest
    DIR/rest.safetensors        everything outside the blocks (embeddings, final norm, head)

    stream_compress("Qwen/Qwen2.5-0.5B", "out", Spec(bits=3), batches)   # one block in RAM
    model = load_compressed("out")            # an ordinary HF model with QLinear layers

`stream_compress` never builds the float model: parameters start on the meta device, each
block's tensors are read from the source safetensors when the calibration reaches it and
are released once its shard is written. `load_compressed` builds the same skeleton and
assigns the stored tensors, so its peak memory is the compressed size.
"""
import json
import os
import shutil
import struct

import torch
import torch.nn as nn

from .. import qweights as Q
from .pipeline import OptionError, Spec, compress, find_blocks, realize, say, state_bits

MANIFEST = "bantam_compress.json"
FORMAT = 1


class LocalCheckpoint:
    """Random access to the tensors of a directory of .safetensors shards."""

    def __init__(self, path):
        self.path = path
        idx = os.path.join(path, "model.safetensors.index.json")
        if os.path.exists(idx):
            files = sorted(set(json.load(open(idx))["weight_map"].values()))
        else:
            files = sorted(f for f in os.listdir(path) if f.endswith(".safetensors"))
        if not files:
            raise FileNotFoundError(f"no .safetensors weights in {path}")
        self.where = {}
        for fn in files:
            with open(os.path.join(path, fn), "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                h = json.loads(f.read(n))
            for name, v in h.items():
                if name != "__metadata__":
                    a, b = v["data_offsets"]
                    self.where[name] = (fn, v["dtype"], tuple(v["shape"]), 8 + n + a, 8 + n + b)

    def tensor(self, name, raw=False, index=None):
        """raw=True returns the tensor's bytes as uint8 in its shape (for 1-byte formats).
        index=i reads only slice i along the first dimension."""
        fn, dt, shape, a, b = self.where[name]
        if index is not None:
            step = (b - a) // shape[0]
            a, b, shape = a + index * step, a + (index + 1) * step, shape[1:]
        with open(os.path.join(self.path, fn), "rb") as f:
            f.seek(a)
            buf = bytearray(b - a)
            f.readinto(buf)
        dtype = torch.uint8 if raw else Q._ST_DTYPES[dt]
        t = torch.frombuffer(buf, dtype=dtype) if b > a else torch.empty(0, dtype=dtype)
        return t.reshape(shape)


class LayoutError(RuntimeError):
    """A compressed directory written under another transformers major version, whose
    module tree the installed one does not build."""
    bantam_usage = True                 # bantamtrain.cli.main prints such an error in one line


def _stacked_mxfp4(blocks, scales):
    """gpt-oss's packed experts -> float weights in the layout its module applies (x @ W):
    blocks (..., out, G, 16) uint8 with two FP4 codes per byte, scales (..., out, G) ->
    (..., in, out) with in = 32 G. The same values as transformers' own
    convert_moe_packed_tensors."""
    from .mxfp4 import decode
    *pre, G, B = blocks.shape
    w = decode(blocks.reshape(-1, G * B), scales.reshape(-1, G), group=2 * B)
    return w.view(*pre, 2 * G * B).transpose(-2, -1).contiguous()


class _Source:
    """Loads parts of a source checkpoint into a model whose parameters are on the meta
    device. Checkpoint keys are mapped to parameter names with transformers' own conversion
    rules (renamed modules, per-expert tensors merged into 3-D parameters), so every model
    family loads the way from_pretrained would load it."""

    def __init__(self, model, ck, dtype, device=None):
        self.model, self.ck, self.dtype, self.device = model, ck, dtype, device
        self.prefix = getattr(model, "base_model_prefix", "")
        meta = model.state_dict()
        self.shapes = {k: tuple(v.shape) for k, v in meta.items()}
        self.mapping, self.target, self.ren, self.conv = [], {}, [], []
        self.fanout = {}                               # source key -> every parameter it fills
        # MXFP4-packed weights (compressed-tensors "mxfp4-pack-quantized", e.g. Kimi K3's
        # routed experts) are read as the float weights they encode
        self.packed = {k[:-len("_packed")]: (k, k[:-len("_packed")] + "_scale") for k, v in ck.where.items()
                       if k.endswith(".weight_packed") and v[1] != "I32"
                       and k[:-len("_packed")] + "_scale" in ck.where}
        side = {x for pair in self.packed.values() for x in pair}
        # compressed-tensors integer formats (llm-compressor W4A16 ..., Kimi-K2-Thinking):
        # int32 words of packed codes, or plain int8 codes, with scales (and zero points)
        from .packq import config_bits
        self.pack_bits = config_bits(model.config)
        self.intq = {}
        for k, v in ck.where.items():
            base = k[:-len("_packed")] if k.endswith(".weight_packed") and v[1] == "I32" else \
                (k if k.endswith(".weight") and v[1] == "I8" else None)
            if base is not None and base + "_scale" in ck.where:
                self.intq[base] = tuple(x for x in (k, base + "_scale", base + "_zero_point", base + "_shape")
                                        if x in ck.where)
        side |= {x for group in self.intq.values() for x in group}
        # block-scaled FP8 (DeepSeek-V3): an F8_E4M3 weight next to its weight_scale_inv
        self.fp8 = {k: k + "_scale_inv" for k, v in ck.where.items()
                    if v[1] == "F8_E4M3" and k + "_scale_inv" in ck.where}
        side |= set(self.fp8.values())
        # DeepSeek-V4: `X.weight` (F8_E4M3, or int8 holding two FP4 codes per byte) next to
        # `X.scale` (E8M0 exponents, one per 128 x 128 block or per 32 weights)
        self.scaled = {k: k[:-len("weight")] + "scale" for k, v in ck.where.items()
                       if k.endswith(".weight") and v[1] in ("F8_E4M3", "I8")
                       and k[:-len("weight")] + "scale" in ck.where}
        side |= set(self.scaled.values())
        # gpt-oss: all experts of a layer in one tensor, as MXFP4 blocks (E, out, in/32, 16)
        # and scales (E, out, in/32)
        self.stacked = {k[:-len("_blocks")]: (k, k[:-len("_blocks")] + "_scales") for k, v in ck.where.items()
                        if k.endswith("_blocks") and v[1] == "U8" and k[:-len("_blocks")] + "_scales" in ck.where}
        side |= {x for pair in self.stacked.values() for x in pair}
        keys = [k for k in ck.where if k not in side] + list(self.packed) + list(self.stacked) + list(self.intq)
        try:
            from transformers.core_model_loading import (WeightConverter, WeightRenaming,
                                                         rename_source_key)
            try:                                       # the model's own ordered rules: by class, by
                from transformers.conversion_mapping import get_model_conversion_mapping   # model type,
                self.mapping = get_model_conversion_mapping(model) or []                   # legacy names
            except ImportError:
                from transformers.conversion_mapping import get_checkpoint_conversion_mapping
                self.mapping = get_checkpoint_conversion_mapping(model.config.model_type) or []
            ren = [m for m in self.mapping if isinstance(m, WeightRenaming)]
            conv = [m for m in self.mapping if isinstance(m, WeightConverter)]
            self.ren, self.conv = ren, conv
            for k in keys:
                rk, pat = rename_source_key(k, ren, conv, self.prefix, meta)
                if rk not in meta and k in meta:
                    rk, pat = rename_source_key(k, [], [], self.prefix, meta)
                self.target[k] = rk
                if pat is not None:                    # a converter that splits one stored tensor
                    c = next((c for c in conv if pat in c.source_patterns and len(c.target_patterns) > 1), None)
                    first = c.target_patterns[0].replace("\\", "") if c is not None else None
                    if first and first in rk:
                        names = [rk.replace(first, t.replace("\\", "")) for t in c.target_patterns]
                        if all(n in meta for n in names):
                            self.fanout[k] = names
            self.hf = True
        except ImportError:                       # older transformers: names match directly
            self.hf = False
            for k in keys:
                alt = k[len(self.prefix) + 1:] if k.startswith(self.prefix + ".") else f"{self.prefix}.{k}"
                self.target[k] = k if k in meta else alt

    def _read(self, key):
        from .fp8 import decode as fp8_decode
        from .mxfp4 import decode
        if key in self.fp8:
            return fp8_decode(self.ck.tensor(key, raw=True), self.ck.tensor(self.fp8[key]))
        if key in self.scaled:
            w, scale = self.ck.tensor(key, raw=True), self.ck.tensor(self.scaled[key], raw=True)
            if self.ck.where[key][1] == "I8":
                return decode(w, scale, group=2 * w.shape[1] // scale.shape[1])
            return fp8_decode(w, scale)
        if key in self.stacked:
            return _stacked_mxfp4(*(self.ck.tensor(k) for k in self.stacked[key]))
        if key in self.intq:
            from . import packq
            group = {k.rsplit("_", 1)[1] if not k.endswith((".weight", "_packed")) else "w": k
                     for k in self.intq[key]}
            zp = self.ck.tensor(group["point"]) if "point" in group else None
            scale = self.ck.tensor(group["scale"])
            if group["w"].endswith("_packed"):
                cols = int(self.ck.tensor(group["shape"])[-1]) if "shape" in group else None
                return packq.decode(self.ck.tensor(group["w"]), scale, self.pack_bits, cols, zp)
            return packq.dequantize(self.ck.tensor(group["w"]), scale, zp)
        if key not in self.packed:
            return self.ck.tensor(key)
        packed, scale = (self.ck.tensor(k) for k in self.packed[key])
        return decode(packed, scale, group=2 * packed.shape[1] // scale.shape[1])

    def _stored(self, key):
        """The checkpoint tensors behind one (possibly virtual) source key."""
        if key in self.fp8:
            return (key, self.fp8[key])
        if key in self.scaled:
            return (key, self.scaled[key])
        if key in self.stacked:
            return self.stacked[key]
        if key in self.intq:
            return self.intq[key]
        return self.packed.get(key, (key,))

    def _prefetch(self, keys):
        pre = getattr(self.ck, "prefetch", None)       # remote sources: few large requests
        if pre is not None:
            pre([n for k in keys for n in self._stored(k)])

    def expert_fetcher(self, ename, names=("gate_up_proj", "down_proj")):
        """fetch(e) -> expert e's slice of the two 3-D parameters `names` of the Experts
        module `ename`, read from the source without touching the other experts. Raises
        NotImplementedError when the checkpoint's layout does not allow that."""
        plans = [self._expert_plan(f"{ename}.{leaf}") for leaf in names]

        def fetch(e):
            self._prefetch([k for _, keys in plans for k in keys(e)])
            return tuple(read(e) for read, _ in plans)
        return fetch

    def _expert_plan(self, tname):
        """(read(e), keys(e)) for one 3-D expert parameter (E, ...)."""
        keys = [k for k, t in self.target.items() if t == tname]
        shape = self.shapes[tname]
        if not keys:
            raise NotImplementedError(f"{tname}: not in the checkpoint")
        conv, pats = None, {}
        if self.hf:
            from transformers.core_model_loading import apply_renamings
            for k in keys:
                rk = apply_renamings(k, self.ren)
                for c in self.conv:
                    pat = c.rename_source_key(rk)[1]
                    if pat is not None:
                        conv, pats[k] = c, pat
                        break
        if conv is None:                               # stored stacked, in the target layout
            key = keys[0]
            if len(keys) == 1 and key in self.stacked:
                b, sc = self.stacked[key]
                if self.ck.where[b][2][0] != shape[0]:
                    raise NotImplementedError(f"{tname}: {self.ck.where[b][2][0]} stored experts for {shape[0]}")
                return (lambda e: _stacked_mxfp4(self.ck.tensor(b, index=e), self.ck.tensor(sc, index=e))
                        .to(self.dtype)), (lambda e: ())
            if len(keys) != 1 or tuple(self.ck.where[key][2]) != shape or self._stored(key) != (key,):
                raise NotImplementedError(f"{tname}: stacked experts in a packed format")
            return (lambda e: self.ck.tensor(key, index=e).to(self.dtype)), (lambda e: ())
        if len(conv.target_patterns) > 1:
            raise NotImplementedError(f"{tname}: its converter fills several parameters at once")
        by_pat = {}
        for k in keys:
            by_pat.setdefault(pats[k], []).append(k)
        index = {}
        for pat, ks in by_pat.items():                 # one tensor per expert and pattern
            parts = [k.split(".") for k in ks]
            pos = [i for i in range(len(parts[0])) if len({q[i] for q in parts}) > 1]
            if len(ks) != shape[0] or len({len(q) for q in parts}) != 1 or len(pos) > 1:
                raise NotImplementedError(f"{tname}: {len(ks)} source tensors for {shape[0]} experts")
            for q, k in zip(parts, ks):
                index[(pat, int(q[pos[0]]) if pos else 0)] = k
        order = [q for q in conv.source_patterns if q in by_pat]

        def read(e):
            d = {pat: [self._read(index[(pat, e)])] for pat in order}
            for op in conv.operations:                 # the family's own merge rules, on one expert
                d = op.convert(d, source_patterns=conv.source_patterns, target_patterns=conv.target_patterns,
                               full_layer_name=tname, model=self.model, config=self.model.config,
                               missing_keys=None)
            (t,) = d.values()
            if t.shape[0] != 1 or tuple(t.shape[1:]) != shape[1:]:
                raise RuntimeError(f"{tname}: expert {e} converts to {tuple(t.shape)}, expected (1, "
                                   f"{', '.join(map(str, shape[1:]))})")
            return t[0].to(self.dtype)
        return read, (lambda e: [index[(pat, e)] for pat in order])

    def load(self, want):
        """Materialize every parameter whose name satisfies want(name)."""
        keys = [k for k, t in self.target.items() if want(t)]
        if not keys:
            return
        self._prefetch(keys)
        sd = {k: self._read(k) for k in keys}
        if self.hf:
            from transformers.core_model_loading import convert_and_load_state_dict_in_model
            from transformers.modeling_utils import LoadStateDictConfig
            old = os.environ.get("HF_DEACTIVATE_ASYNC_LOAD")
            os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"       # one tensor at a time
            try:
                info = convert_and_load_state_dict_in_model(
                    self.model, sd, LoadStateDictConfig(weight_mapping=self.mapping, dtype=self.dtype))
            finally:
                if old is None:
                    os.environ.pop("HF_DEACTIVATE_ASYNC_LOAD", None)
                else:
                    os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = old
            info = info[0] if isinstance(info, tuple) else info
            bad = getattr(info, "conversion_errors", None) or getattr(info, "mismatched_keys", None)
            if bad:
                raise RuntimeError(f"could not load {list(bad)[:4]}")
        else:
            named = dict(self.model.named_modules())
            for k, t in sd.items():
                mname, leaf = self.target[k].rsplit(".", 1)
                t = t.to(self.dtype) if t.is_floating_point() else t
                named[mname]._parameters[leaf] = nn.Parameter(t, requires_grad=False)
        for p in self.model.parameters():
            p.requires_grad_(False)
        _place(self.model, self.device)


def _place(model, device):
    """Move every real (non-meta) parameter and buffer to `device`; meta ones stay."""
    if device is None:
        return
    device = torch.device(device)
    moved = {}                                         # a tied parameter stays one object
    for mod in model.modules():
        for store in (mod._parameters, mod._buffers):
            for name, t in store.items():
                if t is None or t.is_meta or _on(t.device, device):
                    continue
                if id(t) not in moved:
                    moved[id(t)] = nn.Parameter(t.data.to(device), requires_grad=False) \
                        if isinstance(t, nn.Parameter) else t.to(device)
                store[name] = moved[id(t)]


def _on(have, want):
    """Is a tensor on device `have` already where `want` asks ("cuda" means any index)?"""
    return have.type == want.type and (want.index is None or have.index == want.index)


def _dematerialize(module):
    for sub in module.modules():
        for pname, p in list(sub._parameters.items()):
            if p is not None and not p.is_meta:
                sub._parameters[pname] = nn.Parameter(
                    torch.empty(p.shape, dtype=p.dtype, device="meta"), requires_grad=False)


def _save(tensors, path):
    from safetensors.torch import save_file
    save_file({k: v.detach().cpu().contiguous() for k, v in tensors.items()}, path, metadata={"format": "pt"})


def _block_tensors(prefix, block, entries):
    """Shard contents for one block: quantized entries plus its remaining float tensors."""
    out, quantized = {}, set(entries)
    for name, e in entries.items():
        for key in ("q", "s", "cb", "lr_a", "lr_b"):
            if e.get(key) is not None:
                out[f"{name}.{key}"] = e[key]
    qexperts = {n.split(".items.")[0] for n in entries if ".items." in n}
    for sub_name, sub in block.named_modules():
        full = f"{prefix}.{sub_name}" if sub_name else prefix
        for pname, p in list(sub._parameters.items()) + [
                (b, t) for b, t in sub._buffers.items() if b not in sub._non_persistent_buffers_set]:
            if p is None or p.is_meta or (full in quantized and pname == "weight") or (
                    full in qexperts and p.dim() == 3):         # the experts' matrices: stored as codes
                continue
            out[f"{full}.{pname}"] = p.data if isinstance(p, nn.Parameter) else p
    return out


def _manifest_modules(state):
    return {n: {"bits": e["bits"], "block": e["block"], "conv1d": bool(e.get("conv1d")),
                "rank": 0 if e.get("lr_a") is None else int(e["lr_a"].shape[1]),
                "err": e.get("err"), **({"tokens": e["tokens"]} if "tokens" in e else {}),
                **({"shape": list(e["shape"])} if e.get("shape") else {})}
            for n, e in state.items()}


def _rest_modules(model, bname):
    """Manifest entries for the quantized modules outside the decoder blocks."""
    return {n: {"bits": m.bits, "block": m.block, "conv1d": bool(getattr(m, "_from_conv1d", False)),
                "rank": 0, "err": None}
            for n, m in model.named_modules()
            if isinstance(m, Q.QBase) and not n.startswith(bname + ".")}


def _copy_side_files(src, out_dir):
    for fn in os.listdir(src):
        if fn.endswith((".json", ".model", ".txt", ".jinja", ".py")) and fn != "model.safetensors.index.json" \
                and fn != MANIFEST:
            shutil.copyfile(os.path.join(src, fn), os.path.join(out_dir, fn))


# model_type values that are another family's architecture under a different name: the
# released config is read into that family's class (no remote code is run). Each entry is
# backed by a header check of the released checkpoint (check_source), see docs/METHOD.md.
ALIASES = {"kimi_k2": "deepseek_v3"}


def load_config(path):
    """The model's config. An aliased model_type is built as the family it aliases."""
    from transformers import CONFIG_MAPPING, AutoConfig
    with open(os.path.join(path, "config.json")) as f:
        raw = json.load(f)
    mt = raw.get("model_type")
    if mt not in CONFIG_MAPPING and mt in ALIASES:
        skip = ("model_type", "auto_map", "architectures", "transformers_version")
        return CONFIG_MAPPING[ALIASES[mt]](**{k: v for k, v in raw.items() if k not in skip})
    return AutoConfig.from_pretrained(path)


def skeleton(config, dtype=torch.float32, **model_kw):
    """The model with every parameter on the meta device: no weight memory."""
    from transformers import AutoModelForCausalLM
    with Q._params_on_meta():
        model = AutoModelForCausalLM.from_config(config, dtype=dtype, **model_kw)
    return model.eval()


def check_source(src, dtype=torch.float32, **hub_kw):
    """Dry run of stream_compress on a checkpoint's headers: build the skeleton, map every
    stored tensor to a parameter with the family's conversion rules, and report what would
    not load. For a hub repository only config.json and the safetensors headers are read.

    Returns {"ok", "parameters", "tensors", "missing", "mismatched", "unused",
    "unused_params", "blocks", "expert_modules", "experts", "lazy", "model_class"} and the
    keys of expert_split: missing = parameters no stored tensor maps to; mismatched =
    parameters whose stored tensors hold a different number of weights (element counts
    are compared, not layouts); unused = stored tensors the architecture has no place for
    (DeepSeek's multi-token-prediction modules, ...); lazy = every routed expert can be
    read on its own (what --lazy_experts needs)."""
    from .moe import find_experts, layout
    from .plan import _BUFFER_DTYPES, tensor_params
    ck = hub_kw.pop("ck", None)
    path, ck = _open_source(src, (not os.path.isdir(src)) if ck is None else ck, hub_kw)
    model = skeleton(load_config(path), dtype)
    if hasattr(model, "tie_weights"):
        model.tie_weights()                            # a tied head is the embedding's tensor
    source = _Source(model, ck, dtype)
    where = ck.where
    shapes = {k: (v[1], v[2]) for k, v in where.items()}

    def stored(key):                                   # elements the tensor(s) behind a key decode to
        if key in source.stacked:                      # blocks: two codes per byte
            return 2 * _numel(where[source.stacked[key][0]][2])
        if key in where and where[key][1] in _BUFFER_DTYPES and source._stored(key) == (key,):
            return _numel(where[key][2])               # integer tables are not weights, but must fit
        return sum(tensor_params(k, where[k][1], where[k][2], shapes, None, source.pack_bits)
                   for k in source._stored(key))

    got = {}
    for key, target in source.target.items():
        got[target] = got.get(target, 0) + stored(key)
    groups = {}                                        # tied parameters are one tensor
    state = model.state_dict()
    live = dict(model.named_parameters(remove_duplicate=False))
    live.update({n: b for n, b in model.named_buffers(remove_duplicate=False) if n in state})
    for name in state:
        groups.setdefault(id(live.get(name, state[name])), []).append(name)
    missing, mismatched, params = [], [], 0
    fan = {names[0]: names for names in source.fanout.values()}       # one stored tensor, split
    split = {n for names in fan.values() for n in names[1:]}
    for names in groups.values():
        if all(n in split for n in names):
            continue                                   # counted with the first parameter of its split
        want = _numel(source.shapes[names[0]])
        head = next((n for n in names if n in fan), None)
        if head is not None:
            want = sum(_numel(source.shapes[n]) for n in fan[head])
        have = [got[n] for n in names if n in got]
        if state[names[0]].is_floating_point() or have:
            params += want
        if not have:
            if state[names[0]].is_floating_point() and state[names[0]].is_meta:
                missing.append(names[0])
        elif want not in have:
            mismatched.append((names[0], want, have[0]))
    known = {n for names in groups.values() for n in names}
    unused = [k for k, t in source.target.items() if t not in known]
    unused_params = sum(tensor_params(k, where[k][1], where[k][2], shapes, None, source.pack_bits)
                        for key in unused for k in source._stored(key))
    bname, blocks = find_blocks(model)
    experts = find_experts(model)
    lays = {n: layout(m) for n, m in experts.items()}
    lazy = bool(experts)
    for ename, lay in lays.items():
        try:
            source.expert_fetcher(ename, (lay.first, lay.second))
        except NotImplementedError:
            lazy = False
            break
    return {"ok": not missing and not mismatched, "parameters": params, "tensors": len(where),
            "missing": missing, "mismatched": mismatched, "unused": unused, "unused_params": unused_params,
            "blocks": len(blocks), "expert_modules": len(experts),
            "experts": sum(lay.E for lay in lays.values()), "lazy": lazy,
            "model_class": type(model).__name__, **expert_split(model)}


def expert_split(model):
    """The routed experts as the architecture has them: {"routed_params", "moe_layers",
    "experts_per_layer", "expert_params"}. The planner reads this split off tensor names;
    names stored in an older layout do not show it (Granite-MoE), the class does."""
    from .moe import find_experts, layout
    routed, counts = 0, []
    for m in find_experts(model).values():
        lay = layout(m)
        routed += sum(getattr(m, n).numel() for n in (lay.first, lay.second, *lay.biases.values()))
        counts.append(lay.E)
    return {"routed_params": routed, "moe_layers": len(counts), "experts_per_layer": max(counts, default=0),
            "expert_params": routed / sum(counts) if counts else 0}


def _numel(shape):
    n = 1
    for d in shape:
        n *= d
    return n


LAZY_BYTES = 1 << 30            # "auto": stream a block's experts one at a time above this
EXPERT_SHARD_BYTES = 1 << 30    # size of the shards the streamed experts are written in
_SIDE_FILES = ["*.json", "*.model", "*.txt", "*.jinja", "tokenizer*"]


def _open_source(src, remote, hub_kw):
    """(directory with the config and tokenizer files, checkpoint reader). remote: read the
    weights of a hub repository with ranged requests instead of downloading its shards."""
    if not isinstance(remote, bool):                   # a ready checkpoint reader (tests, other stores)
        return Q._resolve(src, hub_kw) if os.path.isdir(src) else _side_files(src, hub_kw), remote
    if not remote or os.path.isdir(src):
        path = Q._resolve(src, hub_kw)
        return path, LocalCheckpoint(path)
    from .remote import RemoteCheckpoint
    return _side_files(src, hub_kw), RemoteCheckpoint(src, revision=hub_kw.get("revision"),
                                                      token=hub_kw.get("token"))


def _side_files(src, hub_kw):
    from huggingface_hub import snapshot_download
    return snapshot_download(src, revision=hub_kw.get("revision"), token=hub_kw.get("token"),
                             cache_dir=hub_kw.get("cache_dir"), allow_patterns=_SIDE_FILES)


def stream_compress(src, out_dir, spec, batches, dtype=torch.float32, embed_bits=8, log=say,
                    recover_fn=None, lazy_experts="auto", remote=False, device=None, **hub_kw):
    """Quantize the model at `src` (a hub id or a local directory with .safetensors
    weights) into out_dir, holding one decoder block in memory at a time. embed_bits:
    format of the embedding table and an untied head (8, "c4", ... or None for float).

    lazy_experts: True / False / "auto". A mixture-of-experts block's routed experts are
    read, quantized and written one expert at a time instead of with the block ("auto":
    when they exceed LAZY_BYTES as floats), so the peak is one expert, not one block.
    remote: read a hub repository's weights with ranged requests (no download; the
    shards are never on this machine's disk). device: where the block being quantized,
    its statistics and the calibration activations live (default: the CPU); the codes
    are written from the CPU either way. Returns the manifest."""
    from .catalog import MOE_TRANSFORMERS, transformers_version
    from .moe import LazyExperts, find_experts, layout
    path, ck = _open_source(src, remote, hub_kw)
    os.makedirs(out_dir, exist_ok=True)
    model = skeleton(load_config(path), dtype)
    bname, blocks = find_blocks(model)
    major, version = transformers_version()
    if major < MOE_TRANSFORMERS and not find_experts(model) and any(
            "experts" in n.split(".") for n, _ in model.named_modules()):
        # one module per expert (transformers 4): quantized like any other layer
        if lazy_experts is True:
            raise OptionError(f"reading the routed experts one at a time needs transformers {MOE_TRANSFORMERS} or "
                             f"later (installed {version}), which builds them as one module of stacked tensors")
        if log:
            log(f"  note: transformers {version} builds this model's routed experts as separate modules. They are "
                f"quantized as ordinary layers, a block at a time; reading them one at a time and paging them "
                f"(--expert_budget_gb) need transformers {MOE_TRANSFORMERS} or later, for this step and for loading")
    source = _Source(model, ck, dtype, device)
    # everything outside the blocks is needed to reach the first block: embeddings, norms
    source.load(lambda name: not name.startswith(bname + "."))
    if hasattr(model, "tie_weights"):
        model.tie_weights()
    left = [n for n, p in model.named_parameters() if p.is_meta and not n.startswith(bname + ".")]
    if left:
        raise KeyError(f"{src}: not in the checkpoint: {left[:4]}")
    shards, state_meta, bits_n = [], {}, [0, 0]
    pending, lazy_count = {"tensors": {}, "bytes": 0, "block": -1, "part": 0}, [0]

    def flush_experts():
        if pending["tensors"]:
            fn = f"block_{pending['block']:05d}.x{pending['part']:04d}.safetensors"
            _save(pending["tensors"], os.path.join(out_dir, fn))
            shards.append(fn)
            pending.update(tensors={}, bytes=0, part=pending["part"] + 1)

    def expert_sink(i, entries):
        """Write one streamed expert's codes; keep only what the manifest needs."""
        if pending["block"] != i:
            flush_experts()
            pending.update(block=i, part=0)
        kept = {}
        for name, e in entries.items():
            for key in ("q", "s", "cb", "lr_a", "lr_b"):
                if e.get(key) is not None:
                    pending["tensors"][f"{name}.{key}"] = e[key].cpu()     # off the GPU until it is written
                    pending["bytes"] += e[key].numel() * e[key].element_size()
            kept[name] = {k: v for k, v in e.items() if k not in ("q", "s", "cb", "lr_a", "lr_b")}
            kept[name]["stored"] = state_bits({name: e})
        if pending["bytes"] >= EXPERT_SHARD_BYTES:
            flush_experts()
        return kept

    def load_block(i, blk):
        prefix = f"{bname}.{i}"
        lazy, held = {}, []
        if lazy_experts:
            for ename, mod in find_experts(blk, prefix).items():
                lay = layout(mod)
                names = (lay.first, lay.second)
                nbytes = sum(getattr(mod, n).numel() for n in names) * dtype.itemsize
                if spec.bits_for(ename) is None or (lazy_experts == "auto" and nbytes <= LAZY_BYTES):
                    continue
                try:
                    lazy[ename] = source.expert_fetcher(ename, names)
                    held += [f"{ename}.{n}" for n in names]
                except NotImplementedError as e:
                    if lazy_experts is True:
                        raise
                    if log:
                        log(f"  {ename}: loaded whole ({e})")
        source.load(lambda name: name.startswith(prefix + ".") and name not in held)
        for ename, fetch in lazy.items():
            parent, attr = blk, ename[len(prefix) + 1:]
            while "." in attr:
                head, attr = attr.split(".", 1)
                parent = getattr(parent, head)
            setattr(parent, attr, LazyExperts(getattr(parent, attr), fetch))
        lazy_count[0] += len(lazy)
        left = [n for n, p in blk.named_parameters() if p.is_meta]
        if left:
            raise KeyError(f"{bname}.{i}: not in the checkpoint: {left[:4]}")

    def drop_block(i, blk, entries):
        flush_experts()
        fn = f"block_{i:05d}.safetensors"
        _save(_block_tensors(f"{bname}.{i}", blk, entries), os.path.join(out_dir, fn))
        shards.append(fn)
        state_meta.update(_manifest_modules(entries))
        b, n = state_bits(entries)
        bits_n[0] += b
        bits_n[1] += n
        _dematerialize(blk)

    rest_report = {}

    def quantize_rest():
        # embeddings / an untied head by round-to-nearest (or kept), norms in float. Done
        # as soon as the calibration inputs are captured: the float table is then freed
        if embed_bits is not None:
            rest_report.update(Q.quantize_model(
                model, bits=embed_bits, embed_bits=embed_bits, min_numel=spec.min_numel,
                bits_for=lambda name, kind, w: None if (w.is_meta or kind != "embedding") else embed_bits))

    compress(model, batches, spec, log=log, load_block=load_block, drop_block=drop_block,
             recover_fn=recover_fn, after_capture=quantize_rest, expert_sink=expert_sink)
    state_meta.update(_rest_modules(model, bname))
    rest = {}
    for name, t in model.state_dict().items():
        if not t.is_meta:
            rest[name] = t
    seen, dedup = {}, {}
    for name, t in rest.items():                      # tied tensors are stored once
        ptr = (t.data_ptr(), tuple(t.shape)) if t.numel() else (name, ())
        if ptr in seen:
            continue
        seen[ptr] = name
        dedup[name] = t
    _save(dedup, os.path.join(out_dir, "rest.safetensors"))
    _copy_side_files(path, out_dir)
    manifest = {"format": FORMAT, "source": src if not os.path.isdir(src) else os.path.abspath(src),
                "spec": {k: v for k, v in vars(spec).items()}, "embed_bits": embed_bits,
                "blocks": bname, "shards": shards + ["rest.safetensors"], "modules": state_meta,
                "bits_per_weight": bits_n[0] / max(bits_n[1], 1), "quantized_weights": bits_n[1],
                "bytes": sum(os.path.getsize(os.path.join(out_dir, f)) for f in shards + ["rest.safetensors"]),
                "tied_head": bool(rest_report and rest_report.get("tied_head")),
                "lazy_expert_modules": lazy_count[0], "transformers": version}
    if getattr(ck, "requests", None) is not None:      # a remote source: what it cost to read
        manifest["remote"] = {"requests": ck.requests, "bytes_read": ck.bytes_read}
    json.dump(manifest, open(os.path.join(out_dir, MANIFEST), "w"), indent=1)
    return manifest


def expert_calibration(manifest):
    """How well the routed experts were calibrated: {"experts", "median_tokens", "width",
    "underdetermined"} from a manifest, or None for a model without routed experts. An
    expert that received fewer calibration tokens than its input width has an
    underdetermined fit (its statistics are shrunk toward the layer's): two runs can then
    give different, equally good codes, and more calibration text would do better."""
    rows = [(m["tokens"], m["shape"][1]) for n, m in manifest["modules"].items()
            if ".items." in n and n.endswith(".gate_up") and m.get("shape") and "tokens" in m]
    if not rows:
        return None
    toks = sorted(t for t, _ in rows)
    width = max(w for _, w in rows)
    return {"experts": len(rows), "median_tokens": toks[len(toks) // 2], "min_tokens": toks[0], "width": width,
            "underdetermined": sum(1 for t, w in rows if t < w)}


def is_compressed(path):
    return os.path.isdir(path) and os.path.exists(os.path.join(path, MANIFEST))


@torch.no_grad()
def load_compressed(path, dtype=torch.float32, device=None, expert_budget=None, cache_bias=0.0,
                    dense=None, **model_kw):
    """The model stored by stream_compress / save_compressed: a Hugging Face causal LM whose
    quantized layers are bantamtrain.qweights modules. Peak memory is the compressed size.

    expert_budget (bytes): for a mixture-of-experts model, keep at most this many bytes of
    routed experts in memory and read the others from the directory when a token is routed
    to them (moe.Pager, reachable as model.expert_pager). cache_bias > 0 adds
    moe.CacheAwareRouter with that logit bonus for experts already in memory.
    dense: "trunk" or "all" keeps a dequantized copy of those layers (of the resident
    experts, with paging): faster on a CPU, at float memory for the copies."""
    from .moe import CacheAwareRouter, Pager, QExperts, router_attr
    man = json.load(open(os.path.join(path, MANIFEST)))
    if man["format"] > FORMAT:
        raise ValueError(f"{path}: compressed format {man['format']} is newer than this build")
    model = skeleton(load_config(path), dtype, **model_kw)
    mods = man["modules"]

    def bits_for(name, kind, w):                       # exactly what the manifest lists
        m = mods.get(name)
        return None if m is None else (m["bits"], m["block"])

    Q.quantize_model(model, bits=8, embed_bits=8, min_numel=0, bits_for=bits_for)
    named = dict(model.named_modules())
    from .catalog import MOE_TRANSFORMERS, transformers_version
    from .moe import is_experts
    major, version = transformers_version()
    wrote = str(man.get("transformers") or f"{MOE_TRANSFORMERS} or later")
    stray = [n for n in mods if ".items." not in n and n not in named]
    if stray:                                          # e.g. one module per expert, written by transformers 4
        raise LayoutError(f"{path} was compressed with transformers {wrote}; the installed transformers "
                          f"({version}) builds this architecture with other module names (it has no {stray[0]}). "
                          "Load it with the version that compressed it")
    experts = {}
    for name in mods:                                  # quantized Experts modules
        if ".items." in name:
            experts.setdefault(name.split(".items.")[0], None)
    for ename in experts:
        parent = named.get(ename.rsplit(".", 1)[0])
        mod = getattr(parent, ename.rsplit(".", 1)[1], None)
        if mod is None or not is_experts(mod):
            raise LayoutError(f"{path} holds a mixture-of-experts model compressed with transformers {wrote}; the "
                              f"installed transformers ({version}) builds its expert layers differently. Load it "
                              f"with transformers {MOE_TRANSFORMERS} or later")
        g, d = mods[f"{ename}.items.0.gate_up"], mods[f"{ename}.items.0.down"]
        qe = QExperts.like(mod, (g["bits"], d["bits"]), (g["block"], d["block"]))
        setattr(parent, ename.rsplit(".", 1)[1], qe)
        experts[ename] = qe
    named = dict(model.named_modules())
    for name, m in mods.items():
        q = named[name]
        q._from_conv1d = bool(m.get("conv1d"))
        if m.get("rank"):
            r = m["rank"]
            q.lr_a = torch.empty(q.q.shape[0], r, dtype=torch.float16, device="meta")
            q.lr_b = torch.empty(r, q.cols, dtype=torch.float16, device="meta")
    ck = LocalCheckpoint(path)
    if expert_budget is not None and not experts:
        import warnings
        old = wrote.split(".")[0].isdigit() and int(wrote.split(".")[0]) < MOE_TRANSFORMERS and any(
            "experts" in n.split(".") for n in mods)
        warnings.warn(f"{path}: the expert budget is ignored, the directory has no routed experts to page"
                      + (f" (it was compressed with transformers {wrote}, which builds one module per expert: "
                         f"compress it again with transformers {MOE_TRANSFORMERS} or later to page them)" if old else ""),
                      stacklevel=3)                    # the caller of this function, past torch.no_grad
    pager = Pager(expert_budget, device or "cpu") if (expert_budget is not None and experts) else None
    paged = tuple(e + ".items." for e in experts) if pager is not None else ()

    def assign(key, t):
        mname, leaf = key.rsplit(".", 1) if "." in key else ("", key)
        mod = named.get(mname)
        if mod is None or (leaf not in mod._parameters and leaf not in mod._buffers):
            raise RuntimeError(f"{path}: unexpected tensor {key}")
        if leaf in mod._parameters:
            if t.is_floating_point() and t.dtype != dtype:
                t = t.to(dtype)
            mod._parameters[leaf] = nn.Parameter(t, requires_grad=False)
        else:
            mod._buffers[leaf] = t

    for key in ck.where:
        if not key.startswith(paged) or not paged:
            assign(key, ck.tensor(key))
    if pager is not None:
        for li, (ename, qe) in enumerate(experts.items()):
            qe.pager, qe.layer = pager, li
            for e, ex in enumerate(qe.items):
                keys = [k for k in ck.where if k.startswith(f"{ename}.items.{e}.")]
                small = [k for k in keys if k.rsplit(".", 1)[1] == "cb"]
                for k in small:                         # codebooks are tiny: always resident
                    assign(k, ck.tensor(k))
                big = [k for k in keys if k not in small]
                nbytes = sum(ck.where[k][4] - ck.where[k][3] for k in big)
                pre = f"{ename}.items.{e}."
                pager.register((li, e), {"gate_up": ex.gate_up, "down": ex.down}, nbytes,
                               lambda big=big, pre=pre: {k[len(pre):]: ck.tensor(k) for k in big},
                               dense=dense == "all")
            if cache_bias > 0:
                parent = named[ename.rsplit(".", 1)[0]]
                attr = router_attr(parent)
                if attr is None:
                    raise ValueError(f"{ename}: no router found next to the experts for cache_bias")
                setattr(parent, attr, CacheAwareRouter(getattr(parent, attr), qe, cache_bias))
        model.expert_pager = pager
    emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    if hasattr(model, "tie_weights") and not isinstance(emb, Q.QBase):
        model.tie_weights()                # a quantized table is tied through QTiedHead already
    left = [k for k, t in model.state_dict().items() if t.is_meta and not k.startswith(paged or ("\0",))]
    if left:
        raise RuntimeError(f"{path}: tensors missing from the shards: {left[:6]}")
    try:
        from transformers import GenerationConfig
        model.generation_config = GenerationConfig.from_pretrained(path)
    except Exception:
        pass
    if next(model.parameters(), None) is None:
        # every tensor is quantized (an architecture without learnable norms): transformers
        # reads the model's dtype and device off its first parameter
        model.register_parameter("bantam_dtype", nn.Parameter(torch.empty(0, dtype=dtype), requires_grad=False))
    model.compress_manifest = man
    model.eval()
    if device is not None and pager is None:
        model = model.to(device)
    elif pager is not None:
        # everything but the paged experts moves now; their codes move when they are read
        held = {ename: qe.items for ename, qe in experts.items()}
        for qe in experts.values():
            qe.items = nn.ModuleList()
        model = model.to(pager.device)
        for ename, qe in experts.items():
            qe.items = held[ename]
            for ex in qe.items:
                for q in (ex.gate_up, ex.down):
                    q._buffers["cb"] = q.cb.to(pager.device)
    if dense in ("trunk", "all"):
        in_experts = {id(q) for qe in experts.values() for ex in qe.items for q in (ex.gate_up, ex.down)}
        for m in model.modules():
            if isinstance(m, Q.QLinear) and (id(m) not in in_experts or (dense == "all" and pager is None)):
                m.set_dense(True)
    return model


def save_compressed(model, state, out_dir, spec, source="", embed_bits=None):
    """Write an in-memory result of pipeline.compress (float model + state) as a compressed
    directory. The model is realized (its layers become QLinear) in the process."""
    os.makedirs(out_dir, exist_ok=True)
    realize(model, state)
    bname, blocks = find_blocks(model)
    shards = []
    for i, blk in enumerate(blocks):
        fn = f"block_{i:05d}.safetensors"
        _save({f"{bname}.{i}.{k}": v for k, v in blk.state_dict().items()}, os.path.join(out_dir, fn))
        shards.append(fn)
    if embed_bits is not None:
        Q.quantize_model(model, bits=embed_bits, embed_bits=embed_bits, min_numel=spec.min_numel,
                         bits_for=lambda name, kind, w: embed_bits if kind == "embedding" else None)
    rest_mods = _rest_modules(model, bname)
    rest, seen = {}, set()
    for name, t in model.state_dict().items():
        if name.startswith(bname + "."):
            continue
        ptr = (t.data_ptr(), tuple(t.shape))
        if t.numel() and ptr in seen:
            continue
        seen.add(ptr)
        rest[name] = t
    _save(rest, os.path.join(out_dir, "rest.safetensors"))
    model.config.save_pretrained(out_dir)
    b, n = state_bits(state)
    manifest = {"format": FORMAT, "source": source, "spec": dict(vars(spec)), "embed_bits": embed_bits,
                "blocks": bname, "shards": shards + ["rest.safetensors"],
                "modules": {**_manifest_modules(state), **rest_mods}, "bits_per_weight": b / max(n, 1),
                "quantized_weights": n,
                "bytes": sum(os.path.getsize(os.path.join(out_dir, f)) for f in shards + ["rest.safetensors"])}
    json.dump(manifest, open(os.path.join(out_dir, MANIFEST), "w"), indent=1)
    return manifest
