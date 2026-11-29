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
from .pipeline import Spec, compress, find_blocks, realize, say, state_bits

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

    def tensor(self, name, raw=False):
        """raw=True returns the tensor's bytes as uint8 in its shape (for 1-byte formats)."""
        fn, dt, shape, a, b = self.where[name]
        with open(os.path.join(self.path, fn), "rb") as f:
            f.seek(a)
            buf = bytearray(b - a)
            f.readinto(buf)
        dtype = torch.uint8 if raw else Q._ST_DTYPES[dt]
        t = torch.frombuffer(buf, dtype=dtype) if b > a else torch.empty(0, dtype=dtype)
        return t.reshape(shape)


class _Source:
    """Loads parts of a source checkpoint into a model whose parameters are on the meta
    device. Checkpoint keys are mapped to parameter names with transformers' own conversion
    rules (renamed modules, per-expert tensors merged into 3-D parameters), so every model
    family loads the way from_pretrained would load it."""

    def __init__(self, model, ck, dtype):
        self.model, self.ck, self.dtype = model, ck, dtype
        self.prefix = getattr(model, "base_model_prefix", "")
        meta = model.state_dict()
        self.mapping, self.target = [], {}
        # MXFP4-packed weights (compressed-tensors "mxfp4-pack-quantized", e.g. Kimi K3's
        # routed experts) are read as the float weights they encode
        self.packed = {k[:-len("_packed")]: (k, k[:-len("_packed")] + "_scale") for k in ck.where
                       if k.endswith(".weight_packed") and k[:-len("_packed")] + "_scale" in ck.where}
        side = {x for pair in self.packed.values() for x in pair}
        # block-scaled FP8 (DeepSeek-V3): an F8_E4M3 weight next to its weight_scale_inv
        self.fp8 = {k: k + "_scale_inv" for k, v in ck.where.items()
                    if v[1] == "F8_E4M3" and k + "_scale_inv" in ck.where}
        side |= set(self.fp8.values())
        keys = [k for k in ck.where if k not in side] + list(self.packed)
        try:
            from transformers.conversion_mapping import get_checkpoint_conversion_mapping
            from transformers.core_model_loading import (WeightConverter, WeightRenaming,
                                                         rename_source_key)
            self.mapping = get_checkpoint_conversion_mapping(model.config.model_type) or []
            ren = [m for m in self.mapping if isinstance(m, WeightRenaming)]
            conv = [m for m in self.mapping if isinstance(m, WeightConverter)]
            for k in keys:
                rk, _ = rename_source_key(k, ren, conv, self.prefix, meta)
                if rk not in meta and k in meta:
                    rk, _ = rename_source_key(k, [], [], self.prefix, meta)
                self.target[k] = rk
            self.hf = True
        except ImportError:                       # older transformers: names match directly
            self.hf = False
            for k in keys:
                alt = k[len(self.prefix) + 1:] if k.startswith(self.prefix + ".") else f"{self.prefix}.{k}"
                self.target[k] = k if k in meta else alt

    def _read(self, key):
        if key in self.fp8:
            from .fp8 import decode as fp8_decode
            return fp8_decode(self.ck.tensor(key, raw=True), self.ck.tensor(self.fp8[key]))
        if key not in self.packed:
            return self.ck.tensor(key)
        from .mxfp4 import decode
        packed, scale = (self.ck.tensor(k) for k in self.packed[key])
        return decode(packed, scale, group=2 * packed.shape[1] // scale.shape[1])

    def load(self, want):
        """Materialize every parameter whose name satisfies want(name)."""
        keys = [k for k, t in self.target.items() if want(t)]
        if not keys:
            return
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


def _dematerialize(module):
    for sub in module.modules():
        for pname, p in list(sub._parameters.items()):
            if p is not None and not p.is_meta:
                sub._parameters[pname] = nn.Parameter(
                    torch.empty(p.shape, dtype=p.dtype, device="meta"), requires_grad=False)


def _save(tensors, path):
    from safetensors.torch import save_file
    save_file({k: v.detach().contiguous() for k, v in tensors.items()}, path, metadata={"format": "pt"})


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
                    full in qexperts and pname in ("gate_up_proj", "down_proj")):
                continue
            out[f"{full}.{pname}"] = p.data if isinstance(p, nn.Parameter) else p
    return out


def _manifest_modules(state):
    return {n: {"bits": e["bits"], "block": e["block"], "conv1d": bool(e.get("conv1d")),
                "rank": 0 if e.get("lr_a") is None else int(e["lr_a"].shape[1]),
                "err": e.get("err"), **({"tokens": e["tokens"]} if "tokens" in e else {})}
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


def stream_compress(src, out_dir, spec, batches, dtype=torch.float32, embed_bits=8, log=say,
                    recover_fn=None, **hub_kw):
    """Quantize the model at `src` (a hub id or a local directory with .safetensors
    weights) into out_dir, holding one decoder block in memory at a time. embed_bits:
    format of the embedding table and an untied head (8, "c4", ... or None for float).
    Returns the manifest."""
    from transformers import AutoConfig, AutoModelForCausalLM
    path = Q._resolve(src, hub_kw)
    os.makedirs(out_dir, exist_ok=True)
    ck = LocalCheckpoint(path)
    config = AutoConfig.from_pretrained(path)
    with Q._params_on_meta():
        model = AutoModelForCausalLM.from_config(config, dtype=dtype)
    model.eval()
    bname, blocks = find_blocks(model)
    source = _Source(model, ck, dtype)
    # everything outside the blocks is needed to reach the first block: embeddings, norms
    source.load(lambda name: not name.startswith(bname + "."))
    if hasattr(model, "tie_weights"):
        model.tie_weights()
    shards, state_meta, bits_n = [], {}, [0, 0]

    def load_block(i, blk):
        source.load(lambda name: name.startswith(f"{bname}.{i}."))
        left = [n for n, p in blk.named_parameters() if p.is_meta]
        if left:
            raise KeyError(f"{bname}.{i}: not in the checkpoint: {left[:4]}")

    def drop_block(i, blk, entries):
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
             recover_fn=recover_fn, after_capture=quantize_rest)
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
                "tied_head": bool(rest_report and rest_report.get("tied_head"))}
    json.dump(manifest, open(os.path.join(out_dir, MANIFEST), "w"), indent=1)
    return manifest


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
    from transformers import AutoConfig, AutoModelForCausalLM
    from .moe import CacheAwareRouter, Pager, QExperts, router_attr
    man = json.load(open(os.path.join(path, MANIFEST)))
    if man["format"] > FORMAT:
        raise ValueError(f"{path}: compressed format {man['format']} is newer than this build")
    config = AutoConfig.from_pretrained(path)
    with Q._params_on_meta():
        model = AutoModelForCausalLM.from_config(config, dtype=dtype, **model_kw)
    mods = man["modules"]

    def bits_for(name, kind, w):                       # exactly what the manifest lists
        m = mods.get(name)
        return None if m is None else (m["bits"], m["block"])

    Q.quantize_model(model, bits=8, embed_bits=8, min_numel=0, bits_for=bits_for)
    named = dict(model.named_modules())
    experts = {}
    for name in mods:                                  # quantized Experts modules
        if ".items." in name:
            experts.setdefault(name.split(".items.")[0], None)
    for ename in experts:
        parent = named[ename.rsplit(".", 1)[0]]
        mod = getattr(parent, ename.rsplit(".", 1)[1])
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
