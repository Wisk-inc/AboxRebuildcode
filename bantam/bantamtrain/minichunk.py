"""Mini-sequence MLP: run a transformer's feed-forward block a few tokens at a time.

    from bantamtrain.minichunk import chunked_ffn, enable_mlp_chunk
    y = chunked_ffn(fn, x, chunk=1024)     # = fn(x); fn's hidden never exists for all of x
    enable_mlp_chunk(model, 1024)          # ZoomGPT blocks, or every `.mlp` of an HF model

The MLP's hidden activation (4d wide in ZoomGPT, a 2.7-3.5d gate/up pair in Llama-style
models) is the largest tensor a block keeps for backward. The MLP is position-wise, so it
can be computed chunk by chunk: the (..., d) input is flattened to tokens and split into
chunks of `chunk` tokens; each chunk runs under torch.utils.checkpoint, which keeps only its
input, and the outputs are concatenated. In backward each chunk's forward is recomputed (up
to the last layer, whose output backward does not need) and differentiated on its own, so
the hidden exists for one chunk at a time, in forward and in backward. Mini-Sequence
Transformer (Luo et al. 2024, arXiv:2407.15892) does this for the MLP and the LM head;
Blockwise Parallel Transformer (Liu & Abbeel 2023, arXiv:2305.19370) fuses a blockwise FFN
with blockwise attention. The LM-head half is bantamtrain.losses.chunked_cross_entropy.

Cost: one extra forward of the MLP's first layer(s) per step (ZoomGPT: 8d^2 FLOPs per token
per layer, +11 % of the body's training FLOPs) and a loop over chunks. Exact: each output row
is computed from the same input row by the same ops; only the weight-gradient sums run over
chunks (summation order) and matmul kernels may block a smaller M differently. Dropout inside
the MLP draws the same masks in recompute (preserve_rng_state), but not the masks an
unchunked forward would draw. Inputs of at most `chunk` tokens take fn(x) unchanged.
"""
import torch
from torch.utils.checkpoint import checkpoint

MLP_NAMES = ("mlp",)       # HF decoder layers: Llama/Qwen/Mistral/Gemma/SmolLM, GPT-2/Neo


def chunked_ffn(fn, x, chunk, preserve_rng_state=True):
    """fn(x) for a position-wise fn over x (..., d), computed `chunk` tokens at a time.

    With grad enabled every chunk is checkpointed (its hidden is recomputed in backward);
    without, chunks just run one after another. Each chunk is passed as (1, n, d), so modules
    that unpack (batch, seq, dim) work. chunk <= 0 or x with <= chunk tokens: fn(x)."""
    n = x[..., 0].numel()
    if chunk <= 0 or n <= chunk:
        return fn(x)
    parts = x.reshape(1, n, x.shape[-1]).split(chunk, dim=1)
    if torch.is_grad_enabled():
        outs = [checkpoint(fn, p, use_reentrant=False, preserve_rng_state=preserve_rng_state)
                for p in parts]
    else:
        outs = [fn(p) for p in parts]
    if not all(torch.is_tensor(o) for o in outs):
        raise TypeError("mlp_chunk: the MLP must return one tensor per call")
    out = torch.cat(outs, dim=1)
    return out.view(*x.shape[:-1], out.shape[-1])


_SUBCLASSES = {}


def _chunked_class(cls):
    """A subclass of cls whose forward(x) is chunked_ffn(cls.forward, x, self.mlp_chunk)."""
    sub = _SUBCLASSES.get(cls)
    if sub is None:
        def forward(self, *args, **kwargs):
            vals = args + tuple(kwargs.values())
            if len(vals) != 1 or not torch.is_tensor(vals[0]):     # not mlp(hidden_states)
                return cls.forward(self, *args, **kwargs)
            key = next(iter(kwargs), None)
            fn = ((lambda t: cls.forward(self, t)) if key is None
                  else (lambda t: cls.forward(self, **{key: t})))
            return chunked_ffn(fn, vals[0], self.mlp_chunk)
        sub = type(cls.__name__, (cls,), {"forward": forward, "__module__": cls.__module__,
                                          "_bantam_mlp_base": cls})
        _SUBCLASSES[cls] = sub
    return sub


def enable_mlp_chunk(model, chunk, names=MLP_NAMES):
    """Turn the mini-sequence MLP on (chunk > 0 tokens) or off (0), in place; returns the
    number of MLPs changed. ZoomGPT: sets every block's mlp_chunk (fc, activation, fc_out and
    the pre-MLP RMSNorm run per chunk). Any other model (Hugging Face): every submodule whose
    attribute name is in `names` gets a subclass of its own class whose forward runs per
    chunk (LoRA adapters, quantized linears and dropout inside it included; mixture-of-experts
    blocks, which have .experts, are skipped). Parameter names, state_dict and deepcopy are
    unchanged; pickling the whole module object is not supported (save state_dicts)."""
    chunk = int(chunk)
    if chunk < 0:
        raise ValueError(f"mlp_chunk must be >= 0, got {chunk}")
    blocks = getattr(model, "blocks", None)
    if blocks is not None and all(hasattr(b, "ffn") for b in blocks):
        for b in blocks:
            b.mlp_chunk = chunk
        if hasattr(model, "_config"):
            model._config.pop("mlp_chunk", None)
            if chunk:
                model._config["mlp_chunk"] = chunk
        return len(blocks)
    count = 0
    for name, m in list(model.named_modules()):
        if not name or name.rsplit(".", 1)[-1] not in names or hasattr(m, "experts"):
            continue                    # MoE blocks: routers and their output hooks run per call
        base = getattr(type(m), "_bantam_mlp_base", type(m))
        m.__class__ = _chunked_class(base) if chunk else base
        if chunk:
            m.mlp_chunk = chunk
        else:
            m.__dict__.pop("mlp_chunk", None)
        count += 1
    return count


def measure_peak_bytes(fn):
    """(fn(), peak bytes) where peak = the highest total size of the CPU tensors allocated
    while fn runs that are alive at the same time, minus what fn freed of earlier ones
    (torch.profiler memory events: the PyTorch allocator's view, independent of malloc
    caching; tensors that existed before fn count only once freed). CPU only."""
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        out = fn()
    evs = [e for e in prof.profiler.kineto_results.events() if e.name() == "[memory]"
           and e.device_type() == torch.autograd.DeviceType.CPU]
    cur = peak = 0
    for e in sorted(evs, key=lambda e: e.start_ns()):     # stable: same-time events keep order
        cur += e.nbytes()
        peak = max(peak, cur)
    return out, peak
