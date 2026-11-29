"""One tiny random model per architecture family through the whole compression path:
bantam's quantizer (one block at a time) -> compressed directory -> load -> generate,
expert paging for mixture-of-experts families, and a LoRA step on the low-bit base.
This is what "full support" in `bantam models` rests on (compress.catalog.TESTED)."""
import pytest
import torch

T = pytest.importorskip("transformers")
from bantamtrain import lora, qweights as Q  # noqa: E402
from bantamtrain.compress import catalog, moe, pipeline as P, store as S  # noqa: E402

V = 211
C = dict(vocab_size=V, hidden_size=64, num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=64)
G = dict(num_key_value_heads=2)

FAMILIES = {   # model_type -> (config class, model class, kwargs, is MoE)
    "llama": ("LlamaConfig", "LlamaForCausalLM", dict(intermediate_size=128, **G), False),
    "qwen2": ("Qwen2Config", "Qwen2ForCausalLM", dict(intermediate_size=128, **G), False),
    "qwen3": ("Qwen3Config", "Qwen3ForCausalLM", dict(intermediate_size=128, head_dim=16, **G), False),
    "mistral": ("MistralConfig", "MistralForCausalLM", dict(intermediate_size=128, head_dim=16, **G), False),
    "gemma2": ("Gemma2Config", "Gemma2ForCausalLM", dict(intermediate_size=128, head_dim=16, **G), False),
    "gemma3_text": ("Gemma3TextConfig", "Gemma3ForCausalLM", dict(intermediate_size=128, head_dim=16, **G), False),
    "phi3": ("Phi3Config", "Phi3ForCausalLM", dict(intermediate_size=128, pad_token_id=0, bos_token_id=1,
                                                   eos_token_id=2), False),
    "gpt2": ("GPT2Config", "GPT2LMHeadModel", dict(vocab_size=V, n_embd=64, n_layer=2, n_head=4, n_positions=64,
                                                   bos_token_id=0, eos_token_id=0), False),
    "mixtral": ("MixtralConfig", "MixtralForCausalLM", dict(intermediate_size=96, num_local_experts=6,
                                                            num_experts_per_tok=2, **G), True),
    "qwen2_moe": ("Qwen2MoeConfig", "Qwen2MoeForCausalLM", dict(
        intermediate_size=96, num_experts=6, num_experts_per_tok=2, moe_intermediate_size=48,
        shared_expert_intermediate_size=64, decoder_sparse_step=1, **G), True),
    "qwen3_moe": ("Qwen3MoeConfig", "Qwen3MoeForCausalLM", dict(
        intermediate_size=96, num_experts=6, num_experts_per_tok=2, moe_intermediate_size=48,
        decoder_sparse_step=1, head_dim=16, **G), True),
    "deepseek_v2": ("DeepseekV2Config", "DeepseekV2ForCausalLM", dict(
        intermediate_size=96, moe_intermediate_size=48, n_shared_experts=1, n_routed_experts=8,
        num_experts_per_tok=2, n_group=2, topk_group=1, first_k_dense_replace=0, kv_lora_rank=16,
        q_lora_rank=32, qk_rope_head_dim=8, v_head_dim=16, qk_nope_head_dim=8, num_key_value_heads=4), True),
    "deepseek_v3": ("DeepseekV3Config", "DeepseekV3ForCausalLM", dict(
        intermediate_size=96, moe_intermediate_size=48, n_shared_experts=1, n_routed_experts=8,
        num_experts_per_tok=2, n_group=2, topk_group=1, first_k_dense_replace=0, kv_lora_rank=16,
        q_lora_rank=32, qk_rope_head_dim=8, v_head_dim=16, qk_nope_head_dim=8, num_key_value_heads=4), True),
    "deepseek_v4": ("DeepseekV4Config", "DeepseekV4ForCausalLM", dict(
        num_hidden_layers=4, moe_intermediate_size=64, num_key_value_heads=1, head_dim=16, q_lora_rank=32,
        num_experts_per_tok=2, n_routed_experts=8, n_shared_experts=1, max_position_embeddings=256,
        sliding_window=8, o_groups=2, o_lora_rank=48, index_n_heads=4, index_head_dim=8, index_topk=8,
        num_nextn_predict_layers=0,
        layer_types=["sliding_attention", "compressed_sparse_attention", "heavily_compressed_attention",
                     "sliding_attention"],
        mlp_layer_types=["hash_moe", "moe", "moe", "moe"]), True),
    "gpt_oss": ("GptOssConfig", "GptOssForCausalLM", dict(
        intermediate_size=64, num_local_experts=6, num_experts_per_tok=2, head_dim=16, sliding_window=8, **G), True),
    "granitemoe": ("GraniteMoeConfig", "GraniteMoeForCausalLM", dict(
        intermediate_size=48, num_local_experts=6, num_experts_per_tok=2, **G), True),
    "olmoe": ("OlmoeConfig", "OlmoeForCausalLM", dict(
        intermediate_size=48, num_experts=6, num_experts_per_tok=2, **G), True),
    "glm4_moe": ("Glm4MoeConfig", "Glm4MoeForCausalLM", dict(
        intermediate_size=96, moe_intermediate_size=48, n_shared_experts=1, n_routed_experts=8,
        num_experts_per_tok=2, n_group=1, topk_group=1, first_k_dense_replace=0, head_dim=16, **G), True),
}


def build(family):
    cfg_name, model_name, kw, is_moe = FAMILIES[family]
    if not hasattr(T, cfg_name) or not hasattr(T, model_name):
        pytest.skip(f"this transformers has no {model_name}")
    torch.manual_seed(0)
    kw = dict(kw) if family == "gpt2" else {**C, **kw}
    return getattr(T, model_name)(getattr(T, cfg_name)(**kw)).eval(), is_moe


@pytest.fixture(scope="module")
def batches():
    g = torch.Generator().manual_seed(1)
    return [torch.randint(3, V, (4, 24), generator=g) for _ in range(4)]


def coverage(model):
    """Share of the block matrices' weights that ended up as codes: the rest are float
    tensors of two or more dimensions (small recurrent or mixing parameters at best, an
    unsupported expert layout at worst)."""
    coded = left = 0
    for mod in P.find_blocks(model)[1].modules():
        if isinstance(mod, Q.QBase):
            coded += mod.q.shape[0] * mod.cols
        for p in mod._parameters.values():
            if p is not None and p.dim() >= 2 and p.numel() >= 1024:
                left += p.numel()
    return coded / max(coded + left, 1)


def test_the_catalog_claims_only_tested_families():
    assert set(FAMILIES) <= catalog.TESTED            # the rest: SWEEP and SPECIAL below


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_family_end_to_end(family, batches, tmp_path):
    m, is_moe = build(family)
    assert m.config.model_type == family
    x = torch.randint(3, V, (2, 16), generator=torch.Generator().manual_seed(2))
    ref = m(input_ids=x).logits
    m.save_pretrained(tmp_path / "src")
    out = str(tmp_path / "out")
    man = S.stream_compress(str(tmp_path / "src"), out, P.Spec(bits=4, min_numel=1024, order="act"),
                            batches, log=None, embed_bits=8)
    assert man["quantized_weights"] > 0 and 4.0 < man["bits_per_weight"] < 4.7
    q = S.load_compressed(out)
    y = q(input_ids=x).logits
    assert torch.isfinite(y).all() and float((y - ref).norm() / ref.norm()) < 0.7
    assert coverage(q) > 0.9
    assert not any(isinstance(c, torch.nn.Linear) and not isinstance(c, Q.QBase) and c.weight.numel() >= 4096
                   for c in P.find_blocks(q)[1].modules())          # every block linear is packed
    gen = q.generate(x[:1, :4], max_new_tokens=3, do_sample=False)
    assert gen.shape[1] == 7
    experts = [e for e in q.modules() if isinstance(e, moe.QExperts)]
    assert bool(experts) == is_moe
    if is_moe:
        total = sum(ex.nbytes() for e in experts for ex in e.items)
        paged = S.load_compressed(out, expert_budget=total // 3)
        assert torch.equal(paged(input_ids=x).logits, y)
        assert paged.expert_pager.summary()["evictions"] > 0
    # LoRA on the low-bit base: the adapters train, the codes do not move
    rep = lora.apply_lora(q, 4, 8.0, 0.0, "all-linear", exclude=[r"\\.experts\\."])
    assert rep["wrapped"] > 0
    before = {n: b.clone() for n, b in q.named_buffers() if n.endswith(".q")}
    q.train()
    loss = q(input_ids=x, labels=x).loss
    loss.backward()
    grads = [p.grad for n, p in q.named_parameters() if "lora_B" in n and p.grad is not None]
    assert grads and any(float(g.abs().sum()) > 0 for g in grads)
    assert all(torch.equal(b, before[n]) for n, b in q.named_buffers() if n in before)


# ---------------------------------------------------------------- the wider sweep
# Every other causal-LM family of transformers 5.24 that goes through the same path as a
# tiny random model. SWEEP: built from one generic set of small sizes (only the fields a
# config has are passed); SPECIAL: families that need their own (multi-head latent
# attention ranks, layer types of hybrid stacks). Marked slow: about five minutes.
SWEEP = """
    afmoe apertus apertus1p5_text arcee aria_text beam biogpt bitnet bloom cohere cohere2 cohere2_moe cwm
    diffllama doge dory dots1 ernie4_5 ernie4_5_moe exaone exaone4 exaone_moe falcon falcon_h1 falcon_mamba
    flex_olmo flint gemma glm glm4 glm4_moe_lite gpt_neox gpt_neox_japanese granite granite_swa
    granitemoe_swa granitemoeshared helium hunyuan_v1_dense hunyuan_v1_moe hy_v3 hyperclovax inkling_text
    internlm3 iquestcoder jais2 kolibri1 laguna lara_mini lfm2 llama4_text mamba mellum mimo_v2_flash
    minimax minimax_m2 minimax_m3_vl_text ministral ministral3 modernbert-decoder nanochat nemotron
    nemotron_h olmo2 olmo3 opt persimmon phi phimoe rwkv sarvam_moe seed_oss smollm3 solar_open stablelm
    starcoder2 vaultgemma
""".split()
MLA = dict(kv_lora_rank=16, q_lora_rank=32, qk_rope_head_dim=8, v_head_dim=16, qk_nope_head_dim=8,
           num_key_value_heads=4)
SPECIAL = {
    "axk1": dict(**MLA),
    "axk2": dict(**MLA),
    "deepseek_v32": dict(**MLA),
    "glm_moe_dsa": dict(**MLA),
    "granitemoehybrid": dict(num_hidden_layers=4, layer_types=['mamba', 'attention', 'mamba', 'attention']),
    "jamba": dict(num_hidden_layers=8),
    "kimi_linear": dict(num_hidden_layers=4, layer_types=['linear_attention', 'full_attention', 'linear_attention', 'full_attention'], **MLA),
    "lfm2_moe": dict(num_hidden_layers=4, layer_types=['conv', 'full_attention', 'conv', 'full_attention']),
    "minicpm3": dict(**MLA),
    "qwen3_5_moe_text": dict(num_hidden_layers=4),
    "qwen3_5_text": dict(num_hidden_layers=4),
    "qwen3_next": dict(num_hidden_layers=4),
    "recurrent_gemma": dict(num_hidden_layers=4),
    "sarvam_mla": dict(**MLA),
    "youtu": dict(**MLA),
}
SWEEP_MOE = set("""
    afmoe aria_text axk1 axk2 cohere2_moe deepseek_v32 dots1 ernie4_5_moe exaone_moe flex_olmo glm4_moe_lite
    glm_moe_dsa granitemoe_swa granitemoehybrid granitemoeshared hunyuan_v1_moe hy_v3 inkling_text jamba
    kimi_linear kolibri1 laguna lara_mini lfm2_moe llama4_text mellum mimo_v2_flash minimax minimax_m2
    minimax_m3_vl_text nemotron_h phimoe qwen3_5_moe_text qwen3_next sarvam_mla sarvam_moe solar_open
""".split())
GENERIC = dict(vocab_size=V, hidden_size=64, num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=64,
               intermediate_size=128, num_key_value_heads=2, head_dim=16, pad_token_id=0, bos_token_id=1,
               eos_token_id=2, num_experts=6, num_local_experts=6, n_routed_experts=8, num_experts_per_tok=2,
               moe_intermediate_size=48, n_shared_experts=1, n_group=1, topk_group=1, first_k_dense_replace=0,
               decoder_sparse_step=1, shared_expert_intermediate_size=64, moe_num_experts=6, moe_topk=2, moe_k=2,
               num_experts_per_token=2)


def build_generic(family):
    """A tiny random model of `family` from the generic sizes (and its SPECIAL ones)."""
    import inspect
    from transformers import CONFIG_MAPPING
    if family not in CONFIG_MAPPING:
        pytest.skip(f"this transformers has no {family}")
    cls = CONFIG_MAPPING[family]
    fields = set(inspect.signature(cls.__init__).parameters)
    for base in cls.__mro__:
        fields |= set(getattr(base, "__annotations__", {}))
    kw = {k: v for k, v in GENERIC.items() if k in fields}
    kw.update(SPECIAL.get(family, {}))
    torch.manual_seed(0)
    return T.AutoModelForCausalLM.from_config(cls(**kw)).eval()


def test_the_catalog_lists_the_sweep():
    assert not set(SWEEP) & set(SPECIAL) and not (set(SWEEP) | set(SPECIAL)) & set(FAMILIES)
    assert catalog.TESTED == set(FAMILIES) | set(SWEEP) | set(SPECIAL)
    assert SWEEP_MOE <= set(SWEEP) | set(SPECIAL)


@pytest.mark.slow
@pytest.mark.parametrize("family", sorted(set(SWEEP) | set(SPECIAL)))
def test_sweep_family_end_to_end(family, batches, tmp_path):
    m = build_generic(family)
    assert sum(p.numel() for p in m.parameters()) < 12_000_000
    x = torch.randint(3, V, (2, 16), generator=torch.Generator().manual_seed(2))
    ref = m(input_ids=x).logits
    m.save_pretrained(tmp_path / "src")
    out = str(tmp_path / "out")
    man = S.stream_compress(str(tmp_path / "src"), out, P.Spec(bits=4, min_numel=1024, order="act"),
                            batches, log=None, embed_bits=8)
    assert man["quantized_weights"] > 0 and 4.0 < man["bits_per_weight"] < 4.7
    assert S.check_source(str(tmp_path / "src"))["ok"]
    q = S.load_compressed(out)
    y = q(input_ids=x).logits
    assert torch.isfinite(y).all() and float((y - ref).norm() / ref.norm()) < 0.7
    assert coverage(q) > 0.9
    assert not any(isinstance(c, torch.nn.Linear) and not isinstance(c, Q.QBase) and c.weight.numel() >= 4096
                   for c in P.find_blocks(q)[1].modules())
    assert q.generate(x[:1, :4], max_new_tokens=3, do_sample=False).shape[1] == 7
    experts = [e for e in q.modules() if isinstance(e, moe.QExperts)]
    assert bool(experts) == (family in SWEEP_MOE)
    if experts:
        total = sum(ex.nbytes() for e in experts for ex in e.items)
        paged = S.load_compressed(out, expert_budget=total // 3)
        assert torch.equal(paged(input_ids=x).logits, y)
    rep = lora.apply_lora(q, 4, 8.0, 0.0, "all-linear")
    assert rep["wrapped"] > 0
    q.train()
    q(input_ids=x, labels=x).loss.backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0
               for n, p in q.named_parameters() if "lora_B" in n)


# ---------------------------------------------------------------- expert layouts
ALL_MOE = sorted({f for f, v in FAMILIES.items() if v[3]} | SWEEP_MOE)


@pytest.mark.parametrize("family", ALL_MOE)
def test_qexperts_compute_what_the_family_s_experts_compute(family):
    """Layout reads orientation, gate, biases and calling convention off the module: a
    QExperts built from it and given the float weights must reproduce its outputs."""
    m = build(family)[0] if family in FAMILIES else build_generic(family)
    found = moe.find_experts(m)
    assert found, "no routed experts recognized"
    g = torch.Generator().manual_seed(0)
    for name, mod in found.items():
        lay = moe.layout(mod)
        first, second = getattr(mod, lay.first), getattr(mod, lay.second)
        assert first.shape[0] == second.shape[0] == lay.E and lay.M == (2 * lay.I if lay.gated else lay.I)
        qe = moe.QExperts.like(mod, ("c4", "c4"), (64, 64))
        for e, ex in enumerate(qe.items):
            ex.gate_up._dense, ex.down._dense = lay.orient(first.data[e]).clone(), lay.orient(second.data[e]).clone()
            assert ex.gate_up._dense.shape == (lay.M, lay.H) and ex.down._dense.shape == (lay.H, lay.I)
        n, k = 11, 2
        x = torch.randn(n, lay.H, generator=g)
        idx = torch.stack([torch.randperm(lay.E, generator=g)[:k] for _ in range(n)])
        w = torch.rand(n, k, generator=g)
        if lay.dense:                                   # every expert's copy of the tokens, scaled by its score
            score = torch.zeros(n, lay.E).scatter_(1, idx, w)
            args = (x.repeat(lay.E, 1) * score.t().reshape(-1, 1),)
        else:
            args = (x, idx, w)
        with torch.no_grad():
            ref, got = mod(*args), qe(*args)
        assert got.shape == ref.shape and float((got - ref).norm() / ref.norm()) < 1e-5, name
        _, routes = lay.routes(*args)
        assert {e for e, _, _ in routes} == set(idx.unique().tolist())
        break                                           # one experts module per family is enough


def test_layout_reads_the_variants_off_the_module():
    cases = {"mixtral": (False, True, False, {}), "gpt_oss": (True, True, False, {"gate_up", "down"}),
             "aria_text": (True, True, False, set()), "llama4_text": (True, True, True, set()),
             "nemotron_h": (False, False, False, set()), "minimax_m3_vl_text": (False, True, False, set())}
    for family, (transposed, gated, dense, biases) in cases.items():
        m = build(family)[0] if family in FAMILIES else build_generic(family)
        lay = moe.layout(next(iter(moe.find_experts(m).values())))
        assert (lay.transposed, lay.gated, lay.dense, set(lay.biases)) == (transposed, gated, dense, set(biases)), family
        assert lay.first == ("gate_up_proj" if gated else "up_proj")
    assert moe.layout(torch.nn.Linear(4, 4)) is None
