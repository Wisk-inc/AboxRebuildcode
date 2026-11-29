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


def test_the_catalog_claims_only_tested_families():
    assert catalog.TESTED == set(FAMILIES)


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
