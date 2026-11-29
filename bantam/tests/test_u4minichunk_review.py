"""Review of the mini-sequence MLP: recompute reuses the forward's dropout masks on HF models,
keyword calls are chunked too, and memory.py plans a micro-batch of at most mlp_chunk tokens
(or a sequence that short) without the chunk, as bantamtrain.minichunk runs it."""
import copy
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bantamtrain import memory, minichunk  # noqa: E402
from bantamtrain.minichunk import enable_mlp_chunk  # noqa: E402


def test_hf_lora_dropout_recompute_reuses_the_forward_masks(monkeypatch):
    """Same chunks with and without recompute: the forward draws the same masks, so the
    gradients agree only if the recompute restores the RNG (preserve_rng_state)."""
    transformers = pytest.importorskip("transformers")
    from bantamtrain.lora import apply_lora
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=86,
                                   num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, max_position_embeddings=128)
    m = transformers.LlamaForCausalLM(cfg).double()
    apply_lora(m, 4, 8, 0.3, "all-linear")
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.02)
    assert enable_mlp_chunk(m, 13) == 2
    m.train()
    x = torch.randint(0, 128, (2, 40))
    grads = []
    for recompute in (True, False):
        if not recompute:
            monkeypatch.setattr(minichunk, "checkpoint", lambda fn, t, **kw: fn(t))
        m.zero_grad(set_to_none=True)
        torch.manual_seed(1)
        m(input_ids=x, labels=x).loss.backward()
        grads.append({n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys() and grads[0]
    for n in grads[0]:
        assert torch.allclose(grads[0][n], grads[1][n], rtol=0, atol=1e-13), n


def test_hf_keyword_call_is_chunked(monkeypatch):
    transformers = pytest.importorskip("transformers")
    cfg = transformers.GPT2Config(vocab_size=64, n_embd=16, n_layer=1, n_head=2, n_positions=64)
    mlp = transformers.GPT2LMHeadModel(cfg).double().eval().transformer.h[0].mlp
    ref = copy.deepcopy(mlp)
    enable_mlp_chunk(torch.nn.ModuleDict({"mlp": mlp}), 8)
    calls, real = [], minichunk.checkpoint
    monkeypatch.setattr(minichunk, "checkpoint", lambda *a, **k: calls.append(1) or real(*a, **k))
    h = torch.randn(2, 20, 16, dtype=torch.float64, requires_grad=True)
    y = mlp(hidden_states=h)
    assert len(calls) == 5 and torch.allclose(y, ref(h), atol=1e-12)       # 40 tokens / 8


def test_scoreboard_plans_unchunked_when_one_chunk_holds_the_micro_batch():
    base, never = memory.scoreboard(seq=16384), memory.scoreboard(seq=16384, mlp_chunk=10 ** 6)
    keys = ("ckpt", "max_micro", "days", "flops", "per_seq_bytes", "fixed_bytes", "max_seq")
    for a, b in zip(base["rows"], never["rows"]):
        assert {k: a[k] for k in keys} == {k: b[k] for k in keys}
    assert "MLP unchunked" in never["rows"][1]["note"]
    # chunk = seq: micro-batch 1 is not chunked, so it does not fit without recompute;
    # with recompute the micro-batch holds several sequences and the chunk is active again
    same = memory.scoreboard(seq=16384, mlp_chunk=16384)
    for a, b in zip(base["rows"][1:], same["rows"][1:]):
        assert b["ckpt"] and b["max_micro"] > a["max_micro"] and b["flops"] > a["flops"]
    # a sequence of at most mlp_chunk tokens is planned unchunked in max_seq
    sb0, sb1 = memory.scoreboard(), memory.scoreboard(mlp_chunk=50000)
    for a, b in zip(sb0["rows"][1:], sb1["rows"][1:]):
        assert b["max_seq"]["no_ckpt"] == a["max_seq"]["no_ckpt"] < 50000
        assert b["max_seq"]["ckpt"] > a["max_seq"]["ckpt"] > 50000


def test_finetune_table_unchunked_when_the_micro_batch_fits_one_chunk():
    L, N = memory.model_dims(1e9, 2048, 32000)
    plain = memory.finetune_table(N, 2048, L, 2048, 1, 24)
    assert memory.finetune_table(N, 2048, L, 2048, 1, 24, mlp_chunk=2048) == plain
    chunked = memory.finetune_table(N, 2048, L, 2048, 1, 24, mlp_chunk=2047)
    assert all(b["act_gb"] < a["act_gb"] for a, b in zip(plain, chunked) if a["ckpt"] == "no")
