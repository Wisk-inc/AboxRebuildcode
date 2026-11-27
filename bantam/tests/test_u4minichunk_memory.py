"""memory.py with the mini-sequence MLP: measured constants, scoreboard and fine-tune rows,
the longest sequence per row, and the default tables unchanged."""
import contextlib
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bantamtrain import memory  # noqa: E402
from bantamtrain.minichunk import enable_mlp_chunk  # noqa: E402
from bantamtrain.models import ZoomGPT  # noqa: E402


def test_chunked_constants_match_zoomgpt():
    def per_layer(amp, B=2, T=96, d=128):
        got = {}
        for L in (2, 4):
            torch.manual_seed(0)
            m = ZoomGPT(512, d, L, 4, mlp_chunk=32)
            if not amp:
                m = m.to(torch.bfloat16)
            shapes = {s for p in m.parameters() for s in (tuple(p.shape), tuple(p.shape[::-1]))}
            x = torch.randint(0, 512, (B, T))

            def run():
                ctx = torch.autocast("cpu", dtype=torch.bfloat16) if amp else contextlib.nullcontext()
                with ctx:
                    h = m.hidden(x, 1)
                h.float().sum()
            _, saved = memory.measure_saved_bytes(run, list(m.parameters()))
            got[L] = sum(b for shape, _, b in saved if shape not in shapes)
        return (got[4] - got[2]) / (2 * B * T * d)

    for amp, key in ((True, "amp"), (False, "bf16")):
        coef = per_layer(amp)
        assert 0.95 * coef <= memory.ZOOM_ACT_MLP_CHUNK[key] <= 1.1 * coef, (key, coef)
        assert memory.ZOOM_ACT_MLP_CHUNK[key] < 0.6 * memory.ZOOM_ACT[key]


def test_chunked_constants_match_hf_llama():
    transformers = pytest.importorskip("transformers")
    from bantamtrain.lora import apply_lora

    def per_layer(dropout, B=2, T=96, d=128):
        got = {}
        for L in (2, 4):
            torch.manual_seed(0)
            cfg = transformers.LlamaConfig(vocab_size=512, hidden_size=d, intermediate_size=344,
                                           num_hidden_layers=L, num_attention_heads=4,
                                           num_key_value_heads=4, max_position_embeddings=128)
            m = transformers.LlamaForCausalLM(cfg).to(torch.bfloat16)
            apply_lora(m, 8, 16, dropout, "all-linear")
            enable_mlp_chunk(m, 32)
            m.train()
            shapes = {s for mod in m.modules() if hasattr(mod, "in_features")
                      for s in ((mod.out_features, mod.in_features), (mod.in_features, mod.out_features))}
            x = torch.randint(0, 512, (B, T))

            def run():
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    m.model(input_ids=x).last_hidden_state.float().sum()
            _, saved = memory.measure_saved_bytes(run, list(m.parameters()))
            got[L] = sum(b for shape, _, b in saved if shape not in shapes)
        return (got[4] - got[2]) / (2 * B * T * d)

    c0, c5 = per_layer(0.0), per_layer(0.05)
    assert abs(memory.HF_ACT_MLP_CHUNK["lora"] - c0) <= 0.05 * c0
    assert abs(memory.HF_ACT_MLP_CHUNK["lora_dropout"] - (c5 - c0)) <= 0.05 * (c5 - c0)


def test_default_tables_unchanged_and_chunked_rows():
    base, off = memory.scoreboard(), memory.scoreboard(mlp_chunk=0)
    for a, b in zip(base["rows"], off["rows"]):
        assert a == b
    assert "MLP chunk" not in memory.fmt(base, 1e11)
    on = memory.scoreboard(mlp_chunk=2048)
    N, L, d = on["params"], on["layers"], on["d"]
    r1, r2 = base["rows"][1], on["rows"][1]
    assert on["rows"][0] == base["rows"][0]                     # the standard row stays standard
    assert "MLP chunk" in r2["config"] and r2["max_micro"] >= 1.9 * r1["max_micro"]
    assert r2["per_seq_bytes"] == pytest.approx(20.6 * L * 2048 * d)
    assert r2["fixed_bytes"] - r1["fixed_bytes"] == pytest.approx(2048 * 4 * d * 2 * 4.0)
    assert r2["flops"] - r1["flops"] == pytest.approx(8 * L * d * d * 1e11)
    # 16K context: rows 2-5 need full recompute without it, not with it
    long0, long1 = memory.scoreboard(seq=16384), memory.scoreboard(seq=16384, mlp_chunk=2048)
    for a, b in zip(long0["rows"][1:], long1["rows"][1:]):
        assert a["ckpt"] and not b["ckpt"] and b["days"] < 0.9 * a["days"]
    for a, b in zip(base["rows"][1:], on["rows"][1:]):
        assert b["max_seq"]["ckpt"] > 1.25 * a["max_seq"]["ckpt"]
        assert b["max_seq"]["no_ckpt"] > 1.9 * a["max_seq"]["no_ckpt"]
    assert base["rows"][0]["max_seq"] == {"ckpt": 0, "no_ckpt": 0}     # static memory alone overflows


def test_max_seq_is_the_longest_that_fits():
    for mc in (0, 1024):
        sb = memory.scoreboard(mlp_chunk=mc)
        for i, r in enumerate(sb["rows"][1:], 1):
            n = r["max_seq"]["ckpt"]
            at, over = (memory.scoreboard(seq=s, mlp_chunk=mc)["rows"][i] for s in (n, n + 16))
            assert at["fits"] and at["ckpt"] and not over["fits"]
            n = r["max_seq"]["no_ckpt"]
            at, over = (memory.scoreboard(seq=s, mlp_chunk=mc)["rows"][i] for s in (n, n + 16))
            assert at["fits"] and not at["ckpt"] and over["ckpt"]


def test_finetune_rows_shrink_and_default_unchanged():
    L, N = memory.model_dims(1e9, 2048, 32000)
    plain = memory.finetune_table(N, 2048, L, 4096, 4, 24)
    assert plain == memory.finetune_table(N, 2048, L, 4096, 4, 24, mlp_chunk=0)
    chunked = memory.finetune_table(N, 2048, L, 4096, 4, 24, mlp_chunk=2048)
    for a, b in zip(plain, chunked):
        assert b["act_gb"] < a["act_gb"] and b["static_gb"] == a["static_gb"]
    no_ck = [(a, b) for a, b in zip(plain, chunked) if a["ckpt"] == "no"]
    assert all(b["act_gb"] < 0.7 * a["act_gb"] for a, b in no_ck)


def test_memory_cli_mlp_chunk_and_max_seq(capsys):
    assert memory.main(["--mlp_chunk", "2048", "--max_seq"]) == 0
    out = capsys.readouterr().out
    assert "MLP chunk" in out and "longest sequence at micro-batch 1" in out
    assert memory.main([]) == 0
    out = capsys.readouterr().out
    assert "MLP chunk" not in out and "longest sequence" not in out
    assert memory.main(["--finetune", "--params", "1e9", "--gpu_gb", "24", "--mlp_chunk", "1024"]) == 0
