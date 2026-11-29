"""Mini-sequence MLP on Hugging Face models (enable_mlp_chunk, bantam finetune --mlp_chunk) and
bantam pretrain --mlp_chunk end to end."""
import copy
import json
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bantamtrain.minichunk import enable_mlp_chunk  # noqa: E402

transformers = pytest.importorskip("transformers")


def _llama(dtype=torch.float64):
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=86,
                                   num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                   max_position_embeddings=128)
    return transformers.LlamaForCausalLM(cfg).to(dtype)


@pytest.mark.parametrize("ckpt", [False, True])
@pytest.mark.parametrize("quant", [None, 8])
def test_lora_loss_and_gradients_match_unchunked(ckpt, quant):
    from bantamtrain import finetune as ft
    from bantamtrain.lora import apply_lora
    from bantamtrain.qweights import quantize_model
    m = _llama()
    if quant:
        quantize_model(m, quant, min_numel=1024)
    apply_lora(m, 4, 8, 0.0, "all-linear")
    with torch.no_grad():                        # B != 0, so the adapters see real gradients
        for n, p in m.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.02)
    c = copy.deepcopy(m)
    assert enable_mlp_chunk(c, 13) == 2
    assert type(c.model.layers[0].mlp).__name__ == "LlamaMLP"
    assert list(c.state_dict()) == list(m.state_dict())
    if ckpt:
        assert ft.enable_grad_ckpt(m) and ft.enable_grad_ckpt(c)
    m.train()
    c.train()
    x, y = torch.randint(0, 128, (2, 40)), torch.randint(0, 128, (2, 40))
    la, lb = ft.lm_loss(m, x, y, 16), ft.lm_loss(c, x, y, 16)
    la.backward()
    lb.backward()
    assert torch.allclose(la, lb, rtol=1e-12)
    ga = {n: p.grad for n, p in m.named_parameters() if p.grad is not None}
    gb = {n: p.grad for n, p in c.named_parameters() if p.grad is not None}
    assert ga.keys() == gb.keys() and ga
    for n in ga:                                  # adapters are fp32: rounding of fp32 sums
        assert torch.allclose(ga[n].double(), gb[n].double(), rtol=1e-5, atol=1e-9), n


def test_gpt2_conv1d_kwargs_deepcopy_and_disable():
    torch.manual_seed(0)
    cfg = transformers.GPT2Config(vocab_size=128, n_embd=32, n_layer=2, n_head=4, n_positions=64)
    m = transformers.GPT2LMHeadModel(cfg).double().eval()
    c = copy.deepcopy(m)
    assert enable_mlp_chunk(c, 8) == 2
    x = torch.randint(0, 128, (2, 40))
    with torch.no_grad():
        assert torch.allclose(m(x).logits, c(x).logits, rtol=0, atol=1e-12)
        mlp, h = c.transformer.h[0].mlp, torch.randn(2, 40, 32, dtype=torch.float64)
        assert torch.allclose(mlp(hidden_states=h), m.transformer.h[0].mlp(h), atol=1e-12)
    d = copy.deepcopy(c)
    assert d.transformer.h[1].mlp.mlp_chunk == 8 and type(d.transformer.h[1].mlp) is type(mlp)
    assert enable_mlp_chunk(c, 0) == 2
    assert type(c.transformer.h[0].mlp) is transformers.models.gpt2.modeling_gpt2.GPT2MLP
    assert "mlp_chunk" not in vars(c.transformer.h[0].mlp)
    assert enable_mlp_chunk(c, 16) == 2 and c.transformer.h[0].mlp.mlp_chunk == 16


def test_moe_blocks_and_models_without_mlps_are_left_alone():
    class MoE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = torch.nn.ModuleList([torch.nn.Linear(4, 4)])

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = MoE()
    net = torch.nn.Sequential(Layer())
    assert enable_mlp_chunk(net, 8) == 0 and type(net[0].mlp) is MoE
    assert enable_mlp_chunk(torch.nn.Linear(3, 3), 8) == 0


def test_finetune_cli_mlp_chunk(tmp_path):
    from test_finetune_fixtures import rows, run_args, save_model_dir, write_jsonl
    from bantamtrain import finetune as ft
    md = save_model_dir(tmp_path / "m", "chatml")
    data = write_jsonl(tmp_path / "d.jsonl", rows(16))
    logs = {}
    for mc in (0, 24):
        out = tmp_path / f"o{mc}"
        ft.main(run_args(md, data, out, "--max_steps", 3, "--lr", 1e-2, "--mlp_chunk", mc,
                         "--grad_ckpt", int(mc > 0)))
        logs[mc] = json.load(open(out / "log.json"))
    assert "mlp_chunk" not in logs[0]["report"]
    assert logs[24]["report"]["mlp_chunk"] == {"chunk": 24, "mlps": 2}
    assert logs[24]["args"]["mlp_chunk"] == 24
    assert [t["loss"] for t in logs[24]["train"]] == pytest.approx(
        [t["loss"] for t in logs[0]["train"]], rel=1e-4)
    with pytest.raises(SystemExit) as e:
        ft.main(run_args(md, data, tmp_path / "bad", "--mlp_chunk", -1))
    assert e.value.code == 2


def test_pretrain_cli_mlp_chunk(tmp_path):
    from test_pretrain_cli import TINY, make_data
    from bantamtrain.cli import pretrain
    data = make_data(tmp_path / "tok")
    out = str(tmp_path / "out")
    threads, rng = torch.get_num_threads(), torch.get_rng_state()
    try:
        for name, extra in (("a", []), ("b", ["--mlp_chunk", "40"])):
            argv = ["--data", data, "--budget", "5e8", "--name", name, "--out", out,
                    "--zoom", "2:0.5,1:0.5"] + TINY + extra
            assert pretrain.main(argv) == 0
        a, b = (json.load(open(os.path.join(out, f"{n}.json"))) for n in "ab")
        assert a["args"]["mlp_chunk"] == 0 and b["args"]["mlp_chunk"] == 40
        assert b["final_val_loss"] == pytest.approx(a["final_val_loss"], rel=1e-5)
        assert [t["loss"] for t in b["train"]] == pytest.approx([t["loss"] for t in a["train"]], rel=1e-4)
        assert b["model_flops"] == a["model_flops"]               # same budget, same steps
        assert b["model_flops_exact"] > a["model_flops_exact"]    # fc recomputed per chunk
        assert pretrain.build_model(b["args"], 64).blocks[0].mlp_chunk == 40
        assert pretrain.build_model(a["args"], 64).blocks[0].mlp_chunk == 0
        with pytest.raises(SystemExit) as e:
            pretrain.main(argv[:-1] + ["-3"])
        assert e.value.code == 2
    finally:
        torch.set_num_threads(threads)
        torch.set_rng_state(rng)
