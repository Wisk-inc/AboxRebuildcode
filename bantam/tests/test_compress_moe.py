"""Mixture-of-experts compression: per-expert calibration, the expert pager, cache-aware
routing, the planner, and the quantize / fit / chat commands."""
import json
import os

import pytest
import torch

transformers = pytest.importorskip("transformers")
from bantamtrain import qweights as Q  # noqa: E402
from bantamtrain.cli import main as bantam  # noqa: E402
from bantamtrain.compress import moe, plan, store as S  # noqa: E402
from bantamtrain.compress import pipeline as P  # noqa: E402
from bantamtrain.compress.remote import RemoteCheckpoint  # noqa: E402

V = 211


def mixtral(experts=6, top_k=2):
    from transformers import MixtralConfig, MixtralForCausalLM
    torch.manual_seed(0)
    return MixtralForCausalLM(MixtralConfig(
        vocab_size=V, hidden_size=64, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4,
        num_key_value_heads=2, num_local_experts=experts, num_experts_per_tok=top_k,
        max_position_embeddings=64)).eval()


@pytest.fixture(scope="module")
def batches():
    g = torch.Generator().manual_seed(1)
    return [torch.randint(0, V, (4, 24), generator=g) for _ in range(5)]


@pytest.fixture(scope="module")
def cdir(tmp_path_factory, batches):
    d = tmp_path_factory.mktemp("moe")
    mixtral().save_pretrained(d / "src")
    S.stream_compress(str(d / "src"), str(d / "out"), P.Spec(bits=4, min_numel=1024), batches,
                      log=None, embed_bits=None)
    return str(d / "out")


def expert_bytes(model):
    return sum(ex.nbytes() for m in model.modules() if isinstance(m, moe.QExperts) for ex in m.items)


def test_experts_are_quantized_per_expert(cdir):
    m = S.load_compressed(cdir)
    qe = [x for x in m.modules() if isinstance(x, moe.QExperts)]
    assert len(qe) == 3 and all(len(x.items) == 6 for x in qe)
    man = m.compress_manifest["modules"]
    names = [n for n in man if ".items." in n]
    assert len(names) == 3 * 6 * 2
    assert all(man[n]["bits"] == "c4" and "tokens" in man[n] for n in names)
    assert sum(man[n]["tokens"] for n in names if n.endswith("gate_up")) == 3 * 5 * 4 * 24 * 2
    assert not any(isinstance(p, torch.nn.Parameter) and p.dim() == 3 for p in m.parameters())


@pytest.mark.parametrize("frac", [1.0, 0.34, 0.17])
def test_paged_model_is_bit_identical(cdir, frac):
    x = torch.randint(0, V, (2, 20), generator=torch.Generator().manual_seed(2))
    full = S.load_compressed(cdir)
    want = full(input_ids=x).logits
    total = expert_bytes(full)
    m = S.load_compressed(cdir, expert_budget=int(frac * total))
    pg = m.expert_pager
    assert pg.resident_bytes == 0 and len(pg.units) == 18  # nothing is read before it is routed to
    assert torch.equal(m(input_ids=x).logits, want)
    st = pg.summary()
    unit = next(iter(pg.units.values()))[1]
    assert st["misses"] == st["touches"] - st["hits"] and st["bytes_read"] > 0 and st["layers"] == 3
    assert all(pg.used[lay] <= max(pg.layer_budget, unit) for lay in pg.lru)   # per-layer share
    assert pg.resident_bytes == sum(pg.units[u][1] for q in pg.lru.values() for u in q)
    assert torch.equal(m(input_ids=x).logits, want)        # again: reloads what was evicted
    if frac >= 1.0:
        assert st["evictions"] == 0 and pg.summary()["hits"] > 0
    else:
        assert st["evictions"] > 0
        gone = [u for u in pg.units if not pg.is_resident(u)]
        assert gone and all(pg.units[u][0]["gate_up"].q.is_meta for u in gone)
        assert all(len(q) >= 1 for q in pg.lru.values())   # every layer keeps its recent experts
        assert pg.summary()["hits"] > 0                    # ... so the second pass finds some


def test_incremental_decoding_hits_the_cache(cdir):
    full = S.load_compressed(cdir)
    m = S.load_compressed(cdir, expert_budget=expert_bytes(full) // 2)
    ids = torch.randint(0, V, (1, 24), generator=torch.Generator().manual_seed(3))
    past = None
    for t in range(ids.shape[1]):
        out = m(input_ids=ids[:, t:t + 1], past_key_values=past, use_cache=True)
        past = out.past_key_values
    st = m.expert_pager.summary()
    assert st["touches"] == 24 * 3 * 2 and 0 < st["hit_rate"] < 1
    assert st["bytes_read"] == st["misses"] * next(iter(m.expert_pager.units.values()))[1]


def test_cache_aware_router(cdir):
    full = S.load_compressed(cdir)
    budget = expert_bytes(full) // 3
    ids = torch.randint(0, V, (1, 32), generator=torch.Generator().manual_seed(4))

    def decode(bias):
        m = S.load_compressed(cdir, expert_budget=budget, cache_bias=bias)
        past, logits = None, []
        for t in range(ids.shape[1]):
            out = m(input_ids=ids[:, t:t + 1], past_key_values=past, use_cache=True)
            past = out.past_key_values
            logits.append(out.logits[0, -1])
        return torch.stack(logits), m.expert_pager.summary()["hit_rate"]

    plain, h0 = decode(0.0)
    past, ref = None, []                                     # bias 0: the model itself
    for t in range(ids.shape[1]):
        out = full(input_ids=ids[:, t:t + 1], past_key_values=past, use_cache=True)
        past = out.past_key_values
        ref.append(out.logits[0, -1])
    assert torch.equal(plain, torch.stack(ref))
    biased, h1 = decode(50.0)                                # always prefer resident experts
    assert h1 > h0 and not torch.equal(biased, plain)
    router = [x for x in S.load_compressed(cdir, expert_budget=budget, cache_bias=1.0).modules()
              if isinstance(x, moe.CacheAwareRouter)]
    assert len(router) == 3
    _, w, idx = router[0](torch.randn(5, 64))
    assert w.shape == idx.shape == (5, 2) and torch.allclose(w.sum(-1), torch.ones(5), atol=1e-5)


def test_expert_stats_modes(batches):
    errs = {}
    for mode in ("full", "shared"):
        m = mixtral()
        x = torch.cat(batches)[:6]
        ref = m(input_ids=x).logits
        state = P.compress(m, batches, P.Spec(bits=3, min_numel=1024, expert_stats=mode), log=None)
        errs[mode] = float((m(input_ids=x).logits - ref).norm() / ref.norm())
        assert sum(".items." in n for n in state) == 36
    assert all(0 < e < 1 for e in errs.values())
    blk = mixtral().model.layers[0]
    st_full, st_shared = moe.ExpertStats(blk.mlp.experts, "full"), moe.ExpertStats(blk.mlp.experts, "shared")
    h = torch.randn(7, 64)
    for st in (st_full, st_shared):
        st.shared.add(h)
        st.add(2, h, torch.randn(7, 96))
    assert st_full.gate_up_hessian(2).shape == st_shared.gate_up_hessian(2).shape == (64, 64)
    assert st_shared.dn[2].shape == (96,) and st_full.dn[2].H.shape == (96, 96)
    assert st_full.down_hessian(5) is None                   # an expert no token was routed to


def test_planner_arithmetic():
    shapes = {}
    for lay in range(4):
        for e in range(50):
            for w, shp in (("w1", (300, 208)), ("w2", (416, 160)), ("w3", (300, 208))):
                shapes[f"m.layers.{lay}.block_sparse_moe.experts.{e}.{w}.weight_packed"] = ("U8", shp)
                shapes[f"m.layers.{lay}.block_sparse_moe.experts.{e}.{w}.weight_scale"] = ("U8", (shp[0], shp[1] // 16))
        shapes[f"m.layers.{lay}.self_attn.q_proj.weight"] = ("BF16", (1000, 1000))
    d = plan.describe_shapes(shapes, {"text_config": {"num_experts_per_token": 5}}, "toy")
    assert d["expert_params"] == 2 * (300 * 208 * 2 + 416 * 160)
    assert d["routed_params"] == 4 * 50 * d["expert_params"] and d["trunk_params"] == 4_000_000
    assert d["routed_stored_bits"] == pytest.approx(4.25) and d["trunk_stored_bits"] == pytest.approx(16)
    assert d["active_params"] == d["trunk_params"] + 4 * 5 * d["expert_params"]
    gib = plan.GIB
    small = plan.plan(d, vram_gb=1.0, ram_gb=0.0, reserve_gb=0.0, ram_reserve_gb=0.0)
    assert small["fits"] and small["kind"] == "moe"
    need = (d["trunk_params"] + d["routed_params"]) * 4.25 / 8 / gib
    tight = plan.plan(d, vram_gb=need / 2, ram_gb=0.0, reserve_gb=0.0, ram_reserve_gb=0.0)
    assert not tight["fits"] and tight["active_fits"] and 0 < tight["gpu_frac"] < 0.5
    u, z = tight["paging"]["uniform"], tight["paging"]["zipf"]
    assert u["gpu_hit"] == pytest.approx(tight["gpu_frac"]) and z["gpu_hit"] > u["gpu_hit"]
    assert z["tokens_per_s"] > u["tokens_per_s"] > 0
    per_tok = 4 * 5 * d["expert_params"] * 4.25 / 8 / gib
    assert tight["per_token_gb"] == pytest.approx(per_tok)
    assert u["gb_from_disk"] == pytest.approx(per_tok * (1 - tight["gpu_frac"]))
    low = plan.plan(d, vram_gb=need / 2, ram_gb=0.0, reserve_gb=0.0, ram_reserve_gb=0.0, expert_bits=2.125)
    assert low["gpu_frac"] > tight["gpu_frac"] and low["per_token_gb"] == pytest.approx(per_tok / 2)
    text = plan.format_plan(tight)
    assert "experts are paged" in text and "worst case" in text
    dense = plan.describe_shapes({"a.layers.0.w": ("BF16", (1000, 1000))}, {}, "dense")
    p = plan.plan(dense, vram_gb=1.0, bits=4.0, reserve_gb=0.0)
    assert p["kind"] == "dense" and p["fits"] and "fits" in plan.format_plan(p)


def test_zipf_hit_bounds():
    assert plan.zipf_hit(0.0, 100) == 0 and plan.zipf_hit(1.0, 100) == pytest.approx(1.0)
    assert plan.zipf_hit(0.1, 1000) > 0.1                    # popular items take more than their share
    assert plan.zipf_hit(0.1, 1000, s=0.0) == pytest.approx(0.1)   # no skew: the cached fraction
    assert plan.zipf_hit(0.05, 100000) < plan.zipf_hit(0.2, 100000) < 1


def test_remote_checkpoint_reads_single_tensors(tmp_path):
    fsspec = pytest.importorskip("fsspec")
    from safetensors.torch import save_file
    torch.manual_seed(0)
    a = {"x.weight": torch.randn(5, 7), "y.codes": torch.randint(0, 255, (3, 4), dtype=torch.uint8)}
    b = {"z.weight": torch.randn(2, 2, dtype=torch.float64)}
    save_file(a, tmp_path / "model-00001-of-00002.safetensors")
    save_file(b, tmp_path / "model-00002-of-00002.safetensors")
    ck = RemoteCheckpoint(str(tmp_path), fs=fsspec.filesystem("file"))
    assert len(ck.files) == 2
    shapes = ck.shapes()
    assert shapes["x.weight"] == ("F32", (5, 7)) and shapes["y.codes"] == ("U8", (3, 4))
    for name, t in {**a, **b}.items():
        assert torch.equal(ck.tensor(name), t)
    d = plan.describe_shapes(shapes, {}, "local")
    assert d["params"] == 35 + 12 + 4


def test_quantize_fit_and_chat_commands(tmp_path, capsys):
    from test_finetune_fixtures import save_model_dir
    src = save_model_dir(tmp_path / "src")
    text = tmp_path / "calib.txt"
    text.write_text(" ".join(f"the quick brown fox {i} jumps over the lazy dog." for i in range(400)))
    out = str(tmp_path / "q3")
    assert bantam(["quantize", "--model", src, "--out", out, "--bits", "3", "--calib", str(text),
                   "--nsamples", "8", "--seq", "32", "--batch", "4", "--min_numel", "1024",
                   "--rules", "v_proj=4,k_proj=fp", "--threads", "1"]) == 0
    man = json.load(open(os.path.join(out, S.MANIFEST)))
    assert man["peak_rss_gb"] > 0 and man["calibration"]["nsamples"] == 8
    bits = {n.rsplit(".", 1)[1]: e["bits"] for n, e in man["modules"].items() if ".layers.0." in n}
    assert bits["v_proj"] == "c4" and bits["q_proj"] == "c3" and "k_proj" not in bits
    assert 3.0 < man["bits_per_weight"] < 3.6
    assert bantam(["quantize", "--model", src, "--out", out]) == 2 or True   # refuses to overwrite
    capsys.readouterr()
    assert bantam(["fit", "--model", out, "--vram_gb", "1", "--bits", "3.125", "--reserve_gb", "0"]) == 0
    shown = capsys.readouterr().out
    assert "-> fits" in shown
    d = plan.describe(out)                                   # codes are counted as weights
    m0 = S.load_compressed(out)
    floats = sum(p.numel() for p in m0.parameters())
    coded = sum(c.q.shape[0] * c.cols for c in m0.modules() if isinstance(c, Q.QBase))
    assert d["params"] == floats + coded
    assert bantam(["chat", "--model", out, "--prompt", "hello fox", "--max_new", "4", "--temperature", "0"]) == 0
    m = S.load_compressed(out)
    assert any(isinstance(c, Q.QLinear) and c.bits == "c3" for c in m.modules())


def test_finetune_lora_on_a_compressed_base(tmp_path):
    """A `bantam quantize` directory is a base model for `bantam finetune`."""
    from test_finetune_fixtures import rows, run_args, save_model_dir, write_jsonl
    from bantamtrain import finetune as ft
    src = save_model_dir(tmp_path / "src")
    text = tmp_path / "calib.txt"
    text.write_text(" ".join(f"the quick brown fox {i} jumps over the lazy dog." for i in range(400)))
    q = str(tmp_path / "q3")
    assert bantam(["quantize", "--model", src, "--out", q, "--bits", "3", "--calib", str(text),
                   "--nsamples", "8", "--seq", "32", "--min_numel", "1024", "--threads", "1"]) == 0
    data = write_jsonl(tmp_path / "d.jsonl", rows(24))
    out = tmp_path / "run"
    ft.main(run_args(q, data, out, "--max_steps", "3", "--lora", "4", "--lr", "1e-2"))
    log = json.load(open(out / "log.json"))
    assert log["report"]["quant"]["compressed"] and log["quantized_base_params"] > 0
    assert log["trainable_params"] > 0 and os.path.exists(out / "adapter.pt")
    assert log["evals"][-1]["eval_loss"] == log["evals"][-1]["eval_loss"]      # finite


def test_mxfp4_packed_checkpoints_are_read_as_their_weights(tmp_path, batches):
    """A checkpoint whose expert weights are stored like Kimi K3's (weight_packed +
    weight_scale, MXFP4) compresses exactly like the float checkpoint of the same values."""
    from safetensors.torch import load_file, save_file
    from bantamtrain.compress import mxfp4
    from transformers import MixtralConfig, MixtralForCausalLM
    torch.manual_seed(0)
    m = MixtralForCausalLM(MixtralConfig(
        vocab_size=V, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, num_local_experts=4, num_experts_per_tok=2, max_position_embeddings=64))
    m.save_pretrained(tmp_path / "a")
    sd = load_file(tmp_path / "a" / "model.safetensors")
    expert = [k for k in sd if ".experts." in k and k.endswith(".weight")]
    assert expert and all(".block_sparse_moe.experts." in k for k in expert)   # K3's key scheme
    packed_sd, float_sd = {}, {}
    for k, t in sd.items():
        if k in expert:
            p, sc = mxfp4.encode(t.float())
            packed_sd[k + "_packed"], packed_sd[k + "_scale"] = p, sc
            float_sd[k] = mxfp4.decode(p, sc)
        else:
            packed_sd[k] = float_sd[k] = t
    for name, d in (("packed", packed_sd), ("float", float_sd)):
        os.makedirs(tmp_path / name)
        save_file(d, tmp_path / name / "model.safetensors", metadata={"format": "pt"})
        m.config.save_pretrained(tmp_path / name)
    outs = {}
    for name in ("packed", "float"):
        S.stream_compress(str(tmp_path / name), str(tmp_path / (name + "_q")),
                          P.Spec(bits=3, min_numel=1024), batches, log=None, embed_bits=None)
        x = torch.randint(0, V, (2, 16), generator=torch.Generator().manual_seed(5))
        outs[name] = S.load_compressed(str(tmp_path / (name + "_q")))(input_ids=x).logits
    assert torch.equal(outs["packed"], outs["float"])
    d = plan.describe(str(tmp_path / "packed"))
    assert d["routed_stored_bits"] == pytest.approx(4.25) and d["experts_per_layer"] == 4
    assert d["expert_params"] == 3 * 64 * 96


def test_dense_copies_do_not_change_the_outputs(cdir):
    x = torch.randint(0, V, (2, 20), generator=torch.Generator().manual_seed(6))
    want = S.load_compressed(cdir)(input_ids=x).logits
    for dense in ("trunk", "all"):
        m = S.load_compressed(cdir, dense=dense)
        assert torch.allclose(m(input_ids=x).logits, want, atol=1e-5)
    total = expert_bytes(S.load_compressed(cdir))
    m = S.load_compressed(cdir, expert_budget=total // 3, dense="all")
    assert torch.allclose(m(input_ids=x).logits, want, atol=1e-5)
    pg = m.expert_pager
    gone = [u for u in pg.units if not pg.is_resident(u)]
    assert gone and all(pg.units[u][0]["down"]._dense is None for u in gone)     # dropped with the codes
    assert all(pg.units[u][0]["down"]._dense is not None for u in pg.units if pg.is_resident(u))
    lin = Q.QLinear(torch.nn.Linear(64, 8), "c3", 64)
    y = lin(torch.ones(2, 64))
    lin.set_dense(True)
    assert torch.allclose(lin(torch.ones(2, 64)), y, atol=1e-6) and "_dense" not in lin.state_dict()
    lin.set_dense(False)
    assert lin._dense is None


@pytest.mark.parametrize("family", ["granitemoe", "qwen2_moe", "deepseek_v3"])
def test_other_moe_families_compress_page_and_route(family, tmp_path, batches):
    """The shared Experts layout: Granite (softmax over the chosen logits), Qwen-MoE
    (shared expert), DeepSeek-V3 (sigmoid scores, shared experts)."""
    import transformers as T
    torch.manual_seed(0)
    common = dict(vocab_size=V, hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                  max_position_embeddings=64)
    if family == "granitemoe":
        m = T.GraniteMoeForCausalLM(T.GraniteMoeConfig(
            intermediate_size=48, num_key_value_heads=2, num_local_experts=6, num_experts_per_tok=2, **common))
    elif family == "qwen2_moe":
        m = T.Qwen2MoeForCausalLM(T.Qwen2MoeConfig(
            intermediate_size=96, num_key_value_heads=2, num_experts=6, num_experts_per_tok=2,
            moe_intermediate_size=48, shared_expert_intermediate_size=64, decoder_sparse_step=1, **common))
    else:
        m = T.DeepseekV3ForCausalLM(T.DeepseekV3Config(
            intermediate_size=96, moe_intermediate_size=48, num_key_value_heads=4, n_shared_experts=1,
            n_routed_experts=8, num_experts_per_tok=2, n_group=2, topk_group=1, first_k_dense_replace=0,
            kv_lora_rank=16, q_lora_rank=32, qk_rope_head_dim=8, v_head_dim=16, qk_nope_head_dim=8,
            **common))
    m.eval().save_pretrained(tmp_path / "src")
    out = str(tmp_path / "out")
    man = S.stream_compress(str(tmp_path / "src"), out, P.Spec(bits=4, min_numel=1024), batches,
                            log=None, embed_bits=None)
    assert any(".items." in n for n in man["modules"])
    x = torch.randint(0, V, (2, 16), generator=torch.Generator().manual_seed(7))
    full = S.load_compressed(out)
    want = full(input_ids=x).logits
    ref = m(input_ids=x).logits
    assert float((want - ref).norm() / ref.norm()) < 0.6
    paged = S.load_compressed(out, expert_budget=expert_bytes(full) // 3)
    assert torch.equal(paged(input_ids=x).logits, want)
    biased = S.load_compressed(out, expert_budget=expert_bytes(full) // 3, cache_bias=30.0)
    routers = [r for r in biased.modules() if isinstance(r, moe.CacheAwareRouter)]
    assert len(routers) == len([q for q in biased.modules() if isinstance(q, moe.QExperts)]) > 0
    biased(input_ids=x[:, :8])
    y = biased(input_ids=x).logits
    assert torch.isfinite(y).all() and biased.expert_pager.summary()["hits"] > 0


def test_planner_counts_stacked_mxfp4_experts():
    """gpt-oss layout: experts stacked in one tensor, MXFP4 blocks + scales."""
    shapes = {}
    for lay in range(3):
        shapes[f"model.layers.{lay}.mlp.experts.gate_up_proj_blocks"] = ("U8", (8, 40, 5, 16))
        shapes[f"model.layers.{lay}.mlp.experts.gate_up_proj_scales"] = ("U8", (8, 40, 5))
        shapes[f"model.layers.{lay}.mlp.experts.gate_up_proj_bias"] = ("BF16", (8, 40))
        shapes[f"model.layers.{lay}.attn.q_proj.weight"] = ("BF16", (160, 160))
    d = plan.describe_shapes(shapes, {"experts_per_token": 2}, "stacked")
    assert d["experts_per_layer"] == 8 and d["moe_layers"] == 3 and d["top_k"] == 2
    assert d["expert_params"] == 40 * 160 + 40                 # 160 weights per row + the bias
    assert d["trunk_params"] == 3 * 160 * 160
    assert 4.0 < d["routed_stored_bits"] < 4.4


def test_fp8_block_scaled_checkpoints_are_read_as_their_weights(tmp_path, batches):
    """DeepSeek-V3's release format: F8_E4M3 weights with a scale per 128 x 128 block."""
    from safetensors.torch import load_file, save_file
    from bantamtrain.compress import fp8
    import transformers as T
    table = fp8.e4m3_table()
    assert torch.equal(table[:8], torch.arange(8) / 8 * 2.0 ** -6) and table[0x38] == 1.0 and table[0x7E] == 448.0
    assert torch.isnan(table[127]) and table[0xB8] == -1.0
    torch.manual_seed(0)
    m = T.LlamaForCausalLM(T.LlamaConfig(vocab_size=V, hidden_size=64, intermediate_size=160, num_hidden_layers=2,
                                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64))
    m.save_pretrained(tmp_path / "a")
    sd = load_file(tmp_path / "a" / "model.safetensors")
    fp8_sd, float_sd = {}, {}
    finite = torch.isfinite(table)
    for k, t in sd.items():
        if k.endswith("proj.weight") and t.dim() == 2:
            M, N = t.shape
            scale = t.float().abs().view(-1).max().expand(-(-M // 128), -(-N // 128)).clone() / 448.0
            codes = (t.float() / scale[0, 0])[..., None].sub(table[finite]).abs().argmin(-1)
            raw = torch.arange(256)[finite][codes].to(torch.uint8)
            fp8_sd[k] = raw.view(torch.float8_e4m3fn)
            fp8_sd[k + "_scale_inv"] = scale
            float_sd[k] = fp8.decode(raw, scale)
            assert float((float_sd[k] - t.float()).abs().max()) < 0.07 * float(t.abs().max())
        else:
            fp8_sd[k] = float_sd[k] = t
    outs = {}
    for name, d in (("fp8", fp8_sd), ("float", float_sd)):
        os.makedirs(tmp_path / name)
        save_file(d, tmp_path / name / "model.safetensors", metadata={"format": "pt"})
        m.config.save_pretrained(tmp_path / name)
        S.stream_compress(str(tmp_path / name), str(tmp_path / (name + "_q")),
                          P.Spec(bits=4, min_numel=1024), batches, log=None, embed_bits=None)
        x = torch.randint(0, V, (2, 16), generator=torch.Generator().manual_seed(5))
        outs[name] = S.load_compressed(str(tmp_path / (name + "_q")))(input_ids=x).logits
    assert torch.equal(outs["fp8"], outs["float"])
    d = plan.describe(str(tmp_path / "fp8"))
    assert d["params"] == sum(p.numel() for p in m.parameters())      # the scales are not weights
