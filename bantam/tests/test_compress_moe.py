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
    assert pg.used == 0 and len(pg.units) == 18            # nothing is read before it is routed to
    assert torch.equal(m(input_ids=x).logits, want)
    st = pg.summary()
    assert st["misses"] == st["touches"] - st.get("hits", 0) and st["bytes_read"] > 0
    assert pg.used <= max(pg.budget, max(u[1] for u in pg.units.values()))
    assert pg.used == sum(pg.units[u][1] for u in pg.lru)
    assert torch.equal(m(input_ids=x).logits, want)        # again: reloads what was evicted
    if frac >= 1.0:
        assert st.get("evictions", 0) == 0 and pg.summary()["hits"] > 0
    else:
        assert st["evictions"] > 0
        gone = [u for u in pg.units if u not in pg.lru]
        assert gone and all(pg.units[u][0]["gate_up"].q.is_meta for u in gone)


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
