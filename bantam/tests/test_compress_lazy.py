"""Compressing a mixture-of-experts model one expert at a time (moe.LazyExperts), from a
source that is read by ranged requests (compress.remote), and the DeepSeek-V4 release
layout (FP8 with E8M0 scales, routed experts as packed FP4)."""
import json
import os

import pytest
import torch

T = pytest.importorskip("transformers")
from bantamtrain import qweights as Q  # noqa: E402
from bantamtrain.cli import main as bantam  # noqa: E402
from bantamtrain.compress import fp8, moe, mxfp4, plan, pipeline as P, store as S  # noqa: E402
from bantamtrain.compress.remote import RemoteCheckpoint  # noqa: E402
from test_compress_families import ALL_MOE, FAMILIES, V, build, build_generic  # noqa: E402

MOE_FAMILIES = sorted(f for f, v in FAMILIES.items() if v[3])


@pytest.fixture(scope="module")
def batches():
    g = torch.Generator().manual_seed(1)
    return [torch.randint(3, V, (4, 24), generator=g) for _ in range(4)]


def skeleton(path, dtype=torch.float32):
    cfg = T.AutoConfig.from_pretrained(path)
    with Q._params_on_meta():
        model = T.AutoModelForCausalLM.from_config(cfg, dtype=dtype)
    return model.eval()


@pytest.mark.parametrize("family", ALL_MOE)
def test_one_expert_read_equals_the_loaded_parameter(family, tmp_path):
    """fetch(e) applies the family's own merge rules to one expert's source tensors and
    gives exactly the slice from_pretrained would put in the 3-D parameter."""
    m = build(family)[0] if family in FAMILIES else build_generic(family)
    m.save_pretrained(tmp_path / "src")
    sk = skeleton(str(tmp_path / "src"))
    src = S._Source(sk, S.LocalCheckpoint(str(tmp_path / "src")), torch.float32)
    experts = moe.find_experts(m)
    assert experts
    for ename, mod in experts.items():
        lay = moe.layout(mod)
        fetch = src.expert_fetcher(ename, (lay.first, lay.second))
        for e in (0, lay.E - 1, lay.E // 2):
            first, second = fetch(e)
            assert torch.equal(first, getattr(mod, lay.first).data[e]), (ename, e)
            assert torch.equal(second, getattr(mod, lay.second).data[e]), (ename, e)


@pytest.fixture(scope="module")
def mixtral_dirs(tmp_path_factory, batches):
    d = tmp_path_factory.mktemp("lazy")
    m, _ = build("mixtral")
    m.save_pretrained(d / "src")
    spec = P.Spec(bits=4, min_numel=1024, order="act")
    mans = {}
    for name, lazy in (("eager", False), ("lazy", True)):
        mans[name] = S.stream_compress(str(d / "src"), str(d / name), spec, batches, log=None, embed_bits=8,
                                       lazy_experts=lazy)
    return d, mans


def test_lazy_experts_give_the_eager_result(mixtral_dirs):
    """One expert at a time uses the same statistics in the same order: with enough
    calibration tokens per expert the stored tensors are identical, all of them."""
    d, mans = mixtral_dirs
    assert mans["eager"]["lazy_expert_modules"] == 0 and mans["lazy"]["lazy_expert_modules"] == 2
    assert mans["lazy"]["quantized_weights"] == mans["eager"]["quantized_weights"]
    assert abs(mans["lazy"]["bits_per_weight"] - mans["eager"]["bits_per_weight"]) < 1e-9
    a, b = S.LocalCheckpoint(str(d / "eager")), S.LocalCheckpoint(str(d / "lazy"))
    assert set(a.where) == set(b.where)
    for k in a.where:
        assert torch.equal(a.tensor(k), b.tensor(k)), k
    # the experts were written to their own shards, not with the block
    assert any(".x0000." in v[0] for k, v in b.where.items() if ".items." in k)
    assert not any(".x" in v[0] for v in a.where.values())
    cal = S.expert_calibration(mans["lazy"])
    assert cal["experts"] == 12 and cal["underdetermined"] == 0 and cal["median_tokens"] >= cal["width"] == 64
    assert S.expert_calibration(mans["eager"]) == cal
    assert all(m["shape"] == [96 * 2, 64] for n, m in mans["lazy"]["modules"].items() if n.endswith(".gate_up"))


def test_lazy_directory_pages_like_any_other(mixtral_dirs):
    d, _ = mixtral_dirs
    x = torch.randint(3, V, (2, 16), generator=torch.Generator().manual_seed(3))
    full = S.load_compressed(str(d / "lazy"))
    total = sum(ex.nbytes() for m in full.modules() if isinstance(m, moe.QExperts) for ex in m.items)
    paged = S.load_compressed(str(d / "lazy"), expert_budget=total // 3)
    assert torch.equal(paged(input_ids=x).logits, full(input_ids=x).logits)
    assert paged.expert_pager.summary()["evictions"] > 0


def test_streamed_experts_are_split_into_shards(tmp_path, batches, monkeypatch):
    m, _ = build("mixtral")
    m.save_pretrained(tmp_path / "src")
    monkeypatch.setattr(S, "EXPERT_SHARD_BYTES", 20_000)
    man = S.stream_compress(str(tmp_path / "src"), str(tmp_path / "out"), P.Spec(bits=3, min_numel=1024),
                            batches, log=None, lazy_experts=True)
    parts = [f for f in man["shards"] if ".x" in f]
    assert len(parts) > 2 and all(os.path.exists(tmp_path / "out" / f) for f in parts)
    assert man["bytes"] == sum(os.path.getsize(tmp_path / "out" / f) for f in man["shards"])
    x = torch.randint(3, V, (1, 12), generator=torch.Generator().manual_seed(4))
    assert torch.isfinite(S.load_compressed(str(tmp_path / "out"))(input_ids=x).logits).all()


def test_auto_keeps_small_expert_layers_whole(tmp_path, batches):
    m, _ = build("mixtral")
    m.save_pretrained(tmp_path / "src")
    man = S.stream_compress(str(tmp_path / "src"), str(tmp_path / "out"), P.Spec(bits=4, min_numel=1024),
                            batches, log=None)
    assert man["lazy_expert_modules"] == 0


def test_recovery_and_lazy_experts_do_not_mix(tmp_path, batches):
    from bantamtrain.compress.recover import recover_block
    m, _ = build("mixtral")
    m.save_pretrained(tmp_path / "src")
    with pytest.raises(ValueError, match="recover"):
        S.stream_compress(str(tmp_path / "src"), str(tmp_path / "out"),
                          P.Spec(bits=4, min_numel=1024, recover=2), batches, log=None, lazy_experts=True,
                          recover_fn=recover_block)


def test_remote_source_gives_the_local_result(tmp_path, batches):
    """A source read by ranged requests (here: fsspec's local filesystem standing in for
    the hub) compresses to the same directory as the local files, with few requests."""
    import fsspec
    m, _ = build("deepseek_v3")
    m.save_pretrained(tmp_path / "src")
    spec = P.Spec(bits=4, min_numel=1024)
    S.stream_compress(str(tmp_path / "src"), str(tmp_path / "local"), spec, batches, log=None, lazy_experts=True)
    ck = RemoteCheckpoint(str(tmp_path / "src"), fs=fsspec.filesystem("file"))
    man = S.stream_compress(str(tmp_path / "src"), str(tmp_path / "remote"), spec, batches, log=None,
                            lazy_experts=True, remote=ck)
    a, b = S.LocalCheckpoint(str(tmp_path / "local")), S.LocalCheckpoint(str(tmp_path / "remote"))
    assert set(a.where) == set(b.where)
    for k in a.where:
        assert torch.equal(a.tensor(k), b.tensor(k)), k
    n_tensors = len(ck.where)
    assert man["remote"]["bytes_read"] > 0 and 0 < man["remote"]["requests"] < n_tensors
    assert ck._cache == {}                             # everything prefetched was consumed


def test_prefetch_merges_neighbouring_ranges(tmp_path):
    import fsspec
    from safetensors.torch import save_file
    t = {f"w{i}": torch.arange(64, dtype=torch.float32) + i for i in range(10)}
    os.makedirs(tmp_path / "r")
    save_file(t, tmp_path / "r" / "model.safetensors")
    ck = RemoteCheckpoint(str(tmp_path / "r"), fs=fsspec.filesystem("file"))
    ck.prefetch(list(t))
    assert ck.requests == 1
    assert all(torch.equal(ck.tensor(k), v) for k, v in t.items()) and ck.requests == 1
    ck.prefetch(["w3"], gap=0)
    ck.prefetch(["w3", "w9"], gap=0)                   # w3 is cached, w9 alone
    assert ck.requests == 3
    big = {"e": torch.arange(24, dtype=torch.float32).view(4, 3, 2)}
    os.makedirs(tmp_path / "s")
    save_file(big, tmp_path / "s" / "model.safetensors")
    for reader in (RemoteCheckpoint(str(tmp_path / "s"), fs=fsspec.filesystem("file")),
                   S.LocalCheckpoint(str(tmp_path / "s"))):
        assert torch.equal(reader.tensor("e", index=2), big["e"][2])


# ---------------------------------------------------------------- DeepSeek-V4 layout
def v4_tiny():
    if not hasattr(T, "DeepseekV4ForCausalLM"):
        pytest.skip("this transformers has no DeepseekV4ForCausalLM")
    m, _ = build("deepseek_v4")
    return m


def to_v4_release_layout(sd):
    """Re-encode a float state dict (original DeepSeek-V4 key names) the way the release
    stores it: FP8 E4M3 + one E8M0 scale per 128 x 128 block for the attention and
    shared-expert projections, packed FP4 + one E8M0 scale per 32 weights for the routed
    experts. Returns (stored tensors, the float tensors they decode to)."""
    table = fp8.e4m3_table()
    finite = torch.isfinite(table)
    codes_of = torch.arange(256)[finite]
    stored, floats = {}, {}
    for k, t in sd.items():
        mod = k[:-len(".weight")] if k.endswith(".weight") else None
        if mod and ".experts." in k and ".shared_experts." not in k and t.dim() == 2:
            packed, scale = mxfp4.encode(t.float())
            stored[k] = packed.view(torch.int8)
            stored[mod + ".scale"] = scale.view(torch.float8_e8m0fnu)
            floats[k] = mxfp4.decode(packed, scale)
        elif mod and t.dim() == 2 and mod.rpartition(".")[2] in ("wkv", "wo_a", "wo_b", "wq_a", "wq_b", "w1", "w2", "w3"):
            M, N = t.shape
            grid = (-(-M // 128), -(-N // 128))
            e = torch.ceil(torch.log2(t.float().abs().max() / 448.0)).clamp(-127, 127)
            scale = torch.full(grid, float(e) + 127).to(torch.uint8)
            idx = (t.float() / 2.0 ** float(e))[..., None].sub(table[finite]).abs().argmin(-1)
            raw = codes_of[idx].to(torch.uint8)
            stored[k] = raw.view(torch.float8_e4m3fn)
            stored[mod + ".scale"] = scale.view(torch.float8_e8m0fnu)
            floats[k] = fp8.decode(raw, scale)
            assert float((floats[k] - t.float()).abs().max()) < 0.07 * float(t.abs().max())
        else:
            stored[k] = floats[k] = t
    return stored, floats


def test_deepseek_v4_release_layout_is_read_as_its_weights(tmp_path, batches):
    """FP8 + E8M0 scales and packed-FP4 experts compress exactly like the float checkpoint
    of the same values, lazily and eagerly, and the planner counts them as weights."""
    from safetensors.torch import load_file, save_file
    m = v4_tiny()
    m.save_pretrained(tmp_path / "a")
    stored, floats = to_v4_release_layout(load_file(tmp_path / "a" / "model.safetensors"))
    assert any(v.dtype == torch.int8 for v in stored.values())
    assert any(v.dtype == torch.float8_e4m3fn for v in stored.values())
    x = torch.randint(3, V, (2, 16), generator=torch.Generator().manual_seed(5))
    outs = {}
    for name, d, lazy in (("v4", stored, False), ("float", floats, False), ("v4_lazy", stored, True)):
        os.makedirs(tmp_path / name)
        save_file(d, tmp_path / name / "model.safetensors", metadata={"format": "pt"})
        m.config.save_pretrained(tmp_path / name)
        S.stream_compress(str(tmp_path / name), str(tmp_path / (name + "_q")), P.Spec(bits=4, min_numel=1024),
                          batches, log=None, embed_bits=None, lazy_experts=lazy)
        outs[name] = S.load_compressed(str(tmp_path / (name + "_q")))(input_ids=x).logits
    assert torch.equal(outs["v4"], outs["float"])
    assert float((outs["v4_lazy"] - outs["v4"]).norm() / outs["v4"].norm()) < 0.02
    d = plan.describe(str(tmp_path / "v4"))
    # scales and integer index tables are not weights; float buffers (the routers' score
    # correction biases) are stored tensors and are counted
    assert d["params"] == sum(t.numel() for t in m.state_dict().values() if t.is_floating_point())
    assert d["params"] - sum(p.numel() for p in m.parameters()) == 3 * 8
    assert d["experts_per_layer"] == 8 and d["moe_layers"] == 4 and d["top_k"] == 2
    assert 4.0 < d["routed_stored_bits"] <= 4.25 + 1e-9


def test_planner_counts_the_deepseek_v4_layout():
    """Real key names and dtypes of deepseek-ai/DeepSeek-V4-Flash (two layers of them)."""
    shapes = {"embed.weight": ("BF16", (1000, 64)), "head.weight": ("BF16", (1000, 64)),
              "norm.weight": ("BF16", (64,))}
    for lay in range(2):
        p = f"layers.{lay}."
        shapes[p + "attn.wkv.weight"] = ("F8_E4M3", (128, 256))
        shapes[p + "attn.wkv.scale"] = ("F8_E8M0", (1, 2))
        shapes[p + "ffn.gate.weight"] = ("BF16", (4, 64))
        shapes[p + "ffn.gate.tid2eid"] = ("I64", (1000, 6))
        shapes[p + "hc_attn_scale"] = ("F32", (3,))
        for e in range(4):
            for w, shape, sc in (("w1", (32, 32), (32, 2)), ("w2", (64, 16), (64, 1)), ("w3", (32, 32), (32, 2))):
                shapes[p + f"ffn.experts.{e}.{w}.weight"] = ("I8", shape)
                shapes[p + f"ffn.experts.{e}.{w}.scale"] = ("F8_E8M0", sc)
    for e in range(4):                                  # the multi-token-prediction module
        shapes[f"mtp.0.ffn.experts.{e}.w1.weight"] = ("I8", (32, 32))
        shapes[f"mtp.0.ffn.experts.{e}.w1.scale"] = ("F8_E8M0", (32, 2))
    shapes["mtp.0.e_proj.weight"] = ("F8_E4M3", (64, 64))
    shapes["mtp.0.e_proj.scale"] = ("F8_E8M0", (1, 1))
    d = plan.describe_shapes(shapes, {"num_experts_per_tok": 2}, "v4")
    per_expert = 2 * (32 * 32 + 64 * 16 + 32 * 32)      # two FP4 weights per stored byte
    assert d["expert_params"] == per_expert and d["experts_per_layer"] == 4 and d["moe_layers"] == 2
    assert d["routed_params"] == 2 * 4 * per_expert
    assert d["trunk_params"] == 2 * 1000 * 64 + 64 + 2 * (128 * 256 + 4 * 64 + 3)
    assert d["aux_params"] == 4 * 2 * 32 * 32 + 64 * 64
    assert d["params"] == d["trunk_params"] + d["routed_params"] + d["aux_params"]
    assert d["active_params"] == d["trunk_params"] + 2 * 2 * per_expert
    assert abs(d["routed_stored_bits"] - 4.25) < 1e-9
    p = plan.plan(d, vram_gb=96, ram_gb=64)
    assert p["aux_params"] == d["aux_params"] and "multi-token-prediction" in plan.format_plan(p)


def test_fp8_decode_with_power_of_two_scales():
    raw = torch.tensor([[0x38, 0xB8, 0x40, 0x00]], dtype=torch.uint8).repeat(2, 1)   # 1, -1, 2, 0
    scale = torch.tensor([[126, 128]], dtype=torch.uint8)                            # 2^-1, 2^1 per 2 columns
    w = fp8.decode(raw, scale)
    assert torch.equal(w, torch.tensor([[0.5, -0.5, 4.0, 0.0]]).repeat(2, 1))
    assert torch.equal(fp8.decode(raw, torch.tensor([[0.5, 2.0]])), w)               # float scales: same thing


def test_quantize_command_streams_experts(tmp_path, capsys):
    m, _ = build("qwen3_moe")
    src = tmp_path / "src"
    m.save_pretrained(src)
    text = tmp_path / "calib.txt"
    text.write_text(" ".join(str(i % 97) for i in range(4000)))
    from tokenizers import Tokenizer, models, pre_tokenizers
    tok = Tokenizer(models.WordLevel({str(i): i for i in range(V)}, unk_token="0"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    T.PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="0").save_pretrained(src)
    out = tmp_path / "q"
    assert bantam(["quantize", "--model", str(src), "--out", str(out), "--bits", "3", "--nsamples", "8",
                   "--seq", "16", "--batch", "4", "--min_numel", "1024", "--lazy_experts", "on"]) == 0
    assert "streamed one expert at a time" in capsys.readouterr().out
    man = json.load(open(out / "bantam_compress.json"))
    assert man["lazy_expert_modules"] == 2 and man["peak_rss_gb"] > 0


# ---------------------------------------------------------------- linears with their own forward
class Grouped(torch.nn.Linear):
    """Block-diagonal linear, as DeepSeek-V4's grouped output projection."""

    def __init__(self, d_in, d_out, groups):
        super().__init__(d_in, d_out * groups, bias=False)
        self.n_groups = groups

    def forward(self, x):
        w = self.weight.view(self.n_groups, -1, x.shape[-1]).transpose(1, 2)
        y = torch.bmm(x.reshape(-1, self.n_groups, x.shape[-1]).transpose(0, 1), w).transpose(0, 1)
        return y.reshape(*x.shape[:-2], self.n_groups, -1)


class Wrap(torch.nn.Module):
    def __init__(self, groups=3, d=64, r=48):
        super().__init__()
        self.proj = Grouped(d, r, groups)

    def forward(self, x):
        return self.proj(x)


def test_grouped_linear_is_calibrated_per_group_and_keeps_its_forward():
    torch.manual_seed(0)
    blk = Wrap()
    scale = torch.tensor([0.05, 1.0, 20.0])            # the groups see very different inputs
    mix = [torch.randn(64, 64) for _ in range(3)]
    calls = []
    for _ in range(6):
        x = torch.stack([torch.randn(40, 64) @ mix[g] * scale[g] for g in range(3)], dim=1)
        calls.append(((x,), {}))
    spec = P.Spec(bits=3, min_numel=16)
    targets = P.block_targets(blk, "b", spec)
    assert list(targets) == ["b.proj"] and not Q.plain_forward(blk.proj)
    hess = P.collect_hessians(blk, calls, targets)["b.proj"]
    assert isinstance(hess, P.GroupedHessian) and len(hess.groups) == 3 and hess.n == 3 * 6 * 40
    ref = [blk(c[0][0]) for c in calls]
    W = blk.proj.weight.data.clone()

    def err(h):
        blk.proj.weight.data.copy_(W)
        e = P.quantize_layer(blk.proj, h, 3, spec)
        out = [blk(c[0][0]) for c in calls]
        # every group counts the same: relative error per group, averaged
        num = torch.stack([sum(((o - r)[:, g] ** 2).sum() for o, r in zip(out, ref)) for g in range(3)])
        den = torch.stack([sum((r[:, g] ** 2).sum() for r in ref) for g in range(3)])
        return float((num / den).mean()), e

    pooled, _ = err(hess.H)                            # one Hessian for all rows: the large group dominates
    per_group, entry = err(hess)
    assert per_group < 0.8 * pooled
    assert entry["q"].shape[0] == 3 * 48 and 0 < entry["err"] < 0.2
    # realized: still the subclass, same outputs as the fake-quantized float module
    fake = blk(calls[0][0][0])
    P.realize(blk, {"proj": entry})
    assert isinstance(blk.proj, Grouped) and isinstance(blk.proj, Q.QBase)
    real = blk(calls[0][0][0])
    assert float((real - fake).norm() / fake.norm()) < 1e-5


def test_lora_leaves_linears_with_their_own_forward_alone():
    from bantamtrain import lora
    m = torch.nn.Sequential(torch.nn.Linear(64, 64), Wrap(groups=2, d=32, r=32))
    rep = lora.apply_lora(m, 4, 8.0, 0.0, "all-linear")
    assert rep["wrapped"] == 1 and isinstance(m[1].proj, Grouped)
    x = torch.randn(5, 2, 32)
    assert m[1](x).shape == (5, 2, 32)


def test_deepseek_v4_grouped_projection_is_quantized(tmp_path, batches):
    m = v4_tiny()
    m.save_pretrained(tmp_path / "src")
    man = S.stream_compress(str(tmp_path / "src"), str(tmp_path / "out"), P.Spec(bits=4, min_numel=1024),
                            batches, log=None)
    names = [n for n in man["modules"] if n.endswith("o_a_proj")]
    assert len(names) == 4
    q = S.load_compressed(str(tmp_path / "out"))
    mod = dict(q.named_modules())[names[0]]
    assert isinstance(mod, Q.QBase) and type(mod).__name__ == "QDeepseekV4GroupedLinear"
    assert all(man["modules"][n]["err"] is not None and man["modules"][n]["err"] < 0.1 for n in names)


# ---------------------------------------------------------------- eval, paged fine-tuning
@pytest.fixture(scope="module")
def moe_cli_dirs(tmp_path_factory):
    """A tiny Qwen3-MoE with a real tokenizer, its text, and its 4- and 3-bit directories."""
    from test_finetune_fixtures import make_tokenizer
    d = tmp_path_factory.mktemp("cli")
    tok = make_tokenizer("bpe")
    torch.manual_seed(0)
    cfg = T.Qwen3MoeConfig(vocab_size=len(tok), hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                           num_key_value_heads=2, head_dim=16, intermediate_size=96, num_experts=6,
                           num_experts_per_tok=2, moe_intermediate_size=48, decoder_sparse_step=1,
                           max_position_embeddings=256, bos_token_id=0, eos_token_id=0)
    T.Qwen3MoeForCausalLM(cfg).save_pretrained(d / "src")
    tok.save_pretrained(d / "src")
    text = d / "text.txt"
    text.write_text(" ".join(f"the cat sat on a mat and the dog ran {i} fast." for i in range(600)))
    for bits in (4, 3):
        assert bantam(["quantize", "--model", str(d / "src"), "--out", str(d / f"q{bits}"), "--bits", str(bits),
                       "--calib", str(text), "--nsamples", "8", "--seq", "32", "--min_numel", "1024",
                       "--threads", "1", "--lazy_experts", "on" if bits == 3 else "off"]) == 0
    return d, str(text)


def test_eval_command_compares_models(moe_cli_dirs, capsys, tmp_path):
    d, text = moe_cli_dirs
    out = tmp_path / "eval.json"
    capsys.readouterr()
    assert bantam(["eval", "--model", str(d / "src"), str(d / "q4"), str(d / "q3"), "--data", text,
                   "--seq", "32", "--windows", "6", "--threads", "1", "--json", str(out)]) == 0
    shown = capsys.readouterr().out
    assert "vs first" in shown and shown.count("perplexity") >= 4
    rows = json.load(open(out))["rows"]
    assert [r["format"] for r in rows][0] == "float" and "bits/weight" in rows[1]["format"]
    assert all(r["tokens"] == 6 * 31 and r["perplexity"] > 1 for r in rows)
    assert rows[1]["weight_bytes"] < rows[0]["weight_bytes"] and rows[2]["weight_bytes"] < rows[1]["weight_bytes"]
    # the same numbers as the library call
    from bantamtrain.cli.eval import perplexity, read_text
    tok = T.AutoTokenizer.from_pretrained(str(d / "src"))
    ids = tok(read_text(text), return_tensors="pt").input_ids[0]
    ppl, _, n = perplexity(S.load_compressed(str(d / "q4")), ids, 32, 6)
    assert n == rows[1]["tokens"] and abs(ppl - rows[1]["perplexity"]) < 1e-3 * ppl


def test_eval_with_expert_paging_gives_the_same_perplexity(moe_cli_dirs, capsys, tmp_path):
    d, text = moe_cli_dirs
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    common = ["eval", "--model", str(d / "q3"), "--data", text, "--seq", "32", "--windows", "4",
              "--threads", "1", "--dense_cache", "0"]
    assert bantam(common + ["--json", str(a)]) == 0
    assert bantam(common + ["--json", str(b), "--expert_budget_gb", "0.00002"]) == 0
    ra, rb = json.load(open(a))["rows"][0], json.load(open(b))["rows"][0]
    assert ra["perplexity"] == rb["perplexity"]                       # paging never changes the outputs
    assert "paging" in rb and rb["paging"]["evictions"] > 0 and "paging" not in ra
    assert "expert hit rate" in capsys.readouterr().out


def test_eval_rejects_text_shorter_than_a_window(moe_cli_dirs, tmp_path):
    d, _ = moe_cli_dirs
    short = tmp_path / "s.txt"
    short.write_text("the cat sat")
    assert bantam(["eval", "--model", str(d / "q4"), "--data", str(short), "--seq", "64"]) == 2


def test_finetune_on_a_paged_compressed_moe(moe_cli_dirs, tmp_path):
    """LoRA on a compressed mixture-of-experts base whose experts do not all fit: the
    adapters train while experts are read and evicted."""
    from test_finetune_fixtures import rows, run_args, write_jsonl
    from bantamtrain import finetune as ft
    d, _ = moe_cli_dirs
    data = write_jsonl(tmp_path / "d.jsonl", rows(24))
    out = tmp_path / "run"
    ft.main(run_args(str(d / "q4"), data, out, "--max_steps", "3", "--lr", "1e-2",
                     "--expert_budget_gb", "0.00002"))
    log = json.load(open(out / "log.json"))
    assert log["report"]["quant"]["compressed"] and log["trainable_params"] > 0
    assert log["evals"][-1]["eval_loss"] == log["evals"][-1]["eval_loss"]      # finite
    assert os.path.exists(out / "adapter.pt")


def test_all_linear_lora_leaves_routed_experts_to_explicit_targets(moe_cli_dirs, tmp_path):
    from bantamtrain import lora
    from test_finetune_fixtures import rows, run_args, write_jsonl
    from bantamtrain import finetune as ft
    d, _ = moe_cli_dirs
    q = S.load_compressed(str(d / "q4"))
    rep = lora.apply_lora(q, 4, 8.0, 0.0, "all-linear")
    names = lora.lora_module_names(q) if hasattr(lora, "lora_module_names") else [
        n for n, m in q.named_modules() if isinstance(m, lora.LoRALinear)]
    assert rep["wrapped"] > 0 and not any(".items." in n for n in names)       # as on the float model
    q = S.load_compressed(str(d / "q4"))
    rep = lora.apply_lora(q, 4, 8.0, 0.0, ("gate_up", "down"))
    assert rep["wrapped"] == 2 * 6 * 2                                         # 2 layers x 6 experts x 2
    # asked for by name on a paged model: a clear refusal instead of adapters on missing weights
    data = write_jsonl(tmp_path / "d.jsonl", rows(12))
    with pytest.raises(SystemExit, match="paged"):
        ft.main(run_args(str(d / "q4"), data, tmp_path / "run", "--max_steps", "1", "--lora_targets", "gate_up,down",
                         "--expert_budget_gb", "0.00002"))


# ---------------------------------------------------------------- gpt-oss
def test_stacked_mxfp4_equals_the_reference_unpacking():
    mx = pytest.importorskip("transformers.integrations.mxfp4")
    g = torch.Generator().manual_seed(0)
    blocks = torch.randint(0, 256, (3, 8, 2, 16), dtype=torch.uint8, generator=g)     # E, out, G, 16
    scales = torch.randint(110, 135, (3, 8, 2), dtype=torch.uint8, generator=g)
    mine = S._stacked_mxfp4(blocks, scales)
    assert mine.shape == (3, 64, 8)                                                   # (E, in, out)
    ref = mx.convert_moe_packed_tensors(blocks, scales, dtype=torch.float32)
    assert torch.equal(mine, ref.reshape(mine.shape))
    assert torch.equal(S._stacked_mxfp4(blocks[1], scales[1]), mine[1])               # one expert's slice


def gpt_oss_release_layout(sd):
    """A float gpt-oss state dict -> (the release layout: MXFP4 blocks + scales for the
    experts' matrices, the float tensors those decode to)."""
    stored, floats = {}, {}
    for k, t in sd.items():
        if k.endswith(("experts.gate_up_proj", "experts.down_proj")):
            E, d_in, d_out = t.shape                                    # applied as x @ W
            rows = t.float().transpose(1, 2).reshape(E * d_out, d_in)
            packed, scale = mxfp4.encode(rows)
            stored[k + "_blocks"] = packed.view(E, d_out, d_in // 32, 16)
            stored[k + "_scales"] = scale.view(E, d_out, d_in // 32)
            floats[k] = mxfp4.decode(packed, scale).view(E, d_out, d_in).transpose(1, 2).contiguous()
        else:
            stored[k] = floats[k] = t
    return stored, floats


def test_gpt_oss_release_layout_is_read_as_its_weights(tmp_path, batches):
    from safetensors.torch import load_file, save_file
    m, _ = build("gpt_oss")
    m.save_pretrained(tmp_path / "a")
    stored, floats = gpt_oss_release_layout(load_file(tmp_path / "a" / "model.safetensors"))
    assert sum(k.endswith("_blocks") for k in stored) == 4
    x = torch.randint(3, V, (2, 16), generator=torch.Generator().manual_seed(5))
    outs = {}
    for name, d, lazy in (("oss", stored, False), ("float", floats, False), ("oss_lazy", stored, True)):
        os.makedirs(tmp_path / name)
        save_file(d, tmp_path / name / "model.safetensors", metadata={"format": "pt"})
        m.config.save_pretrained(tmp_path / name)
        man = S.stream_compress(str(tmp_path / name), str(tmp_path / (name + "_q")),
                                P.Spec(bits=4, min_numel=1024), batches, log=None, embed_bits=None,
                                lazy_experts=lazy)
        assert man["lazy_expert_modules"] == (2 if lazy else 0)
        outs[name] = S.load_compressed(str(tmp_path / (name + "_q")))(input_ids=x).logits
    assert torch.equal(outs["oss"], outs["float"])
    assert float((outs["oss_lazy"] - outs["oss"]).norm() / outs["oss"].norm()) < 0.02
    # per-expert biases travel with the quantized experts, and paging keeps the outputs
    q = S.load_compressed(str(tmp_path / "oss_q"))
    qe = [e for e in q.modules() if isinstance(e, moe.QExperts)]
    assert len(qe) == 2 and all(not e.gate_up_proj_bias.is_meta and e.down_proj_bias.shape == (6, 64) for e in qe)
    total = sum(ex.nbytes() for e in qe for ex in e.items)
    paged = S.load_compressed(str(tmp_path / "oss_q"), expert_budget=total // 3)
    assert torch.equal(paged(input_ids=x).logits, outs["oss"])
    d = plan.describe(str(tmp_path / "oss"))
    assert d["params"] == sum(p.numel() for p in m.parameters()) and d["experts_per_layer"] == 6
    assert 4.25 < d["routed_stored_bits"] < 5.0         # 4.25 for the matrices, the float biases on top


# ---------------------------------------------------------------- dry run, aliases, skeletons
@pytest.mark.parametrize("family", ["llama", "gpt2", "mixtral", "deepseek_v3", "deepseek_v4", "gpt_oss"])
def test_check_source_accepts_what_from_pretrained_saves(family, tmp_path):
    m, is_moe = build(family)
    m.save_pretrained(tmp_path / "src")
    r = S.check_source(str(tmp_path / "src"))
    assert r["ok"] and not r["missing"] and not r["mismatched"] and not r["unused"]
    stored = {id(t): t for t in list(m.parameters()) + [b for n, b in m.named_buffers() if n in m.state_dict()]}
    assert r["parameters"] == sum(t.numel() for t in stored.values())      # a tied head counts once
    assert r["blocks"] == len(P.find_blocks(m)[1]) and r["model_class"] == type(m).__name__
    assert bool(r["experts"]) == is_moe and r["lazy"] == is_moe


def test_check_source_reports_what_would_not_load(tmp_path):
    from safetensors.torch import load_file, save_file
    m, _ = build("deepseek_v3")
    m.save_pretrained(tmp_path / "src")
    f = tmp_path / "src" / "model.safetensors"
    sd = load_file(f)
    gone = next(k for k in sd if k.endswith("experts.3.down_proj.weight"))
    short = next(k for k in sd if k.endswith("q_a_proj.weight"))
    sd.pop(gone)
    sd[short] = sd[short][:, :-1].contiguous()
    sd["model.layers.2.self_attn.o_proj.weight"] = torch.zeros(3, 3)       # a layer past the model's depth
    sd["mtp.0.ffn.w.weight"] = torch.zeros(5, 5)
    save_file(sd, f, metadata={"format": "pt"})
    r = S.check_source(str(tmp_path / "src"))
    assert not r["ok"]
    assert any("down_proj" in n for n, _, _ in r["mismatched"]) and any("q_a_proj" in n for n, _, _ in r["mismatched"])
    assert sorted(r["unused"]) == ["model.layers.2.self_attn.o_proj.weight", "mtp.0.ffn.w.weight"]
    assert r["unused_params"] == 9 + 25
    d = plan.describe(str(tmp_path / "src"))                # the planner sets the same tensors apart
    assert d["aux_params"] == 9 + 25


def test_an_aliased_model_type_loads_as_the_family_it_is(tmp_path, batches):
    """Kimi K2's config says model_type kimi_k2 with remote code; the architecture is
    DeepSeek-V3's. Bantam reads the config into that class and runs no remote code."""
    m, _ = build("deepseek_v3")
    m.save_pretrained(tmp_path / "src")
    cfg = json.load(open(tmp_path / "src" / "config.json"))
    cfg.update(model_type="kimi_k2", auto_map={"AutoModelForCausalLM": "modeling_deepseek.DeepseekV3ForCausalLM"})
    json.dump(cfg, open(tmp_path / "src" / "config.json", "w"))
    with pytest.raises(Exception):
        T.AutoConfig.from_pretrained(str(tmp_path / "src"))
    assert type(S.load_config(str(tmp_path / "src"))).__name__ == "DeepseekV3Config"
    assert S.check_source(str(tmp_path / "src"))["ok"]
    S.stream_compress(str(tmp_path / "src"), str(tmp_path / "out"), P.Spec(bits=4, min_numel=1024), batches,
                      log=None)
    x = torch.randint(3, V, (2, 16), generator=torch.Generator().manual_seed(2))
    y = S.load_compressed(str(tmp_path / "out"))(input_ids=x).logits
    assert float((y - m(input_ids=x).logits).norm() / y.norm()) < 0.7
    from bantamtrain.compress import catalog
    e = {"model_type": "kimi_k2", "format": "fp8-block", "describe": {}, "check": {"ok": True}}
    assert catalog.support(e) == ("full", "tested family (as deepseek_v3), checkpoint checked")
    e["check"] = {"ok": False, "missing": 2, "mismatched": 0, "model_class": "DeepseekV3ForCausalLM"}
    assert catalog.support(e)[0] == "plan only" and "2 parameters" in catalog.support(e)[1]
    assert catalog.support({"model_type": "kimi_k3", "format": "mxfp4", "describe": {}})[0] == "plan only"


def test_skeletons_never_allocate_large_tensors(monkeypatch):
    """Building a model on the meta device must not create its big tensors for real even
    for a moment: a 3-D experts tensor of tens of GiB is refused by a small machine."""
    monkeypatch.setattr(Q, "META_BYTES", 4096)
    made = []
    real_empty = torch.empty

    def spy(*a, **kw):
        t = real_empty(*a, **kw)
        if not t.is_meta and t.numel() * t.element_size() >= 4096:
            made.append(tuple(t.shape))
        return t
    monkeypatch.setattr(torch, "empty", spy)
    cfg = T.MixtralConfig(vocab_size=V, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, num_local_experts=6,
                          num_experts_per_tok=2, max_position_embeddings=64)
    sk = S.skeleton(cfg)
    assert made == []
    assert all(p.is_meta for p in sk.parameters()) and sum(p.numel() for p in sk.parameters()) > 100_000
    assert torch.empty is spy and not torch.zeros(64, 64).is_meta      # the factories are restored


def test_layers_past_the_model_depth_are_auxiliary():
    """DeepSeek-V3 stores its multi-token-prediction module as layer 61 of a 61-layer model."""
    shapes = {"model.embed_tokens.weight": ("BF16", (100, 16))}
    for lay in range(3):
        shapes[f"model.layers.{lay}.self_attn.q_proj.weight"] = ("BF16", (16, 16))
        for e in range(4):
            shapes[f"model.layers.{lay}.mlp.experts.{e}.gate_proj.weight"] = ("BF16", (8, 16))
    d = plan.describe_shapes(shapes, {"num_hidden_layers": 2, "num_experts_per_tok": 2}, "v3")
    assert d["moe_layers"] == 2 and d["aux_params"] == 16 * 16 + 4 * 8 * 16
    assert d["trunk_params"] == 100 * 16 + 2 * 16 * 16 and d["routed_params"] == 2 * 4 * 8 * 16
    assert d["active_params"] == d["trunk_params"] + 2 * 2 * 8 * 16
    assert plan.describe_shapes(shapes, {"num_experts_per_tok": 2}, "v3")["aux_params"] == 0   # depth unknown


# ---------------------------------------------------------------- compressed-tensors integer formats
def test_pack_quantized_bit_layout():
    """Element i of a row sits at bit i * bits of its int32 words, offset to unsigned."""
    from bantamtrain.compress import packq
    codes4 = torch.arange(8, dtype=torch.int8)[None] - 8                 # unsigned 0..7
    assert packq.pack(codes4, 4).tolist() == [[0x76543210]]
    codes2 = (torch.tensor([0, 1, 2, 3] * 4, dtype=torch.int8) - 2)[None]
    assert packq.pack(codes2, 2).view(torch.uint8).tolist() == [[0xE4] * 4]
    codes8 = (torch.tensor([1, 2, 3, 4], dtype=torch.int16) - 128).to(torch.int8)[None]
    assert packq.pack(codes8, 8).tolist() == [[0x04030201]]
    g = torch.Generator().manual_seed(0)
    for bits in (2, 4, 8):
        lo = -(1 << (bits - 1))
        for cols in (64, 61, 5):
            codes = torch.randint(lo, -lo, (7, cols), generator=g).to(torch.int8)
            packed = packq.pack(codes, bits)
            assert packed.dtype == torch.int32 and packed.shape == (7, -(-cols * bits // 32))
            assert torch.equal(packq.unpack(packed, bits, cols), codes)
    with pytest.raises(NotImplementedError):
        packq.unpack(torch.zeros(1, 3, dtype=torch.int32), 3, 8)
    with pytest.raises(ValueError):
        packq.unpack(torch.zeros(1, 1, dtype=torch.int32), 4, 9)


def test_pack_quantized_decode_scales_and_zero_points():
    from bantamtrain.compress import packq
    codes = torch.tensor([[-8, -1, 0, 7, 3, 3, -4, 2]], dtype=torch.int8)
    packed = packq.pack(codes, 4)
    group = torch.tensor([[0.5, 2.0]])                                    # two groups of four columns
    w = packq.decode(packed, group, 4, 8)
    assert torch.equal(w, torch.tensor([[-4.0, -0.5, 0.0, 3.5, 6.0, 6.0, -8.0, 4.0]]))
    assert torch.equal(packq.decode(packed, torch.tensor([[0.25]]), 4, 8), codes.float() * 0.25)   # per channel
    assert torch.equal(packq.decode(packed, torch.tensor([0.25]), 4, 8), codes.float() * 0.25)     # per tensor
    zp = torch.tensor([[1, -2]], dtype=torch.int8)
    assert torch.equal(packq.decode(packed, group, 4, 8, zero_point=zp),
                       (codes.float() - torch.tensor([[1.0] * 4 + [-2.0] * 4])) * torch.tensor([[0.5] * 4 + [2.0] * 4]))
    assert packq.config_bits({"quantization_config": {"config_groups": {"g": {"weights": {"num_bits": 2}}}}}) == 2
    assert packq.config_bits({}) == 4 and packq.config_bits(T.LlamaConfig()) == 4


def k2_thinking_layout(sd, group=32):
    """Routed experts as int4 pack-quantized with one scale per `group` columns, the way
    Kimi-K2-Thinking's are released. Returns (stored tensors, the floats they decode to)."""
    from bantamtrain.compress import packq
    stored, floats = {}, {}
    for k, t in sd.items():
        if ".experts." in k and ".shared_experts." not in k and k.endswith(".weight") and t.dim() == 2:
            R, C = t.shape
            g = group if C % group == 0 else C
            scale = (t.float().view(R, -1, g).abs().amax(-1) / 7).clamp_min(1e-8)
            codes = (t.float().view(R, -1, g) / scale[..., None]).round().clamp(-8, 7).view(R, C).to(torch.int8)
            stored[k + "_packed"] = packq.pack(codes, 4)
            stored[k + "_scale"] = scale.to(torch.bfloat16)
            stored[k + "_shape"] = torch.tensor([R, C], dtype=torch.int32)
            floats[k] = packq.dequantize(codes, scale.to(torch.bfloat16))
        else:
            stored[k] = floats[k] = t
    return stored, floats


def test_pack_quantized_experts_are_read_as_their_weights(tmp_path, batches):
    """Kimi-K2-Thinking's layout on a tiny DeepSeek-V3: int4 experts next to float trunk."""
    from safetensors.torch import load_file, save_file
    m, _ = build("deepseek_v3")
    m.save_pretrained(tmp_path / "a")
    stored, floats = k2_thinking_layout(load_file(tmp_path / "a" / "model.safetensors"))
    assert sum(k.endswith("weight_packed") for k in stored) == 2 * 8 * 3
    cfg = json.load(open(tmp_path / "a" / "config.json"))
    cfg["quantization_config"] = {"format": "pack-quantized", "quant_method": "compressed-tensors",
                                  "config_groups": {"group_0": {"weights": {"num_bits": 4, "group_size": 32}}}}
    x = torch.randint(3, V, (2, 16), generator=torch.Generator().manual_seed(5))
    outs = {}
    for name, d, lazy in (("int4", stored, False), ("float", floats, False), ("int4_lazy", stored, True)):
        os.makedirs(tmp_path / name)
        save_file(d, tmp_path / name / "model.safetensors", metadata={"format": "pt"})
        json.dump(cfg if name != "float" else {k: v for k, v in cfg.items() if k != "quantization_config"},
                  open(tmp_path / name / "config.json", "w"))
        S.stream_compress(str(tmp_path / name), str(tmp_path / (name + "_q")), P.Spec(bits=3, min_numel=1024),
                          batches, log=None, embed_bits=None, lazy_experts=lazy)
        outs[name] = S.load_compressed(str(tmp_path / (name + "_q")))(input_ids=x).logits
    assert torch.equal(outs["int4"], outs["float"])
    assert float((outs["int4_lazy"] - outs["int4"]).norm() / outs["int4"].norm()) < 0.02
    r = S.check_source(str(tmp_path / "int4"))
    assert r["ok"] and r["lazy"] and r["experts"] == 16
    d = plan.describe(str(tmp_path / "int4"))
    assert d["params"] == sum(t.numel() for t in m.state_dict().values() if t.is_floating_point())
    from bantamtrain.compress import catalog
    assert catalog.weight_format(cfg, d) == "pack-quantized" and "pack-quantized" in catalog.READABLE


def test_int_quantized_linears_are_read_as_their_weights(tmp_path, batches):
    """compressed-tensors "int-quantized": int8 `weight` + `weight_scale` (W8A8 models)."""
    from safetensors.torch import load_file, save_file
    m, _ = build("llama")
    m.save_pretrained(tmp_path / "a")
    stored, floats = {}, {}
    for k, t in load_file(tmp_path / "a" / "model.safetensors").items():
        if k.endswith("proj.weight"):
            scale = (t.float().abs().amax(1, keepdim=True) / 127).clamp_min(1e-8)       # per channel
            codes = (t.float() / scale).round().clamp(-128, 127).to(torch.int8)
            stored[k], stored[k + "_scale"] = codes, scale
            stored[k + "_zero_point"] = torch.zeros(t.shape[0], 1, dtype=torch.int8)
            floats[k] = codes.float() * scale
        else:
            stored[k] = floats[k] = t
    x = torch.randint(3, V, (2, 16), generator=torch.Generator().manual_seed(5))
    outs = {}
    for name, d in (("int8", stored), ("float", floats)):
        os.makedirs(tmp_path / name)
        save_file(d, tmp_path / name / "model.safetensors", metadata={"format": "pt"})
        m.config.save_pretrained(tmp_path / name)
        S.stream_compress(str(tmp_path / name), str(tmp_path / (name + "_q")), P.Spec(bits=4, min_numel=1024),
                          batches, log=None, embed_bits=None)
        outs[name] = S.load_compressed(str(tmp_path / (name + "_q")))(input_ids=x).logits
    assert torch.equal(outs["int8"], outs["float"])
    assert S.check_source(str(tmp_path / "int8"))["ok"]
    assert plan.describe(str(tmp_path / "int8"))["params"] == sum(p.numel() for p in m.parameters())


def test_fit_check_reports_the_loader_dry_run(tmp_path, capsys):
    m, _ = build("mixtral")
    m.save_pretrained(tmp_path / "src")
    assert bantam(["fit", "--model", str(tmp_path / "src"), "--check", "1", "--vram_gb", "1", "--reserve_gb", "0"]) == 0
    shown = capsys.readouterr().out
    assert "loader check (MixtralForCausalLM, 2 blocks): OK" in shown
    assert "12 routed experts in 2 layers" in shown and "possible" in shown
    assert bantam(["fit", "--model", str(tmp_path / "src"), "--check", "1", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["check"]["ok"] is True
    from safetensors.torch import load_file, save_file
    f = tmp_path / "src" / "model.safetensors"
    sd = load_file(f)
    sd.pop(next(k for k in sd if k.endswith("q_proj.weight")))
    save_file(sd, f, metadata={"format": "pt"})
    assert bantam(["fit", "--model", str(tmp_path / "src"), "--check", "1"]) == 0
    shown = capsys.readouterr().out
    assert "FAILED: 1 parameters have no stored tensor" in shown and "missing: model.layers.0.self_attn.q_proj.weight" in shown


def test_suggest_picks_the_widest_setting_that_fits():
    G = plan.GIB
    dense = {"name": "d", "params": 40e9, "trunk_params": 40e9, "routed_params": 0, "aux_params": 0,
             "moe_layers": 0, "experts_per_layer": 0, "expert_params": 0, "top_k": 0, "active_params": 40e9}
    s = plan.suggest(dense, vram_gb=96)
    assert s["kind"] == "whole" and s["expert_bits"] == 16 and "nothing to compress" in s["how"]
    s = plan.suggest(dense, vram_gb=48)                       # 40B: 37 GiB at 8.125 bits, 42 GiB budget
    assert s["expert_bits"] == 8.125 and "--quant 8" in s["how"]
    s = plan.suggest(dense, vram_gb=24)
    assert s["expert_bits"] == 3.125 and s["how"].endswith("--bits 3")
    assert plan.suggest(dense, vram_gb=12)["kind"] == "none"
    assert "nothing" in plan.format_suggestion(plan.suggest(dense, vram_gb=12))
    # mixture of experts: 10B trunk, 40 layers x 100 experts x 50M = 200B routed, 8 per token
    moe = {"name": "m", "params": 210e9, "trunk_params": 10e9, "routed_params": 200e9, "aux_params": 0,
           "moe_layers": 40, "experts_per_layer": 100, "expert_params": 50e6, "top_k": 8,
           "active_params": 10e9 + 40 * 8 * 50e6}
    s = plan.suggest(moe, vram_gb=96)                          # 4.125 trunk + 3.125 experts = 4.8 + 72.8 GiB
    assert s["kind"] == "whole" and (s["trunk_bits"], s["expert_bits"]) == (4.125, 3.125)
    assert s["how"].endswith("--bits 4 --rules 'experts=3'")
    assert abs(s["plan"]["trunk_gb"] - 10e9 * 4.125 / 8 / G) < 1e-6
    s = plan.suggest(moe, vram_gb=64)                          # 2-bit experts: 4.8 + 49.5 GiB
    assert s["kind"] == "whole" and s["expert_bits"] == 2.125 and "experts=2" in s["how"]
    s = plan.suggest(moe, vram_gb=32, ram_gb=64)               # nothing fits whole: page
    assert s["kind"] == "paged" and s["expert_bits"] == 3.125 and "--expert_budget_gb" in s["how"]
    txt = plan.format_suggestion(s)
    assert "paged at 3.125" in txt and "tokens/s" in txt
    assert "cannot load this architecture" in plan.format_suggestion(s, runnable=False)
    assert "bantam quantize" not in plan.format_suggestion(s, runnable=False)
    assert plan.suggest(moe, vram_gb=8)["kind"] == "none"      # one token's experts alone do not fit


def test_models_command_lists_what_a_gpu_can_do(tmp_path, capsys, monkeypatch):
    from bantamtrain.compress import catalog
    dense = {"name": "org/dense-40b", "params": 40e9, "trunk_params": 40e9, "routed_params": 0, "aux_params": 0,
             "moe_layers": 0, "experts_per_layer": 0, "expert_params": 0, "top_k": 0, "active_params": 40e9}
    moe_d = {"name": "org/moe-210b", "params": 210e9, "trunk_params": 10e9, "routed_params": 200e9, "aux_params": 0,
             "moe_layers": 40, "experts_per_layer": 100, "expert_params": 50e6, "top_k": 8,
             "active_params": 10e9 + 40 * 8 * 50e6}
    entries = [
        {"id": "org/dense-40b", "model_type": "llama", "format": "float", "describe": dense, "check": {"ok": True}},
        {"id": "org/moe-210b", "model_type": "deepseek_v3", "format": "fp8-block", "describe": moe_d},
        {"id": "org/custom", "model_type": "not_a_real_type", "format": "float", "describe": dense},
        {"id": "org/odd-format", "model_type": "llama", "format": "gguf", "describe": dense},
        {"id": "org/gated", "gated": True},
    ]
    path = tmp_path / "catalog.json"
    json.dump(entries, open(path, "w"))
    monkeypatch.setattr(catalog, "PATH", str(path))
    assert bantam(["models", "--vram_gb", "96"]) == 0
    out = capsys.readouterr().out
    assert "org/dense-40b" in out and "fits whole: 16 bits (float)" in out
    assert "full (tested family, checkpoint checked)" in out and "full (tested family)" in out
    assert "trunk 4.125 + experts 3.125 bits" in out
    assert "plan only (custom architecture (not_a_real_type))" in out and "weights stored as gguf" in out
    assert "gated" in out
    assert bantam(["models", "--vram_gb", "32", "--json", "--family", "moe"]) == 0
    (row,) = json.loads(capsys.readouterr().out)
    assert row["kind"] == "paged" and row["paged"][0] < row["paged"][1] and "--expert_budget_gb" in row["how"]
    assert bantam(["models", "--vram_gb", "96", "--only", "fits", "--json"]) == 0
    assert {r["id"] for r in json.loads(capsys.readouterr().out)} == {"org/dense-40b", "org/moe-210b", "org/custom",
                                                                    "org/odd-format"}
    assert bantam(["models", "--only", "full", "--json"]) == 0
    assert {r["id"] for r in json.loads(capsys.readouterr().out)} == {"org/dense-40b", "org/moe-210b"}


def test_the_shipped_catalog_is_consistent():
    """Every entry of the catalog shipped with the package has the fields the table needs,
    and no "full" entry failed its checkpoint check."""
    from bantamtrain.compress import catalog
    entries = catalog.load()
    assert len(entries) >= 30 and len({e["id"] for e in entries}) == len(entries)
    rs = catalog.rows(entries, 96, 128)
    assert len(rs) == len(entries)
    for e, r in zip(entries, rs):
        if "describe" not in e:
            assert e.get("gated") and r["support"] == "plan only"
            continue
        d = e["describe"]
        assert d["params"] == d["trunk_params"] + d["routed_params"] + d.get("aux_params", 0) > 0
        assert r["kind"] in ("whole", "paged", "none") and r["format"]
        if r["support"] == "full" and "check" in e:
            assert e["check"]["ok"], e["id"]
            assert e["check"]["parameters"] <= d["params"]          # stored tensors the class ignores
    assert catalog.format_rows(rs).count("\n") == len(rs) + 1


def test_a_subclass_that_spells_out_the_plain_product_counts_as_plain():
    """Falcon's FalconLinear overrides forward with `input @ weight.T (+ bias)`: LoRA must
    still adapt it, while a grouped projection must be left alone."""
    from bantamtrain import lora

    class SpelledOut(torch.nn.Linear):
        def forward(self, input):
            hidden = input @ self.weight.T
            return hidden if self.bias is None else hidden + self.bias

    Q._ACTS_LINEAR.pop(SpelledOut, None)
    assert Q.plain_forward(SpelledOut(8, 4)) and Q.plain_forward(SpelledOut(8, 4, bias=False))
    assert not Q.plain_forward(Grouped(8, 4, 2))
    m = torch.nn.Sequential(SpelledOut(64, 64), torch.nn.Linear(64, 64))
    assert lora.apply_lora(m, 4, 8.0, 0.0, "all-linear")["wrapped"] == 2
    meta = SpelledOut(8, 4)
    meta._parameters["weight"] = torch.nn.Parameter(torch.empty(4, 8, device="meta"), requires_grad=False)

    class Unknown(torch.nn.Linear):
        def forward(self, input):
            return super().forward(input) * 2
    assert not Q.plain_forward(Unknown(8, 4))
    u = Unknown(8, 4)
    u._parameters["weight"] = torch.nn.Parameter(torch.empty(4, 8, device="meta"), requires_grad=False)

    class Fresh(torch.nn.Linear):                       # never tried, weights on meta: assumed special
        def forward(self, input):
            return input @ self.weight.T
    f = Fresh(8, 4, bias=False)
    f._parameters["weight"] = torch.nn.Parameter(torch.empty(4, 8, device="meta"), requires_grad=False)
    assert not Q.plain_forward(f) and Fresh not in Q._ACTS_LINEAR


def test_device_argument_follows_the_same_path(tmp_path, batches):
    """An explicit device gives the default result (on this machine both are the CPU; the
    CUDA path differs only in where tensors are placed)."""
    m, _ = build("qwen3_moe")
    m.save_pretrained(tmp_path / "src")
    spec = P.Spec(bits=4, min_numel=1024)
    S.stream_compress(str(tmp_path / "src"), str(tmp_path / "a"), spec, batches, log=None, lazy_experts=True)
    S.stream_compress(str(tmp_path / "src"), str(tmp_path / "b"), spec, batches, log=None, lazy_experts=True,
                      device="cpu")
    a, b = S.LocalCheckpoint(str(tmp_path / "a")), S.LocalCheckpoint(str(tmp_path / "b"))
    assert set(a.where) == set(b.where) and all(torch.equal(a.tensor(k), b.tensor(k)) for k in a.where)
    cpu, c0, c1 = torch.device("cpu"), torch.device("cuda:0"), torch.device("cuda:1")
    assert S._on(cpu, cpu) and S._on(c0, torch.device("cuda")) and S._on(c1, torch.device("cuda"))
    assert not S._on(c0, c1) and not S._on(cpu, c0) and not S._on(c0, cpu)
    tied = torch.nn.Linear(4, 4)
    holder = torch.nn.ModuleList([tied, torch.nn.Linear(4, 4)])
    holder[1].weight = tied.weight
    S._place(holder, "cpu")
    assert holder[1].weight is holder[0].weight
    from bantamtrain.compress.gptq import Hessian
    h = Hessian(4)
    h.add(torch.ones(3, 4))
    assert h.H.device.type == "cpu" and h.n == 3 and float(h.H[0, 0]) == 3.0


def test_quantize_command_reports_its_device(tmp_path, capsys):
    from test_finetune_fixtures import save_model_dir
    src = save_model_dir(tmp_path / "src")
    text = tmp_path / "calib.txt"
    text.write_text(" ".join(f"the quick brown fox {i} jumps over the lazy dog." for i in range(400)))
    assert bantam(["quantize", "--model", src, "--out", str(tmp_path / "q"), "--calib", str(text), "--nsamples", "4",
                   "--seq", "32", "--min_numel", "1024", "--threads", "1", "--device", "cpu"]) == 0
    man = json.load(open(tmp_path / "q" / "bantam_compress.json"))
    assert man["device"] == "cpu" and "peak_vram_gb" not in man


def test_catalog_short_names_resolve_to_hub_ids(tmp_path, capsys, monkeypatch):
    from bantamtrain.compress import catalog
    assert catalog.resolve("deepseek-v3", quiet=True) == "deepseek-ai/DeepSeek-V3"
    assert catalog.resolve("KIMI-K2-THINKING", quiet=True) == "moonshotai/Kimi-K2-Thinking"
    assert catalog.resolve("gpt-oss-120b", quiet=True) == "openai/gpt-oss-120b"
    assert catalog.resolve("some-org/some-model") == "some-org/some-model"       # ids pass through
    assert catalog.resolve(str(tmp_path)) == str(tmp_path)                       # so do paths
    assert catalog.resolve("no-such-model-anywhere", quiet=True) == "no-such-model-anywhere"
    with pytest.raises(SystemExit, match="several"):
        catalog.resolve("deepseek", quiet=True)
    monkeypatch.chdir(tmp_path)
    os.makedirs(tmp_path / "deepseek-v3")                                         # a local directory wins
    assert catalog.resolve("deepseek-v3", quiet=True) == "deepseek-v3"
    assert bantam(["models", "--resolve", "qwen3-235b-a22b"]) == 0
    assert capsys.readouterr().out.strip() == "Qwen/Qwen3-235B-A22B"


def test_a_catalog_model_too_large_to_load_whole_is_refused_with_what_to_run(tmp_path, monkeypatch, capsys):
    """chat, eval and finetune load a model whole. For a catalog model larger than the
    machine's memory they say so at once (the catalog holds the size: no request, no
    download) and name the commands that work."""
    from bantamtrain.compress import catalog
    G = plan.GIB
    assert catalog.pick("gpt-oss-20b", "chat", 16, (64 * G, 24 * G)) == "openai/gpt-oss-20b"     # it fits
    assert catalog.pick("some-org/some-model", "chat", 16, (1, None)) == "some-org/some-model"    # not in the catalog
    assert catalog.pick(str(tmp_path), "chat", 16, (1, None)) == str(tmp_path)                     # a directory
    assert catalog.pick("deepseek-v3", "chat", 16, (None, None)) == "deepseek-ai/DeepSeek-V3"     # memory unknown
    with pytest.raises(SystemExit) as e:
        catalog.pick("deepseek-v3", "chat", 16, (128 * G, 96 * G))
    msg = str(e.value)
    assert "deepseek-ai/DeepSeek-V3 has 671.0B parameters, 1,250 GiB at 16 bits" in msg       # without the MTP module
    assert "128 GiB of RAM and swap and a 96 GiB GPU" in msg
    assert "bantam fit --model deepseek-ai/DeepSeek-V3 --vram_gb 96 --ram_gb 128" in msg
    assert "bantam quantize --model deepseek-ai/DeepSeek-V3 --out DIR --bits 4 --rules 'experts=3' --remote 1" in msg
    assert "bantam chat --model DIR --expert_budget_gb" in msg                                  # its experts are paged
    with pytest.raises(SystemExit) as e:                    # fits whole once compressed: no paging flag
        catalog.pick("deepseek-v4-flash", "eval", 16, (128 * G, 96 * G))
    assert str(e.value).rstrip().endswith("bantam eval --model DIR")
    with pytest.raises(SystemExit) as e:                    # a machine without a GPU: its RAM is the device
        catalog.pick("gpt-oss-20b", "finetune", 32, (16 * G, None))
    assert "--vram_gb 16 --ram_gb 0" in str(e.value) and "GPU," not in str(e.value)
    with pytest.raises(SystemExit) as e:                    # nothing Bantam can run
        catalog.pick("kimi-k3", "finetune", 16, (128 * G, 96 * G))
    assert "cannot run it compressed" in str(e.value) and "bantam quantize" not in str(e.value)
    with pytest.raises(SystemExit, match="even at 2 bits"):  # too small a machine for one token's weights
        catalog.pick("deepseek-v4-pro", "chat", 16, (8 * G, None))
    ram, vram = catalog.machine()
    assert ram > 2 ** 30 and (vram is None or vram > 0)

    # the three commands: refused before a tokenizer or a weight is asked of the hub
    def no_hub(*a, **k):
        raise AssertionError("the hub was asked for something")
    monkeypatch.setattr(T.AutoTokenizer, "from_pretrained", no_hub)
    monkeypatch.setattr(T.AutoModelForCausalLM, "from_pretrained", no_hub)
    monkeypatch.setattr(catalog, "machine", lambda: (128 * G, 96 * G))
    capsys.readouterr()
    for argv in (["chat", "--model", "deepseek-v3", "--prompt", "hi"],
                 ["eval", "--model", "kimi-k2-thinking"],
                 ["finetune", "--model", "qwen3-235b-a22b", "--jsonl", str(tmp_path / "x.jsonl"),
                  "--out", str(tmp_path / "run"), "--device", "cpu"]):
        assert bantam(argv) == 1
        err = capsys.readouterr().err
        assert f"bantam {argv[0]}: " in err and "cannot be loaded whole" in err
        assert f"bantam {argv[0]} --model DIR" in err
    assert not os.path.exists(tmp_path / "run")


def test_what_needs_transformers_5_says_so(moe_cli_dirs, tmp_path, monkeypatch, capsys):
    """transformers before 5 builds a mixture-of-experts layer as one module per expert:
    such a model compresses as ordinary layers, but the catalog does not call it fully
    supported, a compressed directory records the version it was written with, and the
    two situations a user can run into are named instead of failing somewhere inside."""
    from bantamtrain.compress import catalog
    d, text = moe_cli_dirs
    assert catalog.transformers_version() == (int(T.__version__.split(".")[0]), T.__version__)
    by_id = {e["id"]: e for e in catalog.load()}
    v3, dense = by_id["deepseek-ai/DeepSeek-V3"], by_id["Qwen/Qwen3-32B"]
    assert catalog.support(v3)[0] == catalog.support(dense)[0] == "full"
    assert catalog._native("kimi_k2", S.ALIASES) and not catalog._native("kimi_k2", {"kimi_k2": "no_such_type"})
    monkeypatch.setattr(catalog, "transformers_version", lambda: (4, "4.57.6"))
    level, why = catalog.support(v3)
    assert level == "plan only" and "transformers 5 or later (installed 4.57.6)" in why
    assert catalog.support(dense)[0] == "full"                      # dense models are not affected
    with pytest.raises(SystemExit, match="cannot run it compressed with this installation"):
        catalog.pick("deepseek-v3", "chat", 16, (128 * plan.GIB, 96 * plan.GIB))
    monkeypatch.setattr(catalog, "_native", lambda mt, aliases: False)   # a class this transformers lacks
    level, why = catalog.support(by_id["deepseek-ai/DeepSeek-V4-Flash"])
    assert level == "plan only" and "needs a newer transformers (deepseek_v4 is not in the installed 4.57.6)" == why
    assert catalog.support(by_id["moonshotai/Kimi-K3"])[1] == "custom architecture (kimi_k3)"
    monkeypatch.undo()

    man = json.load(open(d / "q4" / "bantam_compress.json"))
    assert man["transformers"] == T.__version__
    # a mixture-of-experts directory under a transformers that builds its experts differently
    monkeypatch.setattr(moe, "is_experts", lambda m: False)
    with pytest.raises(RuntimeError, match="builds its expert layers differently"):
        S.load_compressed(str(d / "q4"))
    monkeypatch.undo()
    # ... and a directory whose module names this transformers does not build
    import shutil
    shutil.copytree(d / "q4", tmp_path / "other")
    names = json.load(open(tmp_path / "other" / "bantam_compress.json"))
    key = next(n for n in names["modules"] if ".items." not in n)
    names["modules"][key.replace(".", ".old_layout.", 1)] = names["modules"].pop(key)
    names["transformers"] = "4.57.6"
    json.dump(names, open(tmp_path / "other" / "bantam_compress.json", "w"))
    with pytest.raises(RuntimeError, match="compressed with transformers 4.57.6.*other module names"):
        S.load_compressed(str(tmp_path / "other"))
    capsys.readouterr()                                    # one line from the command, exit code 2
    assert bantam(["eval", "--model", str(tmp_path / "other"), "--data", text, "--seq", "32", "--windows", "2"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("bantam eval: error: ") and "Traceback" not in err and len(err.strip().splitlines()) == 1
    # asking for one expert at a time where the experts are separate modules
    monkeypatch.setattr(catalog, "transformers_version", lambda: (4, "4.57.6"))
    monkeypatch.setattr(moe, "find_experts", lambda module, prefix="": {})
    with pytest.raises(ValueError, match="needs transformers 5 or later"):
        S.stream_compress(str(d / "src"), str(tmp_path / "o"), P.Spec(bits=4, min_numel=1024),
                          [torch.randint(3, 50, (2, 16))], log=None, lazy_experts=True)
    monkeypatch.undo()
    # the command reports such a conflict as a usage error, not a traceback
    capsys.readouterr()
    assert bantam(["quantize", "--model", str(d / "src"), "--out", str(tmp_path / "rec"), "--calib", text,
                   "--nsamples", "4", "--seq", "32", "--min_numel", "1024", "--threads", "1",
                   "--lazy_experts", "on", "--recover", "2"]) == 2
    err = capsys.readouterr().err
    assert "bantam quantize: error: block-wise recovery" in err and "Traceback" not in err
    # a budget with nothing to page: said, not silently ignored
    m, _ = build("llama")
    m.save_pretrained(tmp_path / "dense")
    S.stream_compress(str(tmp_path / "dense"), str(tmp_path / "dq"), P.Spec(bits=4, min_numel=1024),
                      [torch.randint(3, V, (2, 16))], log=None)
    with pytest.warns(UserWarning, match="no routed experts to page"):
        q = S.load_compressed(str(tmp_path / "dq"), expert_budget=1 << 20)
    assert not hasattr(q, "expert_pager") or q.expert_pager is None


def test_the_architecture_s_expert_split_overrides_tensor_names(tmp_path):
    """Granite-MoE stores its experts under names that do not say so; the class knows."""
    m, _ = build("granitemoe")
    m.save_pretrained(tmp_path / "src")
    by_name = plan.describe(str(tmp_path / "src"))
    check = S.check_source(str(tmp_path / "src"))
    lay = [moe.layout(e) for e in moe.find_experts(m).values()]
    routed = sum(getattr(e, x).numel() for e in moe.find_experts(m).values() for x in ("gate_up_proj", "down_proj"))
    assert check["routed_params"] == routed and check["moe_layers"] == 2 and check["experts_per_layer"] == lay[0].E
    d = plan.refine(by_name, check)
    assert d["routed_params"] == routed and d["trunk_params"] == check["parameters"] - routed
    assert d["moe_layers"] == 2 and d["experts_per_layer"] == 6 and d["split_from"] == "architecture"
    assert d["active_params"] == d["trunk_params"] + routed / 12 * 2 * 2          # top_k 2 in each of 2 layers
    assert d["active_params"] < check["parameters"]
    # nothing to fix: the same object comes back; a failed check changes nothing
    m2, _ = build("deepseek_v3")
    m2.save_pretrained(tmp_path / "v3")
    d2 = plan.describe(str(tmp_path / "v3"))
    assert plan.refine(d2, S.check_source(str(tmp_path / "v3"))) is d2
    assert plan.refine(by_name, {"ok": False}) is by_name and plan.refine(by_name, None) is by_name


def test_fit_check_uses_the_architecture_s_split(tmp_path, capsys):
    m, _ = build("granitemoe")
    m.save_pretrained(tmp_path / "src")
    assert bantam(["fit", "--model", str(tmp_path / "src"), "--check", "1", "--vram_gb", "1", "--reserve_gb", "0",
                   "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["describe"]["routed_params"] == out["check"]["routed_params"] > 0
    assert out["plans"][0]["kind"] == "moe"


def test_readme_python_snippet_for_compression(tmp_path):
    """The calls of the README's "Use it from Python" compression example, on a tiny model."""
    from bantamtrain.compress import plan
    from bantamtrain.compress.pipeline import Spec
    from bantamtrain.compress.store import check_source, load_compressed, stream_compress
    m, _ = build("qwen2")
    m.save_pretrained(tmp_path / "src")
    src = str(tmp_path / "src")
    desc = plan.describe(src)
    assert "suggested" in plan.format_suggestion(plan.suggest(desc, vram_gb=24))
    assert check_source(src)["ok"]
    ids = torch.randint(3, V, (4, 24), generator=torch.Generator().manual_seed(0))
    stream_compress(src, str(tmp_path / "q3"), Spec(bits=3, min_numel=1024), [ids], log=None)
    model = load_compressed(str(tmp_path / "q3"))
    assert torch.isfinite(model(input_ids=ids[:1]).logits).all()
    readme = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "README.md")).read()
    for call in ("plan.describe(", "plan.format_suggestion(plan.suggest(", "check_source(", "stream_compress(",
                 "load_compressed(", "expert_budget="):
        assert call in readme


def test_quantize_notes_underdetermined_experts(tmp_path, capsys):
    """Few calibration tokens for many experts: the command says so and the manifest keeps it."""
    m, _ = build("qwen3_moe")
    src = tmp_path / "src"
    m.save_pretrained(src)
    text = tmp_path / "calib.txt"
    text.write_text(" ".join(str(i % 97) for i in range(4000)))
    from tokenizers import Tokenizer, models, pre_tokenizers
    tok = Tokenizer(models.WordLevel({str(i): i for i in range(V)}, unk_token="0"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    T.PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="0").save_pretrained(src)
    assert bantam(["quantize", "--model", str(src), "--out", str(tmp_path / "few"), "--nsamples", "2", "--seq", "16",
                   "--batch", "2", "--min_numel", "1024"]) == 0
    out = capsys.readouterr().out
    assert "fewer calibration tokens than their input width (64" in out and "--nsamples" in out
    cal = json.load(open(tmp_path / "few" / "bantam_compress.json"))["expert_calibration"]
    assert cal["experts"] == 12 and cal["underdetermined"] > 0 and cal["median_tokens"] < 64
    assert bantam(["quantize", "--model", str(src), "--out", str(tmp_path / "many"), "--nsamples", "64", "--seq", "16",
                   "--batch", "8", "--min_numel", "1024"]) == 0
    more = json.load(open(tmp_path / "many" / "bantam_compress.json"))["expert_calibration"]
    assert more["median_tokens"] > cal["median_tokens"] and more["underdetermined"] <= cal["underdetermined"]
