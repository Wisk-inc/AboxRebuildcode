"""Review of bantamtrain.fused_step: the exact global norm with parameters of mixed dtypes (torch
groups them in its own order), --fused_clip global through the non-reentrant recomputation of
grad_ckpt and ce_chunk (retain_graph), and the refusal of a multi-rank process group."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bantamtrain.fused_step import FusedStep  # noqa: E402
from bantamtrain.models import ZoomGPT  # noqa: E402
from bantamtrain.optim import build_optimizer  # noqa: E402


@pytest.mark.parametrize("mode", ["global", "param"])
def test_mixed_dtype_norm_and_step_equal_clip_grad_norm(mode):
    """fp32 and bf16 gradients interleaved: the returned global norm and the weights are those of
    clip_grad_norm_ + step bit for bit (the per-tensor norms are stacked in torch's group order)."""
    clip = 0.1 if mode == "global" else 1e9
    for trial in range(12):
        g = torch.Generator().manual_seed(trial)
        dts = [torch.bfloat16 if (7 * i + trial) % 3 == 0 else torch.float32
               for i in range(3 + trial % 5)]
        ps = [torch.nn.Parameter(torch.randn(13 + i, generator=g).to(dt))
              for i, dt in enumerate(dts)]
        qs = [torch.nn.Parameter(p.detach().clone()) for p in ps]
        x = torch.randn(5, generator=g)

        def loss(P):
            return sum((p.float() * (i + 1)).sin().sum() * x.sum() for i, p in enumerate(P)) * 3
        loss(ps).backward()
        want = torch.nn.utils.clip_grad_norm_(ps, clip)
        torch.optim.SGD(ps, lr=0.1).step()
        fs = FusedStep(torch.optim.SGD(qs, lr=0.1), clip=clip, clip_mode=mode)
        fs.backward(loss(qs))
        assert torch.equal(fs.finish(), want), trial
        assert all(torch.equal(p, q) for p, q in zip(ps, qs)), trial


def test_global_clip_through_checkpointing_and_chunked_ce():
    """The norm pass keeps the graph (retain_graph) while grad_ckpt and ce_chunk recompute in
    backward; zoom k=2 slot steps in between. Same weights and norms as clip_grad_norm_ + step."""
    def make():
        torch.manual_seed(0)
        m = ZoomGPT(64, d=32, n_layer=2, n_head=2, zoom_ks=[2], grad_ckpt=True, ce_chunk=8)
        return m, build_optimizer(m, "muon", 1e-2, 0.1, state_bits=8)

    def train(m, opt, fused):
        params, g, norms = list(m.parameters()), torch.Generator().manual_seed(1), []
        fs = FusedStep(opt, params, clip=0.05, clip_mode="global") if fused else None
        for s in range(3):
            k = 2 if s % 2 else 1
            x = torch.randint(0, 64, (3, 18), generator=g)
            opt.zero_grad(set_to_none=True)
            loss = m(x[:, :16], x[:, k:16 + k], k=k)
            if fs is None:
                loss.backward()
                norms.append(torch.nn.utils.clip_grad_norm_(params, 0.05))
                opt.step()
            else:
                fs.backward(loss)
                norms.append(fs.finish())
        return norms, fs
    a, oa = make()
    na, _ = train(a, oa, False)
    b, ob = make()
    nb, fs = train(b, ob, True)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
    assert all(torch.equal(x, y) for x, y in zip(na, nb))
    assert fs.stats["two_pass_steps"] == 3 and fs.stats["global_over_clip"] == 3


def test_a_multi_rank_process_group_is_refused(monkeypatch):
    """Under DDP each rank would step with its own gradient before the all-reduce: refused in the
    Python API too (the CLIs refuse WORLD_SIZE > 1); a single-rank group is fine."""
    w = torch.nn.Parameter(torch.zeros(3))
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda *a, **k: 2)
    with pytest.raises(RuntimeError, match="single-process"):
        FusedStep(torch.optim.SGD([w], lr=0.1))
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda *a, **k: 1)
    FusedStep(torch.optim.SGD([w], lr=0.1)).remove()
