"""The 0.4 experimental options together: accounting that has to stay right when two of
them are on at once."""
import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from bantamtrain.models import ZoomGPT
from bantamtrain.tokdrop import TokDrop

V = 96


@pytest.mark.parametrize("depth", [3, 4, 6])
def test_tokdrop_charges_only_the_blocks_that_run_under_grow(depth):
    """--tokdrop with --grow: at depth 3 of 6 only blocks 1 and 2 drop tokens (3-5 are
    idle), so only their saving may be taken off the budget."""
    torch.manual_seed(0)
    m = ZoomGPT(V, 32, 6, 2)
    m.depth = depth
    td = TokDrop(0.25, grain=4).attach(m)
    td.set_frac(0.1)
    x = torch.randint(0, V, (2, 65))
    with FlopCounterMode(display=False) as fc:
        m(x[:, :64], x[:, 1:65]).backward()
    assert td.flops_per_step(m, 2, 64, 1, exact=True) == pytest.approx(fc.get_total_flops(), rel=1e-9)
    full = m.flops_per_step(2, 64, 1)
    saved = full - td.flops_per_step(m, 2, 64, 1)
    m.depth = 6
    assert saved <= m.flops_per_step(2, 64, 1) - td.flops_per_step(m, 2, 64, 1)
