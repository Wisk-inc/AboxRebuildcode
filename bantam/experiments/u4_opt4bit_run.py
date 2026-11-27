"""`bantam pretrain` with the rounding of 4-bit momentum / first-moment codes set
(upgrade opt4bit design arm; the CLI uses optim.STATE4_ROUNDING).

    python3 experiments/u4_opt4bit_run.py stochastic --data ... --state_bits 4 ...
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bantamtrain import optim  # noqa: E402
from bantamtrain.cli import pretrain  # noqa: E402

if __name__ == "__main__":
    assert sys.argv[1] in ("nearest", "stochastic"), "first argument: nearest | stochastic"
    optim.STATE4_ROUNDING = sys.argv[1]
    sys.exit(pretrain.main(sys.argv[2:]))
