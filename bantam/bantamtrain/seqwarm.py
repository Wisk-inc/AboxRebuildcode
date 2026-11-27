"""Sequence-length warm-up: train on short windows first, then on the full --seq.

Li, Zhang & He (2022, "The Stability-Efficiency Dilemma") start GPT-2/GPT-3 pre-training
on short truncated sequences and grow the length linearly to the full context; Composer's
SeqLengthWarmup, GrowLength (Jin et al., 2023, 128 -> 256 -> ... ) and Dataset
Decomposition (Pouransari et al., 2024, buckets of 2^i-token sequences) are variants, and
modded-nanogpt grows its attention window instead. Here the number of tokens per step stays
the same at every length: a step at length s trains on rows(batch, s) ~ batch * seq / s rows
of s tokens, so the LR schedule (a function of the FLOP fraction) and the tokens per step
are those of the run without warm-up. Each step is charged ZoomGPT.flops_per_step(rows, s, k):
only attention gets cheaper, so the saving per token is small at short --seq (about 5% at
s=64 for the 5.8M model at seq 256). Evaluation always uses the full --seq.

Spec (--seq_warmup; "" = off):
  [MODE:]START:FRAC[:STEP]       linear from START tokens to --seq over the first FRAC of the
                                 budget (Li et al.'s pacing), rounded down to a multiple of
                                 STEP (default 8; in split mode to a divisor of --seq)
  [MODE:]linear:START:FRAC[:STEP]  the same
  [MODE:]steps:L:F[,L:F...]      a staircase: length L for a share F of the budget each, then
                                 --seq for the rest
MODE (how a step's rows are formed):
  truncate (default)  rows windows of the data stream, each cut to its first s tokens: more,
                      independent rows per step (Li et al. truncate; Composer truncate=True,
                      here with the batch scaled so tokens per step stay constant)
  split               the step's usual `batch` windows, each cut into seq/s consecutive rows:
                      the same tokens, targets and data order as the run without warm-up, only
                      attention stops at the row boundaries (Composer truncate=False). s must
                      divide --seq.
Every length must be a multiple of every zoom level (the zoom merge groups k tokens).

Measured (TinyStories, 5.8M ZoomGPT, Muon, 6.8e13 FLOPs, CPU): 64:0.3 gave 2.707 (3 seeds)
against 2.737 for the baseline (1.07x compute to match) and 2.572 against 2.589 on top of
--recipe best (2 seeds); split:64:0.3 matched truncate (1 seed). docs/METHOD.md section 16.
"""
import math

MODES = ("truncate", "split")
DEFAULT_STEP = 8


def _lcm(xs):
    out = 1
    for x in xs:
        out = out * int(x) // math.gcd(out, int(x))
    return out


class SeqWarmup:
    """Piecewise-constant training length as a function of the FLOP fraction.

    kind "linear": stages = [(start, frac)] (ramp from start to seq over frac);
    kind "steps": stages = [(length, share), ...] (seq after the last share)."""

    def __init__(self, kind, stages, seq, ks=(1,), mode="truncate", step=DEFAULT_STEP):
        if mode not in MODES:
            raise ValueError(f"seq warm-up mode must be one of {MODES}, got {mode!r}")
        if kind not in ("linear", "steps"):
            raise ValueError(f"seq warm-up kind must be linear or steps, got {kind!r}")
        if not (isinstance(step, int) and step >= 1):
            raise ValueError(f"seq warm-up step must be an int >= 1, got {step!r}")
        self.kind, self.stages, self.seq, self.mode, self.step = kind, list(stages), seq, mode, step
        self.quantum = _lcm(list(ks) + [1])        # every length a multiple of every zoom k
        self._divisors = [d for d in range(1, seq + 1) if seq % d == 0 and d % self.quantum == 0]
        if not self.stages:
            raise ValueError("seq warm-up has no stages")
        for L, f in self.stages:
            if not (isinstance(L, int) and 0 < L < seq):
                raise ValueError(f"seq warm-up length {L!r} must be an int in [1, --seq {seq})")
            if not self.allowed(L):
                raise ValueError(f"seq warm-up length {L} is not usable: {self._rule()}")
            if not (math.isfinite(f) and f > 0):
                raise ValueError(f"seq warm-up fraction {f!r} must be > 0")
        if kind == "linear" and (len(self.stages) != 1 or self.stages[0][1] > 1):
            raise ValueError("a linear seq warm-up has one start length and a fraction <= 1")
        if kind == "steps":
            if sum(f for _, f in self.stages) > 1 + 1e-9:
                raise ValueError("seq warm-up shares sum to more than 1")

    def _rule(self):
        if self.mode == "split":
            return (f"split mode needs a divisor of --seq {self.seq} that is a multiple of "
                    f"{self.quantum}")
        return f"lengths must be multiples of {self.quantum} (the zoom levels)"

    def allowed(self, L):
        if L % self.quantum:
            return False
        return self.seq % L == 0 if self.mode == "split" else True

    def _floor(self, L):
        """Largest usable length <= L (linear ramp rounding)."""
        if self.mode == "split":
            ok = [d for d in self._divisors if d <= L]
            return ok[-1] if ok else None
        q = _lcm([self.step, self.quantum])
        return q * int(L // q)

    def length_at(self, frac):
        """Training length at budget fraction frac (the full --seq once the warm-up is over)."""
        if self.kind == "linear":
            start, f = self.stages[0]
            if frac >= f - 1e-12:
                return self.seq
            raw = start + (self.seq - start) * max(frac, 0.0) / f
            return max(start, self._floor(raw) or start)
        acc = 0.0
        for L, f in self.stages:
            if frac < acc + f - 1e-12:
                return L
            acc += f
        return self.seq

    def end(self):
        """Budget fraction at which training reaches the full --seq."""
        return self.stages[0][1] if self.kind == "linear" else sum(f for _, f in self.stages)

    def breakpoints(self):
        """[(budget fraction, length)]: where each length starts, ending with (end, seq)."""
        if self.kind == "steps":
            out, acc = [], 0.0
            for L, f in self.stages:
                out.append((acc, L))
                acc += f
            return out + [(acc, self.seq)]
        start, f = self.stages[0]
        if self.mode == "split":
            levels = [d for d in self._divisors if start < d < self.seq]
        else:
            q = _lcm([self.step, self.quantum])
            levels = range(q * (start // q + 1), self.seq, q)
        out = [(0.0, start)]    # each level starts where the raw ramp reaches it
        out += [((L - start) / (self.seq - start) * f, L) for L in levels]
        return out + [(f, self.seq)]

    def rows(self, batch, s):
        """Rows of s tokens per micro-batch of `batch` full windows (same tokens per step)."""
        if s == self.seq:
            return batch
        if self.mode == "split":
            return batch * (self.seq // s)
        return max(1, int(math.floor(batch * self.seq / s + 0.5)))

    def max_rows(self, batch):
        """Most rows one micro-batch reads (truncate mode reads that many stream windows)."""
        return max(self.rows(batch, L) for _, L in self.breakpoints())

    def next(self, stream, batch, s, k):
        """(x, y) int64 CPU tensors of rows(batch, s) rows of s tokens; y[:, i] = token i + k.
        stream: pretrain.ChunkStream (truncate mode reads rows windows of s + pad tokens)."""
        if self.mode == "split" or s == self.seq:
            chunk = stream.next(batch)
            seq = self.seq
            x, y = chunk[:, :seq], chunk[:, k:seq + k]
            if s == seq:
                return x, y
            return x.reshape(-1, s), y.reshape(-1, s)
        chunk = stream.next(self.rows(batch, s), length=s)
        return chunk[:, :s], chunk[:, k:s + k]

    def describe(self):
        return {"mode": self.mode, "kind": self.kind, "stages": [list(s) for s in self.stages],
                "step": self.step, "end_frac": self.end(),
                "breakpoints": [[round(f, 6), L] for f, L in self.breakpoints()]}

    @staticmethod
    def parse(spec, seq, ks=(1,)):
        """--seq_warmup spec -> SeqWarmup, or None when spec is empty / off."""
        spec = "" if spec is None else str(spec).strip()
        if spec.lower() in ("", "0", "off", "none"):
            return None
        mode = "truncate"
        head, _, rest = spec.partition(":")
        if head in MODES:
            mode, spec = head, rest
        head, _, rest = spec.partition(":")
        kind = "steps" if head == "steps" or ("," in spec and head != "linear") else "linear"
        if head in ("linear", "steps"):
            spec = rest
        try:
            if kind == "linear":
                parts = spec.split(":")
                if len(parts) not in (2, 3):
                    raise ValueError
                stages = [(int(parts[0]), float(parts[1]))]
                step = int(parts[2]) if len(parts) == 3 else DEFAULT_STEP
            else:
                stages, step = [], DEFAULT_STEP
                for part in spec.split(","):
                    L, colon, f = part.strip().partition(":")
                    if not colon:
                        raise ValueError
                    stages.append((int(L), float(f)))
        except ValueError:
            raise ValueError("expected [MODE:]START:FRAC[:STEP] or "
                             "[MODE:]steps:LEN:FRAC[,LEN:FRAC...] (e.g. 64:0.3)") from None
        return SeqWarmup(kind, stages, seq, ks, mode, step)


class Tally:
    """Per-length counters in the run log: log["seq_warmup_by_length"][length] =
    {steps, tokens, model_flops}."""

    def __init__(self, log):
        self.d = log.setdefault("seq_warmup_by_length", {})

    def add(self, s, tokens, flops):
        e = self.d.setdefault(str(s), {"steps": 0, "tokens": 0, "model_flops": 0.0})
        e["steps"] += 1
        e["tokens"] += tokens
        e["model_flops"] += flops
