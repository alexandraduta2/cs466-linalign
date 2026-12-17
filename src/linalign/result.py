"""Alignment result object and helpers shared by all aligners."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .kernels import OP_DEL, OP_INS, OP_PAIR, rescore_ops
from .scoring import Scoring

GAP = ord("-")


def encode(seq) -> np.ndarray:
    """Encode a DNA/RNA/protein string (or bytes) as an upper-case uint8 array."""
    if isinstance(seq, np.ndarray):
        if seq.dtype != np.uint8:
            raise TypeError("encoded sequences must be uint8 arrays")
        return np.ascontiguousarray(seq)
    if isinstance(seq, str):
        seq = seq.encode("ascii")
    return np.frombuffer(bytes(seq).upper(), dtype=np.uint8).copy()


def decode(arr: np.ndarray) -> str:
    return arr.tobytes().decode("ascii")


class Stats:
    """Counts DP cells and tracks the peak bytes held in DP buffers at once."""

    def __init__(self) -> None:
        self.cells = 0
        self.cur_bytes = 0
        self.peak_bytes = 0

    def alloc(self, *arrays: np.ndarray) -> None:
        self.cur_bytes += sum(int(x.nbytes) for x in arrays)
        if self.cur_bytes > self.peak_bytes:
            self.peak_bytes = self.cur_bytes

    def free(self, *arrays: np.ndarray) -> None:
        self.cur_bytes -= sum(int(x.nbytes) for x in arrays)


def ops_to_strings(a: np.ndarray, b: np.ndarray, ops: np.ndarray) -> tuple[str, str]:
    """Turn forward-ordered ops into the two gapped strings."""
    out_a = np.full(ops.shape[0], GAP, dtype=np.uint8)
    out_b = np.full(ops.shape[0], GAP, dtype=np.uint8)
    out_a[ops != OP_INS] = a
    out_b[ops != OP_DEL] = b
    return decode(out_a), decode(out_b)


def rescore(a: np.ndarray, b: np.ndarray, ops: np.ndarray, sc: Scoring) -> int:
    """Independently score an alignment; raises if it does not consume a and b exactly."""
    score, i, j = rescore_ops(a, b, ops, sc.match, sc.mismatch, sc.gap_open, sc.gap_extend)
    if i != a.shape[0] or j != b.shape[0]:
        raise ValueError(f"alignment covers {i}/{a.shape[0]} and {j}/{b.shape[0]} residues")
    return int(score)


@dataclass
class AlignmentResult:
    """An optimal (or band-optimal) global alignment.

    Attributes
    ----------
    score : the DP optimum the algorithm computed.
    aligned_a, aligned_b : the two rows of the alignment, with '-' for gaps.
    ops : uint8 array of operations (0 pair, 1 deletion, 2 insertion).
    method : name of the algorithm used.
    cells : number of DP cells computed (a machine-independent work measure).
    dp_bytes : peak bytes held in DP buffers at one time (analytical memory).
    band : (L, U) diagonal band actually used, or None for unbanded methods.
    certified_optimal : for banded methods, True if the band score is proven to be
        the global optimum; None for exact methods.
    band_rounds : number of band-doubling rounds (banded auto mode).
    """

    score: int
    aligned_a: str
    aligned_b: str
    ops: np.ndarray = field(repr=False)
    method: str = ""
    cells: int = 0
    dp_bytes: int = 0
    band: tuple[int, int] | None = None
    certified_optimal: bool | None = None
    band_rounds: int = 0

    @property
    def length(self) -> int:
        return int(self.ops.shape[0])

    @property
    def matches(self) -> int:
        a = np.frombuffer(self.aligned_a.encode(), dtype=np.uint8)
        b = np.frombuffer(self.aligned_b.encode(), dtype=np.uint8)
        return int(np.sum((a == b) & (a != GAP)))

    @property
    def identity(self) -> float:
        return self.matches / self.length if self.length else 1.0

    @property
    def gap_bases(self) -> int:
        return int(np.sum(self.ops != OP_PAIR))

    @property
    def gap_runs(self) -> int:
        ops = self.ops
        if ops.shape[0] == 0:
            return 0
        is_gap = ops != OP_PAIR
        starts = is_gap.copy()
        starts[1:] &= ops[1:] != ops[:-1]
        return int(np.sum(starts))

    def summary(self) -> str:
        lines = [
            f"method      {self.method}",
            f"score       {self.score}",
            f"length      {self.length}",
            f"identity    {self.matches}/{self.length} ({100 * self.identity:.2f}%)",
            f"gaps        {self.gap_bases} bases in {self.gap_runs} runs",
            f"DP cells    {self.cells:,}",
            f"DP memory   {self.dp_bytes:,} bytes",
        ]
        if self.band is not None:
            cert = {True: "yes", False: "no", None: "n/a"}[self.certified_optimal]
            lines.append(f"band        diagonals {self.band[0]}..{self.band[1]}"
                         f" (rounds: {self.band_rounds}, certified optimal: {cert})")
        return "\n".join(lines)

    def pretty(self, width: int = 60, name_a: str = "a", name_b: str = "b") -> str:
        """Blocked, human-readable alignment with a match line."""
        out = []
        pad = max(len(name_a), len(name_b), 1)
        ia = ib = 0
        A, B = self.aligned_a, self.aligned_b
        for start in range(0, len(A), width):
            ca, cb = A[start:start + width], B[start:start + width]
            mid = "".join("|" if x == y and x != "-" else (" " if "-" in (x, y) else ".")
                          for x, y in zip(ca, cb))
            na = sum(c != "-" for c in ca)
            nb = sum(c != "-" for c in cb)
            out.append(f"{name_a:<{pad}} {ia + 1:>8} {ca} {ia + na}")
            out.append(f"{'':<{pad}} {'':>8} {mid}")
            out.append(f"{name_b:<{pad}} {ib + 1:>8} {cb} {ib + nb}")
            out.append("")
            ia += na
            ib += nb
        return "\n".join(out)


def finish(method: str, a: np.ndarray, b: np.ndarray, ops: np.ndarray, score: int,
           stats: Stats, **extra) -> AlignmentResult:
    sa, sb = ops_to_strings(a, b, ops)
    return AlignmentResult(score=int(score), aligned_a=sa, aligned_b=sb, ops=ops,
                           method=method, cells=int(stats.cells),
                           dp_bytes=int(stats.peak_bytes), **extra)


def trivial_ops(m: int, n: int) -> np.ndarray:
    """Alignment of a sequence against an empty one."""
    if m and n:
        raise ValueError("trivial_ops needs one empty sequence")
    return np.full(m + n, OP_DEL if m else OP_INS, dtype=np.uint8)


def swap_ops(ops: np.ndarray) -> np.ndarray:
    """Exchange the roles of the two sequences (deletion <-> insertion)."""
    out = ops.copy()
    out[ops == OP_DEL] = OP_INS
    out[ops == OP_INS] = OP_DEL
    return out
