"""Is the slowdown on long runs caused by the machine (heat / power limits) or
by the sequence length itself?

Times Myers-Miller in ONE process on a short pair, then a long pair, then the
short pair again, then the short pair after a cool-down pause. Prints speed in
million DP cells per second for each run.

* If the short pair gets slower after the long run and recovers after the
  pause, the machine is throttling (heat or power limits).
* If the short pair stays fast and only the long pair is slow, the slowdown
  comes from the length itself (e.g. memory caches).

Usage::

    python scripts/diag_speed.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from linalign import myers_miller  # noqa: E402
from linalign.io import read_fasta  # noqa: E402


def run(label, a, b, reps=1):
    rates = []
    for _ in range(reps):
        t0 = time.perf_counter()
        r = myers_miller(a, b)
        dt = time.perf_counter() - t0
        rates.append(r.cells / dt / 1e6)
    print(f"{label:<40} {dt:7.2f} s per run   {min(rates):5.0f}-{max(rates):5.0f} Mcells/s")


def main() -> int:
    hiv = read_fasta(ROOT / "data/raw/hiv.fasta")
    sar = read_fasta(ROOT / "data/raw/sarbecovirus.fasta")
    sa, sb = hiv[0].seq, hiv[1].seq
    la, lb = sar[0].seq, sar[1].seq
    myers_miller(sa[:2000], sb[:2000])  # compile / load kernels

    run("1. short pair (9 kb), 6 runs", sa, sb, 6)
    run("2. long pair (30 kb), 1 run", la, lb)
    run("3. short pair again, 6 runs", sa, sb, 6)
    run("4. long pair again, 1 run", la, lb)
    print("   pausing 60 s to let the CPU cool down ...")
    time.sleep(60)
    run("5. short pair after pause, 6 runs", sa, sb, 6)
    run("6. long pair, first 15 kb, 1 run", la[:15000], lb[:15000])
    run("7. long pair after pause, 1 run", la, lb)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
