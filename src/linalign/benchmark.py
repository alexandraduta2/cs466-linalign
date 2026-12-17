"""Benchmark worker: runs ONE alignment job in a fresh process and prints JSON.

Run by ``bench/run_bench.py`` as ``python -m linalign.benchmark '<job json>'`` so
that every measurement starts from a clean interpreter (peak RSS is per process).

Measurements
------------
seconds         wall-clock time of each repeat (Numba compilation excluded by a
                warm-up call on a small input first)
traced_peak     peak bytes seen by tracemalloc during one extra, separate run.
                Every DP buffer is a NumPy array allocated from Python, so this
                tracks the algorithm's memory plus small Python overhead.
rss_baseline    process resident memory just before the timed runs
rss_peak        peak resident memory of the whole process (includes the
                interpreter, NumPy and Numba: tens of MB)
dp_bytes        analytical peak bytes held in DP buffers (from the aligner)
cells           DP cells computed
"""

from __future__ import annotations

import gc
import json
import os
import statistics
import sys
import time
import tracemalloc

from .api import LINEAR_METHODS, align, canonical
from .io import get_record
from .scoring import Scoring

FULL_METHODS = {"nw", "gotoh"}


def _rss_now() -> int | None:
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except ImportError:
        return None


def _rss_peak() -> int | None:
    try:
        import psutil
        info = psutil.Process().memory_info()
        if hasattr(info, "peak_wset"):          # Windows
            return int(info.peak_wset)
    except ImportError:
        pass
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak if sys.platform == "darwin" else peak * 1024)
    except ImportError:
        return None


def scoring_for(method: str, job: dict) -> Scoring:
    s = job.get("scoring") or {}
    if method in LINEAR_METHODS:
        return Scoring.linear(s.get("match", 2), s.get("mismatch", -1), s.get("gap", -2))
    return Scoring(s.get("match", 2), s.get("mismatch", -1),
                   s.get("gap_open", -5), s.get("gap_extend", -1))


def run_job(job: dict) -> dict:
    method = canonical(job["method"])
    sc = scoring_for(method, job)
    ra = get_record(job["fasta_a"], job.get("id_a"), job.get("index_a", 0))
    rb = get_record(job["fasta_b"], job.get("id_b"), job.get("index_b", 0))
    a, b = ra.seq, rb.seq
    m, n = len(a), len(b)
    out = dict(job, method=method, id_a=ra.id, id_b=rb.id, len_a=m, len_b=n, mn=m * n,
               status="ok", python=sys.version.split()[0], pid=os.getpid())
    w = job.get("w")
    w0 = job.get("w0", 32)
    cap = job.get("full_max_bytes", 4 << 30)
    kw = dict(method=method, scoring=sc, w=w, w0=w0, max_bytes=cap)

    # Full-matrix methods need (m+1)(n+1) bytes of back-pointers.
    if method in FULL_METHODS:
        need = (m + 1) * (n + 1)
        out["estimated_bytes"] = need
        if need > cap:
            out["status"] = "skipped_too_large"
            return out

    # Warm-up: compile (or load cached) Numba kernels on a small input.
    align(a[:200], b[:200], **kw)
    gc.collect()
    out["rss_baseline"] = _rss_now()

    times = []
    res = None
    try:
        for _ in range(max(1, int(job.get("repeats", 3)))):
            t0 = time.perf_counter()
            res = align(a, b, **kw)
            times.append(time.perf_counter() - t0)
            gc.collect()
        if job.get("traced", True):
            tracemalloc.start()
            align(a, b, **kw)
            out["traced_peak"] = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
    except MemoryError:
        out["status"] = "out_of_memory"
        return out

    out.update(
        seconds=statistics.median(times), seconds_min=min(times), seconds_all=times,
        rss_peak=_rss_peak(), score=res.score, cells=res.cells, dp_bytes=res.dp_bytes,
        aln_length=res.length, identity=res.identity, gap_bases=res.gap_bases,
        gap_runs=res.gap_runs,
        band_L=None if res.band is None else res.band[0],
        band_U=None if res.band is None else res.band[1],
        certified_optimal=res.certified_optimal, band_rounds=res.band_rounds,
        scoring=dict(match=sc.match, mismatch=sc.mismatch, gap_open=sc.gap_open,
                     gap_extend=sc.gap_extend),
    )
    return out


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m linalign.benchmark '<job json>'", file=sys.stderr)
        return 2
    job = json.loads(argv[0])
    try:
        out = run_job(job)
    except Exception as exc:  # report, don't crash the harness
        out = dict(job, status=f"error: {type(exc).__name__}: {exc}")
    print("RESULT " + json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
