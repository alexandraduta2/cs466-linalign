"""Benchmark harness: runs every (method, pair) job in its own process and
appends one row per job to a CSV file.

Presets for the four experiments of the project plus a free-form mode::

    python bench/run_bench.py e1   # scaling on synthetic pairs (data/synthetic/scaling_*.fasta)
    python bench/run_bench.py e2   # real genome sets, all pairs within each set
    python bench/run_bench.py e3   # band width study on sarbecovirus (and globin) pairs
    python bench/run_bench.py run --all-pairs data/raw/sarbecovirus.fasta -m myers-miller gotoh

E4 (gap model accuracy) has its own script: bench/gap_model.py.

Re-running with the same --out file skips jobs that are already in it, so an
interrupted run can simply be started again.
"""

from __future__ import annotations

import argparse
import csv
import glob
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from linalign.io import read_fasta  # noqa: E402

COLUMNS = [
    "experiment", "set", "method", "w", "id_a", "id_b", "len_a", "len_b", "mn", "status",
    "score", "seconds", "seconds_min", "cells", "dp_bytes", "traced_peak", "rss_baseline",
    "rss_peak", "aln_length", "identity", "gap_bases", "gap_runs", "band_L", "band_U",
    "certified_optimal", "band_rounds", "repeats", "match", "mismatch", "gap_open",
    "gap_extend", "estimated_bytes", "fasta_a", "fasta_b", "python", "machine",
]

ALL_METHODS = ["nw", "gotoh", "hirschberg", "myers-miller", "banded", "banded-mm"]


# ----------------------------------------------------------------------------
# Pair sources
# ----------------------------------------------------------------------------

def pairs_all(path: str, max_pairs: int | None = None):
    recs = read_fasta(path)
    out = []
    for i, j in itertools.combinations(range(len(recs)), 2):
        out.append(dict(set=Path(path).stem, fasta_a=path, id_a=recs[i].id, index_a=i,
                        fasta_b=path, id_b=recs[j].id, index_b=j))
    return out[:max_pairs] if max_pairs else out


def pairs_consecutive(path: str, max_pairs: int | None = None):
    recs = read_fasta(path)
    out = []
    for k in range(0, len(recs) - 1, 2):
        out.append(dict(set=Path(path).stem, fasta_a=path, id_a=recs[k].id, index_a=k,
                        fasta_b=path, id_b=recs[k + 1].id, index_b=k + 1))
    return out[:max_pairs] if max_pairs else out


def pairs_cross(path_a: str, path_b: str, max_pairs: int | None = None):
    ra, rb = read_fasta(path_a), read_fasta(path_b)
    out = []
    for i, x in enumerate(ra):
        for j, y in enumerate(rb):
            out.append(dict(set=f"{Path(path_a).stem}_x_{Path(path_b).stem}",
                            fasta_a=path_a, id_a=x.id, index_a=i,
                            fasta_b=path_b, id_b=y.id, index_b=j))
    return out[:max_pairs] if max_pairs else out


def pairs_with_reference(path: str, ref_id: str):
    """One fixed record against every other record of the file."""
    recs = read_fasta(path)
    ref = [k for k, r in enumerate(recs) if r.id.split(".")[0] == ref_id.split(".")[0]]
    if not ref:
        raise SystemExit(f"{path}: no record {ref_id}")
    i = ref[0]
    return [dict(set=Path(path).stem, fasta_a=path, id_a=recs[i].id, index_a=i,
                 fasta_b=path, id_b=r.id, index_b=j)
            for j, r in enumerate(recs) if j != i]


# ----------------------------------------------------------------------------
# Running jobs
# ----------------------------------------------------------------------------

def parse_method(spec: str):
    """'banded' -> ('banded', None);  'banded:w=64' -> ('banded', 64)."""
    if ":" in spec:
        name, opt = spec.split(":", 1)
        key, val = opt.split("=")
        if key != "w":
            raise SystemExit(f"unknown method option {opt!r}")
        return name, int(val)
    return spec, None


def job_key(job) -> tuple:
    w = job.get("w")
    return (job["experiment"], job["set"], job["method"], "" if w is None else str(w),
            job["id_a"], job["id_b"])


def done_keys(out: Path) -> set:
    if not out.exists():
        return set()
    with open(out, newline="") as fh:
        return {(r["experiment"], r["set"], r["method"], r["w"], r["id_a"], r["id_b"])
                for r in csv.DictReader(fh)}


def machine_tag() -> str:
    import platform
    return f"{platform.system()} {platform.machine()} {platform.processor() or ''}".strip()


def run_jobs(jobs: list[dict], out: Path, timeout: int) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    done = done_keys(out)
    todo = [j for j in jobs if job_key(j) not in done]
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} already in {out}, running {len(todo)}")
    new_file = not out.exists()
    machine = machine_tag()
    with open(out, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        for k, job in enumerate(todo, 1):
            t0 = time.time()
            label = (f"[{k}/{len(todo)}] {job['method']}"
                     f"{'' if job.get('w') is None else ':w=' + str(job['w'])} "
                     f"{job['id_a']} vs {job['id_b']}")
            print(label, end=" ... ", flush=True)
            env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
            try:
                proc = subprocess.run([sys.executable, "-m", "linalign.benchmark", json.dumps(job)],
                                      capture_output=True, text=True, timeout=timeout, env=env)
                lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
                if lines:
                    row = json.loads(lines[-1][len("RESULT "):])
                else:
                    err = (proc.stderr.strip().splitlines() or ["no output"])[-1]
                    row = dict(job, status=f"crashed (exit {proc.returncode}): {err}"[:300])
            except subprocess.TimeoutExpired:
                row = dict(job, status=f"timeout_{timeout}s")
            sc = row.pop("scoring", None) or {}
            row.update(sc)
            row["machine"] = machine
            writer.writerow(row)
            fh.flush()
            status = row.get("status")
            if status == "ok":
                print(f"score {row['score']}  {row['seconds']:.2f}s  "
                      f"traced {row.get('traced_peak', 0) / 1e6:.1f} MB  "
                      f"(wall {time.time() - t0:.0f}s)")
            else:
                print(status)


def make_jobs(pairs, methods, experiment, args) -> list[dict]:
    jobs = []
    for p in pairs:
        for spec in methods:
            name, w = parse_method(spec)
            job = dict(p, experiment=experiment, method=name, w=w, w0=args.w0,
                       repeats=args.repeats, full_max_bytes=int(args.full_max_gb * (1 << 30)),
                       traced=not args.no_traced)
            if args.scoring:
                job["scoring"] = args.scoring
            jobs.append(job)
    return jobs


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def add_common(p: argparse.ArgumentParser, default_out: str):
    p.add_argument("--out", default=default_out, help="CSV file to append results to")
    p.add_argument("--repeats", type=int, default=3, help="timed runs per job (median reported)")
    p.add_argument("--full-max-gb", type=float, default=4.0,
                   help="skip full-matrix methods whose back-pointer matrix would exceed this")
    p.add_argument("--timeout", type=int, default=3600, help="seconds per job")
    p.add_argument("--w0", type=int, default=32, help="starting half-width for auto banding")
    p.add_argument("--max-pairs", type=int, default=None, help="limit pairs per set (for a quick run)")
    p.add_argument("--no-traced", action="store_true", help="skip the extra tracemalloc run")
    p.add_argument("--scoring", type=json.loads, default=None,
                   help='JSON overrides, e.g. \'{"gap_open": -10}\'')


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    e1 = sub.add_parser("e1", help="scaling: synthetic pairs of increasing length")
    add_common(e1, "results/e1_scaling.csv")
    e1.add_argument("--files", nargs="+", default=None,
                    help="paired FASTA files (default: data/synthetic/scaling_*.fasta)")
    e1.add_argument("-m", "--methods", nargs="+", default=ALL_METHODS)

    e2 = sub.add_parser("e2", help="real genome sets: all pairs within each set")
    add_common(e2, "results/e2_real.csv")
    e2.add_argument("--sets", nargs="+", default=[
        "data/raw/sarbecovirus.fasta", "data/processed/mito_rotated.fasta",
        "data/raw/hiv.fasta"], help="FASTA files; all pairs inside each file are aligned")
    e2.add_argument("--cross", nargs=2, action="append", default=None, metavar=("A", "B"),
                    help="also align every record of A with every record of B "
                         "(default: globin_human x globin_mouse if both exist)")
    e2.add_argument("-m", "--methods", nargs="+", default=ALL_METHODS)

    e3 = sub.add_parser("e3", help="band width: score loss and time vs band half-width")
    add_common(e3, "results/e3_band.csv")
    e3.add_argument("--fasta", default="data/raw/sarbecovirus.fasta")
    e3.add_argument("--ref", default="NC_045512", help="reference record aligned against all others")
    e3.add_argument("--cross", nargs=2, action="append", default=None, metavar=("A", "B"))
    e3.add_argument("--widths", nargs="+", type=int,
                    default=[16, 32, 64, 128, 256, 512, 1024, 2048, 4096])
    e3.add_argument("--kinds", nargs="+", default=["banded", "banded-mm"])

    run = sub.add_parser("run", help="free-form: choose pair sources and methods")
    add_common(run, "results/custom.csv")
    run.add_argument("--experiment", default="custom")
    run.add_argument("--all-pairs", nargs="+", default=[], help="all pairs within each file")
    run.add_argument("--paired", nargs="+", default=[], help="records 1&2, 3&4, ... are pairs")
    run.add_argument("--cross", nargs=2, action="append", default=[], metavar=("A", "B"))
    run.add_argument("-m", "--methods", nargs="+", required=True,
                     help="method names; banded ones accept ':w=<half-width>'")

    args = ap.parse_args(argv)
    os.chdir(ROOT)

    if args.cmd == "e1":
        files = args.files or sorted(glob.glob("data/synthetic/scaling_*.fasta"),
                                     key=lambda f: int("".join(c for c in Path(f).stem if c.isdigit()) or 0))
        if not files:
            raise SystemExit("no data/synthetic/scaling_*.fasta files; run scripts/make_synthetic.py first")
        pairs = [p for f in files for p in pairs_consecutive(f, args.max_pairs)]
        jobs = make_jobs(pairs, args.methods, "e1", args)

    elif args.cmd == "e2":
        pairs = []
        for f in args.sets:
            if not Path(f).exists():
                print(f"skipping {f} (not found)")
                continue
            if len(read_fasta(f)) < 2:
                print(f"skipping {f} (fewer than 2 records)")
                continue
            pairs += pairs_all(f, args.max_pairs)
        cross = args.cross
        if cross is None:
            default = ("data/raw/globin_human.fasta", "data/raw/globin_mouse.fasta")
            cross = [default] if all(Path(x).exists() for x in default) else []
        for a, b in cross:
            pairs += pairs_cross(a, b, args.max_pairs)
        jobs = make_jobs(pairs, args.methods, "e2", args)

    elif args.cmd == "e3":
        pairs = pairs_with_reference(args.fasta, args.ref)
        if args.max_pairs:
            pairs = pairs[:args.max_pairs]
        cross = args.cross
        if cross is None:
            default = ("data/raw/globin_human.fasta", "data/raw/globin_mouse.fasta")
            cross = [default] if all(Path(x).exists() for x in default) else []
        for a, b in cross:
            pairs += pairs_cross(a, b)
        methods = ["myers-miller"] + [f"{k}:w={w}" for k in args.kinds for w in args.widths]
        jobs = make_jobs(pairs, methods, "e3", args)

    else:
        pairs = []
        for f in args.all_pairs:
            pairs += pairs_all(f, args.max_pairs)
        for f in args.paired:
            pairs += pairs_consecutive(f, args.max_pairs)
        for a, b in args.cross:
            pairs += pairs_cross(a, b, args.max_pairs)
        jobs = make_jobs(pairs, args.methods, args.experiment, args)

    run_jobs(jobs, Path(args.out), args.timeout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
