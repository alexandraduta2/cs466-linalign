"""E4: do affine gaps reproduce curated alignments better than linear gaps?

Reads reference pairwise alignments (aligned FASTA, gaps written as '-' or '.'),
for example BRAliBase 2.1's k2 set, re-aligns each pair with

* Hirschberg (linear gaps), and
* Myers-Miller (affine gaps),

and scores each result against the reference with the sum-of-pairs score (SPS):
the fraction of residue pairs aligned in the reference that the method also
aligns. Writes one CSV row per pair.

Usage::

    python bench/gap_model.py path/to/k2 --out results/e4_gap_model.csv

Every file found under the given paths (recursively) with a FASTA-like
extension is read; files with more than two records contribute all their pairs.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from linalign import Scoring, hirschberg, myers_miller  # noqa: E402
from linalign.io import read_fasta  # noqa: E402

EXTS = {".fa", ".fasta", ".fas", ".fna", ".afa", ".aln", ".mfa"}
GAPS = set("-.~")


def aligned_pairs(row_a: str, row_b: str) -> set[tuple[int, int]]:
    """Residue index pairs (i, j) placed in the same column."""
    out = set()
    i = j = 0
    for x, y in zip(row_a, row_b):
        ga, gb = x in GAPS, y in GAPS
        if not ga and not gb:
            out.add((i, j))
        if not ga:
            i += 1
        if not gb:
            j += 1
    return out


def ref_identity(row_a: str, row_b: str) -> float:
    """Identical columns / columns where both rows have a residue."""
    both = [(x, y) for x, y in zip(row_a, row_b) if x not in GAPS and y not in GAPS]
    return sum(x == y for x, y in both) / len(both) if both else 0.0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="files or directories with reference alignments")
    ap.add_argument("--out", default="results/e4_gap_model.csv")
    ap.add_argument("--max-files", type=int, default=None)
    ap.add_argument("--match", type=int, default=2)
    ap.add_argument("--mismatch", type=int, default=-1)
    ap.add_argument("--linear-gap", type=int, default=-2)
    ap.add_argument("--gap-open", type=int, default=-5)
    ap.add_argument("--gap-extend", type=int, default=-1)
    args = ap.parse_args(argv)

    lin = Scoring.linear(args.match, args.mismatch, args.linear_gap)
    aff = Scoring(args.match, args.mismatch, args.gap_open, args.gap_extend)

    files = []
    for p in map(Path, args.paths):
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.suffix.lower() in EXTS)
        else:
            files.append(p)
    if args.max_files:
        files = files[:args.max_files]
    if not files:
        raise SystemExit("no alignment files found")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_rows = skipped = 0
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "id_a", "id_b", "len_a", "len_b", "ref_identity", "ref_pairs",
                    "sps_linear", "sps_affine", "score_linear", "score_affine"])
        for f in files:
            try:
                recs = read_fasta(f)
            except Exception:
                skipped += 1
                continue
            if len(recs) < 2 or len({len(r.seq) for r in recs}) != 1:
                skipped += 1  # not an alignment (rows must have equal length)
                continue
            for ra, rb in itertools.combinations(recs, 2):
                ref = aligned_pairs(ra.seq, rb.seq)
                if not ref:
                    continue
                a = "".join(c for c in ra.seq if c not in GAPS)
                b = "".join(c for c in rb.seq if c not in GAPS)
                rl = hirschberg(a, b, lin)
                rf = myers_miller(a, b, aff)
                sps_l = len(ref & aligned_pairs(rl.aligned_a, rl.aligned_b)) / len(ref)
                sps_a = len(ref & aligned_pairs(rf.aligned_a, rf.aligned_b)) / len(ref)
                w.writerow([str(f), ra.id, rb.id, len(a), len(b),
                            f"{ref_identity(ra.seq, rb.seq):.4f}", len(ref),
                            f"{sps_l:.4f}", f"{sps_a:.4f}", rl.score, rf.score])
                n_rows += 1
    print(f"wrote {out}: {n_rows} pairs from {len(files)} files ({skipped} files skipped)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
