"""Make controlled synthetic pairs from a REAL sequence.

Each pair is a window of the source sequence (default: the 73 kb human
beta-globin region) and a mutated copy of it with set substitution and indel
rates. Indel lengths are geometric with the given mean. Output files hold the
pairs as consecutive records (1&2, 3&4, ...), which is what
``bench/run_bench.py e1`` expects.

Examples
--------
Scaling sweep for E1 (20 pairs per length)::

    python scripts/make_synthetic.py scaling --lengths 1000 2000 4000 8000 16000 32000 64000 --pairs 20

Indel-length sweep (how wide must the band be?)::

    python scripts/make_synthetic.py indels --length 20000 --indel-means 2 8 32 128 --pairs 10
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from linalign.io import Record, read_fasta, write_fasta  # noqa: E402

BASES = "ACGT"


def geometric(rng: random.Random, mean: float) -> int:
    """Geometric length >= 1 with the given mean."""
    p = 1.0 / max(mean, 1.0)
    k = 1
    while rng.random() > p:
        k += 1
    return k


def mutate(seq: str, rng: random.Random, sub_rate: float, indel_rate: float,
           indel_mean: float) -> str:
    """Walk along seq; at each base substitute with prob sub_rate and start an
    indel (half insertions, half deletions) with prob indel_rate."""
    out = []
    i = 0
    n = len(seq)
    while i < n:
        r = rng.random()
        if r < indel_rate:
            k = geometric(rng, indel_mean)
            if rng.random() < 0.5:
                out.append("".join(rng.choice(BASES) for _ in range(k)))  # insertion
            else:
                i += k  # deletion
                continue
        c = seq[i]
        if rng.random() < sub_rate:
            c = rng.choice([x for x in BASES if x != c] or BASES)
        out.append(c)
        i += 1
    return "".join(out)


def window(source: str, length: int, rng: random.Random) -> str:
    if length > len(source):
        raise SystemExit(f"window length {length} exceeds source length {len(source)}")
    start = rng.randrange(len(source) - length + 1)
    return source[start:start + length]


def clean(seq: str) -> str:
    """Drop non-ACGT characters (N and other IUPAC codes, rare in these sources)."""
    return "".join(c for c in seq.upper() if c in BASES)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["scaling", "indels"])
    ap.add_argument("--source", default="data/raw/globin_human.fasta")
    ap.add_argument("--outdir", default="data/synthetic")
    ap.add_argument("--seed", type=int, default=466)
    ap.add_argument("--pairs", type=int, default=20)
    ap.add_argument("--sub-rate", type=float, default=0.03)
    ap.add_argument("--indel-rate", type=float, default=0.005)
    ap.add_argument("--indel-mean", type=float, default=3.0)
    ap.add_argument("--lengths", nargs="+", type=int,
                    default=[1000, 2000, 4000, 8000, 16000, 32000, 64000])
    ap.add_argument("--length", type=int, default=20000)
    ap.add_argument("--indel-means", nargs="+", type=float, default=[2, 8, 32, 128])
    args = ap.parse_args(argv)

    src_path = ROOT / args.source if not Path(args.source).is_absolute() else Path(args.source)
    source = clean(read_fasta(src_path)[0].seq)
    outdir = ROOT / args.outdir
    rng = random.Random(args.seed)

    if args.mode == "scaling":
        for L in args.lengths:
            recs = []
            for p in range(args.pairs):
                a = window(source, L, rng)
                b = mutate(a, rng, args.sub_rate, args.indel_rate, args.indel_mean)
                tag = f"len{L}_p{p + 1:02d}"
                recs.append(Record(f"{tag}_a", f"{tag}_a window of {src_path.name}", a))
                recs.append(Record(f"{tag}_b", f"{tag}_b mutated sub={args.sub_rate} "
                                   f"indel={args.indel_rate} mean={args.indel_mean}", b))
            path = outdir / f"scaling_{L}.fasta"
            write_fasta(path, recs)
            print(f"wrote {path} ({args.pairs} pairs)")
    else:
        for mean in args.indel_means:
            recs = []
            for p in range(args.pairs):
                a = window(source, args.length, rng)
                b = mutate(a, rng, args.sub_rate, args.indel_rate, mean)
                tag = f"indel{mean:g}_p{p + 1:02d}"
                recs.append(Record(f"{tag}_a", f"{tag}_a window of {src_path.name}", a))
                recs.append(Record(f"{tag}_b", f"{tag}_b mutated indel mean {mean:g}", b))
            path = outdir / f"indels_{mean:g}.fasta"
            write_fasta(path, recs)
            print(f"wrote {path} ({args.pairs} pairs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
