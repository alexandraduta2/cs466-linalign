"""Build data/raw/hiv.fasta from a LANL subtype reference alignment.

The LANL file is an *alignment* (with '-' gaps) and holds several genomes per
subtype plus recombinant forms. This script keeps one complete genome per pure
HIV-1 subtype (A1, A2, B, C, D, F1, F2, G, H, J, K, ...) and per SIVcpz
lineage, removes the gaps, and makes sure HXB2 (K03455) is the subtype B
genome. All pairs of the result are aligned in E2, so the number of genomes
matters: 15 genomes give 105 pairs.

Usage::

    python scripts/prepare_hiv.py path\\to\\HIV1_REF_genome_DNA.fasta
    python scripts/prepare_hiv.py lanl.fasta --max 15 --min-length 8500
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from linalign.io import Record, read_fasta, strip_gaps, write_fasta  # noqa: E402

PURE_SUBTYPE = re.compile(r"^([A-K][0-9]?|CPZ)$", re.IGNORECASE)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lanl_fasta", help="LANL subtype reference alignment (FASTA)")
    ap.add_argument("--hxb2", default="data/raw/hiv_hxb2.fasta",
                    help="HXB2 FASTA from NCBI, used if the LANL file lacks it")
    ap.add_argument("--out", default="data/raw/hiv.fasta")
    ap.add_argument("--max", type=int, default=15, help="maximum number of genomes")
    ap.add_argument("--min-length", type=int, default=8500,
                    help="drop genomes shorter than this after removing gaps")
    args = ap.parse_args(argv)

    recs = read_fasta(args.lanl_fasta)
    print(f"read {len(recs)} records from {args.lanl_fasta}")
    chosen: dict[str, Record] = {}
    for r in recs:
        subtype = r.id.split(".")[0]
        if not PURE_SUBTYPE.match(subtype):
            continue  # recombinant forms (CRFs) and HIV-2/other SIV
        seq = strip_gaps(r.seq)
        if len(seq) < args.min_length or seq.count("N") > 0.01 * len(seq):
            continue
        key = subtype.upper()
        is_hxb2 = "HXB2" in r.id.upper() or "K03455" in r.id.upper()
        if key not in chosen or is_hxb2:
            chosen[key] = Record(r.id, r.description, seq)

    hxb2_in = any("HXB2" in r.id.upper() or "K03455" in r.id.upper() for r in chosen.values())
    if not hxb2_in and Path(ROOT / args.hxb2).exists():
        h = read_fasta(ROOT / args.hxb2)[0]
        chosen["B"] = Record(h.id, h.description, h.seq)
        print(f"using HXB2 from {args.hxb2} as the subtype B genome")

    order = sorted(chosen, key=lambda k: (k == "CPZ", k))
    out = [chosen[k] for k in order][: args.max]
    write_fasta(ROOT / args.out, out)
    print(f"wrote {args.out} with {len(out)} genomes ({len(out) * (len(out) - 1) // 2} pairs):")
    for r in out:
        print(f"  {r.id:<45} {len(r.seq):>6} bp")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
