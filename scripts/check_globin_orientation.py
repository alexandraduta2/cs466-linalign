"""Check that the mouse and human beta-globin clusters run in the same direction.

Global alignment assumes both sequences are on the same strand. This script
locally aligns the human HBB mRNA (from data/raw/demo_hbb.fasta) against each
cluster and its reverse complement, reports which strand matches best, and,
if the mouse cluster is reversed relative to the human one, writes a
reverse-complemented copy.

Usage::

    python scripts/check_globin_orientation.py
    python scripts/check_globin_orientation.py --mouse data/raw/globin_mouse.fasta --fix
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from linalign.io import Record, read_fasta, write_fasta  # noqa: E402

COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def revcomp(s: str) -> str:
    return s.translate(COMP)[::-1]


def strand_scores(aligner, probe: str, target: str) -> tuple[float, float]:
    return aligner.score(probe, target), aligner.score(probe, revcomp(target))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--human", default="data/raw/globin_human.fasta")
    ap.add_argument("--mouse", default="data/raw/globin_mouse.fasta")
    ap.add_argument("--probe", default="data/raw/demo_hbb.fasta",
                    help="FASTA whose first record is the human HBB mRNA")
    ap.add_argument("--fix", action="store_true",
                    help="overwrite the mouse file with its reverse complement if needed")
    args = ap.parse_args(argv)

    from Bio.Align import PairwiseAligner
    aligner = PairwiseAligner(mode="local", match_score=2, mismatch_score=-1,
                              open_gap_score=-6, extend_gap_score=-1)

    probe = read_fasta(ROOT / args.probe)[0].seq
    human = read_fasta(ROOT / args.human)[0]
    mouse_recs = read_fasta(ROOT / args.mouse)
    if len(mouse_recs) != 1:
        print(f"note: {args.mouse} has {len(mouse_recs)} records; using the first")
    mouse = mouse_recs[0]

    hf, hr = strand_scores(aligner, probe, human.seq)
    mf, mr = strand_scores(aligner, probe, mouse.seq)
    h_strand = "+" if hf >= hr else "-"
    m_strand = "+" if mf >= mr else "-"
    print(f"human cluster {human.id} ({len(human.seq)} bp): forward {hf:.0f}, reverse {hr:.0f} -> HBB on {h_strand}")
    print(f"mouse cluster {mouse.id} ({len(mouse.seq)} bp): forward {mf:.0f}, reverse {mr:.0f} -> Hbb on {m_strand}")

    if h_strand == m_strand:
        print("OK: both clusters run in the same direction. Nothing to change.")
        return 0
    print("The mouse cluster is reversed relative to the human cluster.")
    if args.fix:
        fixed = Record(mouse.id, mouse.description + " [reverse complement]", revcomp(mouse.seq))
        write_fasta(ROOT / args.mouse, [fixed])
        print(f"wrote the reverse complement to {args.mouse}")
    else:
        print("Run again with --fix to overwrite it with its reverse complement.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
