"""Build data/raw/hiv.fasta from NCBI when the LANL HIV database is unreachable.

For each HIV-1 group M subtype (plus SIVcpz) this script has a short list of
well-known reference isolates, most of them from the LANL subtype reference
set. It asks NCBI for each candidate's title and length, keeps the first one per
subtype that is a whole-genome record (not "partial") of 8,500-10,500 bp,
downloads those as FASTA, and writes data/raw/hiv.fasta.

Nothing is assumed: the table it prints shows exactly what NCBI returned and
why each candidate was kept or skipped. Check it before using the file.

Usage::

    python scripts/fetch_hiv_ncbi.py --email your_netid@illinois.edu
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from linalign.io import Record, read_fasta, write_fasta  # noqa: E402

# subtype -> candidate accessions, in order of preference
CANDIDATES = {
    "A1": ["AF004885", "U51190"],
    "A2": ["AF286237", "AF286238"],
    "B": ["K03455"],                     # HXB2, the HIV-1 reference genome
    "C": ["U52953", "AF067155", "U46016"],
    "D": ["K03454", "U88824"],
    "F1": ["AF075703", "AF005494"],
    "F2": ["AJ249238", "AJ249237"],
    "G": ["AF084936", "AF061641"],
    "H": ["AF190127", "AF190128"],
    "J": ["AF082394", "AF082395"],
    "K": ["AJ249235", "AJ249239"],
    "CPZ": ["X52154", "AF447763", "AF103818"],
}
MIN_LEN, MAX_LEN = 8500, 10500


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--email", required=True)
    ap.add_argument("--out", default="data/raw/hiv.fasta")
    ap.add_argument("--include-near-complete", action="store_true",
                    help="also accept near-full-length proviral records (8,500-10,500 bp) whose "
                         "titles list genes instead of saying 'complete genome'")
    args = ap.parse_args(argv)

    from Bio import Entrez
    Entrez.email = args.email

    all_ids = [a for accs in CANDIDATES.values() for a in accs]
    with Entrez.esummary(db="nuccore", id=",".join(all_ids)) as h:
        summaries = Entrez.read(h)
    info = {}
    for s in summaries:
        acc = str(s["AccessionVersion"])
        info[acc.split(".")[0]] = (acc, int(s["Length"]), str(s["Title"]))
    time.sleep(0.4)

    chosen = {}
    near_kept: set = set()
    print(f"{'subtype':<8} {'accession':<12} {'length':>7}  decision  title")
    for subtype, accs in CANDIDATES.items():
        for a in accs:
            if a not in info:
                print(f"{subtype:<8} {a:<12} {'?':>7}  skip      (not returned by NCBI)")
                continue
            acc, length, title = info[a]
            t = title.lower()
            # older records word it differently ("complete proviral genome",
            # "genomic RNA"), so accept any genome record that is not partial
            ok_title = "genom" in t and "partial" not in t
            ok_len = MIN_LEN <= length <= MAX_LEN
            near = args.include_near_complete and ok_len and not ok_title
            take = (ok_title or near) and ok_len and subtype not in chosen
            if take:
                chosen[subtype] = acc
                near_kept.add(acc) if near else None
            why = ("KEEP-near" if acc in near_kept else "KEEP") if take else (
                "skip" if subtype in chosen else "skip*")
            print(f"{subtype:<8} {acc:<12} {length:>7}  {why:<9} {title[:70]}")
    print("(skip* = not a complete genome record, or length outside 8,500-10,500 bp;"
          " KEEP-near = near-full-length proviral record)")

    missing = [s for s in CANDIDATES if s not in chosen]
    if missing:
        print(f"\nno usable genome found for: {', '.join(missing)}")

    ids = list(chosen.values())
    with Entrez.efetch(db="nuccore", id=",".join(ids), rettype="fasta", retmode="text") as h:
        text = h.read()
    tmp = ROOT / "data" / "raw" / "_hiv_download.fasta"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(text, encoding="ascii", newline="\n")
    recs = {r.id: r for r in read_fasta(tmp)}
    tmp.unlink()

    out = []
    for subtype, acc in chosen.items():
        r = recs[acc]
        tag = f"{subtype}, near-complete" if acc in near_kept else subtype
        out.append(Record(r.id, f"{r.id} [{tag}] {r.description.split(' ', 1)[-1]}", r.seq))
    write_fasta(ROOT / args.out, out)
    print(f"\nwrote {args.out}: {len(out)} genomes, {len(out) * (len(out) - 1) // 2} pairs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
