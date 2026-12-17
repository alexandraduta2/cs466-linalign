"""Download every NCBI sequence listed in data/accessions.tsv and rebuild the
processed files.

* Rows are grouped by their ``fasta_file`` column. A file under ``data/raw/``
  is written exactly as NCBI returns it.
* A file under ``data/processed/`` is built from ``data/raw/<set>.fasta``:
  each record is rotated left by its ``rotation_bp`` value (circular
  mitochondrial genomes, so all of them start at tRNA-Phe).

Existing files are kept unless --force is given. Sequences that do not come
from NCBI (the mouse globin cluster from the Penn State server, the LANL HIV
reference set, BRAliBase) are downloaded by hand; see the README.

Usage::

    python scripts/fetch_data.py --email your_netid@illinois.edu
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from linalign.io import Record, read_fasta, write_fasta  # noqa: E402


def efetch_fasta(accessions: list[str], email: str, api_key: str | None) -> str:
    from Bio import Entrez
    Entrez.email = email
    if api_key:
        Entrez.api_key = api_key
    with Entrez.efetch(db="nuccore", id=",".join(accessions), rettype="fasta",
                       retmode="text") as h:
        text = h.read()
    time.sleep(0.4)  # stay under NCBI's 3 requests/second
    return text


def rotate(rec: Record, k: int) -> Record:
    if k == 0:
        return rec
    seq = rec.seq[k:] + rec.seq[:k]
    return Record(rec.id, f"{rec.description} [rotated by {k} to start at tRNA-Phe]", seq)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--email", required=True, help="your email (NCBI requires one)")
    ap.add_argument("--api-key", default=None, help="optional NCBI API key")
    ap.add_argument("--table", default="data/accessions.tsv")
    ap.add_argument("--force", action="store_true", help="re-download existing files")
    args = ap.parse_args(argv)

    rows = list(csv.DictReader(open(ROOT / args.table, newline=""), delimiter="\t"))
    groups = defaultdict(list)
    for r in rows:
        groups[r["fasta_file"]].append(r)

    for target, members in groups.items():
        target_path = ROOT / target
        processed = Path(target).parts[:2] == ("data", "processed")
        raw_path = ROOT / "data" / "raw" / f"{members[0]['set']}.fasta" if processed else target_path

        if args.force or not raw_path.exists():
            accs = [r["accession"] for r in members]
            print(f"downloading {len(accs)} records -> {raw_path.relative_to(ROOT)}")
            text = efetch_fasta(accs, args.email, args.api_key)
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_text(text, encoding="ascii", newline="\n")
        else:
            print(f"keeping {raw_path.relative_to(ROOT)}")

        recs = read_fasta(raw_path)
        by_acc = {r.id: r for r in recs}
        for r in members:
            rec = by_acc.get(r["accession"])
            if rec is None:
                print(f"  WARNING: {r['accession']} missing from {raw_path.name}")
            elif str(len(rec.seq)) != r["length_bp"]:
                print(f"  WARNING: {r['accession']} has {len(rec.seq)} bp, table says {r['length_bp']}")

        if processed and (args.force or not target_path.exists()):
            out = []
            for r in members:
                rec = by_acc[r["accession"]]
                out.append(rotate(rec, int(r.get("rotation_bp") or 0)))
            write_fasta(target_path, out)
            print(f"wrote {target}")
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
