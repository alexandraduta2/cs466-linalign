"""Minimal FASTA reading/writing (no dependencies)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class Record:
    id: str
    description: str
    seq: str


def read_fasta(path) -> list[Record]:
    """Read all records of a FASTA file. Gap characters and whitespace are kept
    out of plain sequences only if they are whitespace; use ``strip_gaps`` for
    aligned FASTA."""
    records: list[Record] = []
    header = None
    chunks: list[str] = []
    with open(path, "r", encoding="ascii", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith(";"):
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append(_make(header, chunks))
                header = line[1:].strip()
                chunks = []
            else:
                if header is None:
                    raise ValueError(f"{path}: sequence data before the first '>' header")
                chunks.append("".join(line.split()))
    if header is not None:
        records.append(_make(header, chunks))
    return records


def _make(header: str, chunks: list[str]) -> Record:
    rid = header.split()[0] if header else ""
    return Record(id=rid, description=header, seq="".join(chunks).upper())


def strip_gaps(seq: str) -> str:
    return seq.replace("-", "").replace(".", "").replace("~", "")


def get_record(path, rid: str | None = None, index: int = 0) -> Record:
    """Pick one record by id (exact, or unique prefix such as 'NC_045512') or index."""
    recs = read_fasta(path)
    if not recs:
        raise ValueError(f"{path}: no FASTA records")
    if rid is None:
        if index >= len(recs):
            raise ValueError(f"{path}: has {len(recs)} records, asked for #{index + 1}")
        return recs[index]
    exact = [r for r in recs if r.id == rid]
    if exact:
        return exact[0]
    pref = [r for r in recs if r.id.split(".")[0] == rid.split(".")[0]]
    if len(pref) == 1:
        return pref[0]
    ids = ", ".join(r.id for r in recs)
    raise ValueError(f"{path}: no unique record {rid!r} (have: {ids})")


def write_fasta(path, records, width: int = 70) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="ascii", newline="\n") as fh:
        for r in records:
            fh.write(f">{r.description or r.id}\n")
            for k in range(0, len(r.seq), width):
                fh.write(r.seq[k:k + width] + "\n")
