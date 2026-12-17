"""Command-line interface: ``linalign align`` and ``linalign methods``."""

from __future__ import annotations

import argparse
import json
import sys
import time

from .api import LINEAR_METHODS, METHODS, align, canonical
from .io import get_record
from .scoring import Scoring


def _pick(path: str, rid: str | None, index: int):
    return get_record(path, rid=rid, index=index)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="linalign",
        description="Exact global alignment of two DNA sequences in linear memory.")
    sub = p.add_subparsers(dest="command", required=True)

    a = sub.add_parser("align", help="align two sequences from FASTA files",
                       formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    a.add_argument("fasta_a", help="FASTA file with the first sequence")
    a.add_argument("fasta_b", nargs="?", default=None,
                   help="FASTA file with the second sequence "
                        "(omit to take records 1 and 2 of fasta_a)")
    a.add_argument("--id-a", default=None, help="record id to use from fasta_a")
    a.add_argument("--id-b", default=None, help="record id to use from fasta_b")
    a.add_argument("-m", "--method", default="myers-miller",
                   help=f"one of: {', '.join(METHODS)}")
    a.add_argument("--match", type=int, default=2)
    a.add_argument("--mismatch", type=int, default=-1)
    a.add_argument("--gap-open", type=int, default=None,
                   help="score added once per gap (default -5 affine, 0 linear)")
    a.add_argument("--gap-extend", type=int, default=None,
                   help="score per gap base (default -1 affine, -2 linear)")
    a.add_argument("-w", "--band", type=int, default=None,
                   help="band half-width for banded methods (default: auto doubling)")
    a.add_argument("--w0", type=int, default=32, help="starting half-width for auto banding")
    a.add_argument("--width", type=int, default=60, help="alignment line width")
    a.add_argument("--format", choices=["pretty", "fasta", "summary", "json"], default="pretty")
    a.add_argument("-o", "--out", default=None, help="write the alignment to this file")

    sub.add_parser("methods", help="list available methods")
    return p


def cmd_align(args) -> int:
    method = canonical(args.method)
    linear = method in LINEAR_METHODS
    gap_open = args.gap_open if args.gap_open is not None else (0 if linear else -5)
    gap_extend = args.gap_extend if args.gap_extend is not None else (-2 if linear else -1)
    if linear and gap_open != 0:
        print(f"error: {method} uses linear gaps; pass --gap-open 0", file=sys.stderr)
        return 2
    sc = Scoring(args.match, args.mismatch, gap_open, gap_extend)

    if args.fasta_b is None:
        ra = _pick(args.fasta_a, args.id_a, 0)
        rb = _pick(args.fasta_a, args.id_b, 1)
    else:
        ra = _pick(args.fasta_a, args.id_a, 0)
        rb = _pick(args.fasta_b, args.id_b, 0)

    t0 = time.perf_counter()
    res = align(ra.seq, rb.seq, method=method, scoring=sc, w=args.band, w0=args.w0)
    elapsed = time.perf_counter() - t0

    header = (f"# {ra.id} ({len(ra.seq)} bp) vs {rb.id} ({len(rb.seq)} bp)\n"
              f"# scoring: match {sc.match}, mismatch {sc.mismatch}, "
              f"gap open {sc.gap_open}, gap extend {sc.gap_extend} "
              f"(a gap of length k scores open + k*extend)\n")
    if args.format == "json":
        text = json.dumps({
            "a": ra.id, "b": rb.id, "len_a": len(ra.seq), "len_b": len(rb.seq),
            "method": res.method, "score": res.score, "length": res.length,
            "identity": res.identity, "gap_bases": res.gap_bases, "gap_runs": res.gap_runs,
            "cells": res.cells, "dp_bytes": res.dp_bytes, "seconds": elapsed,
            "band": res.band, "certified_optimal": res.certified_optimal,
            "aligned_a": res.aligned_a, "aligned_b": res.aligned_b}) + "\n"
    elif args.format == "fasta":
        text = f">{ra.description}\n{res.aligned_a}\n>{rb.description}\n{res.aligned_b}\n"
    else:
        text = header + res.summary() + f"\ntime        {elapsed:.3f} s\n"
        if args.format == "pretty":
            text += "\n" + res.pretty(args.width, ra.id, rb.id)
    if args.out:
        with open(args.out, "w", encoding="ascii", newline="\n") as fh:
            fh.write(text)
        print(f"wrote {args.out}  (score {res.score}, {elapsed:.2f} s)")
    else:
        sys.stdout.write(text)
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "methods":
        for name, (fn, linear, banded) in METHODS.items():
            kind = "linear gaps" if linear else "affine gaps"
            extra = ", banded" if banded else ""
            doc = (fn.__doc__ or "").strip().splitlines()[0]
            print(f"{name:<13} {kind}{extra}: {doc}")
        return 0
    try:
        return cmd_align(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
