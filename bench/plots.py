"""Make the report figures and summary tables from the benchmark CSV files.

    python bench/plots.py            # reads results/*.csv, writes figures/*.png and results/summary_*.csv

Each figure is skipped if its CSV is missing.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# Fixed categorical order (colour follows the method, never its rank) plus a
# marker per method so identity never relies on colour alone.
STYLE = {
    "nw":           ("#257de0", "o", "Needleman-Wunsch (full, linear)"),
    "gotoh":        ("#f47230", "s", "Gotoh (full, affine)"),
    "hirschberg":   ("#00b894", "^", "Hirschberg (linear space)"),
    "myers-miller": ("#f2a600", "D", "Myers-Miller (linear space)"),
    "banded":       ("#ee7fac", "v", "Banded Gotoh (auto)"),
    "banded-mm":    ("#008a17", "P", "Banded Myers-Miller (auto)"),
}
ORDER = list(STYLE)

# Readable names for the data sets on the x axis.
SET_LABELS = {
    "hiv": "HIV-1/SIV",
    "mito_rotated": "Primate mtDNA",
    "sarbecovirus": "Sarbecovirus",
    "globin_human_x_globin_mouse": "Human × mouse\nβ-globin",
}


def set_label(name: str) -> str:
    return SET_LABELS.get(name, name.replace("_", " "))
TEXT = "#333333"
GRID = "#e6e6e6"


def setup():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "font.size": 9,
        "axes.edgecolor": "#999999", "axes.labelcolor": TEXT, "xtick.color": TEXT,
        "ytick.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "legend.frameon": False, "lines.linewidth": 2,
    })


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def quartiles(vals):
    vals = sorted(v for v in vals if not math.isnan(v))
    if not vals:
        return math.nan, math.nan, math.nan
    if len(vals) < 2:
        return vals[0], vals[0], vals[0]
    q = statistics.quantiles(vals, n=4, method="inclusive")
    return q[0], statistics.median(vals), q[2]


def mb(x):
    return x / 1e6


def save(fig, name, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")


def write_summary(rows, keys, path: Path):
    """Median and IQR of time and memory per group, for report tables."""
    groups = defaultdict(list)
    for r in rows:
        if r["status"] == "ok":
            groups[tuple(r[k] for k in keys)].append(r)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(list(keys) + ["n", "median_len_a", "median_len_b", "seconds_q1", "seconds_median",
                                 "seconds_q3", "traced_mb_median", "dp_mb_median",
                                 "rss_peak_mb_median", "cells_median", "mcells_per_s_median"])
        for key in sorted(groups):
            g = groups[key]
            t = quartiles([num(r["seconds"]) for r in g])
            w.writerow(list(key) + [
                len(g),
                statistics.median(num(r["len_a"]) for r in g),
                statistics.median(num(r["len_b"]) for r in g),
                f"{t[0]:.4f}", f"{t[1]:.4f}", f"{t[2]:.4f}",
                f"{mb(statistics.median(num(r['traced_peak']) for r in g)):.3f}",
                f"{mb(statistics.median(num(r['dp_bytes']) for r in g)):.3f}",
                f"{mb(statistics.median(num(r['rss_peak']) for r in g)):.1f}",
                f"{statistics.median(num(r['cells']) for r in g):.0f}",
                f"{statistics.median(num(r['cells']) / num(r['seconds']) / 1e6 for r in g):.1f}",
            ])
    print(f"wrote {path.relative_to(ROOT)}")


def check_scores(rows, label):
    """Every exact method must report the same score for the same pair."""
    exact = {"gotoh", "myers-miller"}
    by_pair = defaultdict(set)
    for r in rows:
        if r["status"] == "ok" and r["method"] in exact:
            by_pair[(r["set"], r["id_a"], r["id_b"])].add(r["score"])
    bad = [k for k, v in by_pair.items() if len(v) > 1]
    if bad:
        print(f"WARNING {label}: Gotoh and Myers-Miller disagree on {len(bad)} pairs: {bad[:3]}")
    else:
        print(f"{label}: Gotoh and Myers-Miller agree on all {len(by_pair)} pairs they both ran")


# ----------------------------------------------------------------------------
# E1: scaling
# ----------------------------------------------------------------------------

def plot_e1(rows, outdir):
    ok = [r for r in rows if r["status"] == "ok"]
    if not ok:
        return
    check_scores(ok, "E1")
    for metric, ylabel, fname, xkey in [
        ("seconds", "Time per alignment (s, median and IQR)", "e1_time.png", "mn"),
        ("traced_peak", "Peak traced memory (MB, median and IQR)", "e1_memory.png", "len"),
    ]:
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        for meth in ORDER:
            pts = defaultdict(list)
            for r in ok:
                if r["method"] != meth:
                    continue
                L = int(num(r["len_a"]) + num(r["len_b"])) // 2
                L = int(round(L, -2))
                pts[L].append(r)
            if not pts:
                continue
            xs, med, lo, hi = [], [], [], []
            for L in sorted(pts):
                g = pts[L]
                x = statistics.median(num(r["mn"]) for r in g) if xkey == "mn" else L
                vals = [num(r[metric]) for r in g]
                if metric == "traced_peak":
                    vals = [mb(v) for v in vals]
                q1, q2, q3 = quartiles(vals)
                xs.append(x); med.append(q2); lo.append(q2 - q1); hi.append(q3 - q2)
            color, marker, label = STYLE[meth]
            ax.errorbar(xs, med, yerr=[lo, hi], color=color, marker=marker, markersize=5,
                        capsize=2, label=label)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("m × n (DP cells of the full matrix)" if xkey == "mn"
                      else "Sequence length (bp)")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=7.5, loc="upper left")
        save(fig, fname, outdir)
    write_summary(ok, ("method", "set"), ROOT / "results" / "summary_e1.csv")


# ----------------------------------------------------------------------------
# E2: real genome sets
# ----------------------------------------------------------------------------

def plot_e2(rows, outdir):
    ok = [r for r in rows if r["status"] == "ok"]
    if not ok:
        return
    check_scores(ok, "E2")
    sets = sorted({r["set"] for r in ok},
                  key=lambda s: statistics.median(num(r["len_a"]) for r in ok if r["set"] == s))
    methods = [m for m in ORDER if any(r["method"] == m for r in ok)]
    skipped = {(r["set"], r["method"]) for r in rows if r["status"].startswith("skipped")}
    for metric, ylabel, fname in [
        ("seconds", "Time per pair (s, log scale)", "e2_time.png"),
        ("traced_peak", "Peak traced memory (MB, log scale)", "e2_memory.png"),
    ]:
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        width = 0.8 / max(len(methods), 1)
        for k, meth in enumerate(methods):
            color, marker, label = STYLE[meth]
            for s_idx, s in enumerate(sets):
                vals = [num(r[metric]) for r in ok if r["set"] == s and r["method"] == meth]
                if metric == "traced_peak":
                    vals = [mb(v) for v in vals]
                x = s_idx - 0.4 + width * (k + 0.5)
                if not vals:
                    if (s, meth) in skipped:
                        ax.annotate("too\nlarge", (x, 0), xycoords=("data", "axes fraction"),
                                    ha="center", va="bottom", fontsize=6, color="#777777")
                    continue
                q1, q2, q3 = quartiles(vals)
                ax.errorbar([x], [q2], yerr=[[q2 - q1], [q3 - q2]], color=color, marker=marker,
                            markersize=6, capsize=2, linestyle="none",
                            label=label if s_idx == 0 else None)
        labels = []
        for s in sets:
            L = statistics.median(num(r["len_a"]) for r in ok if r["set"] == s)
            n_pairs = len({(r["id_a"], r["id_b"]) for r in ok if r["set"] == s})
            labels.append(f"{set_label(s)}\n~{L / 1000:.1f} kb, {n_pairs} pair{'s' if n_pairs != 1 else ''}")
        ax.set_xticks(range(len(sets)), labels)
        ax.set_yscale("log")
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
        ax.legend(fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
        save(fig, fname, outdir)
    write_summary(ok, ("set", "method"), ROOT / "results" / "summary_e2.csv")


# ----------------------------------------------------------------------------
# E3: band width
# ----------------------------------------------------------------------------

def plot_e3(rows, outdir):
    ok = [r for r in rows if r["status"] == "ok"]
    if not ok:
        return
    opt = {(r["id_a"], r["id_b"]): num(r["score"]) for r in ok if r["method"] == "myers-miller"}
    mm_time = {(r["id_a"], r["id_b"]): num(r["seconds"]) for r in ok if r["method"] == "myers-miller"}
    pairs = sorted(opt, key=lambda p: -max(num(r["identity"]) for r in ok
                                           if (r["id_a"], r["id_b"]) == p and r["method"] == "myers-miller"))
    palette = [v[0] for v in STYLE.values()] + ["#6a4ce2", "#ec4647"]
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]

    # Score lost vs band width (banded Gotoh rows; banded-MM gives identical scores).
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for k, p in enumerate(pairs[:8]):
        g = sorted((num(r["w"]), opt[p] - num(r["score"])) for r in ok
                   if r["method"] == "banded" and (r["id_a"], r["id_b"]) == p and r["w"])
        if not g:
            continue
        ident = [num(r["identity"]) for r in ok if r["method"] == "myers-miller"
                 and (r["id_a"], r["id_b"]) == p][0]
        xs, ys = zip(*g)
        ax.plot(xs, [max(y, 0.5) for y in ys], color=palette[k], marker=markers[k], markersize=5,
                label=f"{p[1]} ({100 * ident:.0f}% id.)")
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel("Band half-width w (diagonals each side)")
    ax.set_ylabel("Score below the optimum (0 drawn at 0.5)")
    ax.legend(fontsize=7.5, title=f"vs {pairs[0][0] if pairs else ''}", title_fontsize=7.5)
    save(fig, "e3_score_loss.png", outdir)

    # Time vs band width, median over pairs, with Myers-Miller as reference.
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for meth in ("banded", "banded-mm"):
        by_w = defaultdict(list)
        for r in ok:
            if r["method"] == meth and r["w"]:
                by_w[int(num(r["w"]))].append(num(r["seconds"]))
        if not by_w:
            continue
        ws = sorted(by_w)
        q = [quartiles(by_w[w]) for w in ws]
        color, marker, _ = STYLE[meth]
        ax.errorbar(ws, [x[1] for x in q], yerr=[[x[1] - x[0] for x in q], [x[2] - x[1] for x in q]],
                    color=color, marker=marker, markersize=5, capsize=2,
                    label={"banded": "Banded Gotoh, fixed w", "banded-mm": "Banded Myers-Miller, fixed w"}[meth])
    if mm_time:
        t = statistics.median(mm_time.values())
        ax.axhline(t, color=STYLE["myers-miller"][0], linestyle="--", linewidth=1.5,
                   label="Myers-Miller, full matrix width")
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel("Band half-width w (diagonals each side)")
    ax.set_ylabel("Time per pair (s, median and IQR)")
    ax.legend(fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    save(fig, "e3_time.png", outdir)

    # Table: smallest certified w per pair.
    path = ROOT / "results" / "summary_e3.csv"
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id_a", "id_b", "identity", "optimum", "smallest_w_exact", "smallest_w_certified"])
        for p in pairs:
            g = sorted((int(num(r["w"])), num(r["score"]), r["certified_optimal"]) for r in ok
                       if r["method"] == "banded" and (r["id_a"], r["id_b"]) == p and r["w"])
            exact = next((x[0] for x in g if x[1] == opt[p]), "")
            cert = next((x[0] for x in g if x[2] == "True"), "")
            ident = [num(r["identity"]) for r in ok if r["method"] == "myers-miller"
                     and (r["id_a"], r["id_b"]) == p][0]
            w.writerow([p[0], p[1], f"{ident:.4f}", int(opt[p]), exact, cert])
    print(f"wrote {path.relative_to(ROOT)}")


# ----------------------------------------------------------------------------
# E4: gap model
# ----------------------------------------------------------------------------

def plot_e4(rows, outdir):
    if not rows:
        return
    bins = [(0.2, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for key, meth, label, shift in [("sps_linear", "hirschberg", "Linear gaps (Hirschberg)", -0.12),
                                    ("sps_affine", "myers-miller", "Affine gaps (Myers-Miller)", 0.12)]:
        xs, med, lo, hi = [], [], [], []
        for k, (a, b) in enumerate(bins):
            vals = [num(r[key]) for r in rows if a <= num(r["ref_identity"]) < b]
            if not vals:
                continue
            q1, q2, q3 = quartiles(vals)
            xs.append(k + shift); med.append(q2); lo.append(q2 - q1); hi.append(q3 - q2)
        color, marker, _ = STYLE[meth]
        ax.errorbar(xs, med, yerr=[lo, hi], color=color, marker=marker, markersize=6, capsize=2,
                    linestyle="none", label=label)
    counts = [sum(a <= num(r["ref_identity"]) < b for r in rows) for a, b in bins]
    ax.set_xticks(range(len(bins)),
                  [f"{int(100 * a)}-{min(int(100 * b), 100)}%\nn={c}" for (a, b), c in zip(bins, counts)])
    ax.set_xlabel("Identity of the reference alignment")
    ax.set_ylabel("Sum-of-pairs score vs reference (median, IQR)")
    ax.set_ylim(0, 1.02)
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7.5, loc="lower right")
    save(fig, "e4_gap_model.png", outdir)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results")
    ap.add_argument("--outdir", default="figures")
    args = ap.parse_args(argv)
    setup()
    res = ROOT / args.results
    out = ROOT / args.outdir
    plot_e1(read(res / "e1_scaling.csv"), out)
    plot_e2(read(res / "e2_real.csv"), out)
    plot_e3(read(res / "e3_band.csv"), out)
    plot_e4(read(res / "e4_gap_model.csv"), out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
