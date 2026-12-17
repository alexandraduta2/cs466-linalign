# linalign

Exact global alignment of long DNA sequences in linear memory.

linalign implements six global aligners behind one interface and a benchmark
suite that measures their accuracy, running time and memory on real genomes
from 9 kb to 73 kb.

| Method (`-m`) | Algorithm | Gaps | Time | DP memory |
| --- | --- | --- | --- | --- |
| `nw` | Needleman–Wunsch, full matrix | linear | O(mn) | O(mn) |
| `gotoh` | Gotoh, full matrix | affine | O(mn) | O(mn) |
| `hirschberg` | Hirschberg (1975) | linear | O(mn), ~2× NW | O(min(m, n)) |
| `myers-miller` | Myers & Miller (1988) | affine | O(mn), ~2× Gotoh | O(min(m, n)) |
| `banded` | Banded Gotoh with band doubling | affine | O(n·w) per round | O(n·w) |
| `banded-mm` | Banded Myers–Miller (linear-space banding) | affine | O(n·w·log(n/w)) per round | O(n) |

The full-matrix methods store one byte of back-pointers per cell, which is the
leanest common full-matrix layout. On a 30 kb × 30 kb pair, Gotoh needs about
900 MB of DP memory and Myers–Miller about 1 MB, with identical scores.

## Install

Requires Python 3.10 or newer. From the project folder (Windows PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[bench,dev]"
```

On macOS or Linux, activate with `source .venv/bin/activate` instead. If
PowerShell refuses to run the activate script, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

`numpy` and `numba` are the only runtime dependencies. The `bench` extra adds
matplotlib, psutil and Biopython; `dev` adds pytest.

The first alignment in a new environment takes a few seconds while Numba
compiles the kernels. The compiled code is cached, so later runs start fast.

## Quick start

```powershell
# Align human HBB and mouse Hbb-bs mRNAs (records 1 and 2 of one file)
linalign align data/raw/demo_hbb.fasta

# Two genomes from one file, chosen by accession
linalign align data/raw/sarbecovirus.fasta --id-a NC_045512 --id-b MN996532 --format summary

# Two files, banded alignment with a fixed half-width of 256 diagonals
linalign align a.fasta b.fasta -m banded -w 256

# Save the gapped alignment as FASTA
linalign align data/raw/demo_hbb.fasta --format fasta -o hbb_aln.fasta

linalign methods          # list all methods
linalign align --help     # all options
```

The summary reports the score, alignment length, identity, gaps, DP cells
computed, DP memory and, for banded methods, the band used and whether the
result is certified optimal.

From Python:

```python
from linalign import Scoring, align, myers_miller

r = myers_miller("ACGTACGTTTGACA", "ACGTTTGCA", Scoring(match=2, mismatch=-1, gap_open=-5, gap_extend=-1))
print(r.score)
print(r.pretty())
r2 = align(seq_a, seq_b, method="banded", w=128)
```

## Scoring convention

All scores are maximised. A gap of length k scores `gap_open + k * gap_extend`.
The defaults are:

- **Affine methods:** match +2, mismatch −1, gap open −5, gap extend −1, so a 1-base gap scores −6 and a 10-base gap scores −15.
- **Linear methods** (`nw`, `hirschberg`): match +2, mismatch −1, gap −2 per base (`gap_open = 0`).

End gaps are scored like any other gap. Bases are compared as plain characters,
so `N` matches `N`.

Other tools write the same gap differently. Biopython's `PairwiseAligner` scores
a length-k gap as `open_gap_score + (k − 1) * extend_gap_score`; use
`Scoring.to_biopython()` to get identical scores (the test suite checks this).

To compare with EMBOSS `stretcher` or `needle`, first confirm their convention
with this pair, which has exactly one optimal alignment with a single 3-base gap:

```
>a
ACTACTACTAGGGCATCATCATC
>b
ACTACTACTACATCATCATC
```

`stretcher -asequence a.fa -bsequence b.fa -gapopen 10 -gapextend 1 -outfile stdout`
should report 88 if EMBOSS charges `open + (k−1)·extend` and 87 if it charges
`open + k·extend` (20 matches × 5 = 100 with its default DNA matrix).
`Scoring.to_emboss()` assumes the first.

## Algorithms in brief

**Hirschberg.** Score the top half of `a` forwards and the bottom half
backwards, keeping one DP row each. The column where the two rows sum to the
maximum is where the optimal path crosses the middle row. Recurse on the two
halves.

**Myers–Miller.** The affine version keeps two rows per pass: best score
(`CC`), and best score ending in a deletion (`DD`). The path can cross the
middle row in two ways:

- **Type 1:** through a cell, in any state.
- **Type 2:** inside a deletion gap that covers rows i\* and i\*+1. Adding the
  forward and backward deletion scores would count that gap's opening twice,
  so one `gap_open` is added back. The two middle residues are emitted as
  deletions, and the sub-problems are told that a deletion touching their shared
  boundary is already open (`tb`/`te` = 0).

**Base cases.** Sub-problems with at most 65,536 DP cells (or a single row) are
solved with the full kernel, which supports the same boundary conditions. This
adds at most 64 KiB of memory.

**Banding.** A band of half-width `w` keeps diagonals
`min(0, n−m) − w ≤ j − i ≤ max(0, n−m) + w`. In auto mode (no `-w`) the band
starts at `--w0 32` and doubles until the result is certified optimal.

**Certificate.** A path that touches diagonal d needs at least
`k = |d| + |d − (n − m)|` gap columns, so its score is at most
`match · ⌊(m + n − k)/2⌋ + gap_extend · k + gap_open`. If the band optimum
beats this bound for the first diagonals outside the band, it is the global
optimum.

**Banded Myers–Miller.** Runs every forward and backward pass inside the
band, translated into each sub-problem's own coordinates. This simple version
costs an extra log(n/w) factor in time; Chao, Pearson & Miller (1992) show how
to remove it.

**Speed.** The inner loops are compiled with Numba. All DP buffers are NumPy
arrays allocated from Python, so `tracemalloc` sees them.

## Tests

```powershell
pytest
```

About 120 tests run in under a minute:

- **Brute force:** every aligner is compared with exhaustive enumeration of all
  alignments, for all sequence pairs up to length 3 and for random pairs up to
  length 7, under several scoring schemes.
- **Deep recursion:** every test runs twice, once with the normal base-case size
  and once with the base case shrunk to 4 cells, so the recursion is exercised
  all the way down.
- **Cross-checks:** Myers–Miller against Gotoh, Hirschberg against NW, and
  banded methods against full ones (band score ≤ optimum, equal when certified,
  path stays inside the band).
- **Biopython:** scores match `PairwiseAligner` exactly.
- **Edge cases:** empty inputs, single bases, a 10-base vs 10 kb pair, ties,
  an all-gap optimum, and gaps built to span the Myers–Miller split row.
- **Interfaces:** the command-line tool and FASTA I/O.

Setting `NUMBA_DISABLE_JIT=1` runs the kernels as plain Python, which is useful
for debugging.

## Data

`data/accessions.tsv` lists every NCBI record used, with exact versions and
lengths. To download them again (Biopython required):

```powershell
python scripts/fetch_data.py --email your_netid@illinois.edu
```

This writes the `data/raw/*.fasta` files and rebuilds
`data/processed/mito_rotated.fasta`. In that file, human and rhesus macaque
mitochondrial genomes are rotated by 576 and 537 bp so that all eight start at
tRNA-Phe, as the other RefSeq mitogenomes do.

| File | Contents | Used in |
| --- | --- | --- |
| `data/raw/sarbecovirus.fasta` | SARS-CoV-2 and 6 related coronaviruses, ~30 kb | E2, E3 |
| `data/processed/mito_rotated.fasta` | 8 primate mitochondrial genomes, ~16.5 kb | E2 |
| `data/raw/hiv.fasta` | one reference genome per HIV-1 subtype + SIVcpz, ~9 kb | E2 |
| `data/raw/globin_human.fasta` | Human beta-globin region U01317.1, 73,308 bp | E1 source, E2/E3 |
| `data/raw/globin_mouse.fasta` | Mouse beta-globin complex X14061.1, 55,856 bp | E2, E3 |
| `data/raw/demo_hbb.fasta` | Human HBB and mouse Hbb-bs mRNAs | demo |
| `data/synthetic/` | made by `scripts/make_synthetic.py` | E1 |

**Built with helper scripts:**

- **Mouse beta-globin complex:** X14061.1 is in `data/accessions.tsv`, so
  `fetch_data.py` downloads it. Then run `python scripts/check_globin_orientation.py`
  to confirm it runs in the same direction as the human region (add `--fix` to
  reverse-complement it if not).
- **HIV genomes:** `python scripts/fetch_hiv_ncbi.py --email you@illinois.edu`
  picks one complete reference genome per HIV-1 subtype (A1-K, HXB2 for B)
  plus SIVcpz from NCBI, prints what it kept and why, and writes
  `data/raw/hiv.fasta`. If the
  [LANL HIV Sequence Database](https://www.hiv.lanl.gov/) is reachable, its
  subtype reference alignment can be used instead:
  `python scripts/prepare_hiv.py <lanl.fasta>`.
- **BRAliBase 2.1:** download it (Wilm, Mainz & Steger 2006, *Algorithms for
  Molecular Biology* 1:19) and unpack its `k2` pairwise set to
  `data/bralibase/k2`.

## Reproducing the experiments

Every benchmark job runs in a fresh process. Each row of the output CSV
records:

- **Timing:** wall-clock time, the median of `--repeats` runs after a warm-up
  call that excludes Numba compilation.
- **Memory:** the peak traced by `tracemalloc` in a separate run, the
  analytical DP bytes, and the process's peak resident memory.
- **Work:** DP cells computed.
- **Result:** score, identity and gaps.

Re-running a command with the same `--out` skips finished jobs, so an
interrupted run can be resumed. Full-matrix methods are skipped when their
back-pointer matrix would exceed `--full-max-gb` (default 4 GB); raise it if
your machine has more memory. Auto-banded Gotoh obeys the same cap: it stops
doubling before a band that would exceed it and reports its best band result
as not certified.

```powershell
# E1: scaling on synthetic pairs cut from the real globin region
python scripts/make_synthetic.py scaling --lengths 1000 2000 4000 8000 16000 32000 64000 --pairs 20
python bench/run_bench.py e1

# E2: real genome sets, all pairs within each set (+ human x mouse globin if present)
python bench/run_bench.py e2

# E3: band width study (SARS-CoV-2 vs each relative, + globin if present)
python bench/run_bench.py e3

# E4: gap model accuracy on BRAliBase 2.1 k2
python bench/gap_model.py data/bralibase/k2

# Figures (figures/*.png) and summary tables (results/summary_*.csv)
python bench/plots.py
```

**Running time.** On a 2-core cloud machine, Myers–Miller aligns a
30 kb × 30 kb pair in about 7 s and full Gotoh in about 6 s. The full E1 sweep
with 20 pairs at 64 kb takes a few hours, so run it overnight. For a quick pass,
use `--max-pairs 5 --repeats 1`.

**Free-form runs** use the `run` subcommand. For example, the indel-length
sweep:

```powershell
python scripts/make_synthetic.py indels --length 20000 --indel-means 2 8 32 128 --pairs 10
python bench/run_bench.py run --experiment indels --out results/indels.csv `
    --paired data/synthetic/indels_2.fasta data/synthetic/indels_8.fasta data/synthetic/indels_32.fasta data/synthetic/indels_128.fasta `
    -m myers-miller banded:w=16 banded:w=64 banded:w=256 banded:w=1024
```

### Reading the memory numbers

- **`dp_bytes`:** what the algorithm holds in DP buffers, counted exactly.
- **`traced_peak`:** what `tracemalloc` sees. Because every buffer is a NumPy
  array allocated from Python, this tracks `dp_bytes` closely, plus small
  Python overhead. Had the DP rows been Python lists, each cell would cost about
  36 bytes (a 28-byte int object plus an 8-byte pointer) instead of 8, and
  tracemalloc would show that overhead.
- **`rss_peak`:** the whole process. It includes the interpreter, NumPy and
  Numba (about 150 MB here), so it only separates the methods when the DP
  memory is large. On Windows it is read with psutil (peak working set). On
  Linux and macOS it comes from `resource.getrusage`.

## Repository layout

```
src/linalign/
  scoring.py       scoring scheme and gap convention
  kernels.py       Numba DP kernels (NW, Gotoh, linear-space passes, rescoring)
  full.py          full-matrix NW and Gotoh (banded + boundary-aware variant)
  hirschberg.py    Hirschberg
  myers_miller.py  Myers-Miller (optionally banded)
  banded.py        banded Gotoh / banded Myers-Miller, band doubling, certificate
  api.py           align(..., method=...)
  result.py        AlignmentResult, encoding, rescoring
  io.py            FASTA reading/writing
  cli.py           linalign command
  benchmark.py     single-job benchmark worker (run in a subprocess)
tests/             pytest suite
scripts/           fetch_data.py, make_synthetic.py, fetch_hiv_ncbi.py,
                   check_globin_orientation.py, prepare_hiv.py
bench/             run_bench.py (E1-E3), gap_model.py (E4), plots.py
data/              accessions.tsv, raw/, processed/, synthetic/
results/, figures/ benchmark output
```

## References

1. Hirschberg, D. S. (1975). A linear space algorithm for computing maximal common subsequences. *Communications of the ACM* 18(6), 341–343.
2. Gotoh, O. (1982). An improved algorithm for matching biological sequences. *Journal of Molecular Biology* 162, 705–708.
3. Myers, E. W. & Miller, W. (1988). Optimal alignments in linear space. *CABIOS* 4(1), 11–17.
4. Chao, K.-M., Pearson, W. R. & Miller, W. (1992). Aligning two sequences within a specified diagonal band. *CABIOS* 8(5), 481–487.
5. Wilm, A., Mainz, I. & Steger, G. (2006). An enhanced RNA alignment benchmark for sequence alignment programs. *Algorithms for Molecular Biology* 1, 19.
