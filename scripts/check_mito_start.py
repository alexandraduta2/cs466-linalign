from Bio import SeqIO
from Bio.Align import PairwiseAligner

recs = list(SeqIO.parse("data/raw/mito.fasta", "fasta"))
probe = recs[0].seq[700:900]

al = PairwiseAligner(mode="local", match_score=2, mismatch_score=-1,
                     open_gap_score=-3, extend_gap_score=-1)

for r in recs:
    aln = al.align(probe, r.seq)[0]
    start = aln.aligned[1][0][0]
    print(f"{r.id:<14} len={len(r.seq):>6}  probe at {start:>6}  "
          f"offset={start - 700:>+6}  score={aln.score:.0f}/400")