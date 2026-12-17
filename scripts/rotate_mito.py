from pathlib import Path
from Bio import SeqIO
from Bio.Align import PairwiseAligner

recs = list(SeqIO.parse("data/raw/mito.fasta", "fasta"))
probe = recs[0].seq[700:900]   # human 12S rRNA region
TARGET = 124                   # probe position when a genome starts at tRNA-Phe

al = PairwiseAligner(mode="local", match_score=2, mismatch_score=-1,
                     open_gap_score=-3, extend_gap_score=-1)

def probe_pos(seq):
    return al.align(probe, seq)[0].aligned[1][0][0]

for r in recs:
    cut = probe_pos(r.seq) - TARGET
    if abs(cut) > 50:          # small shifts are just indels; leave them
        r.seq = r.seq[cut:] + r.seq[:cut]
        r.description += f" [rotated by {cut} to start at tRNA-Phe]"
        print(f"rotated {r.id} by {cut}")

Path("data/processed").mkdir(parents=True, exist_ok=True)
SeqIO.write(recs, "data/processed/mito_rotated.fasta", "fasta")

print("\nafter rotation:")
for r in recs:
    print(f"{r.id:<14} len={len(r.seq):>6}  probe at {probe_pos(r.seq):>4}")