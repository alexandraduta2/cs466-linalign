import json

import pytest

from linalign.cli import main
from linalign.io import Record, get_record, read_fasta, strip_gaps, write_fasta


@pytest.fixture
def fastas(tmp_path):
    a = tmp_path / "a.fa"
    b = tmp_path / "b.fa"
    both = tmp_path / "both.fa"
    a.write_text(">seqA first one\nACGTACGT\nTTGACA\n")
    b.write_text(">seqB.2 second\nACGTTTGCA\n")
    both.write_text(">x1\nACGTACGTTTGACA\n>x2\nACGTTTGCA\n")
    return a, b, both


def test_read_fasta_multiline(fastas):
    a, _, both = fastas
    recs = read_fasta(a)
    assert len(recs) == 1 and recs[0].id == "seqA" and recs[0].seq == "ACGTACGTTTGACA"
    assert [r.id for r in read_fasta(both)] == ["x1", "x2"]


def test_get_record_by_prefix(fastas):
    _, b, _ = fastas
    assert get_record(b, "seqB").id == "seqB.2"
    with pytest.raises(ValueError):
        get_record(b, "nope")


def test_write_roundtrip(tmp_path):
    p = tmp_path / "o.fa"
    write_fasta(p, [Record("r1", "r1 desc", "A" * 150)])
    assert read_fasta(p)[0].seq == "A" * 150


def test_strip_gaps():
    assert strip_gaps("AC-G.T~") == "ACGT"


@pytest.mark.parametrize("method", ["nw", "hirschberg", "gotoh", "myers-miller", "banded",
                                    "banded-mm"])
def test_cli_json(fastas, capsys, method):
    a, b, _ = fastas
    assert main(["align", str(a), str(b), "-m", method, "--format", "json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["aligned_a"].replace("-", "") == "ACGTACGTTTGACA"
    assert out["aligned_b"].replace("-", "") == "ACGTTTGCA"


def test_cli_two_records_one_file(fastas, capsys):
    _, _, both = fastas
    assert main(["align", str(both)]) == 0
    text = capsys.readouterr().out
    assert "score" in text and "x1" in text and "x2" in text


def test_cli_out_file(fastas, tmp_path):
    a, b, _ = fastas
    out = tmp_path / "aln.fa"
    assert main(["align", str(a), str(b), "--format", "fasta", "-o", str(out)]) == 0
    recs = read_fasta(out)
    assert strip_gaps(recs[0].seq) == "ACGTACGTTTGACA"


def test_cli_linear_rejects_gap_open(fastas, capsys):
    a, b, _ = fastas
    assert main(["align", str(a), str(b), "-m", "nw", "--gap-open", "-5"]) == 2


def test_cli_methods(capsys):
    assert main(["methods"]) == 0
    assert "myers-miller" in capsys.readouterr().out
