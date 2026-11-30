import json

import pytest
from openpyxl import Workbook

from scripts.build_decontaminated_manifests import (
    DecontaminationTargets,
    classify_record,
    extract_training_record,
    filter_jsonl,
    load_iei_targets,
    load_ird_targets,
    normalize_hgvs,
    summarize_gene_overlap,
)


def _record(cpra, gene, hgvsc, hgvsp="", label="positive"):
    text = (
        "The basic information of variant "
        f"{cpra} is as follows:\n"
        f"Gene symbol: {gene}\n"
        "Transcript: NM_TEST\n"
        f"DNA change: {hgvsc}\n"
        f"Protein change: {hgvsp}"
    )
    return {
        "messages": [
            {"role": "system", "content": "test"},
            {"role": "assistant", "content": text},
            {"role": "user", "content": "What is your final diagnosis?"},
            {"role": "assistant", "content": label},
        ]
    }


def _write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def test_extract_training_record_and_label():
    record = extract_training_record(
        json.dumps(
            _record(
                "chr1-10-A-C",
                "GENEA",
                "c.10A>C",
                "p.Lys4Thr",
                label="negative",
            )
        ),
        line_number=7,
    )

    assert record.line_number == 7
    assert record.cpra == "CHR1-10-A-C"
    assert record.gene == "GENEA"
    assert record.hgvsc == "C.10A>C"
    assert record.hgvsp == "P.LYS4THR"
    assert record.label == "negative"


def test_normalize_hgvs_removes_spaces_and_downstream_protein_suffix():
    assert normalize_hgvs(" c.10 A>C p.Lys4Thr ") == "C.10A>C"


def test_extract_training_record_discards_non_hgvs_continuation_text():
    record = extract_training_record(
        json.dumps(
            _record(
                "chr1-10-A-C",
                "GENEA",
                "c.10A>C",
                "What is your plan at current step?",
            )
        ),
        line_number=1,
    )

    assert record.hgvsc == "C.10A>C"
    assert record.hgvsp == ""


def test_classify_record_reports_all_exact_match_reasons():
    record = extract_training_record(
        json.dumps(
            _record("chr1-10-A-C", "GENEA", "c.10A>C", "p.Lys4Thr")
        ),
        line_number=1,
    )
    targets = DecontaminationTargets(
        cpra={"CHR1-10-A-C"},
        gene_hgvsc={("GENEA", "C.10A>C")},
        gene_hgvsp={("GENEA", "P.LYS4THR")},
        genes={"GENEA"},
    )

    reasons = classify_record(record, targets)

    assert reasons == ("cpra", "gene_hgvsc", "gene_hgvsp")


def test_filter_jsonl_keeps_original_lines_and_writes_audit(tmp_path):
    input_path = tmp_path / "train.jsonl"
    output_path = tmp_path / "train.decontam.jsonl"
    audit_path = tmp_path / "excluded.tsv"
    records = [
        _record("chr1-10-A-C", "GENEA", "c.10A>C", "p.Lys4Thr"),
        _record(
            "chr1-20-T-G",
            "GENEB",
            "c.20T>G",
            "p.Val7Gly",
            label="negative",
        ),
        _record("chr1-30-G-A", "GENEC", "c.30G>A", "p.Arg10His"),
    ]
    _write_jsonl(input_path, records)
    original_lines = input_path.read_bytes().splitlines(keepends=True)
    targets = DecontaminationTargets(
        cpra={"CHR1-10-A-C"},
        gene_hgvsc={("GENEB", "C.20T>G")},
        gene_hgvsp=set(),
        genes={"GENEA", "GENEB"},
    )

    summary = filter_jsonl(input_path, output_path, audit_path, targets, "test")

    retained = output_path.read_bytes().splitlines(keepends=True)
    assert retained == [original_lines[2]]
    assert summary["total_records"] == 3
    assert summary["removed_records"] == 2
    assert summary["retained_records"] == 1
    assert summary["removed_by_label"] == {"negative": 1, "positive": 1}
    assert summary["removed_by_reason"]["cpra"] == 1
    assert summary["removed_by_reason"]["gene_hgvsc"] == 1
    assert len(audit_path.read_text().splitlines()) == 3


def test_summarize_gene_overlap_reports_positive_and_all_record_deletions(
    tmp_path,
):
    path = tmp_path / "train.jsonl"
    _write_jsonl(
        path,
        [
            _record("chr1-10-A-C", "GENEA", "c.10A>C", "p.Lys4Thr"),
            _record(
                "chr1-20-T-G",
                "GENEA",
                "c.20T>G",
                "p.Val7Gly",
                label="negative",
            ),
            _record("chr1-30-G-A", "GENEB", "c.30G>A", "p.Arg10His"),
            _record(
                "chr1-40-C-T",
                "GENEC",
                "c.40C>T",
                "p.Leu14Phe",
                label="negative",
            ),
        ],
    )

    summary = summarize_gene_overlap(path, test_genes={"GENEA", "GENEB"})

    assert summary["test_genes_with_any_training_records"] == 2
    assert summary["any_training_gene_list"] == [
        "GENEA",
        "GENEB",
    ]
    assert summary["test_genes_with_positive_training_records"] == 2
    assert summary["positive_training_gene_list"] == [
        "GENEA",
        "GENEB",
    ]
    assert summary["records_removed_to_eliminate_positive_test_gene_records"] == 2
    assert summary["records_removed_to_eliminate_all_test_gene_records"] == 3
    assert summary["all_test_gene_records_by_label"] == {
        "negative": 1,
        "positive": 2,
    }
    assert summary["retained_after_positive_gene_removal"] == 2
    assert summary["retained_after_all_gene_removal"] == 1


def test_load_iei_targets_combines_s2_and_metadata(tmp_path):
    s2_path = tmp_path / "s2.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "S2"
    sheet.append(["Table S2"])
    sheet.append(["Table note"])
    sheet.append(["Sample_info", None, None])
    sheet.append(["case_ID", "cpra", "Gene"])
    sheet.append([1, "chr1-10-A-C", "GENEA"])
    workbook.save(s2_path)

    metadata_path = tmp_path / "metadata.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "result_1"
    sheet.append(
        [
            "Source.Name",
            "cpra",
            "gene symbol",
            "zygosity",
            "predict",
            "AdjustedScore",
            "rank",
            "transcript",
            "dna change",
            "protein change",
        ]
    )
    sheet.append(
        [
            1,
            "chr1-10-A-C",
            "GENEA",
            "Het",
            "positive",
            0.9,
            1,
            "NM_TEST",
            "c.10 A>C",
            "p.Lys4Thr",
        ]
    )
    workbook.save(metadata_path)

    targets = load_iei_targets(s2_path, metadata_path)

    assert targets.cpra == {"CHR1-10-A-C"}
    assert targets.gene_hgvsc == {("GENEA", "C.10A>C")}
    assert targets.gene_hgvsp == {("GENEA", "P.LYS4THR")}
    assert targets.genes == {"GENEA"}


def test_load_ird_targets_uses_mapped_hgvsc(tmp_path):
    path = tmp_path / "ird_mapping.tsv"
    path.write_text(
        "case_id\tcpra\tgene\tsample_hgvsc_set\tmapped_hgvsc\t"
        "mapping_status\tvep_candidates\n"
        "1\tchr1-10-A-C\tGENEA\tc.10A>C\tc.10A>C\tunique\tc.10A>C\n"
        "2\tchr1-20-T-G\tGENEB\tc.20T>G\tc.20T>G\tunique\tc.20T>G\n",
        encoding="utf-8",
    )

    targets = load_ird_targets(path)

    assert targets.cpra == {"CHR1-10-A-C", "CHR1-20-T-G"}
    assert targets.gene_hgvsc == {
        ("GENEA", "C.10A>C"),
        ("GENEB", "C.20T>G"),
    }
    assert targets.genes == {"GENEA", "GENEB"}


def test_load_ird_targets_resolves_unique_unassigned_sample_variant(tmp_path):
    path = tmp_path / "ird_mapping.tsv"
    path.write_text(
        "case_id\tcpra\tgene\tsample_hgvsc_set\tmapped_hgvsc\t"
        "mapping_status\tvep_candidates\n"
        "17\tchr4-658734-G-A\tPDE6B\tc.1923_1969delinsTCTGGG;"
        "c.2193+1G>A\tc.2193+1G>A\tvep+sample-set-unique\tc.2193+1G>A\n"
        "17\tchr4-657561-C-T\tPDE6B\tc.1923_1969delinsTCTGGG;"
        "c.2193+1G>A\t\tunresolved_no_vep_set_edge\t"
        "c.1086C>T;c.1923C>T\n",
        encoding="utf-8",
    )

    targets = load_ird_targets(path)

    assert targets.cpra == {"CHR4-657561-C-T", "CHR4-658734-G-A"}
    assert targets.gene_hgvsc == {
        ("PDE6B", "C.1923_1969DELINSTCTGGG"),
        ("PDE6B", "C.2193+1G>A"),
    }


def test_load_ird_targets_rejects_ambiguous_unresolved_sample(tmp_path):
    path = tmp_path / "ird_mapping.tsv"
    path.write_text(
        "case_id\tcpra\tgene\tsample_hgvsc_set\tmapped_hgvsc\t"
        "mapping_status\tvep_candidates\n"
        "1\tchr1-10-A-C\tGENEA\tc.10A>C;c.20A>G\t\tunresolved\t\n"
        "1\tchr1-20-A-G\tGENEB\tc.10A>C;c.20A>G\t\tunresolved\t\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Could not uniquely assign"):
        load_ird_targets(path)

