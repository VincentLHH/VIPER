#!/usr/bin/env python3
"""Build exact-variant-decontaminated IEI and IRD training manifests.

The script removes whole training JSONL records when the represented variant
matches an evaluation variant by CPRA, normalized gene+HGVSc, or normalized
gene+HGVSp. It never modifies the source manifests.

Example:
    python scripts/build_decontaminated_manifests.py \
        --output-dir ../../data/decontam/20261126
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from openpyxl import load_workbook


CODE_ROOT = Path(__file__).resolve().parents[1]
VIPER_ROOT = CODE_ROOT.parents[1]

DEFAULT_IEI_TRAINING = VIPER_ROOT / "data" / "Trainset-20250819.jsonl"
DEFAULT_IEI_S2 = (
    VIPER_ROOT
    / "revision"
    / "1027"
    / "Supplementary Tables-20261023.xlsx"
)
DEFAULT_IEI_METADATA = CODE_ROOT / "Eval" / "example_metadata.xlsx"
DEFAULT_IRD_TRAINING = VIPER_ROOT / "data" / "IRD" / "Trainset-IRD.jsonl"
DEFAULT_IRD_MAPPING = (
    VIPER_ROOT / "audit" / "ird_cpra_hgvsc_row_mapping_20261020.tsv"
)

CPRA_PATTERN = re.compile(
    r"The basic information of variant\s+([^\s]+)\s+is as follows",
    re.ASCII,
)
GENE_PATTERN = re.compile(r"Gene symbol:\s*([^\n]*)", re.ASCII)
HGVSC_PATTERN = re.compile(r"DNA change:\s*([^\n]*)", re.ASCII)
HGVSP_PATTERN = re.compile(r"Protein change:\s*([^\n]*)", re.ASCII)


@dataclass(frozen=True)
class DecontaminationTargets:
    cpra: set[str]
    gene_hgvsc: set[tuple[str, str]]
    gene_hgvsp: set[tuple[str, str]]
    genes: set[str]


@dataclass(frozen=True)
class TrainingRecord:
    line_number: int
    label: str
    cpra: str
    gene: str
    hgvsc: str
    hgvsp: str


def normalize_cpra(value: object) -> str:
    return "".join(str(value).split()).upper()


def normalize_hgvs(value: object) -> str:
    token = (
        str(value)
        .replace("\u00a0", " ")
        .replace("\u200b", "")
        .strip()
        .rstrip("#¤")
        .strip()
    )
    if " p." in token:
        token = token.split(" p.", 1)[0]
    return "".join(token.split()).upper()


def _extract_label(record: dict) -> str:
    for message in reversed(record.get("messages", [])):
        content = str(message.get("content", "")).strip().lower()
        if message.get("role") == "assistant" and content in {
            "positive",
            "negative",
        }:
            return content
    return "unknown"


def extract_training_record(
    line: str, *, line_number: int
) -> TrainingRecord | None:
    record = json.loads(line)
    text = "\n".join(
        str(message.get("content", ""))
        for message in record.get("messages", [])
    )
    cpra_match = CPRA_PATTERN.search(text)
    gene_match = GENE_PATTERN.search(text)
    hgvsc_match = HGVSC_PATTERN.search(text)
    hgvsp_match = HGVSP_PATTERN.search(text)
    if not any((cpra_match, gene_match, hgvsc_match, hgvsp_match)):
        return None
    hgvsc = normalize_hgvs(hgvsc_match.group(1)) if hgvsc_match else ""
    hgvsp = normalize_hgvs(hgvsp_match.group(1)) if hgvsp_match else ""
    if not re.match(r"^[CN]\.", hgvsc):
        hgvsc = ""
    if not re.match(r"^P\.", hgvsp):
        hgvsp = ""
    return TrainingRecord(
        line_number=line_number,
        label=_extract_label(record),
        cpra=normalize_cpra(cpra_match.group(1)) if cpra_match else "",
        gene=(gene_match.group(1).strip().upper() if gene_match else ""),
        hgvsc=hgvsc,
        hgvsp=hgvsp,
    )


def classify_record(
    record: TrainingRecord, targets: DecontaminationTargets
) -> tuple[str, ...]:
    reasons: list[str] = []
    if record.cpra and record.cpra in targets.cpra:
        reasons.append("cpra")
    if (
        record.gene
        and record.hgvsc
        and (record.gene, record.hgvsc) in targets.gene_hgvsc
    ):
        reasons.append("gene_hgvsc")
    if (
        record.gene
        and record.hgvsp
        and (record.gene, record.hgvsp) in targets.gene_hgvsp
    ):
        reasons.append("gene_hgvsp")
    return tuple(reasons)


def _iter_dict_rows(
    worksheet, required: set[str]
) -> Iterable[dict[str, object]]:
    header: list[object] | None = None
    for row in worksheet.iter_rows(values_only=True):
        if header is None:
            normalized = {
                str(value).strip()
                for value in row
                if value not in (None, "")
            }
            if required.issubset(normalized):
                header = list(row)
            continue
        yield {
            str(field).strip(): value
            for field, value in zip(header, row)
            if field not in (None, "")
        }
    if header is None:
        raise KeyError(
            "Could not find required header fields: "
            + ", ".join(sorted(required))
        )


def load_iei_targets(s2_path: Path, metadata_path: Path) -> DecontaminationTargets:
    workbook = load_workbook(s2_path, data_only=True, read_only=True)
    if "S2" not in workbook.sheetnames:
        workbook.close()
        raise KeyError(f"Sheet S2 not found in {s2_path}.")
    try:
        test_rows = list(
            _iter_dict_rows(
                workbook["S2"],
                {"case_ID", "cpra", "Gene"},
            )
        )
    finally:
        workbook.close()

    test_keys = {
        (normalize_cpra(row["cpra"]), str(row["Gene"]).strip().upper())
        for row in test_rows
        if row.get("cpra") not in (None, "") and row.get("Gene") not in (None, "")
    }
    if not test_keys:
        raise ValueError("No IEI evaluation variants were found in S2.")

    hgvsc_by_key: dict[tuple[str, str], set[str]] = {}
    hgvsp_by_key: dict[tuple[str, str], set[str]] = {}
    workbook = load_workbook(metadata_path, data_only=True, read_only=True)
    if "result_1" not in workbook.sheetnames:
        workbook.close()
        raise KeyError(f"Sheet result_1 not found in {metadata_path}.")
    try:
        for row in _iter_dict_rows(
            workbook["result_1"],
            {"cpra", "gene symbol", "dna change", "protein change"},
        ):
            key = (
                normalize_cpra(row["cpra"]),
                str(row["gene symbol"]).strip().upper(),
            )
            if key not in test_keys:
                continue
            hgvsc = normalize_hgvs(row.get("dna change", ""))
            hgvsp = normalize_hgvs(row.get("protein change", ""))
            if hgvsc:
                hgvsc_by_key.setdefault(key, set()).add(hgvsc)
            if hgvsp:
                hgvsp_by_key.setdefault(key, set()).add(hgvsp)
    finally:
        workbook.close()

    return DecontaminationTargets(
        cpra={cpra for cpra, _ in test_keys},
        gene_hgvsc={
            (gene, hgvsc)
            for (cpra, gene), values in hgvsc_by_key.items()
            for hgvsc in values
        },
        gene_hgvsp={
            (gene, hgvsp)
            for (cpra, gene), values in hgvsp_by_key.items()
            for hgvsp in values
        },
        genes={gene for _, gene in test_keys},
    )


def load_ird_targets(mapping_path: Path) -> DecontaminationTargets:
    with mapping_path.open(encoding="utf-8", newline="") as handle:
        mapping_rows = list(csv.DictReader(handle, delimiter="\t"))

    rows_by_case: dict[str, list[tuple[int, dict[str, str]]]] = defaultdict(
        list
    )
    mapped_hgvsc_by_case: dict[str, set[str]] = defaultdict(set)
    for index, row in enumerate(mapping_rows):
        case_id = str(row.get("case_id", "")).strip()
        rows_by_case[case_id].append((index, row))
        mapped_hgvsc = normalize_hgvs(row.get("mapped_hgvsc", ""))
        if mapped_hgvsc:
            mapped_hgvsc_by_case[case_id].add(mapped_hgvsc)

    resolved_mapping_by_line: dict[int, str] = {}
    for case_id, case_rows in rows_by_case.items():
        unresolved = [
            (index, row)
            for index, row in case_rows
            if not normalize_hgvs(row.get("mapped_hgvsc", ""))
        ]
        if not unresolved:
            continue

        sample_hgvsc = {
            hgvsc
            for _, row in case_rows
            for token in str(row.get("sample_hgvsc_set", "")).split(";")
            if (hgvsc := normalize_hgvs(token))
        }
        remaining = sample_hgvsc - mapped_hgvsc_by_case[case_id]
        if len(unresolved) != 1 or len(remaining) != 1:
            details = ", ".join(
                str(row.get("cpra", "")).strip()
                for _, row in unresolved
            )
            raise ValueError(
                "Could not uniquely assign IRD HGVSc for case "
                f"{case_id}: unresolved rows [{details}], "
                f"remaining sample HGVSc {sorted(remaining)}."
            )
        index, _ = unresolved[0]
        resolved_mapping_by_line[index] = next(iter(remaining))

    cpra: set[str] = set()
    gene_hgvsc: set[tuple[str, str]] = set()
    genes: set[str] = set()
    for index, row in enumerate(mapping_rows):
        gene = str(row.get("gene", "")).strip().upper()
        if gene:
            genes.add(gene)
        cpra_value = normalize_cpra(row.get("cpra", ""))
        if cpra_value:
            cpra.add(cpra_value)
        hgvsc = (
            normalize_hgvs(row.get("mapped_hgvsc", ""))
            or resolved_mapping_by_line.get(index, "")
        )
        if gene and hgvsc:
            gene_hgvsc.add((gene, hgvsc))
    if not genes:
        raise ValueError(f"No IRD target genes were found in {mapping_path}.")
    return DecontaminationTargets(
        cpra=cpra,
        gene_hgvsc=gene_hgvsc,
        gene_hgvsp=set(),
        genes=genes,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def filter_jsonl(
    input_path: Path,
    output_path: Path,
    audit_path: Path,
    targets: DecontaminationTargets,
    dataset: str,
) -> dict[str, object]:
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Refusing to overwrite the source manifest.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.parent.mkdir(parents=True, exist_ok=True)

    total = removed = retained = unparsed = 0
    removed_by_label: dict[str, int] = {}
    retained_by_label: dict[str, int] = {}
    removed_by_reason = {"cpra": 0, "gene_hgvsc": 0, "gene_hgvsp": 0}
    audit_fields = [
        "dataset",
        "line_number",
        "label",
        "cpra",
        "gene",
        "hgvsc",
        "hgvsp",
        "match_cpra",
        "match_gene_hgvsc",
        "match_gene_hgvsp",
        "match_reason",
    ]

    with (
        input_path.open(encoding="utf-8") as source,
        output_path.open("w", encoding="utf-8") as output,
        audit_path.open("w", encoding="utf-8", newline="") as audit,
    ):
        writer = csv.DictWriter(audit, fieldnames=audit_fields, delimiter="\t")
        writer.writeheader()
        for line_number, line in enumerate(source, start=1):
            total += 1
            record = extract_training_record(line, line_number=line_number)
            if record is None:
                unparsed += 1
                output.write(line)
                retained += 1
                continue
            reasons = classify_record(record, targets)
            if reasons:
                removed += 1
                removed_by_label[record.label] = (
                    removed_by_label.get(record.label, 0) + 1
                )
                for reason in reasons:
                    removed_by_reason[reason] += 1
                writer.writerow(
                    {
                        "dataset": dataset,
                        "line_number": line_number,
                        "label": record.label,
                        "cpra": record.cpra,
                        "gene": record.gene,
                        "hgvsc": record.hgvsc,
                        "hgvsp": record.hgvsp,
                        "match_cpra": "cpra" in reasons,
                        "match_gene_hgvsc": "gene_hgvsc" in reasons,
                        "match_gene_hgvsp": "gene_hgvsp" in reasons,
                        "match_reason": ";".join(reasons),
                    }
                )
                continue
            retained += 1
            retained_by_label[record.label] = (
                retained_by_label.get(record.label, 0) + 1
            )
            output.write(line)

    summary: dict[str, object] = {
        "dataset": dataset,
        "input_path": str(input_path),
        "output_path": str(output_path),
        "audit_path": str(audit_path),
        "input_sha256": _sha256(input_path),
        "output_sha256": _sha256(output_path),
        "total_records": total,
        "removed_records": removed,
        "retained_records": retained,
        "unparsed_records_retained": unparsed,
        "removed_by_label": dict(sorted(removed_by_label.items())),
        "retained_by_label": dict(sorted(retained_by_label.items())),
        "removed_by_reason": removed_by_reason,
        "target_counts": {
            "test_genes": len(targets.genes),
            "target_cpras": len(targets.cpra),
            "target_gene_hgvsc": len(targets.gene_hgvsc),
            "target_gene_hgvsp": len(targets.gene_hgvsp),
        },
    }
    return summary


def summarize_gene_overlap(
    training_path: Path, *, test_genes: set[str]
) -> dict[str, object]:
    total = 0
    any_genes: set[str] = set()
    positive_genes: set[str] = set()
    positive_records_for_test_genes = 0
    all_records_for_test_genes = 0
    all_test_gene_records_by_label: dict[str, int] = {}
    for line_number, line in enumerate(
        training_path.open(encoding="utf-8"), start=1
    ):
        record = extract_training_record(line, line_number=line_number)
        if record is None:
            continue
        total += 1
        if record.gene in test_genes:
            any_genes.add(record.gene)
            all_records_for_test_genes += 1
            all_test_gene_records_by_label[record.label] = (
                all_test_gene_records_by_label.get(record.label, 0) + 1
            )
            if record.label == "positive":
                positive_genes.add(record.gene)
                positive_records_for_test_genes += 1
    return {
        "parsed_training_records": total,
        "test_genes": len(test_genes),
        "test_genes_with_any_training_records": len(any_genes),
        "test_genes_with_positive_training_records": len(positive_genes),
        "any_training_gene_list": sorted(any_genes),
        "positive_training_gene_list": sorted(positive_genes),
        "records_removed_to_eliminate_positive_test_gene_records": (
            positive_records_for_test_genes
        ),
        "records_removed_to_eliminate_all_test_gene_records": (
            all_records_for_test_genes
        ),
        "all_test_gene_records_by_label": dict(
            sorted(all_test_gene_records_by_label.items())
        ),
        "retained_after_positive_gene_removal": (
            total - positive_records_for_test_genes
        ),
        "retained_after_all_gene_removal": total - all_records_for_test_genes,
    }


def count_exact_matches(
    training_path: Path, targets: DecontaminationTargets
) -> dict[str, object]:
    records = 0
    matched_records = 0
    matched_test_cpras: set[str] = set()
    matched_gene_hgvsc: set[tuple[str, str]] = set()
    matched_gene_hgvsp: set[tuple[str, str]] = set()
    for line_number, line in enumerate(
        training_path.open(encoding="utf-8"), start=1
    ):
        record = extract_training_record(line, line_number=line_number)
        if record is None:
            continue
        records += 1
        reasons = classify_record(record, targets)
        if not reasons:
            continue
        matched_records += 1
        if record.cpra in targets.cpra:
            matched_test_cpras.add(record.cpra)
        if (record.gene, record.hgvsc) in targets.gene_hgvsc:
            matched_gene_hgvsc.add((record.gene, record.hgvsc))
        if (record.gene, record.hgvsp) in targets.gene_hgvsp:
            matched_gene_hgvsp.add((record.gene, record.hgvsp))
    return {
        "parsed_training_records": records,
        "matched_training_records": matched_records,
        "matched_target_cpras": len(matched_test_cpras),
        "matched_target_gene_hgvsc": len(matched_gene_hgvsc),
        "matched_target_gene_hgvsp": len(matched_gene_hgvsp),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iei-training", type=Path, default=DEFAULT_IEI_TRAINING)
    parser.add_argument("--iei-s2", type=Path, default=DEFAULT_IEI_S2)
    parser.add_argument("--iei-metadata", type=Path, default=DEFAULT_IEI_METADATA)
    parser.add_argument("--ird-training", type=Path, default=DEFAULT_IRD_TRAINING)
    parser.add_argument("--ird-mapping", type=Path, default=DEFAULT_IRD_MAPPING)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=VIPER_ROOT / "data" / "decontam" / "20261126",
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for dataset, source, target_loader in (
        (
            "IEI",
            args.iei_training,
            lambda: load_iei_targets(args.iei_s2, args.iei_metadata),
        ),
        (
            "IRD",
            args.ird_training,
            lambda: load_ird_targets(args.ird_mapping),
        ),
    ):
        targets = target_loader()
        output_path = output_dir / f"Trainset-{dataset}-decontam-20261126.jsonl"
        audit_path = output_dir / f"Trainset-{dataset}-excluded-20261126.tsv"
        summary = filter_jsonl(
            source, output_path, audit_path, targets, dataset
        )
        summary["post_filter_exact_overlap"] = count_exact_matches(
            output_path, targets
        )
        summary["post_filter_gene_overlap"] = summarize_gene_overlap(
            output_path, test_genes=targets.genes
        )
        summaries.append(summary)

    summary_path = output_dir / "decontamination_summary.json"
    summary_path.write_text(
        json.dumps(summaries, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summaries, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

