#!/usr/bin/env python3
"""Evaluate VIPER decontaminated-model inference results."""

from __future__ import annotations

import ast
import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


CODE_ROOT = Path(__file__).resolve().parents[1]


def find_viper_root() -> Path:
    """Locate the enclosing VIPER project from normal or worktree layouts."""
    for parent in (CODE_ROOT, *CODE_ROOT.parents):
        if (parent / "data").is_dir() and (parent / "revision").is_dir():
            return parent
    raise RuntimeError("could not locate the VIPER project root")


VIPER_ROOT = find_viper_root()


# IEI consequences are normalized to lowercase simplified categories.
IEI_EXCLUDED_CONSEQUENCES = frozenset(
    {
        "intron",
        "noncoding",
        "3-utr",
        "5-utr",
        "upstream1k",
        "downstream1k",
    }
)

# IRD consequences use the original VEP names. Non-coding transcripts are
# excluded to keep the biological filter consistent with IEI.
IRD_EXCLUDED_CONSEQUENCES = frozenset(
    {
        "3_prime_utr_variant",
        "5_prime_utr_variant",
        "intron_variant",
        "upstream_gene_variant",
        "downstream_gene_variant",
        "intergenic_variant",
        "non_coding_transcript_exon_variant",
        "non_coding_transcript_variant",
    }
)

DEFAULT_TOPK = (1, 2, 3, 5, 10, 20, 35, 50, 80, 100, 200)


def parse_consequence_terms(value: object) -> tuple[str, ...]:
    """Parse a plain or serialized-list consequence value."""
    text = str(value or "").strip()
    if not text:
        return ()
    if text.startswith("["):
        parsed = ast.literal_eval(text)
        return tuple(str(term).strip() for term in parsed)
    return (text,)


def should_drop_consequence(
    value: object,
    excluded: frozenset[str],
) -> bool:
    """Return whether all represented consequences are excluded."""
    normalized = frozenset(
        term.lower() for term in parse_consequence_terms(value)
    )
    return bool(normalized) and normalized.issubset(excluded)


def adjusted_score(response: object, cumulative_probability: float) -> float:
    """Map the generated response to the ranking score."""
    probability = float(cumulative_probability)
    if str(response).strip().lower() == "positive":
        return probability
    return 1.0 - probability


def rank_sample_records(
    records: list[dict[str, object]],
    excluded_consequences: frozenset[str],
) -> list[dict[str, object]]:
    """Filter, score, and rank retained records within one sample."""
    retained = [
        {**record, "source_index": index}
        for index, record in enumerate(records)
        if not should_drop_consequence(
            record.get("functional_consequence"),
            excluded_consequences,
        )
    ]
    for record in retained:
        record["score"] = adjusted_score(
            record.get("response"),
            float(record["prop"][0]),
        )
    retained.sort(
        key=lambda record: (
            -float(record["score"]),
            int(record["source_index"]),
        )
    )
    for rank, record in enumerate(retained, start=1):
        record["ordinary_rank"] = rank
    return retained


def _normalize_identifier(value: object) -> str:
    return "".join(str(value or "").split()).upper()


def load_iei_causal_rows(s2_path: Path) -> list[dict[str, object]]:
    """Read causal-variant rows from the IEI S2 table."""
    frame = pd.read_excel(
        s2_path,
        sheet_name="S2",
        header=3,
        usecols="A:C",
    )
    frame.columns = ["case", "cpra", "gene"]
    return [
        {
            "case": str(int(row.case)),
            "cpra": str(row.cpra),
            "gene": str(row.gene),
        }
        for row in frame.itertuples(index=False)
    ]


def load_iei_sample_map(
    path: Path,
    causal_rows: list[dict[str, object]],
) -> dict[str, str]:
    """Load and validate the IEI inference-sample-to-case map."""
    frame = pd.read_csv(path, encoding="utf-8-sig")
    mapping = {
        str(row.CASE_ID): str(int(row.CASE_NUM_ID))
        for row in frame.itertuples(index=False)
    }
    cases = {str(row["case"]) for row in causal_rows}
    mapped_cases = list(mapping.values())
    if len(mapped_cases) != len(set(mapped_cases)):
        raise ValueError("duplicate case assignment in IEI sample map")
    if set(mapped_cases) != cases:
        raise ValueError("IEI sample map does not cover exactly the S2 cases")
    if len(mapping) != len(frame):
        raise ValueError("duplicate sample name in IEI sample map")
    return mapping


def _normalize_hgvs(value: object) -> str:
    token = (
        str(value or "")
        .replace("\u00a0", " ")
        .replace("\u200b", "")
        .strip()
        .rstrip("#¤")
        .strip()
    )
    if " p." in token:
        token = token.split(" p.", 1)[0]
    return "".join(token.split()).upper()


def load_training_variant_keys(
    training_path: Path,
) -> tuple[set[str], set[tuple[str, str]], set[tuple[str, str]]]:
    """Load exact CPRA and gene-HGVS keys from a training manifest."""
    cpra_pattern = re.compile(
        r"The basic information of variant\s+([^\s]+)\s+is as follows",
        re.ASCII,
    )
    gene_pattern = re.compile(r"Gene symbol:\s*([^\n]*)", re.ASCII)
    hgvsc_pattern = re.compile(r"DNA change:\s*([^\n]*)", re.ASCII)
    hgvsp_pattern = re.compile(r"Protein change:\s*([^\n]*)", re.ASCII)
    cpras: set[str] = set()
    gene_hgvsc: set[tuple[str, str]] = set()
    gene_hgvsp: set[tuple[str, str]] = set()

    with training_path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            text = "\n".join(
                str(message.get("content", ""))
                for message in record.get("messages", [])
            )
            cpra_match = cpra_pattern.search(text)
            gene_match = gene_pattern.search(text)
            hgvsc_match = hgvsc_pattern.search(text)
            hgvsp_match = hgvsp_pattern.search(text)
            if cpra_match:
                cpras.add(_normalize_identifier(cpra_match.group(1)))
            if not gene_match:
                continue
            gene = gene_match.group(1).strip().upper()
            if hgvsc_match:
                hgvsc = _normalize_hgvs(hgvsc_match.group(1))
                if hgvsc.startswith(("C.", "N.")):
                    gene_hgvsc.add((gene, hgvsc))
            if hgvsp_match:
                hgvsp = _normalize_hgvs(hgvsp_match.group(1))
                if hgvsp.startswith("P."):
                    gene_hgvsp.add((gene, hgvsp))
    return cpras, gene_hgvsc, gene_hgvsp


def attach_iei_overlap(
    causal_rows: list[dict[str, object]],
    training_path: Path,
    metadata_path: Path,
) -> list[dict[str, object]]:
    """Attach legacy exact-overlap flags to IEI causal rows."""
    cpras, gene_hgvsc, gene_hgvsp = load_training_variant_keys(
        training_path
    )
    metadata = pd.read_excel(
        metadata_path,
        usecols=["cpra", "gene symbol", "dna change", "protein change"],
    )
    annotation: dict[tuple[str, str], dict[str, set[str]]] = {}
    for row in metadata.itertuples(index=False):
        key = (
            _normalize_identifier(row.cpra),
            str(getattr(row, "_1")).strip().upper(),
        )
        hgvsc = _normalize_hgvs(getattr(row, "_2"))
        hgvsp = _normalize_hgvs(getattr(row, "_3"))
        values = annotation.setdefault(key, {"c": set(), "p": set()})
        if hgvsc:
            values["c"].add(hgvsc)
        if hgvsp:
            values["p"].add(hgvsp)

    result = []
    for row in causal_rows:
        cpra = _normalize_identifier(row["cpra"])
        gene = str(row["gene"]).strip().upper()
        values = annotation.get((cpra, gene), {"c": set(), "p": set()})
        overlap = (
            cpra in cpras
            or any((gene, value) in gene_hgvsc for value in values["c"])
            or any((gene, value) in gene_hgvsp for value in values["p"])
        )
        result.append({**row, "overlap": overlap})
    return result


def load_resolved_ird_mapping(
    mapping_path: Path,
) -> list[dict[str, str]]:
    """Load IRD row mappings and resolve a unique sample-set remainder."""
    with mapping_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    rows_by_case: dict[str, list[tuple[int, dict[str, str]]]] = {}
    for index, row in enumerate(rows):
        case = str(row.get("case_id", "")).strip()
        rows_by_case.setdefault(case, []).append((index, row))

    for case, case_rows in rows_by_case.items():
        mapped_hgvsc = {
            _normalize_hgvs(row.get("mapped_hgvsc", ""))
            for _, row in case_rows
            if _normalize_hgvs(row.get("mapped_hgvsc", ""))
        }
        unresolved = [
            (index, row)
            for index, row in case_rows
            if not _normalize_hgvs(row.get("mapped_hgvsc", ""))
        ]
        if not unresolved:
            continue
        sample_hgvsc = {
            _normalize_hgvs(term)
            for _, row in case_rows
            for term in str(row.get("sample_hgvsc_set", "")).split(";")
            if _normalize_hgvs(term)
        }
        remaining = sample_hgvsc - mapped_hgvsc
        if len(unresolved) != 1 or len(remaining) != 1:
            raise ValueError(
                f"could not uniquely resolve IRD mapping for case {case}"
            )
        index, row = unresolved[0]
        rows[index] = {**row, "resolved_hgvsc": next(iter(remaining))}
    return rows


def attach_ird_overlap(
    causal_rows: list[dict[str, object]],
    training_path: Path,
    mapping_path: Path,
) -> list[dict[str, object]]:
    """Attach legacy exact-overlap flags to IRD causal rows."""
    cpras, gene_hgvsc, _ = load_training_variant_keys(training_path)
    mapping_rows = load_resolved_ird_mapping(mapping_path)
    overlap_by_key: dict[tuple[str, str], bool] = {}
    for row in mapping_rows:
        case = str(row.get("case_id", "")).strip()
        cpra = _normalize_identifier(row.get("cpra", ""))
        gene = str(row.get("gene", "")).strip().upper()
        hgvsc = (
            _normalize_hgvs(row.get("mapped_hgvsc", ""))
            or _normalize_hgvs(row.get("resolved_hgvsc", ""))
        )
        overlap = cpra in cpras or bool(
            gene and hgvsc and (gene, hgvsc) in gene_hgvsc
        )
        overlap_by_key[(case, cpra)] = (
            overlap_by_key.get((case, cpra), False) or overlap
        )

    return [
        {
            **row,
            "overlap": overlap_by_key.get(
                (
                    str(row["case"]),
                    _normalize_identifier(row["cpra"]),
                ),
                False,
            ),
        }
        for row in causal_rows
    ]


def load_ird_causal_rows(summary_path: Path) -> list[dict[str, object]]:
    """Read causal-variant rows from the IRD summary workbook."""
    frame = pd.read_excel(summary_path, sheet_name="Sheet1", header=1)
    return [
        {
            "case": str(int(row.case_ID)),
            "cpra": str(row.cpra),
            "gene": str(row.Gene),
            "phenotype": str(row.Phenotype),
        }
        for row in frame.itertuples(index=False)
    ]


def _normalize_phenotype(value: object) -> str:
    text = " ".join(str(value or "").strip().lower().split())
    return re.sub(r"^inherited retinal disease,\s*", "", text)


def reconstruct_ird_sample_map(
    sample_information: list[dict[str, object]],
    case_information: dict[str, dict[str, object]],
) -> list[dict[str, object]]:
    """Recover a deterministic one-to-one IRD sample-to-case mapping."""
    samples = [str(row["sample_name"]) for row in sample_information]
    cases = sorted(case_information, key=int)
    if len(samples) != len(cases):
        raise ValueError("IRD sample and case counts differ")

    scores = np.full((len(samples), len(cases)), -1, dtype=int)
    for sample_index, sample in enumerate(sample_information):
        sample_phenotype = _normalize_phenotype(sample["phenotype"])
        sample_cpras = {
            _normalize_identifier(value) for value in sample["cpras"]
        }
        for case_index, case in enumerate(cases):
            case_phenotype = _normalize_phenotype(
                case_information[case]["phenotype"]
            )
            phenotype_matches = bool(sample_phenotype) and (
                case_phenotype == sample_phenotype
                or case_phenotype.startswith(sample_phenotype + ",")
                or case_phenotype.startswith(sample_phenotype + " ")
            )
            if phenotype_matches:
                case_cpras = {
                    _normalize_identifier(value)
                    for value in case_information[case]["cpras"]
                }
                scores[sample_index, case_index] = len(
                    sample_cpras & case_cpras
                )

    rows, columns = linear_sum_assignment(-scores)
    result = []
    for sample_index, case_index in zip(rows, columns):
        score = int(scores[sample_index, case_index])
        if score < 0:
            raise ValueError(
                f"unassigned IRD sample {samples[sample_index]}: "
                "no phenotype-compatible case"
            )
        target = len(case_information[cases[case_index]]["cpras"])
        if score != target:
            raise ValueError(
                f"IRD sample {samples[sample_index]} does not contain all "
                f"target CPRAs for case {cases[case_index]}: {score}/{target}"
            )
        result.append(
            {
                "sample_name": samples[sample_index],
                "case": cases[case_index],
                "matched_cpras": score,
                "target_cpras": target,
            }
        )
    if len({row["case"] for row in result}) != len(cases):
        raise ValueError("IRD mapping is not one-to-one")
    return result


def extract_inference_record(
    record: dict[str, object],
    dataset: str,
) -> dict[str, object]:
    """Extract evaluation fields from one inference JSONL record."""
    labels = ast.literal_eval(str(record["labels"]))
    annotation = (
        json.loads(str(labels["anno"]))
        if isinstance(labels.get("anno"), str)
        else labels.get("anno", {})
    )
    consequence = (
        annotation.get("functional consequences", "")
        if dataset == "IEI"
        else labels.get("functional consequences", "")
    )
    message_text = "\n".join(
        str(message.get("content", ""))
        for message in record.get("messages", [])
    )
    phenotype_match = re.search(
        r"Clinical phenotype:\s*([^\n]+)",
        message_text,
    )
    return {
        "cpra": _normalize_identifier(labels.get("cpra", "")),
        "gene": str(labels.get("gene symbol", "")).strip().upper(),
        "response": str(record.get("response", "")).strip().lower(),
        "prop": list(record.get("prop") or [float("nan")]),
        "functional_consequence": consequence,
        "phenotype": (
            _normalize_phenotype(phenotype_match.group(1))
            if phenotype_match
            else ""
        ),
    }


def read_results_by_sample(
    ranges_path: Path,
    results_path: Path,
    dataset: str,
) -> list[dict[str, object]]:
    """Read JSONL into per-sample evaluation records."""
    ranges = pd.read_csv(ranges_path)
    samples = []
    with results_path.open(encoding="utf-8") as handle:
        for range_row in ranges.itertuples(index=False):
            line_count = int(range_row.line_count)
            records = []
            for _ in range(line_count):
                try:
                    raw_record = json.loads(next(handle))
                except StopIteration as exc:
                    raise ValueError(
                        f"{results_path} ended before declared sample ranges"
                    ) from exc
                records.append(extract_inference_record(raw_record, dataset))
            samples.append(
                {
                    "sample_name": str(range_row.sample_name),
                    "line_count": line_count,
                    "records": records,
                }
            )
        if next(handle, None) is not None:
            raise ValueError(f"{results_path} has records outside declared ranges")
    return samples


def extract_ird_sample_information(
    samples: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Collect IRD phenotype and CPRA sets from parsed sample records."""
    result = []
    for sample in samples:
        records = sample["records"]
        phenotype = next(
            (
                str(record["phenotype"])
                for record in records
                if record.get("phenotype")
            ),
            "",
        )
        result.append(
            {
                "sample_name": str(sample["sample_name"]),
                "phenotype": phenotype,
                "cpras": {
                    str(record["cpra"])
                    for record in records
                    if record.get("cpra")
                },
            }
        )
    return result


def evaluate_cohort(
    *,
    dataset: str,
    causal_rows: list[dict[str, object]],
    sample_to_case: dict[str, str],
    ranges_path: Path,
    results_path: Path,
    excluded_consequences: frozenset[str],
    topk: tuple[int, ...] = DEFAULT_TOPK,
    n_resamples: int = 10_000,
    seed: int = 42,
    samples: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    """Filter, rank, and evaluate one decontaminated-model cohort."""
    if samples is None:
        samples = read_results_by_sample(ranges_path, results_path, dataset)
    sample_names = {str(sample["sample_name"]) for sample in samples}
    required_samples = set(sample_to_case)
    if required_samples != sample_names & required_samples:
        raise ValueError("one or more mapped samples are absent from ranges")

    ranked_by_case: dict[str, list[dict[str, object]]] = {}
    unfiltered_cpras_by_case: dict[str, set[str]] = {}
    positive_calls_by_case: dict[str, int] = {}
    filter_counts: dict[tuple[str, bool], int] = {}
    for sample in samples:
        sample_name = str(sample["sample_name"])
        case = sample_to_case.get(sample_name)
        if case is None:
            continue
        records = sample["records"]
        unfiltered_cpras_by_case[case] = {
            str(record["cpra"]) for record in records if record["cpra"]
        }
        for record in records:
            consequence = str(record["functional_consequence"])
            dropped = should_drop_consequence(
                consequence,
                excluded_consequences,
            )
            filter_counts[(consequence, dropped)] = (
                filter_counts.get((consequence, dropped), 0) + 1
            )
        ranked = rank_sample_records(records, excluded_consequences)
        ranked_by_case[case] = ranked
        positive_calls_by_case[case] = sum(
            record["response"] == "positive" for record in ranked
        )

    mapped_cases = set(sample_to_case.values())
    if set(ranked_by_case) != mapped_cases:
        raise ValueError("not every mapped case has an output sample")

    normalized_causal_rows = [
        {
            **row,
            "case": str(row["case"]),
            "cpra": _normalize_identifier(row["cpra"]),
        }
        for row in causal_rows
    ]
    for row in normalized_causal_rows:
        case = str(row["case"])
        cpra = _normalize_identifier(row["cpra"])
        if cpra not in unfiltered_cpras_by_case.get(case, set()):
            raise ValueError(
                f"causal variant {cpra} is absent before filtering "
                f"for case {case}"
            )

    evaluated = compute_adjusted_ranks(
        normalized_causal_rows,
        ranked_by_case,
    )
    response_by_key = {}
    for case, records in ranked_by_case.items():
        for record in records:
            key = (case, str(record["cpra"]))
            current = response_by_key.get(key)
            if current is None or record["ordinary_rank"] < current[0]:
                response_by_key[key] = (
                    int(record["ordinary_rank"]),
                    str(record["response"]),
                )
    for row in evaluated:
        key = (str(row["case"]), str(row["cpra"]))
        row["response"] = response_by_key.get(key, (math.inf, "missing"))[1]
        row["dataset"] = dataset

    subsets = [("full", evaluated)]
    if all("overlap" in row for row in evaluated):
        subsets.append(
            (
                "legacy_de_overlap",
                [row for row in evaluated if not row["overlap"]],
            )
        )

    metrics = []
    for subset_name, subset_rows in subsets:
        for metric in summarize_metrics(subset_rows, topk):
            metric.update({"dataset": dataset, "subset": subset_name})
            metric.update(
                bootstrap_metric_intervals(
                    subset_rows,
                    metric,
                    n_resamples=n_resamples,
                    seed=seed,
                )
            )
            metrics.append(metric)

    return {
        "rows": evaluated,
        "metrics": metrics,
        "filter_counts": filter_counts,
        "positive_calls_by_case": positive_calls_by_case,
        "positive_call_summary": summarize_positive_counts(
            list(positive_calls_by_case.values())
        ),
        "sample_count": len(samples),
        "mapped_sample_count": len(sample_to_case),
    }


def compute_adjusted_ranks(
    causal_rows: list[dict[str, object]],
    ranked_records_by_case: dict[str, list[dict[str, object]]],
) -> list[dict[str, object]]:
    """Attach best ordinary and adjusted causal-variant ranks."""
    best_rank: dict[str, dict[str, int]] = {}
    for case, records in ranked_records_by_case.items():
        case_ranks: dict[str, int] = {}
        for record in records:
            cpra = str(record["cpra"])
            rank = int(record["ordinary_rank"])
            case_ranks[cpra] = min(case_ranks.get(cpra, rank), rank)
        best_rank[case] = case_ranks

    rows = []
    for causal_row in causal_rows:
        case = str(causal_row["case"])
        cpra = str(causal_row["cpra"])
        ordinary_rank = best_rank.get(case, {}).get(cpra, math.inf)
        rows.append(
            {
                **causal_row,
                "ordinary_rank": ordinary_rank,
                "adjusted_rank": ordinary_rank,
            }
        )

    rows_by_case: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        rows_by_case.setdefault(str(row["case"]), []).append(row)

    for patient_rows in rows_by_case.values():
        ordinary = [
            float(row["ordinary_rank"])
            for row in patient_rows
            if not math.isinf(float(row["ordinary_rank"]))
        ]
        for row in patient_rows:
            own = float(row["ordinary_rank"])
            if math.isinf(own):
                continue
            row["adjusted_rank"] = own - sum(other < own for other in ordinary)
    return rows


def summarize_metrics(
    rows: list[dict[str, object]],
    topk: tuple[int, ...] = DEFAULT_TOPK,
) -> list[dict[str, object]]:
    """Summarize positive calls and Top-k outcomes."""
    rows_by_case: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        rows_by_case.setdefault(str(row["case"]), []).append(row)
    patient_count = len(rows_by_case)

    metrics: list[dict[str, object]] = [
        {
            "metric": "positive_call",
            "variant_hits": sum(
                str(row["response"]).lower() == "positive" for row in rows
            ),
            "variant_total": len(rows),
            "patient_any_hits": sum(
                any(
                    str(row["response"]).lower() == "positive"
                    for row in patient_rows
                )
                for patient_rows in rows_by_case.values()
            ),
            "patient_all_hits": sum(
                all(
                    str(row["response"]).lower() == "positive"
                    for row in patient_rows
                )
                for patient_rows in rows_by_case.values()
            ),
            "patient_total": patient_count,
        }
    ]

    for k in topk:
        metrics.append(
            {
                "metric": f"top{k}",
                "variant_hits": sum(
                    float(row["adjusted_rank"]) <= k for row in rows
                ),
                "variant_total": len(rows),
                "patient_any_hits": sum(
                    any(
                        float(row["adjusted_rank"]) <= k
                        for row in patient_rows
                    )
                    for patient_rows in rows_by_case.values()
                ),
                "patient_all_hits": sum(
                    all(
                        float(row["adjusted_rank"]) <= k
                        for row in patient_rows
                    )
                    for patient_rows in rows_by_case.values()
                ),
                "patient_total": patient_count,
            }
        )
    return metrics


def build_patient_bootstrap_indices(
    patient_ids: list[str],
    n_resamples: int,
    seed: int,
) -> np.ndarray:
    """Return reproducible patient-level bootstrap positions."""
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    patients = sorted(set(patient_ids))
    if not patients:
        raise ValueError("at least one patient is required")
    return np.random.default_rng(seed).integers(
        0,
        len(patients),
        size=(n_resamples, len(patients)),
    )


def summarize_positive_counts(values: list[int]) -> dict[str, float]:
    """Summarize the positive-call distribution across patients."""
    if not values:
        raise ValueError("at least one positive-call count is required")
    array = np.asarray(values, dtype=float)
    q1, q3 = np.percentile(array, [25, 75])
    return {
        "total": float(array.sum()),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "q1": float(q1),
        "q3": float(q3),
        "minimum": float(array.min()),
        "maximum": float(array.max()),
        "zero_patients": int((array == 0).sum()),
    }


def bootstrap_metric_intervals(
    rows: list[dict[str, object]],
    metric: dict[str, object],
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, float]:
    """Estimate patient-cluster percentile intervals for one metric."""
    cases = sorted({str(row["case"]) for row in rows})
    positions = build_patient_bootstrap_indices(cases, n_resamples, seed)
    rows_by_case = {
        case: [row for row in rows if str(row["case"]) == case]
        for case in cases
    }
    metric_name = str(metric["metric"])
    variant_values = []
    any_values = []
    all_values = []

    for draw in positions:
        selected = [rows_by_case[cases[index]] for index in draw]
        flat = [row for patient_rows in selected for row in patient_rows]
        if metric_name == "positive_call":
            variant_values.append(
                sum(str(row["response"]).lower() == "positive" for row in flat)
                / len(flat)
            )
            any_values.append(
                sum(
                    any(
                        str(row["response"]).lower() == "positive"
                        for row in patient_rows
                    )
                    for patient_rows in selected
                )
                / len(selected)
            )
            all_values.append(
                sum(
                    all(
                        str(row["response"]).lower() == "positive"
                        for row in patient_rows
                    )
                    for patient_rows in selected
                )
                / len(selected)
            )
            continue

        k = int(metric_name.removeprefix("top"))
        variant_values.append(
            sum(float(row["adjusted_rank"]) <= k for row in flat) / len(flat)
        )
        any_values.append(
            sum(
                any(float(row["adjusted_rank"]) <= k for row in patient_rows)
                for patient_rows in selected
            )
            / len(selected)
        )
        all_values.append(
            sum(
                all(float(row["adjusted_rank"]) <= k for row in patient_rows)
                for patient_rows in selected
            )
            / len(selected)
        )

    return {
        "variant_ci_low": float(np.percentile(variant_values, 2.5)),
        "variant_ci_high": float(np.percentile(variant_values, 97.5)),
        "patient_any_ci_low": float(np.percentile(any_values, 2.5)),
        "patient_any_ci_high": float(np.percentile(any_values, 97.5)),
        "patient_all_ci_low": float(np.percentile(all_values, 2.5)),
        "patient_all_ci_high": float(np.percentile(all_values, 97.5)),
    }


def sha256_file(path: Path) -> str:
    """Calculate an input file SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_evaluation_outputs(
    *,
    output_dir: Path,
    summary: dict[str, object],
    metrics: list[dict[str, object]],
    per_variant_rows: list[dict[str, object]],
    sample_map: list[dict[str, object]],
    filter_counts: list[dict[str, object]],
    run_metadata: dict[str, object],
) -> None:
    """Write every evaluation artifact to one run directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    for filename, rows in (
        ("metrics.tsv", metrics),
        ("per_variant.tsv", per_variant_rows),
        ("sample_case_mapping.tsv", sample_map),
        ("consequence_filter_counts.tsv", filter_counts),
    ):
        pd.DataFrame(rows).to_csv(
            output_dir / filename,
            sep="\t",
            index=False,
        )


def _metric_rows_by_subset(
    metrics: list[dict[str, object]],
) -> dict[str, dict[str, dict[str, object]]]:
    result: dict[str, dict[str, dict[str, object]]] = {}
    for row in metrics:
        subset = str(row["subset"])
        metric = str(row["metric"])
        result.setdefault(subset, {})[metric] = row
    return result


def _input_metadata(path: Path) -> dict[str, object]:
    return {
        "path": str(path.resolve()),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def _git_revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=CODE_ROOT,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _nonstandard_response_counts(
    samples: list[dict[str, object]],
) -> dict[str, int]:
    counts = Counter(
        str(record["response"])
        for sample in samples
        for record in sample["records"]
        if str(record["response"]) not in {"positive", "negative"}
    )
    return dict(sorted(counts.items()))


def audit_old_iei_ranks(
    metadata_path: Path,
    s2_path: Path,
) -> dict[str, object]:
    """Recompute old IEI ranks and compare them with the published S2 ranks."""
    metadata = pd.read_excel(metadata_path, sheet_name="result_1")
    records_by_case: dict[str, list[dict[str, object]]] = {}
    for row in metadata.itertuples(index=False):
        case = str(int(row._0))
        response = str(row.predict).strip().lower()
        adjusted = float(row.AdjustedScore)
        cumulative_probability = (
            adjusted if response == "positive" else 1.0 - adjusted
        )
        records_by_case.setdefault(case, []).append(
            {
                "cpra": _normalize_identifier(row.cpra),
                "response": response,
                "prop": [cumulative_probability],
                "functional_consequence": getattr(
                    row, "_10", ""
                ),
            }
        )

    ranked_records_by_case = {
        case: rank_sample_records(records, IEI_EXCLUDED_CONSEQUENCES)
        for case, records in records_by_case.items()
    }

    s2_frame = pd.read_excel(s2_path, sheet_name="S2", header=3)
    causal_rows = [
        {
            "case": str(int(row.iloc[0])),
            "cpra": _normalize_identifier(row.iloc[1]),
            "gene": str(row.iloc[2]),
            "published_rank": float(row.iloc[17]),
        }
        for _, row in s2_frame.iterrows()
    ]
    recomputed = compute_adjusted_ranks(
        causal_rows,
        ranked_records_by_case,
    )
    mismatches = [
        {
            "case": row["case"],
            "cpra": row["cpra"],
            "recomputed": row["adjusted_rank"],
            "published": row["published_rank"],
        }
        for row in recomputed
        if float(row["adjusted_rank"]) != float(row["published_rank"])
    ]
    return {
        "matched_ranks": len(recomputed) - len(mismatches),
        "total_ranks": len(recomputed),
        "mismatches": mismatches,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=VIPER_ROOT / "audit" / "decontam_evaluation_20261209",
    )
    parser.add_argument(
        "--iei-results",
        type=Path,
        default=(
            VIPER_ROOT
            / "data"
            / "output"
            / "IEI-decontam-261126"
            / "IEI-results.jsonl"
        ),
    )
    parser.add_argument(
        "--iei-ranges",
        type=Path,
        default=(
            VIPER_ROOT
            / "data"
            / "output"
            / "IEI-decontam-261126"
            / "sample_ranges_VIPER.csv"
        ),
    )
    parser.add_argument(
        "--iei-sample-map",
        type=Path,
        default=VIPER_ROOT / "data" / "sample_id_map.csv",
    )
    parser.add_argument(
        "--iei-s2",
        type=Path,
        default=(
            VIPER_ROOT
            / "revision"
            / "1209"
            / "Supplementary Tables-20261209.xlsx"
        ),
    )
    parser.add_argument(
        "--old-iei-s2",
        type=Path,
        default=(
            VIPER_ROOT
            / "revision"
            / "1027"
            / "Supplementary Tables-20261023.xlsx"
        ),
        help="Historical S2 workbook used only for the old-VIPER rank audit.",
    )
    parser.add_argument(
        "--ird-results",
        type=Path,
        default=(
            VIPER_ROOT
            / "data"
            / "output"
            / "IRD-decontam-261126"
            / "IRD-results.jsonl"
        ),
    )
    parser.add_argument(
        "--ird-ranges",
        type=Path,
        default=(
            VIPER_ROOT
            / "data"
            / "output"
            / "IRD-decontam-261126"
            / "sample_ranges_IRD.csv"
        ),
    )
    parser.add_argument(
        "--ird-summary",
        type=Path,
        default=VIPER_ROOT / "data" / "IRD" / "summary-62S.xlsx",
    )
    parser.add_argument(
        "--iei-training",
        type=Path,
        default=VIPER_ROOT / "data" / "Trainset-20250819.jsonl",
    )
    parser.add_argument(
        "--ird-training",
        type=Path,
        default=VIPER_ROOT / "data" / "IRD" / "Trainset-IRD.jsonl",
    )
    parser.add_argument(
        "--ird-hgvsc-map",
        type=Path,
        default=(
            VIPER_ROOT
            / "audit"
            / "ird_cpra_hgvsc_row_mapping_20261020.tsv"
        ),
    )
    parser.add_argument(
        "--old-iei-metadata",
        type=Path,
        default=CODE_ROOT / "Eval" / "example_metadata.xlsx",
    )
    parser.add_argument(
        "--bootstrap-replicates",
        type=int,
        default=10_000,
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--skip-legacy-overlap",
        action="store_true",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the complete decontaminated-model evaluation."""
    args = _parser().parse_args(argv)

    audit = audit_old_iei_ranks(args.old_iei_metadata, args.old_iei_s2)
    if audit["matched_ranks"] != audit["total_ranks"]:
        first_mismatch = audit["mismatches"][0]
        raise ValueError(
            "old IEI rank audit failed: "
            f"{audit['matched_ranks']}/{audit['total_ranks']}; "
            f"first mismatch={first_mismatch}"
        )

    iei_samples = read_results_by_sample(
        args.iei_ranges,
        args.iei_results,
        "IEI",
    )
    iei_causal = load_iei_causal_rows(args.iei_s2)
    iei_mapping = load_iei_sample_map(args.iei_sample_map, iei_causal)
    if not args.skip_legacy_overlap:
        iei_causal = attach_iei_overlap(
            iei_causal,
            args.iei_training,
            args.old_iei_metadata,
        )
    iei_result = evaluate_cohort(
        dataset="IEI",
        causal_rows=iei_causal,
        sample_to_case=iei_mapping,
        ranges_path=args.iei_ranges,
        results_path=args.iei_results,
        excluded_consequences=IEI_EXCLUDED_CONSEQUENCES,
        n_resamples=args.bootstrap_replicates,
        seed=args.seed,
        samples=iei_samples,
    )

    ird_samples = read_results_by_sample(
        args.ird_ranges,
        args.ird_results,
        "IRD",
    )
    ird_causal = load_ird_causal_rows(args.ird_summary)
    ird_case_information = {}
    for row in ird_causal:
        case = str(row["case"])
        entry = ird_case_information.setdefault(
            case,
            {"phenotype": row["phenotype"], "cpras": set()},
        )
        entry["cpras"].add(_normalize_identifier(row["cpra"]))
    ird_sample_information = extract_ird_sample_information(ird_samples)
    ird_map_rows = reconstruct_ird_sample_map(
        ird_sample_information,
        ird_case_information,
    )
    ird_mapping = {
        str(row["sample_name"]): str(row["case"])
        for row in ird_map_rows
    }
    if not args.skip_legacy_overlap:
        ird_causal = attach_ird_overlap(
            ird_causal,
            args.ird_training,
            args.ird_hgvsc_map,
        )
    ird_result = evaluate_cohort(
        dataset="IRD",
        causal_rows=ird_causal,
        sample_to_case=ird_mapping,
        ranges_path=args.ird_ranges,
        results_path=args.ird_results,
        excluded_consequences=IRD_EXCLUDED_CONSEQUENCES,
        n_resamples=args.bootstrap_replicates,
        seed=args.seed,
        samples=ird_samples,
    )

    metrics = iei_result["metrics"] + ird_result["metrics"]
    per_variant_rows = []
    for result in (iei_result, ird_result):
        for row in result["rows"]:
            per_variant_rows.append({**row, "subset": "full"})

    filter_counts = []
    for dataset, result in (("IEI", iei_result), ("IRD", ird_result)):
        for (consequence, dropped), count in sorted(
            result["filter_counts"].items()
        ):
            filter_counts.append(
                {
                    "dataset": dataset,
                    "consequence": consequence,
                    "drop": dropped,
                    "count": count,
                }
            )

    sample_map_rows = [
        {
            "dataset": "IEI",
            "sample_name": sample,
            "case": case,
            "mapping_method": "sample_id_map.csv",
        }
        for sample, case in iei_mapping.items()
    ] + [
        {
            "dataset": "IRD",
            "sample_name": row["sample_name"],
            "case": row["case"],
            "mapping_method": "phenotype+causal-cpra",
            "matched_cpras": row["matched_cpras"],
            "target_cpras": row["target_cpras"],
        }
        for row in ird_map_rows
    ]

    summary = {
        "old_iei_rank_audit": audit,
        "datasets": {
            "IEI": {
                "positive_call_summary": iei_result[
                    "positive_call_summary"
                ],
                "metrics": _metric_rows_by_subset(iei_result["metrics"]),
                "nonstandard_responses": _nonstandard_response_counts(
                    iei_samples
                ),
            },
            "IRD": {
                "positive_call_summary": ird_result[
                    "positive_call_summary"
                ],
                "metrics": _metric_rows_by_subset(ird_result["metrics"]),
                "nonstandard_responses": _nonstandard_response_counts(
                    ird_samples
                ),
            },
        },
    }

    input_paths = [
        args.iei_results,
        args.iei_ranges,
        args.iei_sample_map,
        args.iei_s2,
        args.old_iei_s2,
        args.ird_results,
        args.ird_ranges,
        args.ird_summary,
        args.iei_training,
        args.ird_training,
        args.ird_hgvsc_map,
        args.old_iei_metadata,
    ]
    run_metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_revision": _git_revision(),
        "arguments": {
            key: str(value)
            for key, value in vars(args).items()
        },
        "seed": args.seed,
        "bootstrap_replicates": args.bootstrap_replicates,
        "iei_excluded_consequences": sorted(
            IEI_EXCLUDED_CONSEQUENCES
        ),
        "ird_excluded_consequences": sorted(
            IRD_EXCLUDED_CONSEQUENCES
        ),
        "inputs": {
            str(path): _input_metadata(path)
            for path in input_paths
        },
    }
    write_evaluation_outputs(
        output_dir=args.output_dir,
        summary=summary,
        metrics=metrics,
        per_variant_rows=per_variant_rows,
        sample_map=sample_map_rows,
        filter_counts=filter_counts,
        run_metadata=run_metadata,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
