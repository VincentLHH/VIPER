#!/usr/bin/env python3
"""Evaluate VIPER decontaminated-model inference results."""

from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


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
    return {
        "cpra": _normalize_identifier(labels.get("cpra", "")),
        "gene": str(labels.get("gene symbol", "")).strip().upper(),
        "response": str(record.get("response", "")).strip().lower(),
        "prop": list(record.get("prop") or [float("nan")]),
        "functional_consequence": consequence,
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
