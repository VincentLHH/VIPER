#!/usr/bin/env python3
"""Evaluate VIPER decontaminated-model inference results."""

from __future__ import annotations

import ast
import math

import numpy as np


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
