#!/usr/bin/env python3
"""Evaluate VIPER decontaminated-model inference results."""

from __future__ import annotations

import ast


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
