import numpy as np
import pytest

from scripts.evaluate_decontam_results import (
    DEFAULT_TOPK,
    IEI_EXCLUDED_CONSEQUENCES,
    IRD_EXCLUDED_CONSEQUENCES,
    adjusted_score,
    build_patient_bootstrap_indices,
    compute_adjusted_ranks,
    parse_consequence_terms,
    rank_sample_records,
    should_drop_consequence,
    summarize_metrics,
    summarize_positive_counts,
)


def test_parse_consequence_terms_supports_serialized_lists():
    value = "['splice_region_variant', 'intron_variant']"

    assert parse_consequence_terms(value) == (
        "splice_region_variant",
        "intron_variant",
    )


def test_ird_filter_removes_pure_non_coding_combinations():
    assert should_drop_consequence(
        "['intron_variant', 'non_coding_transcript_variant']",
        IRD_EXCLUDED_CONSEQUENCES,
    )


def test_ird_filter_retains_splice_plus_intron():
    assert not should_drop_consequence(
        "['splice_region_variant', 'intron_variant']",
        IRD_EXCLUDED_CONSEQUENCES,
    )


def test_iei_filter_uses_simplified_categories():
    assert should_drop_consequence("Noncoding", IEI_EXCLUDED_CONSEQUENCES)
    assert not should_drop_consequence("Synonymous", IEI_EXCLUDED_CONSEQUENCES)


def test_adjusted_score_transforms_positive_negative_and_nonstandard():
    assert adjusted_score("positive", 0.8) == pytest.approx(0.8)
    assert adjusted_score("negative", 0.8) == pytest.approx(0.2)
    assert adjusted_score("fp", 0.8) == pytest.approx(0.2)


def test_rank_sample_records_filters_before_ranking_and_keeps_best_duplicate():
    records = [
        {
            "cpra": "A",
            "response": "positive",
            "prop": [0.90],
            "functional_consequence": "Missense",
        },
        {
            "cpra": "B",
            "response": "positive",
            "prop": [0.99],
            "functional_consequence": "Missense",
        },
        {
            "cpra": "C",
            "response": "negative",
            "prop": [0.85],
            "functional_consequence": "Missense",
        },
        {
            "cpra": "D",
            "response": "positive",
            "prop": [0.80],
            "functional_consequence": "Intron",
        },
        {
            "cpra": "A",
            "response": "positive",
            "prop": [0.70],
            "functional_consequence": "Missense",
        },
    ]

    ranked = rank_sample_records(
        records,
        excluded_consequences=IEI_EXCLUDED_CONSEQUENCES,
    )
    ranks = {}
    for row in ranked:
        ranks[row["cpra"]] = min(
            ranks.get(row["cpra"], row["ordinary_rank"]),
            row["ordinary_rank"],
        )

    assert "D" not in ranks
    assert ranks["B"] == 1
    assert ranks["A"] == 2
    assert ranks["C"] == 4


def test_compute_adjusted_ranks_subtracts_better_causal_variants():
    causal_rows = [
        {"case": "1", "cpra": "A"},
        {"case": "1", "cpra": "B"},
        {"case": "2", "cpra": "C"},
    ]
    ranked = {
        "1": [
            {"cpra": "A", "ordinary_rank": 2},
            {"cpra": "B", "ordinary_rank": 7},
        ],
        "2": [{"cpra": "C", "ordinary_rank": 3}],
    }

    rows = compute_adjusted_ranks(causal_rows, ranked)
    adjusted = {row["cpra"]: row["adjusted_rank"] for row in rows}

    assert adjusted == {"A": 2, "B": 6, "C": 3}


def test_compute_adjusted_ranks_uses_best_duplicate_annotation():
    rows = compute_adjusted_ranks(
        [{"case": "1", "cpra": "A"}],
        {
            "1": [
                {"cpra": "A", "ordinary_rank": 2},
                {"cpra": "A", "ordinary_rank": 8},
            ]
        },
    )

    assert rows[0]["ordinary_rank"] == 2
    assert rows[0]["adjusted_rank"] == 2


def test_compute_adjusted_ranks_marks_absent_causal_as_infinite():
    rows = compute_adjusted_ranks(
        [{"case": "1", "cpra": "MISSING"}],
        {"1": []},
    )

    assert np.isinf(rows[0]["adjusted_rank"])


def test_summarize_metrics_reports_variant_and_patient_outcomes():
    rows = [
        {"case": "1", "response": "positive", "adjusted_rank": 1},
        {"case": "1", "response": "negative", "adjusted_rank": 6},
        {"case": "2", "response": "positive", "adjusted_rank": 20},
    ]

    metrics = summarize_metrics(rows)
    top5 = next(row for row in metrics if row["metric"] == "top5")

    assert top5["variant_hits"] == 1
    assert top5["patient_any_hits"] == 1
    assert top5["patient_all_hits"] == 0
    assert DEFAULT_TOPK == (1, 2, 3, 5, 10, 20, 35, 50, 80, 100, 200)


def test_bootstrap_indices_are_seeded_and_patient_clustered():
    first = build_patient_bootstrap_indices(["3", "1", "2"], 10, 42)
    second = build_patient_bootstrap_indices(["2", "3", "1"], 10, 42)

    assert first.shape == (10, 3)
    assert np.array_equal(first, second)


def test_summarize_positive_counts_reports_distribution():
    result = summarize_positive_counts([0, 1, 1, 4])

    assert result == {
        "total": 6,
        "mean": 1.5,
        "median": 1.0,
        "q1": 0.75,
        "q3": 1.75,
        "minimum": 0,
        "maximum": 4,
        "zero_patients": 1,
    }
