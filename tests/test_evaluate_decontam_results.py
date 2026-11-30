import pytest

from scripts.evaluate_decontam_results import (
    IEI_EXCLUDED_CONSEQUENCES,
    IRD_EXCLUDED_CONSEQUENCES,
    adjusted_score,
    parse_consequence_terms,
    rank_sample_records,
    should_drop_consequence,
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
