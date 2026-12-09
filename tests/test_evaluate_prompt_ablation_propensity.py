import numpy as np
import pytest

from scripts.evaluate_prompt_ablation_propensity import (
    paired_bootstrap_propensity,
    summarize_propensity,
)


def test_summarize_propensity_uses_patient_cluster_rates():
    by_case = {
        "1": {
            "all_positive": 2,
            "all_total": 4,
            "ranked_positive": 1,
            "ranked_total": 2,
        },
        "2": {
            "all_positive": 1,
            "all_total": 4,
            "ranked_positive": 1,
            "ranked_total": 2,
        },
    }

    result = summarize_propensity(
        by_case,
        n_resamples=100,
        seed=42,
    )

    assert result["all_candidate_positive"]["positive"] == 3
    assert result["all_candidate_positive"]["total"] == 8
    assert result["all_candidate_positive"]["pct"] == pytest.approx(37.5)
    assert result["ranked_candidate_positive"]["pct"] == pytest.approx(50.0)
    assert (
        result["ranked_candidate_positive"]["ci_low"]
        <= result["ranked_candidate_positive"]["pct"]
        <= result["ranked_candidate_positive"]["ci_high"]
    )


def test_paired_bootstrap_propensity_uses_shared_patient_draws():
    original = {
        "1": {
            "all_positive": 1,
            "all_total": 2,
            "ranked_positive": 1,
            "ranked_total": 2,
        },
        "2": {
            "all_positive": 0,
            "all_total": 2,
            "ranked_positive": 0,
            "ranked_total": 2,
        },
    }
    comparison = {
        "1": {
            "all_positive": 2,
            "all_total": 2,
            "ranked_positive": 2,
            "ranked_total": 2,
        },
        "2": {
            "all_positive": 2,
            "all_total": 2,
            "ranked_positive": 2,
            "ranked_total": 2,
        },
    }

    result = paired_bootstrap_propensity(
        original,
        comparison,
        n_resamples=100,
        seed=42,
    )

    effect = result["ranked_candidate_positive"]
    assert effect["difference"] == pytest.approx(75.0)
    assert effect["ci_low"] <= effect["difference"] <= effect["ci_high"]
    assert np.isfinite(effect["ci_low"])
