import json

import pandas as pd
import pytest

from scripts.evaluate_iei_prompt_ablation_results import (
    IEI_MODE_ORDER,
    build_positive_propensity_rows,
    split_iei_result_batches,
    validate_ranges_against_mapped_original,
)


def _write_records(path, records):
    path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )


def test_split_iei_result_batches_preserves_submission_order(tmp_path):
    batch_paths = {
        "sub1": tmp_path / "sub1.jsonl",
        "sub2": tmp_path / "sub2.jsonl",
    }
    _write_records(
        batch_paths["sub1"],
        [
            {"messages": [{"content": f"{mode}-{index}"}]}
            for mode in IEI_MODE_ORDER[:3]
            for index in range(2)
        ],
    )
    _write_records(
        batch_paths["sub2"],
        [
            {"messages": [{"content": f"{mode}-{index}"}]}
            for mode in IEI_MODE_ORDER[3:]
            for index in range(2)
        ],
    )

    paths = split_iei_result_batches(
        batch_paths,
        {mode: 2 for mode in IEI_MODE_ORDER},
        tmp_path / "split",
    )

    assert list(paths) == list(IEI_MODE_ORDER)
    for mode in IEI_MODE_ORDER:
        values = [
            json.loads(line)["messages"][0]["content"]
            for line in paths[mode].read_text(encoding="utf-8").splitlines()
        ]
        assert values == [f"{mode}-0", f"{mode}-1"]


def test_build_positive_propensity_rows_reports_raw_and_ranked_rates():
    result = {
        "samples": [
            {
                "records": [
                    {"response": "positive"},
                    {"response": "negative"},
                    {"response": "positive"},
                ]
            }
        ],
        "filter_counts": {
            ("Missense", False): 2,
            ("Intron", True): 1,
        },
        "positive_calls_by_case": {"1": 1},
    }

    rows = build_positive_propensity_rows({"original": result})

    assert rows[0]["mode"] == "original"
    assert rows[0]["all_positive"] == 2
    assert rows[0]["all_total"] == 3
    assert rows[0]["all_positive_pct"] == pytest.approx(66.66666666666667)
    assert rows[0]["ranked_positive"] == 1
    assert rows[0]["ranked_total"] == 2
    assert rows[0]["ranked_positive_pct"] == pytest.approx(50.0)


def test_validate_ranges_requires_original_sample_order():
    original = pd.DataFrame(
        [
            {"sample_name": "sample-b", "line_count": 2},
            {"sample_name": "sample-a", "line_count": 3},
        ]
    )
    sample_to_case = {"sample-b": "2", "sample-a": "1"}
    ablation = {
        "mode": [
            {"sample_name": "sample-a", "line_count": 3},
            {"sample_name": "sample-b", "line_count": 2},
        ]
    }

    with pytest.raises(ValueError, match="original sample order"):
        validate_ranges_against_mapped_original(
            original_ranges=original,
            sample_order=["sample-b", "sample-a"],
            ablation_ranges=ablation,
        )
