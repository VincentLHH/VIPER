import copy
import json
from pathlib import Path

import pytest

from scripts.evaluate_prompt_ablation_results import (
    IRD_MODE_ORDER,
    assert_result_matches_prompt,
    paired_bootstrap_differences,
    split_combined_result_file,
)


def test_split_combined_result_file_preserves_declared_mode_order(tmp_path):
    combined = tmp_path / "combined.jsonl"
    records = []
    for mode in IRD_MODE_ORDER:
        for index in range(2):
            records.append(
                json.dumps(
                    {
                        "response": "positive",
                        "messages": [
                            {
                                "role": "assistant",
                                "content": f"{mode}-{index}",
                            }
                        ],
                    }
                )
            )
    combined.write_text("\n".join(records) + "\n", encoding="utf-8")

    paths = split_combined_result_file(
        combined,
        {mode: 2 for mode in IRD_MODE_ORDER},
        tmp_path / "split",
    )

    assert list(paths) == list(IRD_MODE_ORDER)
    for mode in IRD_MODE_ORDER:
        values = [
            json.loads(line)["messages"][0]["content"]
            for line in paths[mode].read_text(encoding="utf-8").splitlines()
        ]
        assert values == [f"{mode}-0", f"{mode}-1"]


def test_split_combined_result_file_rejects_unexpected_record_count(tmp_path):
    combined = tmp_path / "combined.jsonl"
    combined.write_text(
        "\n".join(
            json.dumps({"messages": []})
            for _ in range(
                sum(range(1, len(IRD_MODE_ORDER) + 1)) + 1
            )
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unexpected combined result count"):
        split_combined_result_file(
            combined,
            {
                mode: index
                for index, mode in enumerate(IRD_MODE_ORDER, start=1)
            },
            tmp_path / "split",
        )


def test_split_combined_result_file_rejects_truncated_input(tmp_path):
    combined = tmp_path / "combined.jsonl"
    combined.write_text(
        "\n".join(json.dumps({"messages": []}) for _ in range(9)) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="truncated combined result file"):
        split_combined_result_file(
            combined,
            {mode: 2 for mode in IRD_MODE_ORDER},
            tmp_path / "split",
        )


def test_assert_result_matches_prompt_checks_all_input_messages():
    prompt = {
        "messages": [
            {"role": "user", "content": f"message-{index}"}
            for index in range(33)
        ]
    }
    result = {
        "messages": [
            *copy.deepcopy(prompt["messages"][:32]),
            {"role": "assistant", "content": "positive"},
        ]
    }
    assert_result_matches_prompt(result, prompt, context="fixture")

    result["messages"][17]["content"] = "changed"
    with pytest.raises(ValueError, match="message 17"):
        assert_result_matches_prompt(result, prompt, context="fixture")


def test_paired_bootstrap_differences_uses_shared_patient_draws():
    original = [
        {"case": "1", "adjusted_rank": 1, "response": "positive"},
        {"case": "2", "adjusted_rank": 10, "response": "negative"},
    ]
    comparison = [
        {"case": "1", "adjusted_rank": 2, "response": "negative"},
        {"case": "2", "adjusted_rank": 10, "response": "negative"},
    ]

    result = paired_bootstrap_differences(
        original,
        comparison,
        metrics=("top1", "positive_call"),
        n_resamples=20,
        seed=42,
    )

    top1 = result["top1"]
    assert top1["variant_difference"] == pytest.approx(-0.5)
    assert top1["variant_ci_low"] <= top1["variant_difference"]
    assert top1["variant_ci_high"] >= top1["variant_difference"]
    assert result["positive_call"]["variant_difference"] == pytest.approx(-0.5)
