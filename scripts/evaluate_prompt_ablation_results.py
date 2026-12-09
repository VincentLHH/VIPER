#!/usr/bin/env python3
"""Split and evaluate the IRD prompt-ablation inference results.

The inference run writes five test sets into one JSONL file in a fixed order.
This script splits that file, verifies every result against the corresponding
32-message input prompt in the archived test sets, and evaluates the original
and ablated runs with the same IRD ranking and patient-cluster bootstrap code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate_decontam_results import (
    DEFAULT_TOPK,
    IRD_EXCLUDED_CONSEQUENCES,
    VIPER_ROOT,
    _metric_rows_by_subset,
    _nonstandard_response_counts,
    build_patient_bootstrap_indices,
    evaluate_cohort,
    load_ird_causal_rows,
    read_results_by_sample,
    sha256_file,
    summarize_metrics,
)


IRD_MODE_ORDER = (
    "database-masked",
    "phenotype-generic",
    "phenotype-hpo",
    "phenotype-removed",
    "phenotype-shuffled",
)
PROMPT_DATASET = "IRD"
PROMPT_INPUT_MESSAGES = 32
EXPECTED_PROMPT_MESSAGES = 33
PAIRED_METRICS = (
    "positive_call",
    *(f"top{k}" for k in DEFAULT_TOPK),
)


def _json_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def split_combined_result_file(
    combined_path: Path,
    expected_counts: dict[str, int],
    output_dir: Path,
    *,
    mode_order: tuple[str, ...] = IRD_MODE_ORDER,
    output_prefix: str = "IRD",
) -> dict[str, Path]:
    """Split a concatenated result file in the declared mode order."""
    missing_modes = set(mode_order) - set(expected_counts)
    extra_modes = set(expected_counts) - set(mode_order)
    if missing_modes or extra_modes:
        raise ValueError(
            "expected_counts must exactly define mode_order; "
            f"missing={sorted(missing_modes)}, extra={sorted(extra_modes)}"
        )
    if any(expected_counts[mode] < 0 for mode in mode_order):
        raise ValueError("expected result counts must be non-negative")

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        mode: output_dir / f"{output_prefix}-{mode}.jsonl"
        for mode in mode_order
    }
    with combined_path.open(encoding="utf-8") as handle:
        for mode in mode_order:
            with paths[mode].open("w", encoding="utf-8") as output:
                for _ in range(expected_counts[mode]):
                    try:
                        line = next(handle)
                    except StopIteration as exc:
                        raise ValueError(
                            "truncated combined result file while reading "
                            f"mode {mode}"
                        ) from exc
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        raise ValueError(
                            f"mode {mode} contains a non-object JSON record"
                        )
                    output.write(
                        json.dumps(record, ensure_ascii=False) + "\n"
                    )
        if next(handle, None) is not None:
            raise ValueError(
                "unexpected combined result count after reading all modes"
            )
    return paths


def assert_result_matches_prompt(
    result: dict[str, object],
    prompt: dict[str, object],
    *,
    context: str,
) -> None:
    """Require a result's 32 input messages to equal its source prompt."""
    result_messages = result.get("messages")
    prompt_messages = prompt.get("messages")
    if not isinstance(result_messages, list):
        raise ValueError(f"{context}: result messages are not a list")
    if not isinstance(prompt_messages, list):
        raise ValueError(f"{context}: prompt messages are not a list")
    if len(prompt_messages) != EXPECTED_PROMPT_MESSAGES:
        raise ValueError(
            f"{context}: expected {EXPECTED_PROMPT_MESSAGES} prompt messages, "
            f"found {len(prompt_messages)}"
        )
    if len(result_messages) < PROMPT_INPUT_MESSAGES:
        raise ValueError(
            f"{context}: expected at least {PROMPT_INPUT_MESSAGES} result "
            f"messages, found {len(result_messages)}"
        )
    for message_index in range(PROMPT_INPUT_MESSAGES):
        if result_messages[message_index] != prompt_messages[message_index]:
            raise ValueError(
                f"{context}: result and source prompt differ at message "
                f"{message_index}; result_sha256="
                f"{_json_sha256(result_messages[message_index])}, "
                f"prompt_sha256="
                f"{_json_sha256(prompt_messages[message_index])}"
            )


def _prompt_members_by_mode(
    archive_path: Path,
) -> dict[str, list[tarfile.TarInfo]]:
    """Return archived IRD prompt files grouped and ordered by mode."""
    members: dict[str, list[tarfile.TarInfo]] = {
        mode: [] for mode in IRD_MODE_ORDER
    }
    unexpected_ird_jsonl = []
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            if not member.isfile() or not member.name.endswith(".jsonl"):
                continue
            parts = PurePosixPath(member.name).parts
            if PROMPT_DATASET not in parts:
                continue
            dataset_index = parts.index(PROMPT_DATASET)
            if dataset_index + 1 >= len(parts):
                unexpected_ird_jsonl.append(member.name)
                continue
            mode = parts[dataset_index + 1]
            if mode not in members:
                unexpected_ird_jsonl.append(member.name)
                continue
            members[mode].append(member)
    for mode in IRD_MODE_ORDER:
        members[mode].sort(key=lambda member: member.name)
    if unexpected_ird_jsonl:
        raise ValueError(
            "archive contains unexpected IRD JSONL paths: "
            f"{unexpected_ird_jsonl[:5]}"
        )
    empty_modes = [mode for mode in IRD_MODE_ORDER if not members[mode]]
    if empty_modes:
        raise ValueError(f"archive has no IRD prompts for modes {empty_modes}")
    return members


def _member_sample_name(member: tarfile.TarInfo) -> str:
    filename = PurePosixPath(member.name).name
    if not filename.endswith(".jsonl"):
        raise ValueError(f"not a JSONL prompt file: {member.name}")
    return filename.removesuffix(".jsonl")


def validate_split_results_against_prompts(
    *,
    archive_path: Path,
    split_paths: dict[str, Path],
    output_dir: Path,
) -> tuple[dict[str, list[dict[str, object]]], dict[str, Path]]:
    """Validate split results and write sample-range files for evaluation."""
    members_by_mode = _prompt_members_by_mode(archive_path)
    ranges_by_mode: dict[str, list[dict[str, object]]] = {}
    ranges_paths: dict[str, Path] = {}
    range_dir = output_dir / "ranges"
    range_dir.mkdir(parents=True, exist_ok=True)

    selected_members = [
        member
        for mode in IRD_MODE_ORDER
        for member in members_by_mode[mode]
    ]
    # Extract in physical archive order so the gzip stream is consumed once.
    selected_members.sort(key=lambda member: member.offset)
    with tempfile.TemporaryDirectory(
        prefix="viper-ird-prompt-audit-"
    ) as temporary_root_text:
        temporary_root = Path(temporary_root_text)
        # Extract in archive order once. Random extraction from a gzip stream
        # would repeatedly scan and decompress the archive.
        with tarfile.open(archive_path, "r:gz") as archive:
            archive.extractall(
                temporary_root,
                members=selected_members,
            )
        for mode in IRD_MODE_ORDER:
            sample_ranges = []
            result_path = split_paths[mode]
            with result_path.open(encoding="utf-8") as result_handle:
                for member in members_by_mode[mode]:
                    line_count = 0
                    prompt_path = temporary_root / member.name
                    with prompt_path.open(encoding="utf-8") as extracted:
                        for prompt_line_number, prompt_line in enumerate(
                            extracted,
                            start=1,
                        ):
                            if not prompt_line.strip():
                                continue
                            result_line = next(result_handle, None)
                            if result_line is None:
                                raise ValueError(
                                    f"mode {mode} ended before prompt "
                                    f"{member.name}:{prompt_line_number}"
                                )
                            result = json.loads(result_line)
                            prompt = json.loads(prompt_line)
                            assert_result_matches_prompt(
                                result,
                                prompt,
                                context=(
                                    f"mode {mode}, "
                                    f"{member.name}:{prompt_line_number}"
                                ),
                            )
                            line_count += 1
                    if line_count == 0:
                        raise ValueError(
                            f"empty prompt file in mode {mode}: {member.name}"
                        )
                    sample_ranges.append(
                        {
                            "sample_name": _member_sample_name(member),
                            "line_count": line_count,
                        }
                    )
                if next(result_handle, None) is not None:
                    raise ValueError(
                        f"mode {mode} has result records beyond prompt files"
                    )
            ranges_by_mode[mode] = sample_ranges
            ranges_path = range_dir / f"IRD-{mode}-ranges.csv"
            pd.DataFrame(sample_ranges).to_csv(ranges_path, index=False)
            ranges_paths[mode] = ranges_path
    return ranges_by_mode, ranges_paths


def validate_ranges_against_original(
    *,
    original_ranges: pd.DataFrame,
    ablation_ranges: dict[str, list[dict[str, object]]],
) -> None:
    """Require every ablation sample range to match the original cohort."""
    expected = {
        str(row.sample_name): int(row.line_count)
        for row in original_ranges.itertuples(index=False)
    }
    expected_order = list(expected)
    for mode, rows in ablation_ranges.items():
        observed = {
            str(row["sample_name"]): int(row["line_count"])
            for row in rows
        }
        if list(observed) != expected_order:
            raise ValueError(
                f"mode {mode} sample order differs from original ranges"
            )
        if observed != expected:
            differences = {
                sample: (expected.get(sample), observed.get(sample))
                for sample in sorted(set(expected) | set(observed))
                if expected.get(sample) != observed.get(sample)
            }
            raise ValueError(
                f"mode {mode} sample counts differ from original ranges: "
                f"{differences}"
            )


def load_ird_mapping(mapping_path: Path) -> dict[str, str]:
    """Load the validated IRD sample-to-case mapping."""
    frame = pd.read_csv(mapping_path, sep="\t")
    frame = frame[frame["dataset"] == "IRD"]
    mapping = {
        str(row.sample_name): str(int(float(row.case)))
        for row in frame.itertuples(index=False)
    }
    if len(mapping) != len(frame):
        raise ValueError("duplicate IRD sample names in mapping")
    if not mapping:
        raise ValueError("IRD mapping is empty")
    return mapping


def _metric_values_by_patient_draw(
    rows: list[dict[str, object]],
    *,
    metrics: tuple[str, ...],
    positions: np.ndarray,
) -> dict[str, dict[str, np.ndarray]]:
    """Calculate metric rates for every shared patient bootstrap draw."""
    cases = sorted({str(row["case"]) for row in rows})
    rows_by_case = {
        case: [row for row in rows if str(row["case"]) == case]
        for case in cases
    }
    values = {
        metric: {
            "variant": np.empty(len(positions), dtype=float),
            "patient_any": np.empty(len(positions), dtype=float),
            "patient_all": np.empty(len(positions), dtype=float),
        }
        for metric in metrics
    }

    for draw_index, draw in enumerate(positions):
        selected = [rows_by_case[cases[index]] for index in draw]
        flat = [row for patient_rows in selected for row in patient_rows]
        for metric in metrics:
            if metric == "positive_call":
                values[metric]["variant"][draw_index] = sum(
                    str(row["response"]).lower() == "positive"
                    for row in flat
                ) / len(flat)
                values[metric]["patient_any"][draw_index] = sum(
                    any(
                        str(row["response"]).lower() == "positive"
                        for row in patient_rows
                    )
                    for patient_rows in selected
                ) / len(selected)
                values[metric]["patient_all"][draw_index] = sum(
                    all(
                        str(row["response"]).lower() == "positive"
                        for row in patient_rows
                    )
                    for patient_rows in selected
                ) / len(selected)
                continue

            cutoff = int(metric.removeprefix("top"))
            values[metric]["variant"][draw_index] = sum(
                float(row["adjusted_rank"]) <= cutoff for row in flat
            ) / len(flat)
            values[metric]["patient_any"][draw_index] = sum(
                any(
                    float(row["adjusted_rank"]) <= cutoff
                    for row in patient_rows
                )
                for patient_rows in selected
            ) / len(selected)
            values[metric]["patient_all"][draw_index] = sum(
                all(
                    float(row["adjusted_rank"]) <= cutoff
                    for row in patient_rows
                )
                for patient_rows in selected
            ) / len(selected)
    return values


def paired_bootstrap_differences(
    original_rows: list[dict[str, object]],
    comparison_rows: list[dict[str, object]],
    *,
    metrics: tuple[str, ...] = PAIRED_METRICS,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Estimate comparison-minus-original effects on shared patient draws."""
    original_cases = {str(row["case"]) for row in original_rows}
    comparison_cases = {str(row["case"]) for row in comparison_rows}
    if original_cases != comparison_cases:
        raise ValueError(
            "paired bootstrap requires the same patients in both row sets"
        )
    positions = build_patient_bootstrap_indices(
        sorted(original_cases),
        n_resamples,
        seed,
    )
    original_values = _metric_values_by_patient_draw(
        original_rows,
        metrics=metrics,
        positions=positions,
    )
    comparison_values = _metric_values_by_patient_draw(
        comparison_rows,
        metrics=metrics,
        positions=positions,
    )
    original_point = {
        str(row["metric"]): row
        for row in summarize_metrics(original_rows, DEFAULT_TOPK)
    }
    comparison_point = {
        str(row["metric"]): row
        for row in summarize_metrics(comparison_rows, DEFAULT_TOPK)
    }

    result: dict[str, dict[str, float]] = {}
    for metric in metrics:
        original_metric = original_point[metric]
        comparison_metric = comparison_point[metric]
        row: dict[str, float] = {
            "original_variant_rate": (
                float(original_metric["variant_hits"])
                / float(original_metric["variant_total"])
            ),
            "comparison_variant_rate": (
                float(comparison_metric["variant_hits"])
                / float(comparison_metric["variant_total"])
            ),
            "original_patient_any_rate": (
                float(original_metric["patient_any_hits"])
                / float(original_metric["patient_total"])
            ),
            "comparison_patient_any_rate": (
                float(comparison_metric["patient_any_hits"])
                / float(comparison_metric["patient_total"])
            ),
            "original_patient_all_rate": (
                float(original_metric["patient_all_hits"])
                / float(original_metric["patient_total"])
            ),
            "comparison_patient_all_rate": (
                float(comparison_metric["patient_all_hits"])
                / float(comparison_metric["patient_total"])
            ),
        }
        for population in ("variant", "patient_any", "patient_all"):
            difference = (
                comparison_values[metric][population]
                - original_values[metric][population]
            )
            row[f"{population}_difference"] = (
                row[f"comparison_{population}_rate"]
                - row[f"original_{population}_rate"]
            )
            row[f"{population}_ci_low"] = float(
                np.percentile(difference, 2.5)
            )
            row[f"{population}_ci_high"] = float(
                np.percentile(difference, 97.5)
            )
        result[metric] = row
    return result


def _response_counts(samples: list[dict[str, object]]) -> dict[str, int]:
    return dict(
        sorted(
            Counter(
                str(record["response"])
                for sample in samples
                for record in sample["records"]
            ).items()
        )
    )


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
            cwd=Path(__file__).resolve().parents[1],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def evaluate_all_modes(
    *,
    original_results_path: Path,
    original_ranges_path: Path,
    split_paths: dict[str, Path],
    ranges_paths: dict[str, Path],
    causal_rows: list[dict[str, object]],
    sample_to_case: dict[str, str],
    n_resamples: int,
    seed: int,
) -> tuple[
    dict[str, dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    """Evaluate the original and all ablation modes with shared settings."""
    original_samples = read_results_by_sample(
        original_ranges_path,
        original_results_path,
        "IRD",
    )
    original_result = evaluate_cohort(
        dataset="IRD",
        causal_rows=causal_rows,
        sample_to_case=sample_to_case,
        ranges_path=original_ranges_path,
        results_path=original_results_path,
        excluded_consequences=IRD_EXCLUDED_CONSEQUENCES,
        n_resamples=n_resamples,
        seed=seed,
        samples=original_samples,
    )
    results: dict[str, dict[str, object]] = {
        "original": {
            **original_result,
            "samples": original_samples,
        }
    }
    for mode in IRD_MODE_ORDER:
        samples = read_results_by_sample(
            ranges_paths[mode],
            split_paths[mode],
            "IRD",
        )
        results[mode] = {
            **evaluate_cohort(
                dataset="IRD",
                causal_rows=causal_rows,
                sample_to_case=sample_to_case,
                ranges_path=ranges_paths[mode],
                results_path=split_paths[mode],
                excluded_consequences=IRD_EXCLUDED_CONSEQUENCES,
                n_resamples=n_resamples,
                seed=seed,
                samples=samples,
            ),
            "samples": samples,
        }

    metric_rows = []
    per_variant_rows: list[dict[str, object]] = []
    filter_counts: list[dict[str, object]] = []
    paired_rows: list[dict[str, object]] = []
    for mode, result in results.items():
        for row in result["metrics"]:
            metric_rows.append({"mode": mode, **row})
        for row in result["rows"]:
            per_variant_rows.append({"mode": mode, "subset": "full", **row})
        for (consequence, dropped), count in result[
            "filter_counts"
        ].items():
            filter_counts.append(
                {
                    "mode": mode,
                    "consequence": consequence,
                    "drop": dropped,
                    "count": count,
                }
            )
        if mode != "original":
            paired = paired_bootstrap_differences(
                original_result["rows"],
                result["rows"],
                n_resamples=n_resamples,
                seed=seed,
            )
            for metric, values in paired.items():
                paired_rows.append(
                    {
                        "comparison": mode,
                        "baseline": "original",
                        "metric": metric,
                        **values,
                    }
                )
    return results, metric_rows, per_variant_rows, filter_counts, paired_rows


def write_outputs(
    *,
    output_dir: Path,
    results: dict[str, dict[str, object]],
    metric_rows: list[dict[str, object]],
    per_variant_rows: list[dict[str, object]],
    filter_counts: list[dict[str, object]],
    paired_rows: list[dict[str, object]],
    run_metadata: dict[str, object],
) -> None:
    """Persist all split, audit, metric, and paired-comparison outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metric_rows).to_csv(
        output_dir / "metrics.tsv",
        sep="\t",
        index=False,
    )
    pd.DataFrame(per_variant_rows).to_csv(
        output_dir / "per_variant.tsv",
        sep="\t",
        index=False,
    )
    pd.DataFrame(filter_counts).to_csv(
        output_dir / "consequence_filter_counts.tsv",
        sep="\t",
        index=False,
    )
    pd.DataFrame(paired_rows).to_csv(
        output_dir / "PAIRED_DIFFERENCES.tsv",
        sep="\t",
        index=False,
    )
    summary = {
        "dataset": "IRD",
        "mode_order": list(IRD_MODE_ORDER),
        "modes": {
            mode: {
                "sample_count": result["sample_count"],
                "mapped_sample_count": result["mapped_sample_count"],
                "response_counts": _response_counts(result["samples"]),
                "nonstandard_responses": _nonstandard_response_counts(
                    result["samples"]
                ),
                "positive_call_summary": result["positive_call_summary"],
                "metrics": _metric_rows_by_subset(result["metrics"]),
            }
            for mode, result in results.items()
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--combined-results",
        type=Path,
        default=(
            VIPER_ROOT
            / "data"
            / "decontam"
            / "20261126"
            / "results"
            / "IRD-infer-all.jsonl"
        ),
    )
    parser.add_argument(
        "--prompt-archive",
        type=Path,
        default=(
            VIPER_ROOT
            / "audit"
            / "VIPER_prompt_ablation_testsets_20261209.tar.gz"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            VIPER_ROOT
            / "audit"
            / "prompt_ablation_evaluation_IRD_20261209"
        ),
    )
    parser.add_argument(
        "--original-results",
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
        "--original-ranges",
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
        "--ird-mapping",
        type=Path,
        default=(
            VIPER_ROOT
            / "audit"
            / "decontam_evaluation_20261130"
            / "sample_case_mapping.tsv"
        ),
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.bootstrap_replicates < 1:
        raise ValueError("--bootstrap-replicates must be positive")

    original_ranges = pd.read_csv(args.original_ranges)
    expected_counts = {
        "database-masked": int(original_ranges["line_count"].sum()),
        "phenotype-generic": int(original_ranges["line_count"].sum()),
        "phenotype-hpo": int(original_ranges["line_count"].sum()),
        "phenotype-removed": int(original_ranges["line_count"].sum()),
        "phenotype-shuffled": int(original_ranges["line_count"].sum()),
    }
    split_dir = args.output_dir / "split-results"
    split_paths = split_combined_result_file(
        args.combined_results,
        expected_counts,
        split_dir,
    )
    ablation_ranges, ranges_paths = validate_split_results_against_prompts(
        archive_path=args.prompt_archive,
        split_paths=split_paths,
        output_dir=args.output_dir,
    )
    validate_ranges_against_original(
        original_ranges=original_ranges,
        ablation_ranges=ablation_ranges,
    )

    causal_rows = load_ird_causal_rows(args.ird_summary)
    sample_to_case = load_ird_mapping(args.ird_mapping)
    if set(sample_to_case.values()) != {
        str(row["case"]) for row in causal_rows
    }:
        raise ValueError(
            "IRD sample-to-case mapping does not cover exactly "
            "the causal cases"
        )

    (
        results,
        metric_rows,
        per_variant_rows,
        filter_counts,
        paired_rows,
    ) = evaluate_all_modes(
        original_results_path=args.original_results,
        original_ranges_path=args.original_ranges,
        split_paths=split_paths,
        ranges_paths=ranges_paths,
        causal_rows=causal_rows,
        sample_to_case=sample_to_case,
        n_resamples=args.bootstrap_replicates,
        seed=args.seed,
    )

    input_paths = [
        args.combined_results,
        args.prompt_archive,
        args.original_results,
        args.original_ranges,
        args.ird_summary,
        args.ird_mapping,
        *split_paths.values(),
        *ranges_paths.values(),
    ]
    run_metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_revision": _git_revision(),
        "arguments": {
            key: str(value) for key, value in vars(args).items()
        },
        "mode_order": list(IRD_MODE_ORDER),
        "expected_records_per_mode": expected_counts,
        "total_combined_records": sum(expected_counts.values()),
        "prompt_input_messages_checked": PROMPT_INPUT_MESSAGES,
        "prompt_validation": (
            "Every result was matched by mode, lexicographically ordered "
            "sample file, line, and all 32 input messages."
        ),
        "bootstrap": {
            "unit": "patient",
            "method": "percentile",
            "replicates": args.bootstrap_replicates,
            "seed": args.seed,
            "paired_comparisons_use_shared_draws": True,
        },
        "ird_excluded_consequences": sorted(
            IRD_EXCLUDED_CONSEQUENCES
        ),
        "inputs": {
            str(path): _input_metadata(path) for path in input_paths
        },
    }
    write_outputs(
        output_dir=args.output_dir,
        results=results,
        metric_rows=metric_rows,
        per_variant_rows=per_variant_rows,
        filter_counts=filter_counts,
        paired_rows=paired_rows,
        run_metadata=run_metadata,
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir.resolve()),
                "mode_order": list(IRD_MODE_ORDER),
                "records_per_mode": expected_counts,
                "prompt_validation": "passed",
                "bootstrap_replicates": args.bootstrap_replicates,
                "seed": args.seed,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
