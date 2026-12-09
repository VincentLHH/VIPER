#!/usr/bin/env python3
"""Split and evaluate the IEI prompt-ablation inference results.

IEI inference was submitted in two batches. The first contains
database-masked, phenotype-iei, and phenotype-hpo; the second contains
phenotype-removed and phenotype-shuffled. This script verifies all inferred
prompts against the archived test sets and evaluates the original and ablated
runs with the established IEI ranking and patient-cluster bootstrap code.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import pandas as pd

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate_decontam_results import (
    IEI_EXCLUDED_CONSEQUENCES,
    VIPER_ROOT,
    _metric_rows_by_subset,
    _nonstandard_response_counts,
    evaluate_cohort,
    load_iei_causal_rows,
    load_iei_sample_map,
    read_results_by_sample,
    sha256_file,
)
from scripts.evaluate_prompt_ablation_results import (
    assert_result_matches_prompt,
    paired_bootstrap_differences,
    split_combined_result_file,
)


IEI_MODE_ORDER = (
    "database-masked",
    "phenotype-iei",
    "phenotype-hpo",
    "phenotype-removed",
    "phenotype-shuffled",
)
IEI_BATCH_MODES = {
    "sub1": IEI_MODE_ORDER[:3],
    "sub2": IEI_MODE_ORDER[3:],
}
PROMPT_DATASET = "IEI"


def split_iei_result_batches(
    batch_paths: dict[str, Path],
    expected_counts: dict[str, int],
    output_dir: Path,
) -> dict[str, Path]:
    """Split the two IEI inference batches into five mode-specific files."""
    if set(batch_paths) != set(IEI_BATCH_MODES):
        raise ValueError(
            "batch_paths must define exactly sub1 and sub2"
        )
    paths: dict[str, Path] = {}
    for batch_name in ("sub1", "sub2"):
        modes = IEI_BATCH_MODES[batch_name]
        batch_counts = {mode: expected_counts[mode] for mode in modes}
        batch_paths_by_mode = split_combined_result_file(
            batch_paths[batch_name],
            batch_counts,
            output_dir,
            mode_order=modes,
            output_prefix=PROMPT_DATASET,
        )
        paths.update(batch_paths_by_mode)
    return {mode: paths[mode] for mode in IEI_MODE_ORDER}


def build_positive_propensity_rows(
    results: dict[str, dict[str, object]],
) -> list[dict[str, object]]:
    """Summarize positive rates before and after consequence filtering."""
    rows = []
    for mode, result in results.items():
        response_counts = Counter(
            str(record["response"])
            for sample in result["samples"]
            for record in sample["records"]
        )
        all_total = sum(response_counts.values())
        all_positive = response_counts.get("positive", 0)
        ranked_total = sum(
            count
            for (_, dropped), count in result["filter_counts"].items()
            if not dropped
        )
        ranked_positive = sum(result["positive_calls_by_case"].values())
        if all_total == 0 or ranked_total == 0:
            raise ValueError(f"mode {mode} has no evaluable candidates")
        rows.append(
            {
                "mode": mode,
                "all_positive": all_positive,
                "all_total": all_total,
                "all_positive_pct": 100.0 * all_positive / all_total,
                "ranked_positive": ranked_positive,
                "ranked_total": ranked_total,
                "ranked_positive_pct": (
                    100.0 * ranked_positive / ranked_total
                ),
            }
        )
    return rows


def _prompt_members_by_mode(
    archive_path: Path,
) -> dict[str, list[tarfile.TarInfo]]:
    """Return archived IEI prompt members ordered by mode and sample name."""
    members = {mode: [] for mode in IEI_MODE_ORDER}
    unexpected = []
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            if not member.isfile() or not member.name.endswith(".jsonl"):
                continue
            parts = PurePosixPath(member.name).parts
            if PROMPT_DATASET not in parts:
                continue
            dataset_index = parts.index(PROMPT_DATASET)
            if dataset_index + 1 >= len(parts):
                unexpected.append(member.name)
                continue
            mode = parts[dataset_index + 1]
            if mode not in members:
                unexpected.append(member.name)
                continue
            members[mode].append(member)
    if unexpected:
        raise ValueError(
            "archive contains unexpected IEI JSONL paths: "
            f"{unexpected[:5]}"
        )
    if any(not mode_members for mode_members in members.values()):
        raise ValueError("one or more IEI ablation modes are absent")
    for mode in IEI_MODE_ORDER:
        members[mode].sort(key=lambda member: member.name)
    return members


def _sample_name(member: tarfile.TarInfo) -> str:
    filename = PurePosixPath(member.name).name
    if not filename.endswith(".jsonl"):
        raise ValueError(f"not a JSONL prompt file: {member.name}")
    return filename.removesuffix(".jsonl")


def validate_iei_results_against_prompts(
    *,
    archive_path: Path,
    split_paths: dict[str, Path],
    output_dir: Path,
    sample_order: list[str],
) -> tuple[dict[str, list[dict[str, object]]], dict[str, Path]]:
    """Verify each split result against all 32 archived input messages."""
    members_by_mode = _prompt_members_by_mode(archive_path)
    selected_members = [
        member
        for mode in IEI_MODE_ORDER
        for member in members_by_mode[mode]
    ]
    selected_members.sort(key=lambda member: member.offset)

    ranges_by_mode: dict[str, list[dict[str, object]]] = {}
    ranges_paths: dict[str, Path] = {}
    range_dir = output_dir / "ranges"
    range_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="viper-iei-prompt-audit-"
    ) as temporary_root_text:
        temporary_root = Path(temporary_root_text)
        with tarfile.open(archive_path, "r:gz") as archive:
            archive.extractall(
                temporary_root,
                members=selected_members,
            )
        for mode in IEI_MODE_ORDER:
            sample_ranges = []
            members_by_sample = {
                _sample_name(member): member
                for member in members_by_mode[mode]
            }
            if set(members_by_sample) != set(sample_order):
                raise ValueError(
                    f"mode {mode} prompt files do not match mapped samples"
                )
            result_path = split_paths[mode]
            with result_path.open(encoding="utf-8") as result_handle:
                for sample in sample_order:
                    member = members_by_sample[sample]
                    prompt_path = temporary_root / member.name
                    line_count = 0
                    with prompt_path.open(encoding="utf-8") as prompt_handle:
                        for prompt_line_number, prompt_line in enumerate(
                            prompt_handle,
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
                            assert_result_matches_prompt(
                                json.loads(result_line),
                                json.loads(prompt_line),
                                context=(
                                    f"mode {mode}, "
                                    f"{member.name}:{prompt_line_number}"
                                ),
                            )
                            line_count += 1
                    if line_count == 0:
                        raise ValueError(
                            f"empty IEI prompt file: {member.name}"
                        )
                    sample_ranges.append(
                        {
                            "sample_name": _sample_name(member),
                            "line_count": line_count,
                        }
                    )
                if next(result_handle, None) is not None:
                    raise ValueError(
                        f"mode {mode} contains records beyond prompt files"
                    )
            ranges_by_mode[mode] = sample_ranges
            ranges_path = range_dir / f"IEI-{mode}-ranges.csv"
            pd.DataFrame(sample_ranges).to_csv(ranges_path, index=False)
            ranges_paths[mode] = ranges_path
    return ranges_by_mode, ranges_paths


def validate_ranges_against_mapped_original(
    *,
    original_ranges: pd.DataFrame,
    sample_order: list[str],
    ablation_ranges: dict[str, list[dict[str, object]]],
) -> None:
    """Check ablation prompt order and counts against the mapped IEI cohort."""
    original_by_sample = {
        str(row.sample_name): int(row.line_count)
        for row in original_ranges.itertuples(index=False)
    }
    missing = set(sample_order) - set(original_by_sample)
    if missing:
        raise ValueError(
            f"mapped IEI samples absent from original ranges: {sorted(missing)}"
        )
    expected = {
        sample: original_by_sample[sample]
        for sample in sample_order
    }
    for mode, rows in ablation_ranges.items():
        observed = {
            str(row["sample_name"]): int(row["line_count"])
            for row in rows
        }
        if list(observed) != sample_order:
            raise ValueError(
                f"mode {mode} does not follow the original sample order"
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


def evaluate_modes(
    *,
    original_results: Path,
    original_ranges: Path,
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
    """Evaluate original and all IEI prompt-ablation modes."""
    all_original_samples = read_results_by_sample(
        original_ranges,
        original_results,
        "IEI",
    )
    original_samples = [
        sample
        for sample in all_original_samples
        if str(sample["sample_name"]) in sample_to_case
    ]
    if len(original_samples) != len(sample_to_case):
        raise ValueError(
            "mapped IEI samples do not match the original result ranges"
        )
    original_result = evaluate_cohort(
        dataset="IEI",
        causal_rows=causal_rows,
        sample_to_case=sample_to_case,
        ranges_path=original_ranges,
        results_path=original_results,
        excluded_consequences=IEI_EXCLUDED_CONSEQUENCES,
        n_resamples=n_resamples,
        seed=seed,
        samples=original_samples,
    )
    results = {
        "original": {**original_result, "samples": original_samples}
    }
    for mode in IEI_MODE_ORDER:
        samples = read_results_by_sample(
            ranges_paths[mode],
            split_paths[mode],
            "IEI",
        )
        results[mode] = {
            **evaluate_cohort(
                dataset="IEI",
                causal_rows=causal_rows,
                sample_to_case=sample_to_case,
                ranges_path=ranges_paths[mode],
                results_path=split_paths[mode],
                excluded_consequences=IEI_EXCLUDED_CONSEQUENCES,
                n_resamples=n_resamples,
                seed=seed,
                samples=samples,
            ),
            "samples": samples,
        }

    metric_rows = []
    per_variant_rows = []
    filter_rows = []
    paired_rows = []
    for mode, result in results.items():
        for row in result["metrics"]:
            metric_rows.append({"mode": mode, **row})
        for row in result["rows"]:
            per_variant_rows.append({"mode": mode, "subset": "full", **row})
        for (consequence, dropped), count in result[
            "filter_counts"
        ].items():
            filter_rows.append(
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
    return (
        results,
        metric_rows,
        per_variant_rows,
        filter_rows,
        paired_rows,
    )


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


def _key_metrics_table(metric_rows: list[dict[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame(metric_rows)
    selected = frame[
        frame["metric"].isin(("positive_call", "top1", "top5", "top10"))
    ].copy()
    selected["rate_pct"] = (
        100.0
        * selected["variant_hits"].astype(float)
        / selected["variant_total"].astype(float)
    )
    for column in (
        "variant_ci_low",
        "variant_ci_high",
        "patient_any_ci_low",
        "patient_any_ci_high",
        "patient_all_ci_low",
        "patient_all_ci_high",
    ):
        selected[column.replace("_ci_", "_ci_pct_")] = (
            100.0 * selected[column].astype(float)
        )
    return selected[
        [
            "mode",
            "metric",
            "variant_hits",
            "variant_total",
            "rate_pct",
            "variant_ci_pct_low",
            "variant_ci_pct_high",
            "patient_any_hits",
            "patient_any_ci_pct_low",
            "patient_any_ci_pct_high",
            "patient_all_hits",
            "patient_all_ci_pct_low",
            "patient_all_ci_pct_high",
        ]
    ]


def write_outputs(
    *,
    output_dir: Path,
    results: dict[str, dict[str, object]],
    metric_rows: list[dict[str, object]],
    per_variant_rows: list[dict[str, object]],
    filter_rows: list[dict[str, object]],
    paired_rows: list[dict[str, object]],
    propensity_rows: list[dict[str, object]],
    run_metadata: dict[str, object],
) -> None:
    """Persist IEI split, audit, metric, and paired-comparison outputs."""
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
    pd.DataFrame(filter_rows).to_csv(
        output_dir / "consequence_filter_counts.tsv",
        sep="\t",
        index=False,
    )
    pd.DataFrame(paired_rows).to_csv(
        output_dir / "PAIRED_DIFFERENCES.tsv",
        sep="\t",
        index=False,
    )
    pd.DataFrame(propensity_rows).to_csv(
        output_dir / "POSITIVE_PROPENSITY.tsv",
        sep="\t",
        index=False,
    )
    _key_metrics_table(metric_rows).to_csv(
        output_dir / "KEY_METRICS.tsv",
        sep="\t",
        index=False,
    )
    summary = {
        "dataset": "IEI",
        "mode_order": list(IEI_MODE_ORDER),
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
        "--sub1-results",
        type=Path,
        default=(
            VIPER_ROOT
            / "data"
            / "decontam"
            / "20261126"
            / "results"
            / "IEI-infer-sub1.jsonl"
        ),
    )
    parser.add_argument(
        "--sub2-results",
        type=Path,
        default=(
            VIPER_ROOT
            / "data"
            / "decontam"
            / "20261126"
            / "results"
            / "IEI-infer-sub2.jsonl"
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
            / "prompt_ablation_evaluation_IEI_20261209"
        ),
    )
    parser.add_argument(
        "--original-results",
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
        "--original-ranges",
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
        "--iei-sample-map",
        type=Path,
        default=VIPER_ROOT / "data" / "sample_id_map.csv",
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.bootstrap_replicates < 1:
        raise ValueError("--bootstrap-replicates must be positive")

    causal_rows = load_iei_causal_rows(args.iei_s2)
    sample_to_case = load_iei_sample_map(
        args.iei_sample_map,
        causal_rows,
    )
    original_ranges = pd.read_csv(args.original_ranges)
    original_by_sample = {
        str(row.sample_name): int(row.line_count)
        for row in original_ranges.itertuples(index=False)
    }
    sample_order = [
        str(row.sample_name)
        for row in original_ranges.itertuples(index=False)
        if str(row.sample_name) in sample_to_case
    ]
    if set(sample_order) != set(sample_to_case):
        raise ValueError(
            "mapped IEI sample set does not match the original range order"
        )
    missing = set(sample_to_case) - set(original_by_sample)
    if missing:
        raise ValueError(
            f"mapped IEI samples absent from original ranges: {sorted(missing)}"
        )
    expected_count = sum(
        original_by_sample[sample] for sample in sample_to_case
    )
    expected_counts = {
        mode: expected_count for mode in IEI_MODE_ORDER
    }
    split_paths = split_iei_result_batches(
        {
            "sub1": args.sub1_results,
            "sub2": args.sub2_results,
        },
        expected_counts,
        args.output_dir / "split-results",
    )
    ablation_ranges, ranges_paths = validate_iei_results_against_prompts(
        archive_path=args.prompt_archive,
        split_paths=split_paths,
        output_dir=args.output_dir,
        sample_order=sample_order,
    )
    validate_ranges_against_mapped_original(
        original_ranges=original_ranges,
        sample_order=sample_order,
        ablation_ranges=ablation_ranges,
    )

    (
        results,
        metric_rows,
        per_variant_rows,
        filter_rows,
        paired_rows,
    ) = evaluate_modes(
        original_results=args.original_results,
        original_ranges=args.original_ranges,
        split_paths=split_paths,
        ranges_paths=ranges_paths,
        causal_rows=causal_rows,
        sample_to_case=sample_to_case,
        n_resamples=args.bootstrap_replicates,
        seed=args.seed,
    )
    propensity_rows = build_positive_propensity_rows(results)

    input_paths = [
        args.sub1_results,
        args.sub2_results,
        args.prompt_archive,
        args.original_results,
        args.original_ranges,
        args.iei_s2,
        args.iei_sample_map,
        *split_paths.values(),
        *ranges_paths.values(),
    ]
    run_metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_revision": _git_revision(),
        "arguments": {
            key: str(value) for key, value in vars(args).items()
        },
        "mode_order": list(IEI_MODE_ORDER),
        "batch_modes": {
            batch: list(modes)
            for batch, modes in IEI_BATCH_MODES.items()
        },
        "expected_records_per_mode": expected_counts,
        "total_combined_records": 3 * expected_count + 2 * expected_count,
        "prompt_input_messages_checked": 32,
        "prompt_validation": (
            "Every result was matched by mode, original sample-range order, "
            "line, and all 32 input messages."
        ),
        "bootstrap": {
            "unit": "patient",
            "method": "percentile",
            "replicates": args.bootstrap_replicates,
            "seed": args.seed,
            "paired_comparisons_use_shared_draws": True,
        },
        "iei_excluded_consequences": sorted(
            IEI_EXCLUDED_CONSEQUENCES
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
        filter_rows=filter_rows,
        paired_rows=paired_rows,
        propensity_rows=propensity_rows,
        run_metadata=run_metadata,
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir.resolve()),
                "mode_order": list(IEI_MODE_ORDER),
                "batch_modes": {
                    batch: list(modes)
                    for batch, modes in IEI_BATCH_MODES.items()
                },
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
