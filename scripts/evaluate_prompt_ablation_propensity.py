#!/usr/bin/env python3
"""Bootstrap positive-call propensity for VIPER prompt ablations.

This is a lightweight companion to the prompt-ablation evaluators. It reads
already generated split-result JSONL files, applies the dataset-specific
consequence filter, and estimates positive-call propensity before and after
filtering with the same patient-cluster bootstrap used for Top-k comparisons.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate_decontam_results import (
    IEI_EXCLUDED_CONSEQUENCES,
    IRD_EXCLUDED_CONSEQUENCES,
    VIPER_ROOT,
    build_patient_bootstrap_indices,
    load_iei_causal_rows,
    load_iei_sample_map,
    rank_sample_records,
    read_results_by_sample,
)
from scripts.evaluate_iei_prompt_ablation_results import IEI_MODE_ORDER
from scripts.evaluate_prompt_ablation_results import (
    IRD_MODE_ORDER,
    load_ird_mapping,
)


PROPENSITY_METRICS = (
    "all_candidate_positive",
    "ranked_candidate_positive",
)


def _rate(
    by_case: dict[str, dict[str, int]],
    cases: list[str],
    *,
    positive_key: str,
    total_key: str,
) -> float:
    positive = sum(by_case[case][positive_key] for case in cases)
    total = sum(by_case[case][total_key] for case in cases)
    if total == 0:
        raise ValueError(f"zero denominator for {positive_key}")
    return positive / total


def summarize_propensity(
    by_case: dict[str, dict[str, int]],
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Summarize positive-call propensity with patient-cluster CIs."""
    cases = sorted(by_case)
    if not cases:
        raise ValueError("positive-propensity input has no patients")
    positions = build_patient_bootstrap_indices(cases, n_resamples, seed)
    result: dict[str, dict[str, float]] = {}
    for metric in PROPENSITY_METRICS:
        positive_key = (
            "all_positive"
            if metric == "all_candidate_positive"
            else "ranked_positive"
        )
        total_key = (
            "all_total"
            if metric == "all_candidate_positive"
            else "ranked_total"
        )
        rates = np.empty(len(positions), dtype=float)
        for draw_index, draw in enumerate(positions):
            sampled_cases = [cases[index] for index in draw]
            rates[draw_index] = _rate(
                by_case,
                sampled_cases,
                positive_key=positive_key,
                total_key=total_key,
            )
        positive = sum(by_case[case][positive_key] for case in cases)
        total = sum(by_case[case][total_key] for case in cases)
        result[metric] = {
            "positive": float(positive),
            "total": float(total),
            "pct": 100.0 * positive / total,
            "ci_low": float(100.0 * np.percentile(rates, 2.5)),
            "ci_high": float(100.0 * np.percentile(rates, 97.5)),
        }
    return result


def paired_bootstrap_propensity(
    original: dict[str, dict[str, int]],
    comparison: dict[str, dict[str, int]],
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Estimate comparison-minus-original propensity on shared patient draws."""
    original_cases = set(original)
    comparison_cases = set(comparison)
    if original_cases != comparison_cases:
        raise ValueError(
            "propensity comparison requires identical patient sets"
        )
    cases = sorted(original)
    positions = build_patient_bootstrap_indices(cases, n_resamples, seed)
    result: dict[str, dict[str, float]] = {}
    for metric in PROPENSITY_METRICS:
        positive_key = (
            "all_positive"
            if metric == "all_candidate_positive"
            else "ranked_positive"
        )
        total_key = (
            "all_total"
            if metric == "all_candidate_positive"
            else "ranked_total"
        )
        differences = np.empty(len(positions), dtype=float)
        for draw_index, draw in enumerate(positions):
            sampled_cases = [cases[index] for index in draw]
            original_rate = _rate(
                original,
                sampled_cases,
                positive_key=positive_key,
                total_key=total_key,
            )
            comparison_rate = _rate(
                comparison,
                sampled_cases,
                positive_key=positive_key,
                total_key=total_key,
            )
            differences[draw_index] = comparison_rate - original_rate
        original_pct = 100.0 * _rate(
            original,
            cases,
            positive_key=positive_key,
            total_key=total_key,
        )
        comparison_pct = 100.0 * _rate(
            comparison,
            cases,
            positive_key=positive_key,
            total_key=total_key,
        )
        result[metric] = {
            "original_pct": original_pct,
            "comparison_pct": comparison_pct,
            "difference": comparison_pct - original_pct,
            "ci_low": float(100.0 * np.percentile(differences, 2.5)),
            "ci_high": float(100.0 * np.percentile(differences, 97.5)),
        }
    return result


def propensity_by_case(
    samples: list[dict[str, object]],
    sample_to_case: dict[str, str],
    excluded_consequences: frozenset[str],
) -> dict[str, dict[str, int]]:
    """Count raw and consequence-filtered positive calls per patient."""
    result = {
        case: {
            "all_positive": 0,
            "all_total": 0,
            "ranked_positive": 0,
            "ranked_total": 0,
        }
        for case in sample_to_case.values()
    }
    for sample in samples:
        sample_name = str(sample["sample_name"])
        case = sample_to_case.get(sample_name)
        if case is None:
            continue
        records = sample["records"]
        result[case]["all_total"] += len(records)
        result[case]["all_positive"] += sum(
            str(record["response"]).lower() == "positive"
            for record in records
        )
        ranked = rank_sample_records(records, excluded_consequences)
        result[case]["ranked_total"] += len(ranked)
        result[case]["ranked_positive"] += sum(
            str(record["response"]).lower() == "positive"
            for record in ranked
        )
    return result


def _load_iei_inputs() -> tuple[
    dict[str, list[dict[str, object]]],
    dict[str, str],
    frozenset[str],
]:
    causal_rows = load_iei_causal_rows(
        VIPER_ROOT
        / "revision"
        / "1209"
        / "Supplementary Tables-20261209.xlsx"
    )
    sample_to_case = load_iei_sample_map(
        VIPER_ROOT / "data" / "sample_id_map.csv",
        causal_rows,
    )
    results = {
        mode: read_results_by_sample(
            VIPER_ROOT
            / "audit"
            / "prompt_ablation_evaluation_IEI_20261209"
            / "ranges"
            / f"IEI-{mode}-ranges.csv",
            VIPER_ROOT
            / "audit"
            / "prompt_ablation_evaluation_IEI_20261209"
            / "split-results"
            / f"IEI-{mode}.jsonl",
            "IEI",
        )
        for mode in IEI_MODE_ORDER
    }
    original_samples = read_results_by_sample(
        VIPER_ROOT
        / "data"
        / "output"
        / "IEI-decontam-261126"
        / "sample_ranges_VIPER.csv",
        VIPER_ROOT
        / "data"
        / "output"
        / "IEI-decontam-261126"
        / "IEI-results.jsonl",
        "IEI",
    )
    results["original"] = [
        sample
        for sample in original_samples
        if str(sample["sample_name"]) in sample_to_case
    ]
    return results, sample_to_case, IEI_EXCLUDED_CONSEQUENCES


def _load_ird_inputs() -> tuple[
    dict[str, list[dict[str, object]]],
    dict[str, str],
    frozenset[str],
]:
    sample_to_case = load_ird_mapping(
        VIPER_ROOT
        / "audit"
        / "decontam_evaluation_20261130"
        / "sample_case_mapping.tsv"
    )
    results = {
        mode: read_results_by_sample(
            VIPER_ROOT
            / "audit"
            / "prompt_ablation_evaluation_IRD_20261209"
            / "ranges"
            / f"IRD-{mode}-ranges.csv",
            VIPER_ROOT
            / "audit"
            / "prompt_ablation_evaluation_IRD_20261209"
            / "split-results"
            / f"IRD-{mode}.jsonl",
            "IRD",
        )
        for mode in IRD_MODE_ORDER
    }
    results["original"] = read_results_by_sample(
        VIPER_ROOT
        / "data"
        / "output"
        / "IRD-decontam-261126"
        / "sample_ranges_IRD.csv",
        VIPER_ROOT
        / "data"
        / "output"
        / "IRD-decontam-261126"
        / "IRD-results.jsonl",
        "IRD",
    )
    return results, sample_to_case, IRD_EXCLUDED_CONSEQUENCES


def _git_revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("IEI", "IRD"), required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.bootstrap_replicates < 1:
        raise ValueError("--bootstrap-replicates must be positive")
    if args.dataset == "IEI":
        samples_by_mode, sample_to_case, excluded = _load_iei_inputs()
        mode_order = ("original", *IEI_MODE_ORDER)
        output_dir = (
            VIPER_ROOT / "audit" / "prompt_ablation_evaluation_IEI_20261209"
        )
    else:
        samples_by_mode, sample_to_case, excluded = _load_ird_inputs()
        mode_order = ("original", *IRD_MODE_ORDER)
        output_dir = (
            VIPER_ROOT / "audit" / "prompt_ablation_evaluation_IRD_20261209"
        )

    by_mode = {
        mode: propensity_by_case(
            samples_by_mode[mode],
            sample_to_case,
            excluded,
        )
        for mode in mode_order
    }
    summary_rows = []
    for mode in mode_order:
        summary = summarize_propensity(
            by_mode[mode],
            n_resamples=args.bootstrap_replicates,
            seed=args.seed,
        )
        summary_rows.append(
            {
                "mode": mode,
                "all_positive": summary["all_candidate_positive"]["positive"],
                "all_total": summary["all_candidate_positive"]["total"],
                "all_positive_pct": summary["all_candidate_positive"]["pct"],
                "all_ci_low": summary["all_candidate_positive"]["ci_low"],
                "all_ci_high": summary["all_candidate_positive"]["ci_high"],
                "ranked_positive": summary[
                    "ranked_candidate_positive"
                ]["positive"],
                "ranked_total": summary[
                    "ranked_candidate_positive"
                ]["total"],
                "ranked_positive_pct": summary[
                    "ranked_candidate_positive"
                ]["pct"],
                "ranked_ci_low": summary[
                    "ranked_candidate_positive"
                ]["ci_low"],
                "ranked_ci_high": summary[
                    "ranked_candidate_positive"
                ]["ci_high"],
            }
        )
    pd.DataFrame(summary_rows).to_csv(
        output_dir / "PROPENSITY_BOOTSTRAP.tsv",
        sep="\t",
        index=False,
    )

    paired_rows = []
    for mode in mode_order[1:]:
        paired = paired_bootstrap_propensity(
            by_mode["original"],
            by_mode[mode],
            n_resamples=args.bootstrap_replicates,
            seed=args.seed,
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
    pd.DataFrame(paired_rows).to_csv(
        output_dir / "PAIRED_PROPENSITY_DIFFERENCES.tsv",
        sep="\t",
        index=False,
    )

    metadata = {
        "dataset": args.dataset,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_revision": _git_revision(),
        "mode_order": list(mode_order),
        "bootstrap": {
            "unit": "patient",
            "method": "percentile",
            "replicates": args.bootstrap_replicates,
            "seed": args.seed,
            "paired_comparisons_use_shared_draws": True,
        },
        "excluded_consequences": sorted(excluded),
    }
    (output_dir / "propensity_run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "output_dir": str(output_dir.resolve()),
                "modes": list(mode_order),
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
