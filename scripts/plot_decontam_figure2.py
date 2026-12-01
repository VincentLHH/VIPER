#!/usr/bin/env python3
"""Generate VIPER-Decontam Fig. 2 and related performance panels."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/viper-mpl")

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from scripts.evaluate_decontam_results import (
    IEI_EXCLUDED_CONSEQUENCES,
    rank_sample_records,
    read_results_by_sample,
)


CODE_ROOT = Path(__file__).resolve().parents[1]


def find_viper_root() -> Path:
    """Locate the VIPER project from a checkout or linked worktree."""
    for parent in (CODE_ROOT, *CODE_ROOT.parents):
        if (parent / "data").is_dir() and (parent / "revision").is_dir():
            return parent
    raise RuntimeError("could not locate VIPER project root")


VIPER_ROOT = find_viper_root()

MODEL_COLUMNS_IEI = {
    "Base": 14,
    "VIPER-Full": 17,
    "GeneT": 20,
    "Xrare observed": 23,
    "Xrare rank-augmented": 24,
    "Exomiser": 27,
    "PHIVE": 30,
    "PhenIX": 33,
}

MODEL_COLUMNS_IRD = {
    "Base": 12,
    "VIPER-Full": 9,
    "GeneT": 28,
    "Xrare": 15,
    "Exomiser": 19,
    "PHIVE": 22,
    "PhenIX": 25,
}


def _normalize_cpra(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.replace(r"\s+", "", regex=True)
        .str.upper()
    )


def _decontam_ranks(per_variant_path: Path, dataset: str) -> pd.DataFrame:
    frame = pd.read_csv(per_variant_path, sep="\t")
    frame = frame[frame["dataset"] == dataset].copy()
    frame["patient"] = frame["case"].astype(str)
    frame["cpra"] = _normalize_cpra(frame["cpra"])
    return frame[["patient", "cpra", "adjusted_rank"]].rename(
        columns={"adjusted_rank": "VIPER-Decontam"}
    )


def build_iei_rank_table(
    per_variant_path: Path,
    s2_path: Path,
) -> pd.DataFrame:
    s2 = pd.read_excel(s2_path, sheet_name="S2", header=3)
    result = pd.DataFrame(
        {
            "dataset": "IEI",
            "patient": s2.iloc[:, 0].astype(int).astype(str),
            "cpra": _normalize_cpra(s2.iloc[:, 1]),
            "gene": s2.iloc[:, 2].astype(str).str.upper(),
        }
    )
    for name, position in MODEL_COLUMNS_IEI.items():
        result[name] = pd.to_numeric(s2.iloc[:, position], errors="coerce")

    new = _decontam_ranks(per_variant_path, "IEI")
    result = result.merge(
        new,
        on=["patient", "cpra"],
        how="left",
        validate="one_to_one",
    )
    if result["VIPER-Decontam"].isna().any():
        raise ValueError("one or more IEI causal rows lack a Decontam rank")
    return result


def build_ird_rank_table(
    per_variant_path: Path,
    ird_summary_path: Path,
) -> pd.DataFrame:
    summary = pd.read_excel(ird_summary_path, sheet_name="Sheet1", header=1)
    result = pd.DataFrame(
        {
            "dataset": "IRD",
            "patient": summary["case_ID"].astype(int).astype(str),
            "cpra": _normalize_cpra(summary["cpra"]),
            "gene": summary["Gene"].astype(str).str.upper(),
        }
    )
    for name, position in MODEL_COLUMNS_IRD.items():
        result[name] = pd.to_numeric(
            summary.iloc[:, position],
            errors="coerce",
        )

    new = _decontam_ranks(per_variant_path, "IRD")
    result = result.merge(
        new,
        on=["patient", "cpra"],
        how="left",
        validate="one_to_one",
    )
    if result["VIPER-Decontam"].isna().any():
        raise ValueError("one or more IRD causal rows lack a Decontam rank")
    return result


def build_subset_table(s2_path: Path) -> pd.DataFrame:
    s2 = pd.read_excel(s2_path, sheet_name="S2", header=3)
    table = pd.DataFrame(
        {
            "patient": s2.iloc[:, 0].astype(int).astype(str),
            "cpra": _normalize_cpra(s2.iloc[:, 1]),
        }
    )
    positions = {
        "incomp_pen": 7,
        "same_gene_het_pheno": 8,
        "cvid_distinct_var": 9,
        "same_var_het_pheno": 10,
        "comp_het": 11,
    }
    for name, position in positions.items():
        table[name] = s2.iloc[:, position].fillna(0).astype(bool)
    return table


def build_candidate_counts(
    per_variant_path: Path,
    inference_results_path: Path,
    sample_ranges_path: Path,
    sample_map_path: Path,
    legacy_counts_path: Path,
    s2_path: Path,
) -> pd.DataFrame:
    sample_map = pd.read_csv(sample_map_path, encoding="utf-8-sig")
    case_by_sample = {
        str(row.CASE_ID): str(int(row.CASE_NUM_ID))
        for row in sample_map.itertuples(index=False)
    }
    samples = read_results_by_sample(
        sample_ranges_path,
        inference_results_path,
        "IEI",
    )
    new_counts = {}
    for sample in samples:
        patient = case_by_sample.get(str(sample["sample_name"]))
        if patient is None:
            continue
        ranked = rank_sample_records(
            sample["records"],
            IEI_EXCLUDED_CONSEQUENCES,
        )
        new_counts[patient] = sum(
            record["response"] == "positive" for record in ranked
        )

    s2 = pd.read_excel(s2_path, sheet_name="S2", header=3)
    order = (
        s2.iloc[:, 0]
        .astype(int)
        .astype(str)
        .drop_duplicates()
        .tolist()
    )
    legacy = pd.read_excel(legacy_counts_path, sheet_name="CandidateCounts")
    sample_ids = (
        pd.read_excel(legacy_counts_path, sheet_name="Upset")["sample_id"]
        .astype(str)
        .tolist()
    )
    if len(legacy) != len(order) or sample_ids != order:
        raise ValueError("candidate count order does not match S2")

    result = pd.DataFrame({"patient": order})
    result["VIPER-Decontam"] = result["patient"].map(new_counts)
    if result["VIPER-Decontam"].isna().any():
        raise ValueError("missing VIPER-Decontam candidate count")
    if int(result["VIPER-Decontam"].sum()) != 2047:
        raise ValueError("unexpected VIPER-Decontam candidate count")

    legacy = legacy.rename(
        columns={"VIPER": "VIPER-Full", "Phenix": "PhenIX"}
    )
    for column in [
        "Original(input)",
        "VIPER-Full",
        "GeneT",
        "Xrare",
        "Exomiser",
        "PHIVE",
        "PhenIX",
    ]:
        result[column] = legacy[column].to_numpy()
    return result


def _subset_rank_rows(
    rank_table: pd.DataFrame,
    subset_table: pd.DataFrame,
    subset_name: str,
) -> pd.DataFrame:
    if subset_name not in subset_table.columns:
        raise KeyError(f"unknown subset: {subset_name}")
    members = subset_table[subset_table[subset_name]][["patient", "cpra"]]
    result = rank_table.merge(
        members,
        on=["patient", "cpra"],
        how="inner",
        validate="one_to_one",
    )
    if result.empty:
        raise ValueError(f"subset {subset_name} selected no rows")
    return result


def subset_rank_legacy_stats(
    rank_table: pd.DataFrame,
    subset_table: pd.DataFrame,
    subset_name: str,
    reference: str = "VIPER-Decontam",
) -> pd.DataFrame:
    rows = _subset_rank_rows(rank_table, subset_table, subset_name)
    models = [
        "VIPER-Decontam",
        "Base",
        "GeneT",
        "Xrare observed",
        "Xrare rank-augmented",
        "Exomiser",
        "PHIVE",
        "PhenIX",
    ]
    records = []
    for model in models:
        if model == reference:
            p_value = 1.0
            paired_n = len(rows)
        else:
            paired = rows[[reference, model]].dropna()
            paired_n = len(paired)
            differences = paired[reference] - paired[model]
            if paired_n < 3 or (differences == 0).all():
                p_value = 1.0
            else:
                p_value = float(
                    stats.wilcoxon(
                        paired[reference],
                        paired[model],
                        alternative="two-sided",
                    ).pvalue
                )
        records.append(
            {
                "model": model,
                "n": paired_n,
                "p_raw": p_value,
                "top10_recall": float((rows[model] <= 10).mean()),
            }
        )
    result = pd.DataFrame(records)
    result["p_bh"] = multipletests(result["p_raw"], method="fdr_bh")[1]
    return result


def subset_top10_patient_bootstrap(
    rank_table: pd.DataFrame,
    subset_table: pd.DataFrame,
    subset_name: str,
    *,
    reference: str = "VIPER-Decontam",
    n_resamples: int = 10_000,
    seed: int = 42,
) -> pd.DataFrame:
    rows = _subset_rank_rows(rank_table, subset_table, subset_name)
    models = [
        "VIPER-Decontam",
        "Base",
        "GeneT",
        "Xrare observed",
        "Xrare rank-augmented",
        "Exomiser",
        "PHIVE",
        "PhenIX",
    ]
    patients = sorted(rows["patient"].unique())
    patient_index = {patient: index for index, patient in enumerate(patients)}
    patient_counts = np.zeros((len(patients), len(rows)), dtype=np.int16)
    for row_index, patient in enumerate(rows["patient"]):
        patient_counts[patient_index[patient], row_index] = 1
    rng = np.random.default_rng(seed)
    draws = rng.integers(
        0,
        len(patients),
        size=(n_resamples, len(patients)),
    )
    records = []
    for model in models:
        hits = (pd.to_numeric(rows[model], errors="coerce") <= 10).to_numpy(
            dtype=float
        )
        estimate = float(hits.mean())
        bootstrap = []
        for draw in draws:
            weights = patient_counts[draw].sum(axis=0)
            bootstrap.append(float(weights @ hits / weights.sum()))
        low, high = np.percentile(bootstrap, [2.5, 97.5])
        records.append(
            {
                "model": model,
                "estimate": estimate,
                "ci_low": float(low),
                "ci_high": float(high),
                "patients": len(patients),
                "variants": len(rows),
            }
        )
    return pd.DataFrame(records)
