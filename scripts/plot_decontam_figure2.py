#!/usr/bin/env python3
"""Generate VIPER-Decontam Fig. 2 and related performance panels."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/viper-mpl")

import pandas as pd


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
