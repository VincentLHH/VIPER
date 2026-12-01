from pathlib import Path

import pandas as pd
import pytest

from scripts.plot_decontam_figure2 import (
    build_iei_rank_table,
    build_ird_rank_table,
    build_subset_table,
)


CODE_ROOT = Path(__file__).resolve().parents[1]
VIPER_ROOT = next(
    parent
    for parent in (CODE_ROOT, *CODE_ROOT.parents)
    if (parent / "data").is_dir() and (parent / "revision").is_dir()
)
PER_VARIANT = (
    VIPER_ROOT
    / "audit"
    / "decontam_evaluation_20261130"
    / "per_variant.tsv"
)
S2 = (
    VIPER_ROOT
    / "revision"
    / "1130"
    / "Supplementary Tables-20261127.xlsx"
)
IRD_SUMMARY = VIPER_ROOT / "data" / "IRD" / "summary-62S.xlsx"


def test_build_iei_rank_table_has_expected_models_and_shape():
    table = build_iei_rank_table(PER_VARIANT, S2)

    assert table.shape[0] == 258
    assert table["patient"].nunique() == 205
    assert list(table.columns[:4]) == ["dataset", "patient", "cpra", "gene"]
    assert "VIPER-Decontam" in table.columns
    assert "VIPER-Full" in table.columns
    assert "PhenIX" in table.columns


def test_build_ird_rank_table_has_expected_shape():
    table = build_ird_rank_table(PER_VARIANT, IRD_SUMMARY)

    assert table.shape[0] == 93
    assert table["patient"].nunique() == 61
    assert "VIPER-Decontam" in table.columns
    assert "GeneT" in table.columns


def test_build_subset_table_preserves_expected_membership():
    table = build_subset_table(S2)
    expected = {
        "cvid_distinct_var": (156, 128),
        "same_gene_het_pheno": (123, 113),
        "same_var_het_pheno": (13, 12),
        "comp_het": (62, 31),
        "incomp_pen": (3, 3),
    }

    for subset, (rows, patients) in expected.items():
        selected = table[table[subset]]
        assert (len(selected), selected["patient"].nunique()) == (
            rows,
            patients,
        )
