from pathlib import Path

import pandas as pd
import pytest
import matplotlib.pyplot as plt

import scripts.plot_decontam_figure2 as figure_module
from scripts.plot_decontam_figure2 import (
    MODEL_COLORS,
    MODEL_ORDER,
    _format_recall_label,
    build_manifest,
    build_candidate_counts,
    build_iei_rank_table,
    build_ird_rank_table,
    build_subset_table,
    configure_style,
    plot_candidate_count_panel,
    plot_subset_panel,
    plot_topk_panel,
    plot_upset_panel,
    subset_rank_legacy_stats,
    subset_top10_patient_bootstrap,
    _parser,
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
    / "1209"
    / "Supplementary Tables-20261209.xlsx"
)
IRD_SUMMARY = VIPER_ROOT / "data" / "IRD" / "summary-62S.xlsx"
INFERENCE = (
    VIPER_ROOT
    / "data"
    / "output"
    / "IEI-decontam-261126"
    / "IEI-results.jsonl"
)
RANGES = (
    VIPER_ROOT
    / "data"
    / "output"
    / "IEI-decontam-261126"
    / "sample_ranges_VIPER.csv"
)
SAMPLE_MAP = VIPER_ROOT / "data" / "sample_id_map.csv"
LEGACY_COUNTS = (
    VIPER_ROOT
    / "code"
    / "VIPER"
    / "Eval"
    / "combined_results_IEI.xlsx"
)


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


def test_candidate_counts_align_to_205_patients():
    counts = build_candidate_counts(
        PER_VARIANT,
        INFERENCE,
        RANGES,
        SAMPLE_MAP,
        LEGACY_COUNTS,
        S2,
    )

    assert counts.shape[0] == 205
    assert counts["VIPER-Decontam"].sum() == 2047
    assert set(counts.columns) >= {
        "patient",
        "VIPER-Decontam",
        "VIPER-Full",
        "GeneT",
        "Xrare",
        "Exomiser",
        "PHIVE",
        "PhenIX",
    }


def test_legacy_subset_statistics_return_one_row_per_model():
    ranks = build_iei_rank_table(PER_VARIANT, S2)
    subsets = build_subset_table(S2)

    result = subset_rank_legacy_stats(
        ranks,
        subsets,
        "cvid_distinct_var",
    )

    assert set(result["model"]) == {
        "VIPER-Decontam",
        "Base",
        "GeneT",
        "Xrare rank-augmented",
        "Exomiser",
        "PHIVE",
        "PhenIX",
    }
    assert result["p_bh"].between(0, 1).all()


def test_patient_bootstrap_uses_shared_patient_draws():
    ranks = build_iei_rank_table(PER_VARIANT, S2)
    subsets = build_subset_table(S2)

    result = subset_top10_patient_bootstrap(
        ranks,
        subsets,
        "cvid_distinct_var",
        n_resamples=100,
        seed=42,
    )
    vipr = result.set_index("model").loc["VIPER-Decontam"]

    assert vipr["estimate"] == pytest.approx(143 / 156)
    assert 0 <= vipr["ci_low"] <= vipr["ci_high"] <= 1


def test_recall_labels_use_percentage_with_one_decimal():
    assert _format_recall_label(143 / 156) == "91.7%"
    assert _format_recall_label(1.0) == "100.0%"


def test_legacy_subset_significance_is_placed_on_rank_axis(
    tmp_path,
    monkeypatch,
):
    ranks = build_iei_rank_table(PER_VARIANT, S2)
    subsets = build_subset_table(S2)
    captured = {}

    def capture_axis(ax, *args, **kwargs):
        captured["axis"] = ax

    monkeypatch.setattr(
        figure_module,
        "_add_reference_significance_brackets",
        capture_axis,
    )

    plot_subset_panel(
        ranks,
        subsets,
        "cvid_distinct_var",
        "legacy",
        tmp_path / "cvid_legacy",
    )

    assert captured["axis"].get_ylabel() == "Adjusted rank"


def test_style_contract_uses_white_background_and_editable_text():
    configure_style()

    assert plt.rcParams["figure.facecolor"] == "white"
    assert plt.rcParams["axes.facecolor"] == "white"
    assert plt.rcParams["pdf.fonttype"] == 42
    assert plt.rcParams["svg.fonttype"] == "none"
    assert list(MODEL_ORDER)[-1] == "PhenIX"
    assert "Xrare rank-augmented" in MODEL_ORDER
    assert "Xrare observed" not in MODEL_ORDER
    assert "VIPER-Decontam" in MODEL_COLORS


def test_parser_defaults_to_current_revision_and_figure_output():
    args = _parser().parse_args([])

    assert args.s2.name == "Supplementary Tables-20261209.xlsx"
    assert args.s2.parent.name == "1209"
    assert args.output_dir.name == "figure2_decontam_20261209_upper_rank_stats"


def test_upset_panel_outputs_three_formats(tmp_path):
    subsets = build_subset_table(S2)
    prefix = tmp_path / "fig2e"

    plot_upset_panel(subsets, prefix)

    assert (tmp_path / "fig2e.pdf").exists()
    assert (tmp_path / "fig2e.svg").exists()
    assert (tmp_path / "fig2e.png").exists()
    assert (tmp_path / "fig2e.source_data.csv").exists()


@pytest.mark.parametrize(
    ("dataset", "rows", "patients", "top1", "top5", "top10"),
    [
        ("IEI", 258, 205, 170, 226, 241),
        ("IRD", 93, 61, 55, 83, 93),
    ],
)
def test_topk_panel_exports_and_matches_expected_counts(
    tmp_path,
    dataset,
    rows,
    patients,
    top1,
    top5,
    top10,
):
    ranks = (
        build_iei_rank_table(PER_VARIANT, S2)
        if dataset == "IEI"
        else build_ird_rank_table(PER_VARIANT, IRD_SUMMARY)
    )
    prefix = tmp_path / f"{dataset.lower()}_topk"

    plot_topk_panel(
        ranks,
        dataset,
        prefix,
        n_resamples=100,
    )

    source = pd.read_csv(f"{prefix}.source_data.csv")
    vipr = source[source["model"] == "VIPER-Decontam"].set_index("k")["hits"]
    assert source["total"].max() == rows
    assert source["patients"].max() == patients
    assert (vipr[1], vipr[5], vipr[10]) == (top1, top5, top10)
    if dataset == "IEI":
        xrare = source[source["model"] == "Xrare"]
        assert set(xrare["rank_type"]) == {"rank_aug"}
    assert "VIPER-Full" not in set(source["model"])
    assert (tmp_path / f"{dataset.lower()}_topk.pdf").exists()


def test_candidate_count_panel_exports_both_stat_modes(tmp_path):
    counts = build_candidate_counts(
        PER_VARIANT,
        INFERENCE,
        RANGES,
        SAMPLE_MAP,
        LEGACY_COUNTS,
        S2,
    )

    for mode in ("legacy", "patient_cluster"):
        prefix = tmp_path / f"candidate_counts_{mode}"
        plot_candidate_count_panel(
            counts,
            mode,
            prefix,
            n_resamples=100,
        )
        assert (tmp_path / f"candidate_counts_{mode}.pdf").exists()
        stats_path = tmp_path / f"candidate_counts_{mode}.stats.csv"
        source_path = tmp_path / f"candidate_counts_{mode}.source_data.csv"
        assert stats_path.exists()
        assert "VIPER-Full" not in set(
            pd.read_csv(source_path)["model"]
        )
        assert "VIPER-Full" not in set(
            pd.read_csv(stats_path)["model"]
        )


@pytest.mark.parametrize(
    ("subset", "rows", "patients", "top10_hits"),
    [
        ("cvid_distinct_var", 156, 128, 143),
        ("same_gene_het_pheno", 123, 113, 113),
        ("same_var_het_pheno", 13, 12, 13),
        ("comp_het", 62, 31, 58),
    ],
)
def test_subset_panels_export_both_statistics(
    tmp_path,
    subset,
    rows,
    patients,
    top10_hits,
):
    ranks = build_iei_rank_table(PER_VARIANT, S2)
    subsets = build_subset_table(S2)

    for mode in ("legacy", "patient_cluster"):
        prefix = tmp_path / f"{subset}_{mode}"
        plot_subset_panel(
            ranks,
            subsets,
            subset,
            mode,
            prefix,
            n_resamples=100,
        )
        source = pd.read_csv(f"{prefix}.source_data.csv")
        assert source["patient"].nunique() == patients
        assert source["cpra"].nunique() <= rows
        vipr_top10 = (
            source[source["model"] == "VIPER-Decontam"]["adjusted_rank"] <= 10
        ).sum()
        assert vipr_top10 == top10_hits
        assert set(source["model"]).isdisjoint({"VIPER-Full", "Xrare observed"})
        if "Xrare rank-augmented" in set(ranks.columns):
            assert "Xrare" in set(source["model"])


def test_build_manifest_records_panel_counts_and_inputs(tmp_path):
    manifest = build_manifest(
        panel_files=[Path("a.pdf"), Path("c_legacy.pdf"), Path("c_patient.pdf")],
        input_paths=[PER_VARIANT, S2, IRD_SUMMARY],
        row_counts={"IEI": 258, "IRD": 93},
    )

    assert manifest["panel_count"] == 3
    assert manifest["row_counts"] == {"IEI": 258, "IRD": 93}
    assert all("sha256" in item for item in manifest["inputs"])
