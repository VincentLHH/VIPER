#!/usr/bin/env python3
"""Generate VIPER-Decontam Fig. 2 and related performance panels."""

from __future__ import annotations

import os
import sys
import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/viper-mpl")

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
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

MODEL_ORDER = (
    "VIPER-Decontam",
    "Base",
    "GeneT",
    "Xrare rank-augmented",
    "Exomiser",
    "PHIVE",
    "PhenIX",
)

MODEL_ORDER_IRD = (
    "VIPER-Decontam",
    "Base",
    "GeneT",
    "Xrare",
    "Exomiser",
    "PHIVE",
    "PhenIX",
)

MODEL_COLORS = {
    "VIPER-Decontam": "#D55E00",
    "Base": "#4D4D4D",
    "GeneT": "#CC79A7",
    "Xrare observed": "#E69F00",
    "Xrare rank-augmented": "#B8860B",
    "Exomiser": "#0072B2",
    "PHIVE": "#009E73",
    "PhenIX": "#56B4E9",
}

SUBSET_LABELS = {
    "incomp_pen": "Incomplete penetrance",
    "same_gene_het_pheno": "Same gene, heterogeneous phenotype",
    "cvid_distinct_var": "CVID-like, distinct variants",
    "same_var_het_pheno": "Same variant, heterogeneous phenotype",
    "comp_het": "Compound heterozygote",
}


def display_model_name(model: str) -> str:
    """Return the manuscript display label for an internal model key."""
    if model in {"Xrare observed", "Xrare rank-augmented"}:
        return "Xrare"
    return model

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
    models = list(MODEL_ORDER)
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
    result["p_bh"] = 1.0
    compared = result["model"] != reference
    result.loc[compared, "p_bh"] = multipletests(
        result.loc[compared, "p_raw"],
        method="fdr_bh",
    )[1]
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
    models = list(MODEL_ORDER)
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
    weights = patient_counts[draws].sum(axis=1).astype(float)
    denominator = weights.sum(axis=1)
    records = []
    for model in models:
        hits = (pd.to_numeric(rows[model], errors="coerce") <= 10).to_numpy(
            dtype=float
        )
        estimate = float(hits.mean())
        bootstrap = (weights @ hits) / denominator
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


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "sans-serif"],
            "font.size": 7,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 6,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _significance_symbol(p_value: float) -> str:
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"


def _format_recall_label(value: float) -> str:
    """Format a Top-10 recall proportion as a compact percentage label."""
    return f"{float(value) * 100:.1f}%"


def _add_reference_significance_brackets(
    ax: plt.Axes,
    reference_x: float,
    comparisons: list[tuple[float, float]],
    *,
    y_start: float = 1.02,
    y_step: float = 0.065,
) -> None:
    """Draw pairwise brackets from one reference bar to each comparator."""
    top = y_start
    for offset, (comparator_x, _) in enumerate(comparisons):
        y = y_start + offset * y_step
        tick = y_step * 0.28
        ax.plot(
            [reference_x, reference_x, comparator_x, comparator_x],
            [y - tick, y, y, y - tick],
            color="#202020",
            linewidth=0.65,
            clip_on=False,
        )
        top = max(top, y)
    for offset, (comparator_x, p_value) in enumerate(comparisons):
        bracket_y = y_start + offset * y_step
        ax.text(
            (reference_x + comparator_x) / 2,
            bracket_y + y_step * 0.18,
            _significance_symbol(p_value),
            ha="center",
            va="bottom",
            fontsize=5.0,
            color="#202020",
        )
    ax.set_ylim(0, max(ax.get_ylim()[1], top + y_step * 1.05))


def _audit_alignment(
    fig: plt.Figure,
    output_prefix: Path,
    *,
    alignment_options: dict[str, object] | None = None,
) -> None:
    scripts_dir = Path(
        os.environ.get(
            "NATURE_FIGURE_SCRIPTS",
            Path.home() / ".codex" / "skills" / "nature-figure" / "scripts",
        )
    )
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    qa_dir = output_prefix.parent / "qa"
    qa_dir.mkdir(parents=True, exist_ok=True)
    require_matplotlib_panel_alignment(
        fig,
        json_out=qa_dir / f"{output_prefix.name}.alignment.json",
        overlay_svg=qa_dir / f"{output_prefix.name}.alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
        **(alignment_options or {}),
    )


def export_panel(
    fig: plt.Figure,
    output_prefix: Path,
    *,
    multi_axis: bool,
    alignment_options: dict[str, object] | None = None,
) -> None:
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    if multi_axis:
        _audit_alignment(
            fig,
            output_prefix,
            alignment_options=alignment_options,
        )
    fig.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(
        output_prefix.with_suffix(".png"),
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        output_prefix.with_suffix(".tiff"),
        dpi=600,
        bbox_inches="tight",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)


def plot_upset_panel(
    subset_table: pd.DataFrame,
    output_prefix: Path,
) -> None:
    configure_style()
    flags = list(SUBSET_LABELS)
    patients = (
        subset_table.groupby("patient", as_index=False)[flags]
        .any()
        .copy()
    )
    combinations = (
        patients.groupby(flags, dropna=False)
        .size()
        .reset_index(name="count")
    )
    combinations = combinations[combinations["count"] > 0].copy()
    combinations["degree"] = combinations[flags].sum(axis=1)
    combinations = combinations.sort_values(
        ["degree", "count"],
        ascending=[False, False],
    ).reset_index(drop=True)

    set_sizes = patients[flags].sum().sort_values(ascending=False)
    set_order = set_sizes.index.tolist()
    combinations = combinations.sort_values(
        ["degree", "count"],
        ascending=[False, False],
    ).reset_index(drop=True)

    fig = plt.figure(figsize=(170 / 25.4, 65 / 25.4))
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.0, 6.2],
        height_ratios=[2.2, 1.3],
        wspace=0.04,
        hspace=0.04,
    )
    ax_sets = fig.add_subplot(grid[:, 0])
    ax_bars = fig.add_subplot(grid[0, 1])
    ax_matrix = fig.add_subplot(grid[1, 1], sharex=ax_bars)
    ax_sets.set_gid("sets")
    ax_bars.set_gid("intersection-counts")
    ax_matrix.set_gid("membership-matrix")

    y_sets = np.arange(len(set_order))
    ax_sets.barh(
        y_sets,
        [set_sizes[name] for name in set_order],
        color="#4D4D4D",
        height=0.55,
    )
    ax_sets.set_yticks(y_sets)
    ax_sets.set_yticklabels(
        [SUBSET_LABELS[name] for name in set_order],
        fontsize=6,
    )
    ax_sets.invert_yaxis()
    ax_sets.set_xlabel("Patients", fontsize=7)
    ax_sets.tick_params(axis="x", labelsize=6)
    ax_sets.spines["left"].set_visible(False)
    ax_sets.tick_params(axis="y", length=0)

    x = np.arange(len(combinations))
    ax_bars.bar(
        x,
        combinations["count"],
        color="#4D4D4D",
        width=0.62,
    )
    for xpos, count in zip(x, combinations["count"]):
        ax_bars.text(
            xpos,
            count,
            str(int(count)),
            ha="center",
            va="bottom",
            fontsize=6,
        )
    ax_bars.yaxis.tick_right()
    ax_bars.yaxis.set_label_position("right")
    ax_bars.set_ylabel("Patients", fontsize=7)
    ax_bars.tick_params(axis="x", bottom=False, labelbottom=False)
    ax_bars.tick_params(axis="y", labelsize=6)

    ax_matrix.set_yticks(np.arange(len(set_order)))
    ax_matrix.set_yticklabels([])
    ax_matrix.set_ylim(len(set_order) - 0.5, -0.5)
    ax_matrix.set_ylabel("")
    ax_matrix.tick_params(axis="y", length=0)
    for xpos, row in combinations.iterrows():
        selected = [index for index, name in enumerate(set_order) if row[name]]
        if selected:
            ax_matrix.plot(
                [xpos, xpos],
                [min(selected), max(selected)],
                color="#4D4D4D",
                linewidth=1.0,
                zorder=1,
            )
        ax_matrix.scatter(
            [xpos] * len(selected),
            selected,
            s=16,
            color="#0072B2" if len(selected) > 1 else "#4D4D4D",
            zorder=2,
        )
    ax_matrix.set_xticks(x)
    ax_matrix.set_xticklabels([])
    ax_matrix.set_xlabel("Intersection pattern", fontsize=7)
    ax_matrix.tick_params(axis="x", bottom=False)
    ax_matrix.spines["left"].set_visible(False)

    source = combinations.copy()
    source["row_index"] = np.arange(len(source))
    source.to_csv(
        output_prefix.with_name(output_prefix.name + ".source_data.csv"),
        index=False,
    )
    export_panel(
        fig,
        output_prefix,
        multi_axis=True,
        alignment_options={
            "exemptions": [
                {
                    "panels": ["sets"],
                    "checks": ["panel-width", "row"],
                    "reason": (
                        "Set-size bars intentionally occupy a narrower "
                        "companion axis than the intersection grid."
                    ),
                }
            ]
        },
    )


def _topk_models(rank_table: pd.DataFrame, dataset: str) -> list[str]:
    if dataset == "IEI":
        return list(MODEL_ORDER)
    return list(MODEL_ORDER_IRD)


def _bootstrap_topk(
    ranks: np.ndarray,
    patient_positions: np.ndarray,
    patient_count: int,
    *,
    n_resamples: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    draws = rng.integers(
        0,
        patient_count,
        size=(n_resamples, patient_count),
    )
    weights = patient_positions[draws].sum(axis=1).astype(float)
    denominator = weights.sum(axis=1, keepdims=True)
    k_values = np.arange(1, 101)
    hits = (ranks[:, None] <= k_values[None, :]).astype(float)
    bootstrap = (weights @ hits) / denominator
    return np.percentile(bootstrap, [2.5, 97.5], axis=0).T


def plot_topk_panel(
    rank_table: pd.DataFrame,
    dataset: str,
    output_prefix: Path,
    *,
    include_patient_ci: bool = True,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> None:
    configure_style()
    models = _topk_models(rank_table, dataset)
    patients = sorted(rank_table["patient"].unique())
    patient_index = {patient: index for index, patient in enumerate(patients)}
    patient_positions = np.zeros((len(patients), len(rank_table)), dtype=np.int16)
    for row_index, patient in enumerate(rank_table["patient"]):
        patient_positions[patient_index[patient], row_index] = 1

    source_rows = []
    curves = {}
    for model in models:
        ranks = pd.to_numeric(rank_table[model], errors="coerce").to_numpy()
        hits = [(ranks <= k).sum() for k in range(1, 101)]
        recalls = np.asarray(hits, dtype=float) / len(rank_table)
        if include_patient_ci:
            intervals = _bootstrap_topk(
                ranks,
                patient_positions,
                len(patients),
                n_resamples=n_resamples,
                seed=seed,
            )
        else:
            intervals = np.column_stack([recalls, recalls])
        display_name = display_model_name(model)
        curves[display_name] = (recalls, intervals, model)
        for k in range(1, 101):
            source_rows.append(
                {
                    "dataset": dataset,
                    "k": k,
                    "model": display_name,
                    "rank_type": (
                        "rank_aug"
                        if model == "Xrare rank-augmented"
                        else "observed"
                        if model == "Xrare observed"
                        else ""
                    ),
                    "hits": int(hits[k - 1]),
                    "total": len(rank_table),
                    "patients": len(patients),
                    "recall": recalls[k - 1],
                    "ci_low": intervals[k - 1, 0],
                    "ci_high": intervals[k - 1, 1],
                }
            )

    fig, ax = plt.subplots(figsize=(85 / 25.4, 75 / 25.4))
    k_values = np.arange(1, 101)
    color_map = dict(MODEL_COLORS)
    color_map.setdefault("Xrare", MODEL_COLORS["Xrare observed"])
    for display_name, (recalls, intervals, original) in curves.items():
        color = color_map.get(display_name, "#777777")
        linewidth = 1.8 if display_name == "VIPER-Decontam" else 1.0
        ax.plot(
            k_values,
            recalls,
            color=color,
            linewidth=linewidth,
            label=display_name,
        )
        if include_patient_ci:
            ax.fill_between(
                k_values,
                intervals[:, 0],
                intervals[:, 1],
                color=color,
                alpha=0.10,
                linewidth=0,
            )
    for threshold in (1, 5, 10):
        ax.axvline(threshold, color="#B0B0B0", linewidth=0.6, linestyle=":")
    ax.set_xlim(1, 100)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Top-k")
    ax.set_ylabel("Variant-level recall")
    ax.set_xticks([1, 5, 10, 20, 50, 100])
    ax.legend(
        loc="lower right",
        fontsize=5.5,
        handlelength=1.6,
        borderaxespad=0.3,
    )
    source = pd.DataFrame(source_rows)
    source.to_csv(
        output_prefix.with_name(output_prefix.name + ".source_data.csv"),
        index=False,
    )
    export_panel(fig, output_prefix, multi_axis=False)


def _candidate_statistics(
    counts: pd.DataFrame,
    *,
    reference: str,
    models: list[str],
    mode: str,
    n_resamples: int,
    seed: int,
) -> pd.DataFrame:
    if mode == "legacy":
        records = []
        for model in models:
            differences = counts[reference] - counts[model]
            p_value = (
                1.0
                if (differences == 0).all()
                else float(
                    stats.wilcoxon(
                        counts[reference],
                        counts[model],
                        alternative="two-sided",
                    ).pvalue
                )
            )
            records.append({"model": model, "p_raw": p_value})
        result = pd.DataFrame(records)
        result["p_bh"] = multipletests(
            result["p_raw"],
            method="fdr_bh",
        )[1]
        return result

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(counts), size=(n_resamples, len(counts)))
    records = []
    reference_values = counts[reference].to_numpy(dtype=float)
    for model in models:
        values = counts[model].to_numpy(dtype=float)
        estimate = float(values.mean() - reference_values.mean())
        bootstrap = []
        for draw in draws:
            bootstrap.append(
                float(
                    values[draw].mean()
                    - reference_values[draw].mean()
                )
            )
        low, high = np.percentile(bootstrap, [2.5, 97.5])
        records.append(
            {
                "model": model,
                "mean_difference": estimate,
                "ci_low": float(low),
                "ci_high": float(high),
            }
        )
    return pd.DataFrame(records)


def plot_candidate_count_panel(
    counts: pd.DataFrame,
    stats_mode: str,
    output_prefix: Path,
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> None:
    configure_style()
    if stats_mode not in {"legacy", "patient_cluster"}:
        raise ValueError("stats_mode must be legacy or patient_cluster")
    reference = "VIPER-Decontam"
    models = [
        "VIPER-Decontam",
        "GeneT",
        "Xrare",
        "Exomiser",
        "PHIVE",
        "PhenIX",
        "Original(input)",
    ]
    values = [np.log1p(counts[model].to_numpy(dtype=float)) for model in models]

    fig, ax = plt.subplots(figsize=(120 / 25.4, 65 / 25.4))
    box = ax.boxplot(
        values,
        patch_artist=True,
        widths=0.55,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 1.0},
    )
    color_map = dict(MODEL_COLORS)
    color_map["VIPER-Full"] = "#7A7A7A"
    color_map["Xrare"] = MODEL_COLORS["Xrare observed"]
    color_map["Original(input)"] = "#A6A6A6"
    for patch, model in zip(box["boxes"], models):
        patch.set_facecolor(color_map.get(model, "#999999"))
        patch.set_alpha(0.65)
        patch.set_edgecolor("#333333")

    stats_table = _candidate_statistics(
        counts,
        reference=reference,
        models=models[1:],
        mode=stats_mode,
        n_resamples=n_resamples,
        seed=seed,
    )
    if stats_mode == "patient_cluster":
        for index, model in enumerate(models, start=1):
            values_model = counts[model].to_numpy(dtype=float)
            rng = np.random.default_rng(seed)
            draws = rng.integers(
                0,
                len(values_model),
                size=(n_resamples, len(values_model)),
            )
            means = np.array(
                [values_model[draw].mean() for draw in draws]
            )
            mean = values_model.mean()
            low, high = np.percentile(means, [2.5, 97.5])
            ax.errorbar(
                index,
                np.log1p(mean),
                yerr=np.array(
                    [
                        [np.log1p(mean) - np.log1p(low)],
                        [np.log1p(high) - np.log1p(mean)],
                    ]
                ),
                fmt="D",
                color="black",
                markersize=3,
                capsize=2,
                linewidth=0.8,
                zorder=4,
            )
    else:
        top = ax.get_ylim()[1]
        for index, model in enumerate(models[1:], start=2):
            row = stats_table.set_index("model").loc[model]
            p_value = float(row["p_bh"])
            symbol = (
                "***"
                if p_value < 0.001
                else "**"
                if p_value < 0.01
                else "*"
                if p_value < 0.05
                else "ns"
            )
            ax.text(
                index,
                0.96 * top,
                symbol,
                ha="center",
                va="bottom",
                fontsize=6,
            )

    ax.set_xticks(np.arange(1, len(models) + 1))
    candidate_labels = {
        "VIPER-Decontam": "VIPER\nDecontam",
        "GeneT": "GeneT",
        "Xrare": "Xrare",
        "Exomiser": "Exomiser",
        "PHIVE": "PHIVE",
        "PhenIX": "PhenIX",
        "Original(input)": "Raw\ninput",
    }
    ax.set_xticklabels(
        [candidate_labels[model] for model in models],
        ha="center",
        rotation_mode="anchor",
    )
    ax.set_ylabel("Calls + 1 (log)")
    ticks = [0, 1, 10, 100, 1000, 10000, 100000]
    ax.set_yticks(np.log1p(ticks))
    ax.set_yticklabels([str(value) for value in ticks])
    source = counts[["patient", *models]].melt(
        id_vars="patient",
        var_name="model",
        value_name="count",
    )
    source.to_csv(
        output_prefix.with_name(output_prefix.name + ".source_data.csv"),
        index=False,
    )
    stats_table.to_csv(
        output_prefix.with_name(output_prefix.name + ".stats.csv"),
        index=False,
    )
    fig.subplots_adjust(left=0.22, right=0.98, bottom=0.28, top=0.97)
    export_panel(fig, output_prefix, multi_axis=False)


def plot_subset_panel(
    rank_table: pd.DataFrame,
    subset_table: pd.DataFrame,
    subset_name: str,
    stats_mode: str,
    output_prefix: Path,
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> None:
    configure_style()
    if stats_mode not in {"legacy", "patient_cluster"}:
        raise ValueError("stats_mode must be legacy or patient_cluster")
    rows = _subset_rank_rows(rank_table, subset_table, subset_name)
    models = list(MODEL_ORDER)
    if stats_mode == "legacy":
        statistics = subset_rank_legacy_stats(
            rank_table,
            subset_table,
            subset_name,
        )
        estimates = statistics.set_index("model")["top10_recall"]
        intervals = None
    else:
        statistics = subset_top10_patient_bootstrap(
            rank_table,
            subset_table,
            subset_name,
            n_resamples=n_resamples,
            seed=seed,
        )
        estimates = statistics.set_index("model")["estimate"]
        intervals = statistics.set_index("model")[
            ["ci_low", "ci_high"]
        ]

    display_names = {
        "VIPER-Decontam": "VIPER\nDecontam",
        "Base": "Base",
        "GeneT": "GeneT",
        "Xrare rank-augmented": "Xrare",
        "Exomiser": "Exomiser",
        "PHIVE": "PHIVE",
        "PhenIX": "PhenIX",
    }
    fig, (ax_rank, ax_top10) = plt.subplots(
        2,
        1,
        figsize=(85 / 25.4, 100 / 25.4),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0], "hspace": 0.08},
    )
    rng = np.random.default_rng(seed)
    upper = np.nanpercentile(
        rows[models].to_numpy(dtype=float),
        95,
    )
    for index, model in enumerate(models, start=1):
        values = pd.to_numeric(rows[model], errors="coerce").dropna().to_numpy()
        plotted = np.clip(values, 0, upper)
        jitter = rng.uniform(-0.16, 0.16, size=len(plotted))
        ax_rank.scatter(
            index + jitter,
            plotted,
            s=3.5,
            color=MODEL_COLORS[model],
            alpha=0.55,
            linewidths=0,
            rasterized=True,
        )
        med = np.median(plotted)
        ax_rank.plot(
            [index - 0.23, index + 0.23],
            [med, med],
            color="black",
            linewidth=1.0,
        )
    ax_rank.set_ylabel("Adjusted rank")
    ax_rank.set_ylim(0, upper * 1.03)
    ax_rank.tick_params(axis="x", bottom=False, labelbottom=False)
    ax_rank.set_title(
        SUBSET_LABELS[subset_name],
        loc="left",
        fontsize=8,
        pad=8,
    )

    x_positions = np.arange(1, len(models) + 1)
    bar_values = np.array([estimates[model] for model in models], dtype=float)
    ax_top10.bar(
        x_positions,
        bar_values,
        color=[
            MODEL_COLORS["Xrare observed"]
            if model == "Xrare rank-augmented"
            else MODEL_COLORS[model]
            for model in models
        ],
        width=0.62,
        alpha=0.85,
    )
    label_y = bar_values.copy()
    if stats_mode == "patient_cluster":
        label_y = np.maximum(
            label_y,
            np.array([intervals.loc[m, "ci_high"] for m in models], dtype=float),
        )
    for x_position, value, y_position in zip(
        x_positions, bar_values, label_y, strict=True
    ):
        ax_top10.text(
            x_position,
            y_position + 0.03,
            _format_recall_label(value),
            ha="center",
            va="bottom",
            fontsize=5.2,
            color="#202020",
        )
    ax_top10.set_ylim(0, 1.14)
    ax_top10.set_ylabel("Variant-level Top-10 recall")
    ax_top10.set_xticks(x_positions)
    ax_top10.set_xticklabels(
        [display_names[model] for model in models],
        ha="center",
        fontsize=5.8,
        rotation_mode="anchor",
    )
    ax_top10.set_xlim(0.4, len(models) + 0.6)
    if stats_mode == "legacy":
        stats_indexed = statistics.set_index("model")
        reference_x = x_positions[models.index("VIPER-Decontam")]
        comparisons = [
            (float(x_positions[index]), float(stats_indexed.loc[model, "p_bh"]))
            for index, model in enumerate(models)
            if model != "VIPER-Decontam"
        ]
        _add_reference_significance_brackets(
            ax_rank,
            float(reference_x),
            comparisons,
            y_start=upper * 1.04,
            y_step=upper * 0.10,
        )
    else:
        yerr = np.array(
            [
                bar_values - np.array([intervals.loc[m, "ci_low"] for m in models]),
                np.array([intervals.loc[m, "ci_high"] for m in models]) - bar_values,
            ]
        )
        ax_top10.errorbar(
            x_positions,
            bar_values,
            yerr=yerr,
            fmt="none",
            ecolor="black",
            capsize=2,
            linewidth=0.7,
        )

    source_rows = []
    for model in models:
        for row in rows[["patient", "cpra", model]].itertuples(index=False):
            source_rows.append(
                {
                    "subset": subset_name,
                    "model": display_model_name(model),
                    "rank_type": (
                        "rank_aug"
                        if model == "Xrare rank-augmented"
                        else "observed"
                        if model == "Xrare observed"
                        else ""
                    ),
                    "patient": row[0],
                    "cpra": row[1],
                    "adjusted_rank": row[2],
                }
            )
    pd.DataFrame(source_rows).to_csv(
        output_prefix.with_name(output_prefix.name + ".source_data.csv"),
        index=False,
    )
    statistics_out = statistics.copy()
    statistics_out["display_model"] = statistics_out["model"].map(
        display_model_name
    )
    statistics_out.to_csv(
        output_prefix.with_name(output_prefix.name + ".stats.csv"),
        index=False,
    )
    fig.subplots_adjust(left=0.16, right=0.98, bottom=0.36, top=0.97)
    export_panel(
        fig,
        output_prefix,
        multi_axis=True,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(
    *,
    panel_files: list[Path],
    input_paths: list[Path],
    row_counts: dict[str, int],
) -> dict[str, object]:
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "panel_count": len(panel_files),
        "panel_files": [str(path) for path in panel_files],
        "row_counts": row_counts,
        "inputs": [
            {
                "path": str(path.resolve()),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
            for path in input_paths
        ],
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            VIPER_ROOT
            / "audit"
            / "figure2_decontam_20261209_upper_rank_stats"
        ),
    )
    parser.add_argument(
        "--per-variant",
        type=Path,
        default=(
            VIPER_ROOT
            / "audit"
            / "decontam_evaluation_20261130"
            / "per_variant.tsv"
        ),
    )
    parser.add_argument(
        "--s2",
        type=Path,
        default=(
            VIPER_ROOT
            / "revision"
            / "1209"
            / "Supplementary Tables-20261209.xlsx"
        ),
    )
    parser.add_argument(
        "--ird-summary",
        type=Path,
        default=VIPER_ROOT / "data" / "IRD" / "summary-62S.xlsx",
    )
    parser.add_argument(
        "--iei-results",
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
        "--iei-ranges",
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
        "--sample-map",
        type=Path,
        default=VIPER_ROOT / "data" / "sample_id_map.csv",
    )
    parser.add_argument(
        "--legacy-counts",
        type=Path,
        default=(
            VIPER_ROOT
            / "code"
            / "VIPER"
            / "Eval"
            / "combined_results_IEI.xlsx"
        ),
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--stats-mode",
        choices=("legacy", "patient_cluster", "both"),
        default="both",
        help="Generate legacy statistics, patient-cluster statistics, or both.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    output_dir: Path = args.output_dir
    white = output_dir / "white_background"
    common = white / "common"
    source_data = output_dir / "source_data"
    qa_dir = output_dir / "qa"
    for path in (common, source_data, qa_dir):
        path.mkdir(parents=True, exist_ok=True)

    iei_ranks = build_iei_rank_table(args.per_variant, args.s2)
    ird_ranks = build_ird_rank_table(args.per_variant, args.ird_summary)
    subsets = build_subset_table(args.s2)
    counts = build_candidate_counts(
        args.per_variant,
        args.iei_results,
        args.iei_ranges,
        args.sample_map,
        args.legacy_counts,
        args.s2,
    )

    panel_prefixes = []
    fig2a = common / "Fig2a_IEI_topk"
    plot_topk_panel(
        iei_ranks,
        "IEI",
        fig2a,
        n_resamples=args.bootstrap_replicates,
        seed=args.seed,
    )
    panel_prefixes.append(fig2a)

    ird = common / "IRD_topk"
    plot_topk_panel(
        ird_ranks,
        "IRD",
        ird,
        n_resamples=args.bootstrap_replicates,
        seed=args.seed,
    )
    panel_prefixes.append(ird)

    fig2e = common / "Fig2e_subsets_upset"
    plot_upset_panel(subsets, fig2e)
    panel_prefixes.append(fig2e)

    panel_specs = {
        "Fig2b_candidate_counts": None,
        "Fig2c_CVID": "cvid_distinct_var",
        "Fig2d_same_gene": "same_gene_het_pheno",
        "FigS1a_same_variant": "same_var_het_pheno",
        "FigS1b_compound_het": "comp_het",
    }
    stats_modes = (
        ("legacy", "patient_cluster")
        if args.stats_mode == "both"
        else (args.stats_mode,)
    )
    for stats_mode in stats_modes:
        stats_dir = white / f"{stats_mode}_stats"
        stats_dir.mkdir(parents=True, exist_ok=True)
        for panel_name, subset_name in panel_specs.items():
            prefix = stats_dir / panel_name
            if subset_name is None:
                plot_candidate_count_panel(
                    counts,
                    stats_mode,
                    prefix,
                    n_resamples=args.bootstrap_replicates,
                    seed=args.seed,
                )
            else:
                plot_subset_panel(
                    iei_ranks,
                    subsets,
                    subset_name,
                    stats_mode,
                    prefix,
                    n_resamples=args.bootstrap_replicates,
                    seed=args.seed,
                )
            panel_prefixes.append(prefix)

    for candidate in white.rglob("*"):
        if not candidate.is_file():
            continue
        group = (
            candidate.parent.parent.name
            if candidate.parent.name == "qa"
            else candidate.parent.name
        )
        if candidate.name.endswith(
            (".source_data.csv", ".stats.csv")
        ):
            shutil.copy2(
                candidate,
                source_data / f"{group}_{candidate.name}",
            )
        if ".alignment." in candidate.name:
            shutil.copy2(
                candidate,
                qa_dir / f"{group}_{candidate.name}",
            )

    panel_files = [
        prefix.with_suffix(".pdf") for prefix in panel_prefixes
    ]
    manifest = build_manifest(
        panel_files=panel_files,
        input_paths=[
            args.per_variant,
            args.s2,
            args.ird_summary,
            args.iei_results,
            args.iei_ranges,
            args.sample_map,
            args.legacy_counts,
        ],
        row_counts={"IEI": len(iei_ranks), "IRD": len(ird_ranks)},
    )
    (output_dir / "build_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
