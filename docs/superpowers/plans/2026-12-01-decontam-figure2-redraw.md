# VIPER-Decontam Fig. 2 Redraw Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Generate standalone white-background Fig. 2 and performance-supplement panels from VIPER-Decontam results, with legacy and patient-cluster statistical presentations.

**Architecture:** One Python plotting module builds canonical rank, subset and candidate-count tables from persisted evaluation outputs and comparator workbooks, then renders independent panels through shared style/export helpers. Statistical calculations are pure functions; drawing functions consume only validated source tables.

**Tech Stack:** Python 3.10, matplotlib 3.10.8, seaborn 0.13.2, pandas 2.3.3, NumPy 2.2.6, SciPy 1.15.3, statsmodels 0.14.6, pytest.

## Global Constraints

- Use Python/matplotlib exclusively for drawing, previewing and QA.
- Use white or transparent backgrounds only.
- Export editable SVG/PDF text with `pdf.fonttype=42` and `svg.fonttype=none`.
- Use DejaVu Sans as the portable font fallback; do not switch backends because Arial is unavailable.
- Render PNG previews at 300 dpi.
- Use VIPER-Decontam for all panels.
- Use patient-cluster bootstrap with 10,000 replicates and seed 42.
- Use legacy Wilcoxon+BH and patient-cluster presentations for Fig. 2c/d and S1a/b.
- Keep clipping visualization-only; all statistics use all non-missing values.
- Do not use `upsetplot`; build the UpSet panel in matplotlib because the package is unavailable.
- Do not modify the supplied notebooks.
- Do not silently exclude rows. Record all filtering and row/patient counts.
- Every multi-axis panel must pass the matplotlib panel-alignment gate.
- Every PDF must pass text-size and collision audits.

## File Structure

- Create `scripts/plot_decontam_figure2.py`
  - canonical data builders;
  - statistical helpers;
  - panel drawing functions;
  - CLI and output manifest.
- Create `tests/test_plot_decontam_figure2.py`
  - unit and integration tests.
- Modify `requirements.txt`
  - no new package is required.
- Generated artifacts: `../../audit/figure2_decontam_20261201/`

### Public interfaces

```python
def build_iei_rank_table(
    per_variant_path: Path,
    s2_path: Path,
) -> pd.DataFrame

def build_ird_rank_table(
    per_variant_path: Path,
    ird_summary_path: Path,
) -> pd.DataFrame

def build_subset_table(s2_path: Path) -> pd.DataFrame

def build_candidate_counts(
    per_variant_path: Path,
    inference_results_path: Path,
    sample_ranges_path: Path,
    sample_map_path: Path,
    legacy_counts_path: Path,
    s2_path: Path,
) -> pd.DataFrame

def subset_rank_legacy_stats(
    rank_table: pd.DataFrame,
    subset_table: pd.DataFrame,
    subset_name: str,
    reference: str = "VIPER-Decontam",
) -> pd.DataFrame

def subset_top10_patient_bootstrap(
    rank_table: pd.DataFrame,
    subset_table: pd.DataFrame,
    subset_name: str,
    reference: str = "VIPER-Decontam",
    n_resamples: int = 10_000,
    seed: int = 42,
) -> pd.DataFrame

def plot_topk_panel(
    rank_table: pd.DataFrame,
    dataset: str,
    output_prefix: Path,
    include_patient_ci: bool = True,
) -> None

def plot_candidate_count_panel(
    counts: pd.DataFrame,
    stats_mode: Literal["legacy", "patient_cluster"],
    output_prefix: Path,
) -> None

def plot_subset_panel(
    rank_table: pd.DataFrame,
    subset_table: pd.DataFrame,
    subset_name: str,
    stats_mode: Literal["legacy", "patient_cluster"],
    output_prefix: Path,
) -> None

def plot_upset_panel(
    subset_table: pd.DataFrame,
    output_prefix: Path,
) -> None

def export_panel(
    fig: plt.Figure,
    output_prefix: Path,
    *,
    multi_axis: bool,
) -> None

def main(argv: list[str] | None = None) -> int
```

---

### Task 1: Canonical Rank and Subset Tables

**Files:**
- Create: `tests/test_plot_decontam_figure2.py`
- Create: `scripts/plot_decontam_figure2.py`

**Interfaces:**
- Consumes: persisted per-variant output, S2 and IRD summary workbooks.
- Produces: `build_iei_rank_table`, `build_ird_rank_table`, `build_subset_table`.

- [ ] **Step 1: Write failing tests for IEI and IRD rank-table construction**

```python
from pathlib import Path
import pandas as pd
import pytest

from scripts.plot_decontam_figure2 import (
    build_iei_rank_table,
    build_ird_rank_table,
    build_subset_table,
)

VIPER_ROOT = Path(__file__).resolve().parents[3]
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
        assert (len(selected), selected["patient"].nunique()) == (rows, patients)
```

- [ ] **Step 2: Run tests and verify RED**

```bash
MPLCONFIGDIR=/tmp/viper-mpl PYTHONPATH=. pytest -q \
  tests/test_plot_decontam_figure2.py
```

Expected: import failure because the module does not exist.

- [ ] **Step 3: Implement fixed-position workbook extraction**

```python
from __future__ import annotations

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/viper-mpl")

import pandas as pd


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


def build_iei_rank_table(
    per_variant_path: Path,
    s2_path: Path,
) -> pd.DataFrame:
    s2 = pd.read_excel(s2_path, sheet_name="S2", header=3)
    result = pd.DataFrame(
        {
            "dataset": "IEI",
            "patient": s2.iloc[:, 0].astype(int).astype(str),
            "cpra": s2.iloc[:, 1].astype(str)
            .str.replace(r"\s+", "", regex=True)
            .str.upper(),
            "gene": s2.iloc[:, 2].astype(str).str.upper(),
        }
    )
    for name, position in MODEL_COLUMNS_IEI.items():
        result[name] = pd.to_numeric(s2.iloc[:, position], errors="coerce")
    new = pd.read_csv(per_variant_path, sep="\t")
    new = new[new["dataset"] == "IEI"].copy()
    new["patient"] = new["case"].astype(str)
    new["cpra"] = new["cpra"].astype(str).str.upper()
    new = new[["patient", "cpra", "adjusted_rank"]].rename(
        columns={"adjusted_rank": "VIPER-Decontam"}
    )
    result = result.merge(new, on=["patient", "cpra"], how="left", validate="one_to_one")
    if result["VIPER-Decontam"].isna().any():
        raise ValueError("missing VIPER-Decontam rank")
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
            "cpra": summary["cpra"].astype(str)
            .str.replace(r"\s+", "", regex=True)
            .str.upper(),
            "gene": summary["Gene"].astype(str).str.upper(),
        }
    )
    for name, position in MODEL_COLUMNS_IRD.items():
        result[name] = pd.to_numeric(summary.iloc[:, position], errors="coerce")
    new = pd.read_csv(per_variant_path, sep="\t")
    new = new[new["dataset"] == "IRD"].copy()
    new["patient"] = new["case"].astype(str)
    new["cpra"] = new["cpra"].astype(str).str.upper()
    new = new[["patient", "cpra", "adjusted_rank"]].rename(
        columns={"adjusted_rank": "VIPER-Decontam"}
    )
    result = result.merge(new, on=["patient", "cpra"], how="left", validate="one_to_one")
    if result["VIPER-Decontam"].isna().any():
        raise ValueError("missing IRD VIPER-Decontam rank")
    return result


def build_subset_table(s2_path: Path) -> pd.DataFrame:
    s2 = pd.read_excel(s2_path, sheet_name="S2", header=3)
    table = pd.DataFrame(
        {
            "patient": s2.iloc[:, 0].astype(int).astype(str),
            "cpra": s2.iloc[:, 1].astype(str)
            .str.replace(r"\s+", "", regex=True)
            .str.upper(),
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
```

- [ ] **Step 4: Run tests and verify GREEN**

```bash
MPLCONFIGDIR=/tmp/viper-mpl PYTHONPATH=. pytest -q \
  tests/test_plot_decontam_figure2.py
```

- [ ] **Step 5: Commit**

```bash
git add scripts/plot_decontam_figure2.py tests/test_plot_decontam_figure2.py
git commit -m "Build decontaminated figure 2 source tables"
```

---

### Task 2: Candidate Counts and Statistical Helpers

**Files:**
- Modify: `scripts/plot_decontam_figure2.py`
- Modify: `tests/test_plot_decontam_figure2.py`

**Interfaces:**
- Consumes: tables from Task 1.
- Produces: `build_candidate_counts`, `subset_rank_legacy_stats`, `subset_top10_patient_bootstrap`.

- [ ] **Step 1: Write failing tests**

```python
from scripts.plot_decontam_figure2 import (
    build_candidate_counts,
    subset_rank_legacy_stats,
    subset_top10_patient_bootstrap,
)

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
    result = subset_rank_legacy_stats(ranks, subsets, "cvid_distinct_var")
    assert set(result["model"]) == {
        "VIPER-Decontam",
        "Base",
        "GeneT",
        "Xrare observed",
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
```

- [ ] **Step 2: Run tests and verify RED**

```bash
MPLCONFIGDIR=/tmp/viper-mpl PYTHONPATH=. pytest -q \
  tests/test_plot_decontam_figure2.py
```

Expected: missing statistical functions.

- [ ] **Step 3: Implement candidate-count reconstruction**

Read inference output using `scripts.evaluate_decontam_results.read_results_by_sample`
and `rank_sample_records`; compute one positive-call count per mapped case.
Read comparator counts from `CandidateCounts`; align its rows to sheet
`Upset["sample_id"]`, then to S2 case order.

```python
def build_candidate_counts(...):
    # Implementation must:
    # 1. validate 205 candidate-count rows and 205 sample IDs;
    # 2. validate the VIPER-Decontam count sum is 2047;
    # 3. rename Old VIPER as VIPER-Full;
    # 4. return patient-level columns in manuscript model order.
```

The implementation body is:

```python
from scripts.evaluate_decontam_results import (
    IEI_EXCLUDED_CONSEQUENCES,
    rank_sample_records,
    read_results_by_sample,
)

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
    order = s2.iloc[:, 0].astype(int).astype(str).drop_duplicates().tolist()
    legacy = pd.read_excel(legacy_counts_path, sheet_name="CandidateCounts")
    sample_ids = pd.read_excel(
        legacy_counts_path,
        sheet_name="Upset",
    )["sample_id"].astype(str).tolist()
    if len(legacy) != 205 or sample_ids != order:
        raise ValueError("candidate count order does not match S2")

    result = pd.DataFrame({"patient": order})
    result["VIPER-Decontam"] = result["patient"].map(new_counts)
    legacy = legacy.rename(columns={"VIPER": "VIPER-Full", "Phenix": "PhenIX"})
    for column in ["VIPER-Full", "GeneT", "Xrare", "Exomiser", "PHIVE", "PhenIX"]:
        result[column] = legacy[column].to_numpy()
    if result["VIPER-Decontam"].sum() != 2047:
        raise ValueError("unexpected VIPER-Decontam candidate count")
    return result
```

Implement the legacy rank test exactly with paired row values after selecting
the S2 subset. Use `scipy.stats.wilcoxon` and
`statsmodels.stats.multitest.multipletests(method="fdr_bh")`.

Implement the patient-cluster result with:

```python
rng = np.random.default_rng(seed)
patient_draws = rng.integers(0, len(patients), size=(n_resamples, len(patients)))
```

For each draw, include every variant row belonging to each sampled patient and
recalculate variant-level Top-10 recall for all models with the same draw.

- [ ] **Step 4: Run tests and verify GREEN**

```bash
MPLCONFIGDIR=/tmp/viper-mpl PYTHONPATH=. pytest -q \
  tests/test_plot_decontam_figure2.py
```

- [ ] **Step 5: Commit**

```bash
git add scripts/plot_decontam_figure2.py tests/test_plot_decontam_figure2.py
git commit -m "Add figure 2 statistical data builders"
```

---

### Task 3: Shared Style, Export, and matplotlib UpSet

**Files:**
- Modify: `scripts/plot_decontam_figure2.py`
- Modify: `tests/test_plot_decontam_figure2.py`

**Interfaces:**
- Consumes: validated tables and plot-ready statistics.
- Produces: `configure_style`, `export_panel`, `plot_upset_panel`.

- [ ] **Step 1: Write failing tests**

```python
from scripts.plot_decontam_figure2 import (
    MODEL_ORDER,
    MODEL_COLORS,
    configure_style,
    plot_upset_panel,
)


def test_style_contract_uses_white_background_and_editable_text():
    configure_style()
    assert plt.rcParams["figure.facecolor"] == "white"
    assert plt.rcParams["axes.facecolor"] == "white"
    assert plt.rcParams["pdf.fonttype"] == 42
    assert plt.rcParams["svg.fonttype"] == "none"
    assert list(MODEL_ORDER)[-1] == "PhenIX"
    assert "VIPER-Decontam" in MODEL_COLORS


def test_upset_panel_outputs_three_formats(tmp_path):
    subsets = build_subset_table(S2)
    prefix = tmp_path / "fig2e"
    plot_upset_panel(subsets, prefix)
    assert (tmp_path / "fig2e.pdf").exists()
    assert (tmp_path / "fig2e.svg").exists()
    assert (tmp_path / "fig2e.png").exists()
    assert (tmp_path / "fig2e.source_data.csv").exists()
```

- [ ] **Step 2: Run tests and verify RED**

```bash
MPLCONFIGDIR=/tmp/viper-mpl PYTHONPATH=. pytest -q \
  tests/test_plot_decontam_figure2.py
```

- [ ] **Step 3: Implement style and export**

```python
MODEL_ORDER = (
    "VIPER-Decontam",
    "Base",
    "GeneT",
    "Xrare observed",
    "Xrare rank-augmented",
    "Exomiser",
    "PHIVE",
    "PhenIX",
)

MODEL_COLORS = {
    "VIPER-Decontam": "#D55E00",
    "Base": "#4D4D4D",
    "GeneT": "#CC79A7",
    "Xrare observed": "#E69F00",
    "Xrare rank-augmented": "#F0E442",
    "Exomiser": "#0072B2",
    "PHIVE": "#009E73",
    "PhenIX": "#56B4E9",
}


def configure_style() -> None:
    plt.rcParams.update({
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
    })
```

`export_panel` must call `require_matplotlib_panel_alignment` from the
nature-figure script when `multi_axis=True`, then save PDF, SVG and 300-dpi PNG.
It must close the figure after export.

- [ ] **Step 4: Implement the matplotlib-only UpSet**

Use a two-row gridspec:

- top row: intersection-size bars;
- bottom row: membership dots and connector lines;
- columns sorted by total set size and intersection degree;
- set-size bars at the left.

Write every intersection count to
`fig2e.source_data.csv`.

- [ ] **Step 5: Run tests and verify GREEN**

```bash
MPLCONFIGDIR=/tmp/viper-mpl PYTHONPATH=. pytest -q \
  tests/test_plot_decontam_figure2.py
```

- [ ] **Step 6: Commit**

```bash
git add scripts/plot_decontam_figure2.py tests/test_plot_decontam_figure2.py
git commit -m "Add figure 2 plotting and export primitives"
```

---

### Task 4: Top-k, IRD, and Candidate-Count Panels

**Files:**
- Modify: `scripts/plot_decontam_figure2.py`
- Modify: `tests/test_plot_decontam_figure2.py`

**Interfaces:**
- Consumes: rank tables, candidate counts, style/export helpers.
- Produces: `plot_topk_panel`, `plot_candidate_count_panel`.

- [ ] **Step 1: Write failing panel tests**

```python
from scripts.plot_decontam_figure2 import (
    plot_topk_panel,
    plot_candidate_count_panel,
)


@pytest.mark.parametrize(
    ("dataset", "rows", "patients", "top1", "top5", "top10"),
    [
        ("IEI", 258, 205, 170, 226, 241),
        ("IRD", 93, 61, 55, 83, 93),
    ],
)
def test_topk_panel_exports_and_matches_expected_counts(
    tmp_path, dataset, rows, patients, top1, top5, top10
):
    ranks = (
        build_iei_rank_table(PER_VARIANT, S2)
        if dataset == "IEI"
        else build_ird_rank_table(PER_VARIANT, IRD_SUMMARY)
    )
    prefix = tmp_path / f"{dataset.lower()}_topk"
    plot_topk_panel(ranks, dataset, prefix)
    source = pd.read_csv(f"{prefix}.source_data.csv")
    vipr = source[source["model"] == "VIPER-Decontam"].set_index("k")["hits"]
    assert (vipr[1], vipr[5], vipr[10]) == (top1, top5, top10)


def test_candidate_count_panel_exports_both_stat_modes(tmp_path):
    counts = build_candidate_counts(
        PER_VARIANT, INFERENCE, RANGES, SAMPLE_MAP, LEGACY_COUNTS, S2
    )
    for mode in ("legacy", "patient_cluster"):
        prefix = tmp_path / f"candidate_counts_{mode}"
        plot_candidate_count_panel(counts, mode, prefix)
        assert (tmp_path / f"candidate_counts_{mode}.pdf").exists()
```

- [ ] **Step 2: Verify RED**

Run the focused tests and confirm missing functions.

- [ ] **Step 3: Implement Top-k panel**

Use k values 1 through 100. For each model and k, count adjusted ranks ≤ k.
For IEI, use `Xrare rank-augmented` as the optimistic Xrare curve. Keep all
seven comparator rows. For patient-cluster CI bands, use the same patient draw
for all models.

Source columns:

```text
dataset,k,model,hits,total,recall,ci_low,ci_high
```

- [ ] **Step 4: Implement candidate-count panel**

Use a paired distribution representation:

- shared model order;
- VIPER-Decontam highlighted;
- log1p scale if zero and large comparator values coexist;
- source raw counts before any visualization transform.

Legacy mode uses paired Wilcoxon+BH. Patient-cluster mode uses mean difference
and paired percentile intervals.

- [ ] **Step 5: Verify GREEN and inspect preview images**

```bash
MPLCONFIGDIR=/tmp/viper-mpl PYTHONPATH=. pytest -q \
  tests/test_plot_decontam_figure2.py
```

- [ ] **Step 6: Commit**

```bash
git add scripts/plot_decontam_figure2.py tests/test_plot_decontam_figure2.py
git commit -m "Add Top-k and candidate count figure panels"
```

---

### Task 5: Subset Panels in Legacy and Patient-Cluster Modes

**Files:**
- Modify: `scripts/plot_decontam_figure2.py`
- Modify: `tests/test_plot_decontam_figure2.py`

**Interfaces:**
- Consumes: `subset_rank_legacy_stats`, `subset_top10_patient_bootstrap`, `plot_subset_panel`.
- Produces: Fig. 2c/d and S1a/b.

- [ ] **Step 1: Write failing tests**

```python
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
    tmp_path, subset, rows, patients, top10_hits
):
    ranks = build_iei_rank_table(PER_VARIANT, S2)
    subsets = build_subset_table(S2)
    for mode in ("legacy", "patient_cluster"):
        prefix = tmp_path / f"{subset}_{mode}"
        plot_subset_panel(ranks, subsets, subset, mode, prefix)
        source = pd.read_csv(f"{prefix}.source_data.csv")
        assert source["patient"].nunique() == patients
        assert source["cpra"].nunique() <= rows
        vipr_top10 = (
            source[source["model"] == "VIPER-Decontam"]["adjusted_rank"] <= 10
        ).sum()
        assert vipr_top10 == top10_hits
```

- [ ] **Step 2: Verify RED**

```bash
MPLCONFIGDIR=/tmp/viper-mpl PYTHONPATH=. pytest -q \
  tests/test_plot_decontam_figure2.py -k subset
```

- [ ] **Step 3: Implement the shared two-axis layout**

Top axis:

- strip plot of adjusted ranks;
- clipping at the 95th percentile for visual range only;
- y-axis label `Adjusted rank`;
- model order shared with all other panels.

Bottom axis:

- Top-10 recall bars;
- legacy mode: BH-adjusted significance brackets against VIPER-Decontam;
- patient-cluster mode: 95% CI error bars and no variant-level brackets.

- [ ] **Step 4: Verify GREEN**

```bash
MPLCONFIGDIR=/tmp/viper-mpl PYTHONPATH=. pytest -q \
  tests/test_plot_decontam_figure2.py -k subset
```

- [ ] **Step 5: Commit**

```bash
git add scripts/plot_decontam_figure2.py tests/test_plot_decontam_figure2.py
git commit -m "Add subset performance figure panels"
```

---

### Task 6: CLI, Full Export, and Figure QA

**Files:**
- Modify: `scripts/plot_decontam_figure2.py`
- Modify: `tests/test_plot_decontam_figure2.py`
- Modify: `requirements.txt` only if a runtime requirement is genuinely missing

**Interfaces:**
- Consumes: every prior function.
- Produces: complete generated panel set and QA manifest.

- [ ] **Step 1: Write failing manifest test**

```python
from scripts.plot_decontam_figure2 import build_manifest


def test_build_manifest_records_panel_counts_and_inputs():
    manifest = build_manifest(
        panel_files=[Path("a.pdf"), Path("c_legacy.pdf"), Path("c_patient.pdf")],
        input_paths=[PER_VARIANT, S2, IRD_SUMMARY],
        row_counts={"IEI": 258, "IRD": 93},
    )
    assert manifest["panel_count"] == 3
    assert manifest["row_counts"] == {"IEI": 258, "IRD": 93}
    assert all("sha256" in item for item in manifest["inputs"])
```

- [ ] **Step 2: Verify RED**

```bash
MPLCONFIGDIR=/tmp/viper-mpl PYTHONPATH=. pytest -q \
  tests/test_plot_decontam_figure2.py::test_build_manifest_records_panel_counts_and_inputs
```

- [ ] **Step 3: Implement CLI**

CLI arguments:

```text
--output-dir
--per-variant
--s2
--ird-summary
--iei-results
--iei-ranges
--sample-map
--legacy-counts
--bootstrap-replicates
--seed
```

Default output:

```text
VIPER/audit/figure2_decontam_20261201
```

- [ ] **Step 4: Generate all panels**

```bash
MPLCONFIGDIR=/tmp/viper-mpl PYTHONPATH=. python \
  scripts/plot_decontam_figure2.py \
  --output-dir ../../audit/figure2_decontam_20261201
```

- [ ] **Step 5: Run static and rendered QA**

```bash
python /home/liuhaohan/.codex/skills/nature-figure/scripts/validate_figure.py \
  scripts/plot_decontam_figure2.py
```

For every generated PDF:

```bash
python /home/liuhaohan/.codex/skills/nature-figure/scripts/audit_pdf_text.py \
  PANEL.pdf --min-pt 5
python /home/liuhaohan/.codex/skills/nature-figure/scripts/audit_figure_collisions.py \
  PANEL.pdf \
  --json-out QA_DIR/PANEL.collision-audit.json \
  --overlay-pdf QA_DIR/PANEL.collision-audit.pdf
```

Fix any blocking finding and rerender.

- [ ] **Step 6: Inspect all panel previews**

Inspect every PNG at final physical size for:

- clipping;
- unreadable labels;
- missing legends;
- inconsistent model colors;
- incorrect uncertainty bars;
- overlapping significance brackets;
- unintended opaque backgrounds.

- [ ] **Step 7: Run full tests**

```bash
MPLCONFIGDIR=/tmp/viper-mpl PYTHONPATH=. pytest -q tests
```

- [ ] **Step 8: Commit**

```bash
git add scripts/plot_decontam_figure2.py \
  tests/test_plot_decontam_figure2.py \
  requirements.txt
git commit -m "Generate decontaminated figure 2 panels"
```

Do not commit generated PDF/SVG/PNG previews unless explicitly requested.
