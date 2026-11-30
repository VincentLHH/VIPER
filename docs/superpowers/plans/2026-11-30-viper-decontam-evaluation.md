# VIPER Decontaminated-Model Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a reproducible, tested command-line workflow that applies the original consequence filters, reconstructs candidate rankings, verifies all published IEI S2 ranks, and calculates all IEI and IRD decontaminated-model metrics.

**Architecture:** Add one focused evaluation module in the version-controlled Python repository. The module exposes pure helper functions for consequence filtering, score transformation, ranking, adjusted-rank calculation, cohort mapping, metric aggregation, and bootstrap confidence intervals. A CLI orchestrates input loading, validation, output persistence, and run metadata.

**Tech Stack:** Python 3.10, pandas 2.3.3, NumPy 2.2.6, openpyxl 3.1.5, SciPy 1.15.3, pytest.

## Global Constraints

- Consequence filtering must occur before candidate ranking.
- IEI excludes exactly: `Intron`, `Noncoding`, `3-UTR`, `5-UTR`, `Upstream1K`, `Downstream1K`.
- IRD excludes exactly: `3_prime_UTR_variant`, `5_prime_UTR_variant`, `intron_variant`, `upstream_gene_variant`, `downstream_gene_variant`, `intergenic_variant`, `non_coding_transcript_exon_variant`, `non_coding_transcript_variant`.
- For serialized multi-term consequences, drop a record only when every term is in the exclusion set.
- Keep combinations containing at least one term outside the exclusion set.
- A phenotype-positive call requires the exact response `positive`.
- Ranking score is `prop[0]` for `positive` and `1 - prop[0]` for every other response.
- For duplicate retained annotations of one CPRA, use the smallest ordinary rank.
- Subtract other causal variants in the same patient that have a smaller ordinary rank.
- Use patient-cluster percentile bootstrap with 10,000 replicates and seed 42.
- The old IEI rank audit must reproduce all 258 S2 VIPER ranks.
- Add SciPy `1.15.3` to `requirements.txt`.
- Do not modify training or inference inputs.
- Do not choose filters based on resulting performance.

---

## File Structure

- Create: `scripts/evaluate_decontam_results.py`
  - Consequence parsing and filtering.
  - Score transformation and ranking.
  - IEI and IRD input loading.
  - IEI sample mapping and IRD mapping reconstruction.
  - Adjusted-rank and metric calculations.
  - Patient-cluster bootstrap.
  - Old S2 rank audit.
  - CLI, output persistence, and run metadata.
- Create: `tests/test_evaluate_decontam_results.py`
  - Unit tests for pure functions.
  - Synthetic mapping and ranking tests.
  - Output-schema tests.
- Modify: `requirements.txt`
  - Add `scipy==1.15.3`.
- Modify: `README.md`
  - Add the evaluation command and output description.

### Public interfaces

The implementation exposes these exact names:

```python
IEI_EXCLUDED_CONSEQUENCES: frozenset[str]
IRD_EXCLUDED_CONSEQUENCES: frozenset[str]
DEFAULT_TOPK: tuple[int, ...]

def parse_consequence_terms(value: object) -> tuple[str, ...]
def should_drop_consequence(
    value: object, excluded: frozenset[str]
) -> bool
def adjusted_score(response: object, cumulative_probability: float) -> float
def rank_sample_records(
    records: list[dict[str, object]],
    excluded_consequences: frozenset[str],
) -> list[dict[str, object]]
def compute_adjusted_ranks(
    causal_rows: list[dict[str, object]],
    ranked_records_by_case: dict[str, list[dict[str, object]]],
) -> list[dict[str, object]]
def summarize_metrics(
    rows: list[dict[str, object]],
    topk: tuple[int, ...] = DEFAULT_TOPK,
) -> list[dict[str, object]]
def summarize_positive_counts(values: list[int]) -> dict[str, float]
def build_patient_bootstrap_indices(
    patient_ids: list[str],
    n_resamples: int,
    seed: int,
) -> np.ndarray
def reconstruct_ird_sample_map(
    sample_information: list[dict[str, object]],
    case_information: dict[str, dict[str, object]],
) -> list[dict[str, object]]
def audit_old_iei_ranks(
    metadata_path: Path,
    s2_path: Path,
) -> dict[str, object]
```

---

### Task 1: Implement Consequence Filtering, Score Transformation, and Sample Ranking

**Files:**
- Create: `tests/test_evaluate_decontam_results.py`
- Create: `scripts/evaluate_decontam_results.py`

**Interfaces:**
- Consumes: no earlier task outputs.
- Produces: `parse_consequence_terms`, `should_drop_consequence`, `adjusted_score`, `rank_sample_records`, and the two consequence constants.

- [ ] **Step 1: Write failing tests for consequence parsing, filtering, scoring, and ranking**

Add to `tests/test_evaluate_decontam_results.py`:

```python
from scripts.evaluate_decontam_results import (
    IEI_EXCLUDED_CONSEQUENCES,
    IRD_EXCLUDED_CONSEQUENCES,
    adjusted_score,
    parse_consequence_terms,
    rank_sample_records,
    should_drop_consequence,
)


def test_parse_consequence_terms_supports_serialized_lists():
    value = "['splice_region_variant', 'intron_variant']"
    assert parse_consequence_terms(value) == (
        "splice_region_variant",
        "intron_variant",
    )


def test_ird_filter_removes_pure_non_coding_combinations():
    assert should_drop_consequence(
        "['intron_variant', 'non_coding_transcript_variant']",
        IRD_EXCLUDED_CONSEQUENCES,
    )


def test_ird_filter_retains_splice_plus_intron():
    assert not should_drop_consequence(
        "['splice_region_variant', 'intron_variant']",
        IRD_EXCLUDED_CONSEQUENCES,
    )


def test_iei_filter_uses_simplified_categories():
    assert should_drop_consequence("Noncoding", IEI_EXCLUDED_CONSEQUENCES)
    assert not should_drop_consequence("Synonymous", IEI_EXCLUDED_CONSEQUENCES)


def test_adjusted_score_transforms_positive_negative_and_nonstandard():
    assert adjusted_score("positive", 0.8) == pytest.approx(0.8)
    assert adjusted_score("negative", 0.8) == pytest.approx(0.2)
    assert adjusted_score("fp", 0.8) == pytest.approx(0.2)


def test_rank_sample_records_filters_before_ranking_and_keeps_best_duplicate():
    records = [
        {"cpra": "A", "response": "positive", "prop": [0.90]},
        {"cpra": "B", "response": "positive", "prop": [0.99]},
        {"cpra": "C", "response": "negative", "prop": [0.85]},
        {"cpra": "A", "response": "positive", "prop": [0.80]},
    ]
    ranks = {}
    for row in rank_sample_records(
        records,
        excluded_consequences=frozenset(),
    ):
        ranks[row["cpra"]] = min(
            ranks.get(row["cpra"], row["ordinary_rank"]),
            row["ordinary_rank"],
        )
    assert ranks["B"] == 1
    assert ranks["A"] == 2
    assert ranks["C"] == 3
```

The final test assumes each input record includes a consequence key named
`functional_consequence`. Add it explicitly to the fixture as follows:

```python
{"cpra": "A", "response": "positive", "prop": [0.90],
 "functional_consequence": "Missense"}
```

Use `Missense` as the consequence for every record in this test.

- [ ] **Step 2: Run the tests and verify RED**

Run:

```bash
PYTHONPATH=. pytest -q tests/test_evaluate_decontam_results.py
```

Expected: collection fails with `ModuleNotFoundError` or import error because
`scripts.evaluate_decontam_results` does not exist.

- [ ] **Step 3: Implement minimal filtering and ranking**

Create `scripts/evaluate_decontam_results.py` with:

```python
from __future__ import annotations

import ast
from pathlib import Path

IEI_EXCLUDED_CONSEQUENCES = frozenset({
    "intron",
    "noncoding",
    "3-utr",
    "5-utr",
    "upstream1k",
    "downstream1k",
})

IRD_EXCLUDED_CONSEQUENCES = frozenset({
    "3_prime_utr_variant",
    "5_prime_utr_variant",
    "intron_variant",
    "upstream_gene_variant",
    "downstream_gene_variant",
    "intergenic_variant",
    "non_coding_transcript_exon_variant",
    "non_coding_transcript_variant",
})

def parse_consequence_terms(value: object) -> tuple[str, ...]:
    text = str(value or "").strip()
    if not text:
        return ()
    if text.startswith("["):
        parsed = ast.literal_eval(text)
        return tuple(str(term).strip() for term in parsed)
    return (text,)

def should_drop_consequence(
    value: object,
    excluded: frozenset[str],
) -> bool:
    normalized = frozenset(
        term.lower() for term in parse_consequence_terms(value)
    )
    return bool(normalized) and normalized.issubset(excluded)

def adjusted_score(response: object, cumulative_probability: float) -> float:
    probability = float(cumulative_probability)
    if str(response).strip().lower() == "positive":
        return probability
    return 1.0 - probability

def rank_sample_records(
    records: list[dict[str, object]],
    excluded_consequences: frozenset[str],
) -> list[dict[str, object]]:
    retained = [
        {**record, "source_index": index}
        for index, record in enumerate(records)
        if not should_drop_consequence(
            record.get("functional_consequence"),
            excluded_consequences,
        )
    ]
    for record in retained:
        record["score"] = adjusted_score(
            record.get("response"),
            float(record["prop"][0]),
        )
    retained.sort(
        key=lambda record: (
            -float(record["score"]),
            int(record["source_index"]),
        )
    )
    for rank, record in enumerate(retained, start=1):
        record["ordinary_rank"] = rank
    return retained
```

Add a comment above the constants stating that IEI values are normalized to
lowercase and IRD values are VEP consequence names.

- [ ] **Step 4: Run the tests and verify GREEN**

Run:

```bash
PYTHONPATH=. pytest -q tests/test_evaluate_decontam_results.py
```

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add scripts/evaluate_decontam_results.py tests/test_evaluate_decontam_results.py
git commit -m "Add consequence-aware ranking primitives"
```

---

### Task 2: Implement Adjusted Ranks, Cohort Metrics, and Bootstrap Indices

**Files:**
- Modify: `scripts/evaluate_decontam_results.py`
- Modify: `tests/test_evaluate_decontam_results.py`

**Interfaces:**
- Consumes: `rank_sample_records` and record dictionaries containing `cpra`, `ordinary_rank`, `score`, and `response`.
- Produces: `compute_adjusted_ranks`, `summarize_metrics`, `summarize_positive_counts`, `build_patient_bootstrap_indices`, and `DEFAULT_TOPK`.

- [ ] **Step 1: Write failing tests for adjusted rank and metrics**

Append:

```python
import numpy as np
import pytest

from scripts.evaluate_decontam_results import (
    DEFAULT_TOPK,
    build_patient_bootstrap_indices,
    compute_adjusted_ranks,
    summarize_positive_counts,
    summarize_metrics,
)


def test_compute_adjusted_ranks_subtracts_better_causal_variants():
    causal_rows = [
        {"case": "1", "cpra": "A"},
        {"case": "1", "cpra": "B"},
        {"case": "2", "cpra": "C"},
    ]
    ranked = {
        "1": [
            {"cpra": "A", "ordinary_rank": 2},
            {"cpra": "B", "ordinary_rank": 7},
        ],
        "2": [{"cpra": "C", "ordinary_rank": 3}],
    }
    rows = compute_adjusted_ranks(causal_rows, ranked)
    adjusted = {row["cpra"]: row["adjusted_rank"] for row in rows}
    assert adjusted == {"A": 2, "B": 6, "C": 3}


def test_compute_adjusted_ranks_marks_absent_causal_as_infinite():
    rows = compute_adjusted_ranks(
        [{"case": "1", "cpra": "MISSING"}],
        {"1": []},
    )
    assert np.isinf(rows[0]["adjusted_rank"])


def test_summarize_metrics_reports_variant_and_patient_outcomes():
    rows = [
        {"case": "1", "response": "positive", "adjusted_rank": 1},
        {"case": "1", "response": "negative", "adjusted_rank": 6},
        {"case": "2", "response": "positive", "adjusted_rank": 20},
    ]
    metrics = summarize_metrics(rows)
    top5 = next(row for row in metrics if row["metric"] == "top5")
    assert top5["variant_hits"] == 1
    assert top5["patient_any_hits"] == 1
    assert top5["patient_all_hits"] == 0


def test_bootstrap_indices_are_seeded_and_patient_clustered():
    first = build_patient_bootstrap_indices(["3", "1", "2"], 10, 42)
    second = build_patient_bootstrap_indices(["2", "3", "1"], 10, 42)
    assert first.shape == (10, 3)
    assert np.array_equal(first, second)


def test_summarize_positive_counts_reports_distribution():
    result = summarize_positive_counts([0, 1, 1, 4])
    assert result == {
        "total": 6,
        "mean": 1.5,
        "median": 1.0,
        "q1": 0.75,
        "q3": 2.5,
        "minimum": 0,
        "maximum": 4,
        "zero_patients": 1,
    }
```

- [ ] **Step 2: Run the tests and verify RED**

Run:

```bash
PYTHONPATH=. pytest -q tests/test_evaluate_decontam_results.py
```

Expected: import fails because the new functions are absent.

- [ ] **Step 3: Implement adjusted ranks, metrics, and seeded indices**

Add:

```python
import math
import numpy as np

DEFAULT_TOPK = (1, 2, 3, 5, 10, 20, 35, 50, 80, 100, 200)

def compute_adjusted_ranks(
    causal_rows: list[dict[str, object]],
    ranked_records_by_case: dict[str, list[dict[str, object]]],
) -> list[dict[str, object]]:
    best_rank: dict[str, dict[str, int]] = {}
    for case, records in ranked_records_by_case.items():
        case_ranks: dict[str, int] = {}
        for record in records:
            cpra = str(record["cpra"])
            rank = int(record["ordinary_rank"])
            case_ranks[cpra] = min(case_ranks.get(cpra, rank), rank)
        best_rank[case] = case_ranks
    result = []
    for row in causal_rows:
        case = str(row["case"])
        cpra = str(row["cpra"])
        ordinary_rank = best_rank.get(case, {}).get(cpra, math.inf)
        result.append({
            **row,
            "ordinary_rank": ordinary_rank,
            "adjusted_rank": ordinary_rank,
        })

    rows_by_case: dict[str, list[dict[str, object]]] = {}
    for row in result:
        rows_by_case.setdefault(str(row["case"]), []).append(row)

    for rows in rows_by_case.values():
        ordinary = [float(row["ordinary_rank"]) for row in rows]
        for row in rows:
            own = float(row["ordinary_rank"])
            if math.isinf(own):
                continue
            row["adjusted_rank"] = own - sum(
                other < own for other in ordinary if not math.isinf(other)
            )
    return result

def summarize_metrics(
    rows: list[dict[str, object]],
    topk: tuple[int, ...] = DEFAULT_TOPK,
) -> list[dict[str, object]]:
    rows_by_case: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        rows_by_case.setdefault(str(row["case"]), []).append(row)
    patient_count = len(rows_by_case)
    metrics = [
        {
            "metric": "positive_call",
            "variant_hits": sum(
                str(row["response"]).lower() == "positive" for row in rows
            ),
            "variant_total": len(rows),
            "patient_any_hits": sum(
                any(
                    str(row["response"]).lower() == "positive"
                    for row in patient_rows
                )
                for patient_rows in rows_by_case.values()
            ),
            "patient_total": patient_count,
        }
    ]
    for k in topk:
        metrics.append({
            "metric": f"top{k}",
            "variant_hits": sum(
                float(row["adjusted_rank"]) <= k for row in rows
            ),
            "variant_total": len(rows),
            "patient_any_hits": sum(
                any(float(row["adjusted_rank"]) <= k for row in patient_rows)
                for patient_rows in rows_by_case.values()
            ),
            "patient_all_hits": sum(
                all(float(row["adjusted_rank"]) <= k for row in patient_rows)
                for patient_rows in rows_by_case.values()
            ),
            "patient_total": patient_count,
        })
    return metrics

def build_patient_bootstrap_indices(
    patient_ids: list[str],
    n_resamples: int,
    seed: int,
) -> np.ndarray:
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    patients = sorted(set(patient_ids))
    if not patients:
        raise ValueError("at least one patient is required")
    return np.random.default_rng(seed).integers(
        0,
        len(patients),
        size=(n_resamples, len(patients)),
    )

def summarize_positive_counts(values: list[int]) -> dict[str, float]:
    if not values:
        raise ValueError("at least one positive-call count is required")
    array = np.asarray(values, dtype=float)
    q1, q3 = np.percentile(array, [25, 75])
    return {
        "total": float(array.sum()),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "q1": float(q1),
        "q3": float(q3),
        "minimum": float(array.min()),
        "maximum": float(array.max()),
        "zero_patients": int((array == 0).sum()),
    }
```

- [ ] **Step 4: Run the tests and verify GREEN**

Run:

```bash
PYTHONPATH=. pytest -q tests/test_evaluate_decontam_results.py
```

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add scripts/evaluate_decontam_results.py tests/test_evaluate_decontam_results.py
git commit -m "Add adjusted-rank and metric calculations"
```

---

### Task 3: Load IEI Inputs, Validate Sample Mapping, and Audit Old S2 Ranks

**Files:**
- Modify: `scripts/evaluate_decontam_results.py`
- Modify: `tests/test_evaluate_decontam_results.py`

**Interfaces:**
- Consumes: consequence filtering and ranking functions from Tasks 1-2.
- Produces:
  - `load_iei_causal_rows(s2_path: Path) -> list[dict[str, object]]`;
  - `load_iei_sample_map(path: Path, causal_rows: list[dict[str, object]]) -> dict[str, str]`;
  - `extract_inference_record(record: dict[str, object], dataset: str) -> dict[str, object]`;
  - `audit_old_iei_ranks(metadata_path: Path, s2_path: Path) -> dict[str, object]`.

- [ ] **Step 1: Write failing tests for IEI loading and old-rank audit**

Append:

```python
from pathlib import Path

from scripts.evaluate_decontam_results import (
    audit_old_iei_ranks,
    load_iei_causal_rows,
    load_iei_sample_map,
)


def test_load_iei_sample_map_rejects_duplicate_case_mapping(tmp_path):
    mapping = tmp_path / "map.csv"
    mapping.write_text(
        "CASE_ID,CASE_NUM_ID\nSAMPLE_A,1\nSAMPLE_B,1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate case"):
        load_iei_sample_map(
            mapping,
            [{"case": "1"}, {"case": "2"}],
        )


def test_old_iei_rank_audit_reproduces_all_258_ranks():
    result = audit_old_iei_ranks(
        Path("Eval/example_metadata.xlsx"),
        Path(
            "../../revision/1027/"
            "Supplementary Tables-20261023.xlsx"
        ),
    )
    assert result["matched_ranks"] == 258
    assert result["total_ranks"] == 258
```

Also add a temporary-workbook test for `load_iei_causal_rows`:

```python
def test_load_iei_causal_rows_reads_s2_header_rows(tmp_path):
    from openpyxl import Workbook

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "S2"
    sheet.append(["title"])
    sheet.append(["note"])
    sheet.append(["group", None, None])
    sheet.append(["case_ID", "cpra", "Gene"])
    sheet.append([7, "chr1-10-A-C", "GENE"])
    path = tmp_path / "s2.xlsx"
    workbook.save(path)
    rows = load_iei_causal_rows(path)
    assert rows == [{"case": "7", "cpra": "chr1-10-A-C", "gene": "GENE"}]
```

- [ ] **Step 2: Run the tests and verify RED**

Run:

```bash
PYTHONPATH=. pytest -q tests/test_evaluate_decontam_results.py
```

Expected: import failures for the new IEI functions.

- [ ] **Step 3: Implement IEI loaders and published-rank audit**

Add:

```python
import pandas as pd

def load_iei_causal_rows(s2_path: Path) -> list[dict[str, object]]:
    frame = pd.read_excel(
        s2_path,
        sheet_name="S2",
        header=3,
        usecols="A:C",
    )
    frame.columns = ["case", "cpra", "gene"]
    return [
        {
            "case": str(int(row.case)),
            "cpra": str(row.cpra),
            "gene": str(row.gene),
        }
        for row in frame.itertuples(index=False)
    ]

def load_iei_sample_map(
    path: Path,
    causal_rows: list[dict[str, object]],
) -> dict[str, str]:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    mapping = {
        str(row.CASE_ID): str(int(row.CASE_NUM_ID))
        for row in frame.itertuples(index=False)
    }
    cases = {str(row["case"]) for row in causal_rows}
    mapped_cases = list(mapping.values())
    if len(mapped_cases) != len(set(mapped_cases)):
        raise ValueError("duplicate case assignment in IEI sample map")
    if set(mapped_cases) != cases:
        raise ValueError("IEI sample map does not cover exactly the S2 cases")
    return mapping

def extract_inference_record(
    record: dict[str, object],
    dataset: str,
) -> dict[str, object]:
    labels = ast.literal_eval(str(record["labels"]))
    annotation = (
        json.loads(str(labels["anno"]))
        if isinstance(labels.get("anno"), str)
        else labels.get("anno", {})
    )
    consequence = (
        annotation.get("functional consequences", "")
        if dataset == "IEI"
        else labels.get("functional consequences", "")
    )
    return {
        "cpra": str(labels.get("cpra", "")),
        "gene": str(labels.get("gene symbol", "")),
        "response": str(record.get("response", "")).strip().lower(),
        "prop": list(record.get("prop") or [float("nan")]),
        "functional_consequence": consequence,
    }
```

Implement `audit_old_iei_ranks` using the old metadata workbook:

1. read `result_1`;
2. map `Source.Name` to case;
3. retain records not filtered by `IEI_EXCLUDED_CONSEQUENCES`;
4. add `source_index` from metadata row order;
5. calculate score from `predict` and `AdjustedScore`;
6. rank each case;
7. construct S2 causal rows from `case_ID`, `cpra`, `Gene`;
8. compute adjusted ranks;
9. compare with S2 column position 17 (`VIPER rank`);
10. return `matched_ranks`, `total_ranks`, and mismatch details.

Use column position 17 because repeated `rank` headers make name-based access
ambiguous.

- [ ] **Step 4: Run the tests and verify GREEN**

Run:

```bash
PYTHONPATH=. pytest -q tests/test_evaluate_decontam_results.py
```

Expected: all unit and integration tests pass; the audit reports `258/258`.

- [ ] **Step 5: Commit**

```bash
git add scripts/evaluate_decontam_results.py tests/test_evaluate_decontam_results.py
git commit -m "Audit IEI evaluation ranks"
```

---

### Task 4: Load IRD Inputs and Reconstruct the Sample-to-Case Map

**Files:**
- Modify: `scripts/evaluate_decontam_results.py`
- Modify: `tests/test_evaluate_decontam_results.py`

**Interfaces:**
- Consumes: `extract_inference_record` from Task 3.
- Produces:
  - `load_ird_causal_rows(summary_path: Path) -> list[dict[str, object]]`;
  - `extract_ird_sample_information(...) -> list[dict[str, object]]`;
  - `reconstruct_ird_sample_map(...) -> list[dict[str, object]]`.

- [ ] **Step 1: Write failing tests for unique and ambiguous IRD mapping**

Append:

```python
from scripts.evaluate_decontam_results import reconstruct_ird_sample_map


def test_reconstruct_ird_sample_map_assigns_unique_case():
    result = reconstruct_ird_sample_map(
        sample_information=[
            {
                "sample_name": "sample_A",
                "phenotype": "retinitis pigmentosa",
                "cpras": {"CHR1-10-A-C"},
            }
        ],
        case_information={
            "1": {
                "phenotype": "Retinitis pigmentosa",
                "cpras": {"CHR1-10-A-C", "CHR1-20-T-G"},
            }
        },
    )
    assert result[0]["case"] == "1"
    assert result[0]["matched_cpras"] == 1


def test_reconstruct_ird_sample_map_rejects_missing_assignment():
    with pytest.raises(ValueError, match="unassigned"):
        reconstruct_ird_sample_map(
            sample_information=[
                {
                    "sample_name": "sample_A",
                    "phenotype": "cone dystrophy",
                    "cpras": {"CHR1-10-A-C"},
                }
            ],
            case_information={
                "1": {
                    "phenotype": "Retinitis pigmentosa",
                    "cpras": {"CHR1-20-T-G"},
                }
            },
        )


def test_reconstruct_ird_sample_map_rejects_incomplete_causal_match():
    with pytest.raises(ValueError, match="does not contain all target CPRAs"):
        reconstruct_ird_sample_map(
            sample_information=[
                {
                    "sample_name": "sample_A",
                    "phenotype": "retinitis pigmentosa",
                    "cpras": {"CHR1-10-A-C"},
                }
            ],
            case_information={
                "1": {
                    "phenotype": "Retinitis pigmentosa",
                    "cpras": {"CHR1-10-A-C", "CHR1-20-T-G"},
                }
            },
        )
```

- [ ] **Step 2: Run the tests and verify RED**

Run:

```bash
PYTHONPATH=. pytest -q tests/test_evaluate_decontam_results.py
```

Expected: import fails because `reconstruct_ird_sample_map` is absent.

- [ ] **Step 3: Implement IRD loading and deterministic assignment**

Add:

```python
from scipy.optimize import linear_sum_assignment

def _normalize_phenotype(value: object) -> str:
    text = " ".join(str(value or "").strip().lower().split())
    return re.sub(r"^inherited retinal disease,\s*", "", text)

def reconstruct_ird_sample_map(
    sample_information: list[dict[str, object]],
    case_information: dict[str, dict[str, object]],
) -> list[dict[str, object]]:
    samples = [str(row["sample_name"]) for row in sample_information]
    cases = sorted(case_information, key=int)
    scores = np.full((len(samples), len(cases)), -1, dtype=int)
    for sample_index, sample in enumerate(sample_information):
        sample_phenotype = _normalize_phenotype(sample["phenotype"])
        sample_cpras = {str(value).upper() for value in sample["cpras"]}
        for case_index, case in enumerate(cases):
            case_phenotype = _normalize_phenotype(
                case_information[case]["phenotype"]
            )
            phenotype_matches = (
                case_phenotype == sample_phenotype
                or case_phenotype.startswith(sample_phenotype + ",")
                or case_phenotype.startswith(sample_phenotype + " ")
            )
            if phenotype_matches:
                case_cpras = {
                    str(value).upper()
                    for value in case_information[case]["cpras"]
                }
                scores[sample_index, case_index] = len(
                    sample_cpras & case_cpras
                )
    rows, columns = linear_sum_assignment(-scores)
    result = []
    for sample_index, case_index in zip(rows, columns):
        score = int(scores[sample_index, case_index])
        if score < 0:
            raise ValueError(
                f"unassigned IRD sample {samples[sample_index]}: "
                "no phenotype-compatible case"
            )
        target = len(case_information[cases[case_index]]["cpras"])
        if score != target:
            raise ValueError(
                f"IRD sample {samples[sample_index]} does not contain all "
                f"target CPRAs for case {cases[case_index]}: "
                f"{score}/{target}"
            )
        result.append({
            "sample_name": samples[sample_index],
            "case": cases[case_index],
            "matched_cpras": score,
            "target_cpras": target,
        })
    if len({row["case"] for row in result}) != len(cases):
        raise ValueError("IRD mapping is not one-to-one")
    return result
```

Implement `load_ird_causal_rows` with:

```python
def load_ird_causal_rows(summary_path: Path) -> list[dict[str, object]]:
    frame = pd.read_excel(summary_path, sheet_name="Sheet1", header=1)
    return [
        {
            "case": str(int(row.case_ID)),
            "cpra": str(row.cpra),
            "gene": str(row.Gene),
            "phenotype": str(row.Phenotype),
        }
        for row in frame.itertuples(index=False)
    ]
```

Extract sample phenotype and CPRAs from the first record, then stream the
remaining records according to `sample_ranges_IRD.csv`. Parse
`Clinical phenotype:` from the joined messages and remove the
`Inherited retinal disease, ` prefix.

After assignment, assert every mapped sample contains every target CPRA for
its case. Persist the map through the output layer in Task 5.

- [ ] **Step 4: Run the tests and verify GREEN**

Run:

```bash
PYTHONPATH=. pytest -q tests/test_evaluate_decontam_results.py
```

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add scripts/evaluate_decontam_results.py tests/test_evaluate_decontam_results.py
git commit -m "Reconstruct IRD sample mappings"
```

---

### Task 5: Add Cohort Orchestration, Bootstrap Intervals, Persistence, and CLI

**Files:**
- Modify: `scripts/evaluate_decontam_results.py`
- Modify: `tests/test_evaluate_decontam_results.py`

**Interfaces:**
- Consumes: all prior helpers.
- Produces:
  - `evaluate_cohort(...) -> dict[str, object]`;
  - `write_evaluation_outputs(...) -> None`;
  - `main(argv: list[str] | None = None) -> int`.

- [ ] **Step 1: Write failing persistence and CLI tests**

Append:

```python
import json

from scripts.evaluate_decontam_results import (
    bootstrap_metric_intervals,
    write_evaluation_outputs,
)


def test_write_evaluation_outputs_creates_all_schemas(tmp_path):
    rows = [
        {
            "dataset": "IEI",
            "subset": "full",
            "case": "1",
            "cpra": "chr1-10-A-C",
            "gene": "GENE",
            "response": "positive",
            "ordinary_rank": 1,
            "adjusted_rank": 1,
            "overlap": False,
        }
    ]
    metrics = [
        {
            "dataset": "IEI",
            "subset": "full",
            "metric": "top10",
            "variant_hits": 1,
            "variant_total": 1,
            "patient_any_hits": 1,
            "patient_all_hits": 1,
            "patient_total": 1,
        }
    ]
    write_evaluation_outputs(
        output_dir=tmp_path,
        summary={"valid": True},
        metrics=metrics,
        per_variant_rows=rows,
        sample_map=[{"dataset": "IEI", "sample_name": "S1", "case": "1"}],
        filter_counts=[
            {"dataset": "IEI", "consequence": "Intron", "drop": True, "count": 1}
        ],
        run_metadata={"seed": 42},
    )
    expected = {
        "summary.json",
        "metrics.tsv",
        "per_variant.tsv",
        "sample_case_mapping.tsv",
        "consequence_filter_counts.tsv",
        "run_metadata.json",
    }
    assert expected == {path.name for path in tmp_path.iterdir()}
    assert json.loads((tmp_path / "summary.json").read_text())["valid"] is True


def test_bootstrap_metric_intervals_returns_bounded_patient_cluster_ci():
    rows = [
        {"case": "1", "response": "positive", "adjusted_rank": 1},
        {"case": "2", "response": "negative", "adjusted_rank": 20},
    ]
    intervals = bootstrap_metric_intervals(
        rows,
        {
            "metric": "top10",
            "variant_hits": 1,
            "variant_total": 2,
            "patient_any_hits": 1,
            "patient_all_hits": 0,
            "patient_total": 2,
        },
        n_resamples=100,
        seed=42,
    )
    assert 0 <= intervals["variant_ci_low"] <= intervals["variant_ci_high"] <= 1
    assert 0 <= intervals["patient_any_ci_low"] <= intervals["patient_any_ci_high"] <= 1
    assert 0 <= intervals["patient_all_ci_low"] <= intervals["patient_all_ci_high"] <= 1
```

- [ ] **Step 2: Run the test and verify RED**

Run:

```bash
PYTHONPATH=. pytest -q tests/test_evaluate_decontam_results.py::test_write_evaluation_outputs_creates_all_schemas
```

Expected: import fails because `write_evaluation_outputs` is absent.

- [ ] **Step 3: Implement bootstrap intervals and orchestration**

Implement `bootstrap_metric_intervals` with one patient-level resampling matrix
per cohort and outcome:

```python
def bootstrap_metric_intervals(
    rows: list[dict[str, object]],
    metric: dict[str, object],
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, float]:
    cases = sorted({str(row["case"]) for row in rows})
    positions = build_patient_bootstrap_indices(cases, n_resamples, seed)
    rows_by_case = {
        case: [row for row in rows if str(row["case"]) == case]
        for case in cases
    }
    metric_name = str(metric["metric"])
    variant_values = []
    any_values = []
    all_values = []
    for draw in positions:
        selected = [rows_by_case[cases[index]] for index in draw]
        flat = [row for patient_rows in selected for row in patient_rows]
        if metric_name == "positive_call":
            variant_values.append(
                sum(str(row["response"]).lower() == "positive" for row in flat)
                / len(flat)
            )
            any_values.append(
                sum(
                    any(
                        str(row["response"]).lower() == "positive"
                        for row in patient_rows
                    )
                    for patient_rows in selected
                )
                / len(selected)
            )
            continue
        k = int(metric_name.removeprefix("top"))
        variant_values.append(
            sum(float(row["adjusted_rank"]) <= k for row in flat) / len(flat)
        )
        any_values.append(
            sum(
                any(float(row["adjusted_rank"]) <= k for row in patient_rows)
                for patient_rows in selected
            )
            / len(selected)
        )
        all_values.append(
            sum(
                all(float(row["adjusted_rank"]) <= k for row in patient_rows)
                for patient_rows in selected
            )
            / len(selected)
        )
    return {
        "variant_ci_low": float(np.percentile(variant_values, 2.5)),
        "variant_ci_high": float(np.percentile(variant_values, 97.5)),
        "patient_any_ci_low": float(np.percentile(any_values, 2.5)),
        "patient_any_ci_high": float(np.percentile(any_values, 97.5)),
        "patient_all_ci_low": (
            float(np.percentile(all_values, 2.5)) if all_values else float("nan")
        ),
        "patient_all_ci_high": (
            float(np.percentile(all_values, 97.5)) if all_values else float("nan")
        ),
    }
```

Implement persistence exactly as follows:

```python
import hashlib
import json

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def write_evaluation_outputs(
    *,
    output_dir: Path,
    summary: dict[str, object],
    metrics: list[dict[str, object]],
    per_variant_rows: list[dict[str, object]],
    sample_map: list[dict[str, object]],
    filter_counts: list[dict[str, object]],
    run_metadata: dict[str, object],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    for filename, rows in (
        ("metrics.tsv", metrics),
        ("per_variant.tsv", per_variant_rows),
        ("sample_case_mapping.tsv", sample_map),
        ("consequence_filter_counts.tsv", filter_counts),
    ):
        pd.DataFrame(rows).to_csv(
            output_dir / filename,
            sep="\t",
            index=False,
        )
```

When building `run_metadata`, call `sha256_file` for every input path and
record its size with `Path.stat().st_size`.

Implement cohort evaluation with this exact control flow:

```python
def evaluate_cohort(
    *,
    dataset: str,
    causal_rows: list[dict[str, object]],
    sample_to_case: dict[str, str],
    ranges_path: Path,
    results_path: Path,
    excluded_consequences: frozenset[str],
    topk: tuple[int, ...] = DEFAULT_TOPK,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, object]:
    ranges = pd.read_csv(ranges_path)
    ranked_by_case: dict[str, list[dict[str, object]]] = {}
    filter_counts: dict[tuple[str, bool], int] = {}
    positive_calls_by_case: dict[str, int] = {}
    with results_path.open(encoding="utf-8") as handle:
        for range_row in ranges.itertuples(index=False):
            sample_name = str(range_row.sample_name)
            line_count = int(range_row.line_count)
            records = []
            for source_index in range(line_count):
                raw_record = json.loads(next(handle))
                record = extract_inference_record(raw_record, dataset)
                record["source_index"] = source_index
                dropped = should_drop_consequence(
                    record["functional_consequence"],
                    excluded_consequences,
                )
                count_key = (
                    str(record["functional_consequence"]),
                    dropped,
                )
                filter_counts[count_key] = filter_counts.get(count_key, 0) + 1
                records.append(record)
            if next(handle, None) is not None:
                pass
            case = sample_to_case.get(sample_name)
            if case is None:
                continue
            ranked = rank_sample_records(records, excluded_consequences)
            ranked_by_case[case] = ranked
            positive_calls_by_case[case] = sum(
                record["response"] == "positive" for record in ranked
            )
        trailing_record = next(handle, None)
    if trailing_record is not None:
        raise ValueError(f"{results_path} has records outside declared ranges")

    evaluated = compute_adjusted_ranks(causal_rows, ranked_by_case)
    response_by_key = {}
    for case, records in ranked_by_case.items():
        for record in records:
            key = (case, str(record["cpra"]))
            current = response_by_key.get(key)
            if current is None or record["ordinary_rank"] < current[0]:
                response_by_key[key] = (
                    int(record["ordinary_rank"]),
                    str(record["response"]),
                )
    for row in evaluated:
        key = (str(row["case"]), str(row["cpra"]))
        row["response"] = response_by_key.get(key, (math.inf, "missing"))[1]

    subsets = [("full", evaluated)]
    if any("overlap" in row for row in evaluated):
        subsets.append(
            ("legacy_de_overlap", [row for row in evaluated if not row["overlap"]])
        )

    metrics = []
    for subset_name, subset_rows in subsets:
        for metric in summarize_metrics(subset_rows, topk):
            metric.update({
                "dataset": dataset,
                "subset": subset_name,
            })
            metric.update(
                bootstrap_metric_intervals(
                    subset_rows,
                    metric,
                    n_resamples=n_resamples,
                    seed=seed,
                )
            )
            metrics.append(metric)
    return {
        "rows": evaluated,
        "metrics": metrics,
        "filter_counts": filter_counts,
        "positive_calls_by_case": positive_calls_by_case,
        "positive_call_summary": summarize_positive_counts(
            list(positive_calls_by_case.values())
        ),
    }
```

The CLI must expose:

```text
--output-dir
--iei-results
--iei-ranges
--iei-sample-map
--iei-s2
--ird-results
--ird-ranges
--ird-summary
--iei-training
--ird-training
--ird-hgvsc-map
--old-iei-metadata
--bootstrap-replicates
--seed
--skip-legacy-overlap
```

Before writing files, execute the old S2 audit and abort on any mismatch.

- [ ] **Step 4: Run all tests**

Run:

```bash
PYTHONPATH=. pytest -q tests
```

Expected: all project tests pass.

- [ ] **Step 5: Commit**

```bash
git add scripts/evaluate_decontam_results.py tests/test_evaluate_decontam_results.py
git commit -m "Persist reproducible decontaminated evaluation"
```

---

### Task 6: Run Full Regression, Document Usage, and Commit Dependencies

**Files:**
- Modify: `requirements.txt`
- Modify: `README.md`
- Commit existing validated files:
  `scripts/build_decontaminated_manifests.py` and
  `tests/test_build_decontaminated_manifests.py`
- Generated only: `../../audit/decontam_evaluation_20261130/`

**Interfaces:**
- Consumes: the complete CLI and test suite.
- Produces: validated output artifacts and user-facing run instructions.

- [ ] **Step 1: Add the dependency**

Add to `requirements.txt`:

```text
scipy==1.15.3
```

- [ ] **Step 2: Add README usage**

Add a section that explains:

```bash
PYTHONPATH=. python scripts/evaluate_decontam_results.py \
  --output-dir ../../audit/decontam_evaluation_20261130
```

State that the script:

- filters consequences before ranking;
- reconstructs and persists the IRD sample map;
- audits old IEI S2 ranks;
- writes metrics, per-variant results, filter counts, and run metadata.

Also document the existing exact-overlap generator:

```bash
PYTHONPATH=. python scripts/build_decontaminated_manifests.py \
  --output-dir ../../data/decontam/20261126
```

- [ ] **Step 3: Run the full script into the audit directory**

Run:

```bash
PYTHONPATH=. python scripts/evaluate_decontam_results.py \
  --output-dir ../../audit/decontam_evaluation_20261130
```

Expected summary values:

```text
IEI full:
  variants = 258
  patients = 205
  positive calls = 2047
  top1 = 170
  top5 = 226
  top10 = 241

IRD full:
  variants = 93
  patients = 61
  positive calls = 368
  top1 = 55
  top5 = 83
  top10 = 93

old_iei_rank_audit:
  matched = 258
  total = 258
```

- [ ] **Step 4: Re-run the full test suite**

Run:

```bash
PYTHONPATH=. pytest -q tests
```

Expected: all tests pass.

- [ ] **Step 5: Inspect persisted outputs**

Run:

```bash
python -m json.tool ../../audit/decontam_evaluation_20261130/summary.json
python -m json.tool ../../audit/decontam_evaluation_20261130/run_metadata.json
```

Expected:

- no traceback;
- valid JSON;
- `old_iei_rank_audit.matched_ranks == 258`;
- all regression values match the expected summary;
- all six output files exist.

- [ ] **Step 6: Commit implementation and documentation**

```bash
git add scripts/evaluate_decontam_results.py \
  tests/test_evaluate_decontam_results.py \
  scripts/build_decontaminated_manifests.py \
  tests/test_build_decontaminated_manifests.py \
  requirements.txt README.md
git commit -m "Add reproducible decontaminated evaluation workflow"
```

Do not commit inference data, model weights, or large generated JSONL files.
