# VIPER-Decontam Fig. 2 and Performance Supplement Redraw

Date: 2026-12-01

## Goal

Regenerate the performance panels for manuscript Fig. 2 and the related
performance panels in Supplementary Fig. S1 using VIPER-Decontam results.
Deliver standalone white-background panels with editable text so the authors
can assemble the final figure separately.

Two statistical presentations will be generated for interpretability of the
subgroup comparisons:

1. a legacy presentation matching the old notebook, using variant-level
   Wilcoxon signed-rank tests and BH correction;
2. a patient-cluster presentation aligned with the manuscript's current
   statistical standard, using paired patient bootstrap intervals.

## Figure-Level Claim

VIPER-Decontam achieves higher Top-k recall than the evaluated comparator
workflows in IEI, and its ranking advantage remains visible in diagnostically
challenging subsets.

The figure does not claim that candidate-list lengths across tools measure
identical clinical workload.

## Backend and Visual Contract

- Backend: Python, matplotlib and seaborn only.
- Background: white or transparent. No dark outer canvas.
- Text: editable SVG/PDF text, `pdf.fonttype=42`, `svg.fonttype=none`.
- Palette: one consistent color for each model across all panels.
- VIPER-Decontam: signal/accent color and strongest visual salience.
- Comparator colors: restrained, low-saturation, consistent across panels.
- Panel labels: generated as standalone labels only if the panel dimensions
  include space for them; the author will assemble the final lettering.
- Formats: PNG preview at 300 dpi, SVG, PDF, and source-data CSV.
- Every export must pass the multi-panel alignment gate when a standalone
  panel contains multiple axes, the collision audit, and the text-size audit.

## Figure Contract

Results-level question:

Does VIPER-Decontam outperform the comparator workflows in IEI, and does this
advantage persist in clinically challenging subsets without relying on exact
train-test overlap?

Archetype:

Quantitative validation grid with one hero panel and subordinate stress-test
panels.

Panel responsibilities:

| Panel | Evidence role | Comparison | Output |
|---|---|---|---|
| Fig. 2a | Primary quantitative evidence | Variant-level Top-k curves for VIPER-Decontam, Base, GeneT, Xrare observed/augmented, Exomiser, PHIVE and PhenIX | Standalone line plot, optional patient-cluster 95% CI bands |
| Fig. 2b | Candidate-call burden | Per-patient phenotype-positive call counts for VIPER-Decontam and available comparator counts | Standalone paired distribution plot, legacy and patient-cluster variants |
| Fig. 2c | Stratification: CVID-like cohort | Rank distribution and Top-10 recall across models in 128 patients | Two-axis standalone panel |
| Fig. 2d | Stratification: same-gene heterogeneous phenotype | Rank distribution and Top-10 recall in 113 patients | Two-axis standalone panel |
| Fig. 2e | Subset overlap | Membership of five IEI challenge subsets | UpSet plot |
| Supplementary Fig. S1a | Boundary subset: same variant, divergent phenotype | Rank distribution and Top-10 recall in 12 patients | Two-axis standalone panel |
| Supplementary Fig. S1b | Boundary subset: compound heterozygote | Rank distribution and Top-10 recall in 31 patients | Two-axis standalone panel |
| IRD Top-k | Secondary-disease transfer | IRD variant-level Top-k curves | Standalone line plot |

## Data Contracts

### Rank-level data

Primary new-model input:

`VIPER/audit/decontam_evaluation_20261130/per_variant.tsv`

Required columns:

```text
dataset
case
cpra
gene
overlap
ordinary_rank
adjusted_rank
response
```

Comparator IEI ranks:

`VIPER/revision/1130/Supplementary Tables-20261127.xlsx`, sheet `S2`

The workbook contains repeated `rank` headers. Model columns must be addressed
by fixed position, not by header-name lookup.

Comparator IRD ranks:

`VIPER/data/IRD/summary-62S.xlsx`

Again, model rank columns must be addressed by fixed position.

### Subset definitions

Use S2 columns:

| Canonical subset | S2 position | Rows | Patients |
|---|---:|---:|---:|
| `cvid_distinct_var` | 9 | 156 | 128 |
| `same_gene_het_pheno` | 8 | 123 | 113 |
| `same_var_het_pheno` | 10 | 13 | 12 |
| `comp_het` | 11 | 62 | 31 |
| `incomp_pen` | 7 | 3 | 3 |

The UpSet panel uses all five columns and the 205-patient sample-level table.

### Candidate counts

Comparator candidate counts:

`VIPER/code/VIPER/Eval/combined_results_IEI.xlsx`, sheet `CandidateCounts`

Column mapping:

```text
Original(input) -> raw input candidate count
VIPER           -> VIPER-Full candidate count
GeneT           -> GeneT
Xrare           -> Xrare
PHIVE           -> PHIVE
Exomiser        -> Exomiser
Phenix          -> PhenIX
```

The 205 rows align with the `sample_id` order in sheet `Upset`. The build step
will validate this alignment against S2 case IDs before plotting.

New VIPER-Decontam per-patient counts are calculated as the number of records
with exact response `positive` after the IEI consequence filter. The expected
sum is 2,047.

Panel b is labeled "phenotype-positive calls per patient", not "variants
required for diagnostic resolution", because the comparator counts represent
tool-returned candidate-list sizes rather than a harmonized measure of
diagnostic effort.

## Statistical Presentations

### Legacy version

For Fig. 2c, Fig. 2d, Fig. S1a and Fig. S1b:

- show the clipped adjusted-rank strip distribution used by the old script;
- compare each model with VIPER-Decontam using two-sided paired Wilcoxon
  signed-rank tests;
- apply Benjamini-Hochberg correction across comparisons shown in the panel;
- annotate adjusted P values or significance symbols;
- keep clipping visualization-only; statistics use all non-missing rows.

For Fig. 2b:

- use paired patient-level Wilcoxon tests against VIPER-Decontam;
- annotate BH-adjusted comparisons.

### Patient-cluster version

For the same panels:

- resample patients, retaining all variants from each sampled patient;
- use 10,000 paired bootstrap replicates and seed 42;
- draw 95% percentile intervals on Top-10 recall bars;
- write paired Top-10 differences and intervals to source data;
- keep the rank strip plot as descriptive evidence rather than adding
  variant-level P-value brackets.

For Fig. 2b:

- bootstrap the mean candidate count per patient;
- write paired mean differences versus VIPER-Decontam.

Fig. 2a and P2e have one version only. Fig. 2a may include patient-cluster CI
bands; Fig. 2e is descriptive.

## Layout and Sizing

Standalone target sizes:

| Panel | Physical size |
|---|---|
| Fig. 2a | 85 x 75 mm |
| Fig. 2b | 120 x 65 mm |
| Fig. 2c/d and S1a/b | 85 x 100 mm each |
| Fig. 2e | 170 x 65 mm |
| IRD Top-k | 85 x 75 mm |

All sizes are starting dimensions and may be adjusted after visual QA without
changing the scientific content.

## Code Organization

Create:

```text
VIPER/code/VIPER/scripts/plot_decontam_figure2.py
VIPER/code/VIPER/tests/test_plot_decontam_figure2.py
```

The original notebooks remain unchanged and serve only as visual and
structural references. The new script must:

1. build canonical source tables from the persisted evaluation output and S2;
2. validate all case/subset/count alignments;
3. generate both statistical variants;
4. export each panel independently;
5. write one build manifest with input hashes, row counts and exclusions;
6. run static figure validation and rendered QA.

## Output Directory

```text
VIPER/audit/figure2_decontam_20261201/
  source_data/
  white_background/
    legacy_stats/
    patient_cluster_stats/
  qa/
  build_manifest.json
```

## Error Handling

Abort before exporting if:

- S2 rows do not contain 205 patients and 258 causal variants;
- IRD rows do not contain 61 patients and 93 causal variants;
- an S2 case cannot be aligned to candidate counts;
- subset row or patient counts differ from the values above;
- a comparator rank column is missing or non-numeric for all rows;
- VIPER-Decontam positive-call count differs from 2,047;
- a panel contains an axis with no data;
- two outputs would silently overwrite unrelated files.

## Testing and QA

Unit tests cover:

- fixed-position S2 and IRD column extraction;
- subset row/patient counts;
- candidate-count case alignment;
- rank clipping affects only visualization;
- calculation of paired Top-10 differences;
- patient bootstrap uses patients as the resampling unit;
- deterministic output names.

Integration checks cover:

- Fig. 2a Top-1/Top-5/Top-10 point values reproduce 65.89/87.60/93.41 for
  VIPER-Decontam;
- panel c/d subset Top-10 values match the updated manuscript values;
- Fig. 2e membership counts reproduce 62, 41, 41, 16 and the downstream
  combinations from the old UpSet data;
- both statistics variants render with identical plotted ranks;
- white background and editable text are verified on SVG/PDF;
- panel alignment and collision audits pass for every multi-axis panel.

## Non-Goals

- assembling the final Fig. 2 canvas;
- modifying the manuscript during this figure build;
- regenerating VIPER-Full ablation or representation panels;
- substituting old CSV files that were not supplied;
- using simulated values in production outputs.
