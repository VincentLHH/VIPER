# VIPER Decontaminated-Model Evaluation Design

Date: 2026-11-30

## Context

The decontaminated IEI and IRD models have finished inference, but the current
workflow that converts inference JSONL into reportable metrics is not fully
represented in the version-controlled project. In particular, the consequence
filter applied before candidate ranking was missing from the persisted
evaluation code.

The missing filter is material. Re-ranking the old IEI model without the filter
reproduces only 226 of 258 S2 VIPER ranks. Applying the filter before ranking
reproduces all 258 ranks exactly.

This design adds one reproducible evaluation entry point for the
decontaminated-model results and an automated audit against the published S2
ranks.

## Confirmed Analysis Decisions

### Phenotype-positive calls

Only the exact response `positive` is a phenotype-positive call. A response of
`negative`, or any non-standard response, is not a positive call.

For ranking, use the existing adjusted-score rule:

- `positive`: score = `prop[0]`;
- every other response: score = `1 - prop[0]`.

The number and values of non-standard responses are reported in the run
metadata and warnings.

### Consequence filtering

Consequence filtering occurs before candidate ranking. Filtered records do not
consume a rank.

IEI uses the simplified consequences from `labels.anno` and excludes:

```text
Intron
Noncoding
3-UTR
5-UTR
Upstream1K
Downstream1K
```

IRD uses the VEP consequence value from `labels`. To keep the biological rule
consistent with IEI, non-coding transcripts are also excluded:

```text
3_prime_UTR_variant
5_prime_UTR_variant
intron_variant
upstream_gene_variant
downstream_gene_variant
intergenic_variant
non_coding_transcript_exon_variant
non_coding_transcript_variant
```

If the consequence is a serialized list, parse its individual terms. Drop a
record when every term is in the configured exclusion set. Retain the record
when at least one term is outside that set, so splice- and
protein-altering-containing combinations remain rankable. Examples:

- drop `["intron_variant", "non_coding_transcript_variant"]`;
- retain `["splice_region_variant", "intron_variant"]`;
- retain `["missense_variant", "splice_region_variant"]`.

### Ranking and causal-variant rank

Within each sample:

1. remove filtered consequence records;
2. sort retained records by adjusted score descending;
3. assign ordinary ranks to retained annotation rows;
4. for a known causal CPRA appearing in multiple retained annotations, use the
   smallest ordinary rank;
5. adjust each causal-variant rank by subtracting the number of other known
   causal variants in the same patient with a smaller ordinary rank.

The adjusted-rank formula is:

```text
R_adj(v) = R_raw(v) - count(R_raw(u) < R_raw(v), u in causal variants of the patient)
```

A causal variant absent after filtering receives an infinite rank and counts as
a Top-k failure.

### IEI sample mapping

Map inference sample names to S2 numeric cases with
`VIPER/data/sample_id_map.csv`.

The evaluation must:

- include all 205 S2 cases;
- exclude non-S2 output samples from the reported metrics;
- fail if an S2 case has no output sample or if a case maps to multiple samples.

### IRD sample mapping

There is no supplied VCF-filename-to-case mapping. Reconstruct it
deterministically:

1. extract the clinical phenotype from the first record of each sample;
2. restrict candidate cases to those with the same phenotype prefix;
3. score candidate cases by the number of causal CPRAs present in the sample;
4. compute a maximum-weight one-to-one assignment over all 61 samples and 61
   cases;
5. fail unless every sample and case is assigned exactly once and every
   assigned sample contains all target CPRAs for that case.

Persist the recovered map and its phenotype/CPRA match diagnostics. Allow an
explicit mapping TSV to override reconstruction when an authoritative mapping
becomes available.

## Inputs

Default inputs:

```text
IEI inference:
  VIPER/data/output/IEI-decontam-261126/IEI-results.jsonl
  VIPER/data/output/IEI-decontam-261126/sample_ranges_VIPER.csv
  VIPER/data/sample_id_map.csv
  VIPER/revision/1027/Supplementary Tables-20261023.xlsx (S2)

IRD inference:
  VIPER/data/output/IRD-decontam-261126/IRD-results.jsonl
  VIPER/data/output/IRD-decontam-261126/sample_ranges_IRD.csv
  VIPER/data/IRD/summary-62S.xlsx

Legacy overlap audit:
  VIPER/data/Trainset-20250819.jsonl
  VIPER/data/IRD/Trainset-IRD.jsonl
  VIPER/audit/ird_cpra_hgvsc_row_mapping_20261020.tsv

Published-rank audit:
  VIPER/code/VIPER/Eval/example_metadata.xlsx
```

All paths are configurable from the command line.

## Metrics

For IEI and IRD, calculate:

- number of evaluated causal-variant rows and patients;
- fraction of causal variants receiving a positive call;
- fraction of patients with at least one causal variant receiving a positive
  call;
- variant-level Top-k recall;
- fraction of patients with at least one causal variant in Top-k;
- fraction of patients with all causal variants in Top-k;
- per-patient positive-call count and summary distribution.

Calculate the same metrics for the full cohort and, when requested, the legacy
exact-overlap-removed subset.

Top-k values are `1, 2, 3, 5, 10, 20, 35, 50, 80, 100, 200`.

For reported inferential intervals, use patient-cluster percentile bootstrap
with 10,000 replicates and seed 42. Variant-level replicates resample patients
and retain all of their variants, recalculating the denominator.

## Verification and Regression Targets

The implementation must fail the full audit if the old IEI rank reproduction
does not match all 258 S2 VIPER ranks after applying the consequence filter.

The validated expected results for the decontaminated models are:

### IEI

- 65,639 of 70,285 inference records retained after consequence filtering;
- 2,047 positive calls across 205 evaluated patients;
- variant Top-1 170/258, Top-5 226/258, Top-10 241/258;
- at least one causal variant in Top-10 for 195/205 patients;
- all causal variants in Top-10 for 193/205 patients.

### IRD

- 496 of 6,496 inference records retained after consistent non-coding removal;
- 368 positive calls across 61 evaluated patients;
- variant Top-1 55/93, Top-5 83/93, Top-10 93/93;
- at least one causal variant in Top-10 for 61/61 patients;
- all causal variants in Top-10 for 61/61 patients.

## Outputs

Write all outputs under one user-specified run directory:

```text
summary.json
metrics.tsv
per_variant.tsv
sample_case_mapping.tsv
consequence_filter_counts.tsv
run_metadata.json
```

`run_metadata.json` records input paths, sizes, SHA-256 hashes, command
arguments, random seed, bootstrap count, code revision, warnings, and
non-standard response values.

## Code Organization

Add the version-controlled entry point under the existing Python repository:

```text
VIPER/code/VIPER/scripts/evaluate_decontam_results.py
```

Pure functions are kept in the same module initially to avoid introducing a
cross-package dependency before the evaluation interface is stable. Tests live
in:

```text
VIPER/code/VIPER/tests/test_evaluate_decontam_results.py
```

The script may use the already available `scipy.optimize.linear_sum_assignment`
for the IRD one-to-one mapping and must add `scipy` to `requirements.txt`.

## Error Handling

The script exits without writing apparently valid aggregate metrics when:

- inference rows do not match the declared sample ranges;
- an S2 patient is missing or duplicated;
- an IRD sample or case cannot be assigned uniquely;
- an assigned IRD sample is missing a case causal CPRA;
- a causal variant is absent from the inference candidates before consequence
  filtering;
- old S2 ranks cannot be reproduced in full;
- configured consequence categories are misspelled or empty.

## Tests

Unit tests cover:

- IEI and IRD consequence categorization;
- serialized multi-term consequences;
- score transformation for positive, negative, and non-standard responses;
- ordinary and adjusted rank calculation;
- duplicate CPRA handling;
- absent causal-variant handling;
- deterministic patient-cluster bootstrap dimensions and seed;
- mapping validation failures.

Integration verification covers:

- old S2 rank reconstruction: 258/258;
- decontaminated IEI regression targets;
- decontaminated IRD regression targets;
- successful generation and schema checks for every output file.

## Non-goals

- rerunning model inference;
- changing model weights or training data;
- changing manuscript claims in this code task;
- choosing consequence filters based on observed performance.
