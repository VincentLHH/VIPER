#!/usr/bin/env python3
"""Build structured phenotype and database ablation test sets for VIPER.

The input is a directory containing rendered JSONL prompts, with one file per
patient and one JSON object per variant. This script changes only the prompt
blocks that carry patient phenotype or curated database evidence. Message
order, all other annotation fields, and the final label payload are retained.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

import pandas as pd


CODE_ROOT = Path(__file__).resolve().parents[1]


def find_viper_root() -> Path:
    """Locate the enclosing VIPER project from normal or linked layouts."""
    for parent in (CODE_ROOT, *CODE_ROOT.parents):
        if (parent / "data").is_dir() and (parent / "revision").is_dir():
            return parent
    raise RuntimeError("could not locate the VIPER project root")


VIPER_ROOT = find_viper_root()

MESSAGE_COUNT = 33
ELEMENT1_PLAN_INDEX = 4
ELEMENT1_GUIDANCE_INDEX = 6
ELEMENT1_VALUES_INDEX = 8
ELEMENT4_VALUES_INDEX = 26
FINAL_INSTRUCTION_INDEX = 30

DATABASE_FIELDS = (
    "Clinvar database",
    "HGMD database",
    "ACMG evidence items",
    "Database assessment",
)

DATABASE_MASK_VALUE = "Not assessed"
PHENOTYPE_REMOVED_VALUE = "Not provided"
IEI_GENERIC_PHENOTYPE = "Inborn errors of immunity (IEI)"
IRD_GENERIC_PHENOTYPE = "Inherited retinal disease"


def _validate_prompt(prompt: dict) -> None:
    messages = prompt.get("messages")
    if not isinstance(messages, list) or len(messages) != MESSAGE_COUNT:
        raise ValueError(
            f"expected a prompt with {MESSAGE_COUNT} messages"
        )


def _line_pattern(field: str) -> re.Pattern[str]:
    return re.compile(rf"(?m)^{re.escape(field)}:[ \t]*.*$")


def _replace_required_line(content: str, field: str, value: str) -> str:
    pattern = _line_pattern(field)
    if not pattern.search(content):
        raise ValueError(f"prompt does not contain a {field!r} line")
    return pattern.sub(f"{field}: {value}", content, count=1)


def extract_phenotype(prompt: dict) -> str:
    """Read the patient-specific phenotype from the Element 4 value block."""
    _validate_prompt(prompt)
    content = str(prompt["messages"][ELEMENT4_VALUES_INDEX]["content"])
    match = re.search(
        r"(?m)^Clinical phenotype:[ \t]*([^\r\n]+?)[ \t]*$",
        content,
    )
    if match is None:
        raise ValueError(
            "prompt does not contain a structured Clinical phenotype line"
        )
    return match.group(1).strip()


def _replace_phenotype(
    prompt: dict,
    new_phenotype: str,
) -> dict:
    _validate_prompt(prompt)
    extract_phenotype(prompt)
    result = copy.deepcopy(prompt)
    result["messages"][ELEMENT4_VALUES_INDEX]["content"] = _replace_required_line(
        str(result["messages"][ELEMENT4_VALUES_INDEX]["content"]),
        "Clinical phenotype",
        new_phenotype,
    )

    instruction = str(result["messages"][FINAL_INSTRUCTION_INDEX]["content"])
    phenotype_pattern = re.compile(
        r'(phenotypes[ \t]+)"[^"\r\n]*"',
        re.IGNORECASE,
    )
    if phenotype_pattern.search(instruction) is None:
        raise ValueError(
            "final diagnosis instruction does not quote the extracted phenotype"
        )
    result["messages"][FINAL_INSTRUCTION_INDEX]["content"] = (
        phenotype_pattern.sub(
            rf'\1"{new_phenotype}"',
            instruction,
            count=1,
        )
    )
    return result


def apply_phenotype_replacement(prompt: dict, new_phenotype: str) -> dict:
    """Replace the patient phenotype only in the designated prompt blocks."""
    return _replace_phenotype(prompt, new_phenotype)


def apply_database_mask(prompt: dict) -> dict:
    """Mask curated database evidence while retaining the Element 1 structure."""
    _validate_prompt(prompt)
    result = copy.deepcopy(prompt)
    result["messages"][ELEMENT1_PLAN_INDEX]["content"] = (
        "Element 1, I will consider the biological hazard of the mutation "
        "using functional consequences and in silico predictions. Curated "
        "database classifications are not available in this analysis."
    )
    result["messages"][ELEMENT1_GUIDANCE_INDEX]["content"] = (
        "For element 1, biological significance should be assessed using "
        "functional consequences and in silico predictions. ClinVar, HGMD, "
        "ACMG and database-assessment evidence are masked."
    )
    values = str(result["messages"][ELEMENT1_VALUES_INDEX]["content"])
    for field in DATABASE_FIELDS:
        values = _replace_required_line(values, field, DATABASE_MASK_VALUE)
    result["messages"][ELEMENT1_VALUES_INDEX]["content"] = values
    return result


def create_patient_shuffle_map(
    phenotypes: dict[str, str],
    *,
    seed: int = 42,
) -> dict[str, str]:
    """Permute one phenotype per patient while avoiding identity when possible."""
    samples = sorted(phenotypes)
    if len(samples) < 2:
        return {samples[0]: phenotypes[samples[0]]} if samples else {}

    values = [phenotypes[sample] for sample in samples]
    rng = random.Random(seed)
    for _ in range(1000):
        shuffled = values.copy()
        rng.shuffle(shuffled)
        if all(
            shuffled[index] != values[index]
            for index in range(len(values))
        ):
            break
    else:
        # Deterministic fallback for small or highly duplicated sets.
        shuffled = values[1:] + values[:1]
    return dict(zip(samples, shuffled))


def _add_consistent_mapping(
    mapping: dict[str, str],
    sample: str,
    value: str,
) -> None:
    if sample in mapping and mapping[sample] != value:
        raise ValueError(
            f"conflicting HPO terms for sample {sample!r}"
        )
    mapping[sample] = value


def _load_hpo_map(path: Path) -> dict[str, str]:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        frame = pd.read_excel(path)
    else:
        frame = pd.read_csv(path, sep="\t" if path.suffix == ".tsv" else ",")
    required = {"sample_name", "hpo_terms"}
    if not required.issubset(frame.columns):
        raise ValueError(
            "HPO map must contain sample_name and hpo_terms columns"
        )
    result = {}
    for row in frame.itertuples(index=False):
        sample = str(row.sample_name)
        value = str(row.hpo_terms).strip()
        if not sample or not value or value.lower() == "nan":
            continue
        _add_consistent_mapping(result, sample, value)
    return result


def _build_default_hpo_map(dataset: str) -> dict[str, str]:
    if dataset == "IEI":
        s2_path = (
            VIPER_ROOT
            / "revision"
            / "1209"
            / "Supplementary Tables-20261209.xlsx"
        )
        sample_map_path = VIPER_ROOT / "data" / "sample_id_map.csv"
        sample_map = pd.read_csv(sample_map_path)
        sample_to_case = {
            str(row.CASE_ID): str(int(row.CASE_NUM_ID))
            for row in sample_map.itertuples(index=False)
        }
        frame = pd.read_excel(s2_path, sheet_name="S2", header=3)
        case_hpo = {}
        for row in frame.itertuples(index=False):
            case = str(int(row.case_ID))
            value = str(row.HPO_term).strip()
            if value and value.lower() != "nan":
                _add_consistent_mapping(case_hpo, case, value)
        result = {}
        for sample, case in sample_to_case.items():
            if case in case_hpo:
                result[sample] = case_hpo[case]
        return result

    if dataset == "IRD":
        summary_path = VIPER_ROOT / "data" / "IRD" / "summary-62S.xlsx"
        mapping_path = (
            VIPER_ROOT
            / "audit"
            / "decontam_evaluation_20261130"
            / "sample_case_mapping.tsv"
        )
        mapping = pd.read_csv(mapping_path, sep="\t")
        mapping = mapping[mapping["dataset"] == "IRD"]
        sample_to_case = {
            str(row.sample_name): str(row.case)
            for row in mapping.itertuples(index=False)
        }
        frame = pd.read_excel(summary_path, sheet_name="Sheet1", header=1)
        case_hpo = {}
        for row in frame.itertuples(index=False):
            case = str(int(row.case_ID))
            value = str(row.HPO_term).strip()
            if value and value.lower() != "nan":
                _add_consistent_mapping(case_hpo, case, value)
        result = {}
        for sample, case in sample_to_case.items():
            if case in case_hpo:
                result[sample] = case_hpo[case]
        return result

    raise ValueError("dataset must be IEI or IRD")


def _iter_prompt_files(input_dir: Path) -> Iterable[Path]:
    return sorted(
        path
        for path in input_dir.rglob("*.jsonl")
        if path.is_file()
    )


def _read_prompts(path: Path) -> list[dict]:
    prompts = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                prompt = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSON in {path} at line {line_number}"
                ) from exc
            _validate_prompt(prompt)
            prompts.append(prompt)
    return prompts


def _write_prompts(path: Path, prompts: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for prompt in prompts:
            handle.write(json.dumps(prompt, ensure_ascii=False) + "\n")


def build_prompt_ablation_testset(
    *,
    input_dir: Path,
    output_dir: Path,
    dataset: str,
    mode: str,
    seed: int = 42,
    hpo_map_path: Path | None = None,
) -> dict:
    """Write one transformed test-set tree and return its manifest."""
    if not input_dir.is_dir():
        raise ValueError(f"input directory does not exist: {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise ValueError(f"output directory is not empty: {output_dir}")

    files = list(_iter_prompt_files(input_dir))
    if not files:
        raise ValueError(f"no JSONL prompt files found in {input_dir}")

    hpo_map = {}
    if mode == "phenotype-hpo":
        hpo_map = (
            _load_hpo_map(hpo_map_path)
            if hpo_map_path is not None
            else _build_default_hpo_map(dataset)
        )

    file_phenotypes = {}
    if mode == "phenotype-shuffled":
        for source_path in files:
            prompts = _read_prompts(source_path)
            if not prompts:
                continue
            sample = source_path.relative_to(input_dir).as_posix()
            counts = Counter(extract_phenotype(prompt) for prompt in prompts)
            file_phenotypes[sample] = sorted(
                counts.items(),
                key=lambda item: (-item[1], -len(item[0]), item[0]),
            )[0][0]
        shuffle_map = create_patient_shuffle_map(file_phenotypes, seed=seed)
    else:
        shuffle_map = {}

    record_count = 0
    for source_path in files:
        relative_path = source_path.relative_to(input_dir)
        prompts = _read_prompts(source_path)
        transformed = []
        sample = relative_path.as_posix()
        for prompt in prompts:
            if mode == "phenotype-removed":
                prompt = apply_phenotype_replacement(
                    prompt,
                    PHENOTYPE_REMOVED_VALUE,
                )
            elif mode == "phenotype-iei":
                if dataset != "IEI":
                    raise ValueError("phenotype-iei mode requires dataset IEI")
                prompt = apply_phenotype_replacement(
                    prompt,
                    IEI_GENERIC_PHENOTYPE,
                )
            elif mode == "phenotype-generic":
                generic = (
                    IEI_GENERIC_PHENOTYPE
                    if dataset == "IEI"
                    else IRD_GENERIC_PHENOTYPE
                )
                prompt = apply_phenotype_replacement(prompt, generic)
            elif mode == "phenotype-hpo":
                terms = hpo_map.get(source_path.stem)
                if terms is None:
                    raise ValueError(
                        f"missing HPO terms for sample={source_path.stem}"
                    )
                prompt = apply_phenotype_replacement(
                    prompt,
                    f"HPO terms: {terms}",
                )
            elif mode == "phenotype-shuffled":
                prompt = apply_phenotype_replacement(
                    prompt,
                    shuffle_map[sample],
                )
            elif mode == "database-masked":
                prompt = apply_database_mask(prompt)
            else:
                raise ValueError(f"unsupported mode: {mode}")
            transformed.append(prompt)
            record_count += 1
        _write_prompts(output_dir / relative_path, transformed)

    if shuffle_map:
        shuffle_path = output_dir / "patient_shuffle_map.tsv"
        with shuffle_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(["sample_file", "original_phenotype", "shuffled_phenotype"])
            for sample in sorted(shuffle_map):
                writer.writerow(
                    [sample, file_phenotypes[sample], shuffle_map[sample]]
                )

    manifest = {
        "dataset": dataset,
        "mode": mode,
        "seed": seed,
        "input_dir": str(input_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "files": len(files),
        "records": record_count,
    }
    (output_dir / "ablation_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build structured VIPER phenotype or database ablation JSONL "
            "test sets without running inference."
        )
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset", choices=("IEI", "IRD"), required=True)
    parser.add_argument(
        "--mode",
        required=True,
        choices=(
            "phenotype-removed",
            "phenotype-iei",
            "phenotype-generic",
            "phenotype-hpo",
            "phenotype-shuffled",
            "database-masked",
        ),
    )
    parser.add_argument(
        "--hpo-map",
        type=Path,
        help=(
            "Optional CSV/TSV/XLSX mapping with sample_name and hpo_terms "
            "columns. Required only for phenotype-hpo when the default "
            "patient mapping is unavailable."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    manifest = build_prompt_ablation_testset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        dataset=args.dataset,
        mode=args.mode,
        seed=args.seed,
        hpo_map_path=args.hpo_map,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
