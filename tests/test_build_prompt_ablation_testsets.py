import copy
import json
from pathlib import Path

import pytest

from scripts.build_prompt_ablation_testsets import (
    apply_database_mask,
    apply_phenotype_replacement,
    build_prompt_ablation_testset,
    create_patient_shuffle_map,
    extract_phenotype,
)


def fixture_prompt() -> dict:
    messages = [
        {"role": "user", "content": f"unused-{index}"}
        for index in range(33)
    ]
    messages[0] = {
        "role": "system",
        "content": "Consider the clinical phenotype and annotation information.",
    }
    messages[4] = {
        "role": "assistant",
        "content": (
            "Element 1, I will consider the biological hazard according "
            "to database query results."
        ),
    }
    messages[6] = {
        "role": "assistant",
        "content": (
            "ClinVar classifications and HGMD classifications are interpreted "
            "as curated database evidence."
        ),
    }
    messages[8] = {
        "role": "assistant",
        "content": (
            "For element 1, the information is as follows: \n"
            "Clinvar database: Pathogenic \n"
            "HGMD database: DM \n"
            "ACMG evidence items: PVS1,PM2 \n"
            "Database assessment: Pathogenic \n"
            "Functional consequences: Missense \n"
            "SIFT: damaging"
        ),
    }
    messages[26] = {
        "role": "assistant",
        "content": (
            "For element 4, the information is as follows: \n"
            "Disease JSON: [{\"description\": \"OMIM context\"}] \n"
            "Clinical phenotype: Primary immunodeficiency disease, "
            "inborn errors of immunity, recurrent infections"
        ),
    }
    messages[30] = {
        "role": "assistant",
        "content": (
            "I will only reply a single word \"positive\" if the variant "
            "causes any of the phenotypes \"Primary immunodeficiency disease, "
            "inborn errors of immunity, recurrent infections\", and "
            "\"negative\" if it does not."
        ),
    }
    messages[32] = {
        "role": "assistant",
        "content": "{'cpra': 'chr1-10-A-G'}",
    }
    return {"messages": messages}


def test_extract_and_replace_phenotype_only_updates_designated_blocks():
    prompt = fixture_prompt()
    original = copy.deepcopy(prompt)

    assert extract_phenotype(prompt) == (
        "Primary immunodeficiency disease, inborn errors of immunity, "
        "recurrent infections"
    )

    result = apply_phenotype_replacement(
        prompt,
        "Inborn errors of immunity (IEI)",
    )

    assert prompt == original
    assert "Clinical phenotype: Inborn errors of immunity (IEI)" in (
        result["messages"][26]["content"]
    )
    assert 'phenotypes "Inborn errors of immunity (IEI)"' in (
        result["messages"][30]["content"]
    )
    assert result["messages"][8] == original["messages"][8]
    assert result["messages"][32] == original["messages"][32]


def test_database_mask_changes_only_curated_database_blocks():
    prompt = fixture_prompt()
    original = copy.deepcopy(prompt)

    result = apply_database_mask(prompt)

    assert prompt == original
    assert result["messages"][4]["content"] != original["messages"][4]["content"]
    assert result["messages"][6]["content"] != original["messages"][6]["content"]
    masked = result["messages"][8]["content"]
    assert "Clinvar database: Not assessed" in masked
    assert "HGMD database: Not assessed" in masked
    assert "ACMG evidence items: Not assessed" in masked
    assert "Database assessment: Not assessed" in masked
    assert "Functional consequences: Missense" in masked
    assert "SIFT: damaging" in masked
    assert result["messages"][26] == original["messages"][26]
    assert result["messages"][32] == original["messages"][32]


def test_database_mask_preserves_following_lines_when_a_field_is_empty():
    prompt = fixture_prompt()
    prompt["messages"][8]["content"] = (
        "For element 1, the information is as follows: \n"
        "Clinvar database: Pathogenic \n"
        "HGMD database:  \n"
        "ACMG evidence items: \n"
        "Database assessment: Uncertain Significance \n"
        "Functional consequences: Missense"
    )

    masked = apply_database_mask(prompt)["messages"][8]["content"]

    assert "HGMD database: Not assessed" in masked
    assert "ACMG evidence items: Not assessed" in masked
    assert "Database assessment: Not assessed" in masked
    assert "Functional consequences: Missense" in masked


def test_patient_shuffle_map_is_deterministic_and_patient_level():
    phenotypes = {
        "patient_a": "phenotype A",
        "patient_b": "phenotype B",
        "patient_c": "phenotype C",
        "patient_d": "phenotype D",
    }

    first = create_patient_shuffle_map(phenotypes, seed=42)
    second = create_patient_shuffle_map(phenotypes, seed=42)

    assert first == second
    assert set(first.values()) == set(phenotypes.values())
    assert all(first[sample] != phenotype for sample, phenotype in phenotypes.items())


def test_shuffle_uses_the_dominant_patient_phenotype(tmp_path):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    dominant = fixture_prompt()
    sparse = fixture_prompt()
    sparse["messages"][26]["content"] = (
        "For element 4, the information is as follows: \n"
        "Disease JSON: [] \n"
        "Clinical phenotype: Inherited retinal disease,"
    )
    sparse["messages"][30]["content"] = (
        'I will only reply a single word "positive" if the variant causes '
        'any of the phenotypes "Inherited retinal disease, ", and "negative" '
        "if it does not."
    )
    other = fixture_prompt()
    other["messages"][26]["content"] = (
        "For element 4, the information is as follows: \n"
        "Disease JSON: [] \n"
        "Clinical phenotype: Inherited retinal disease, Cone dystrophy"
    )
    other["messages"][30]["content"] = (
        'I will only reply a single word "positive" if the variant causes '
        'any of the phenotypes "Inherited retinal disease, Cone dystrophy", '
        'and "negative" if it does not.'
    )
    (input_dir / "sample_a.jsonl").write_text(
        json.dumps(dominant) + "\n" + json.dumps(sparse) + "\n",
        encoding="utf-8",
    )
    (input_dir / "sample_b.jsonl").write_text(
        json.dumps(other) + "\n",
        encoding="utf-8",
    )

    manifest = build_prompt_ablation_testset(
        input_dir=input_dir,
        output_dir=output_dir,
        dataset="IRD",
        mode="phenotype-shuffled",
        seed=42,
    )

    mapping = (output_dir / "patient_shuffle_map.tsv").read_text(
        encoding="utf-8"
    )
    assert manifest["files"] == 2
    assert "sample_a.jsonl\tPrimary immunodeficiency disease, inborn errors " in mapping
    assert "of immunity, recurrent infections" in mapping


def test_build_prompt_ablation_testset_mirrors_input_tree(tmp_path):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    prompt = fixture_prompt()
    (input_dir / "sample_a.jsonl").write_text(
        json.dumps(prompt) + "\n",
        encoding="utf-8",
    )

    manifest = build_prompt_ablation_testset(
        input_dir=input_dir,
        output_dir=output_dir,
        dataset="IEI",
        mode="phenotype-removed",
        seed=42,
    )

    output_path = output_dir / "sample_a.jsonl"
    assert output_path.exists()
    transformed = json.loads(output_path.read_text(encoding="utf-8"))
    assert "Clinical phenotype: Not provided" in (
        transformed["messages"][26]["content"]
    )
    assert manifest["mode"] == "phenotype-removed"
    assert manifest["files"] == 1
    assert manifest["records"] == 1
    assert manifest["input_dir"] == str(input_dir.resolve())
    assert manifest["output_dir"] == str(output_dir.resolve())


def test_hpo_mode_uses_patient_level_mapping(tmp_path):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    first = fixture_prompt()
    second = fixture_prompt()
    second["messages"][32]["content"] = "{'cpra': 'chr1-20-C-T'}"
    (input_dir / "sample_a.jsonl").write_text(
        json.dumps(first) + "\n" + json.dumps(second) + "\n",
        encoding="utf-8",
    )
    hpo_map = tmp_path / "hpo.csv"
    hpo_map.write_text(
        "sample_name,hpo_terms\nsample_a,HP:0002715;HP:0002205\n",
        encoding="utf-8",
    )

    build_prompt_ablation_testset(
        input_dir=input_dir,
        output_dir=output_dir,
        dataset="IEI",
        mode="phenotype-hpo",
        hpo_map_path=hpo_map,
    )

    transformed = [
        json.loads(line)
        for line in (output_dir / "sample_a.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    assert all(
        extract_phenotype(prompt) == "HPO terms: HP:0002715;HP:0002205"
        for prompt in transformed
    )


def test_phenotype_replacement_rejects_missing_structured_field():
    prompt = fixture_prompt()
    prompt["messages"][26]["content"] = "Disease JSON: []"

    with pytest.raises(ValueError, match="Clinical phenotype"):
        extract_phenotype(prompt)


def test_phenotype_replacement_tolerates_trailing_space_in_final_quote():
    prompt = fixture_prompt()
    prompt["messages"][26]["content"] = (
        "For element 4, the information is as follows: \n"
        "Disease JSON: [] \n"
        "Clinical phenotype: Inherited retinal disease, "
    )
    prompt["messages"][30]["content"] = (
        'I will only reply a single word "positive" if the variant causes '
        'any of the phenotypes "Inherited retinal disease, ", and "negative" '
        "if it does not."
    )

    result = apply_phenotype_replacement(
        prompt,
        "Inherited retinal disease",
    )

    assert 'phenotypes "Inherited retinal disease"' in (
        result["messages"][30]["content"]
    )
