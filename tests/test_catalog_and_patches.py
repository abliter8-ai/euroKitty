"""Catalog schema, Phase 1/2 split, PEFT LoRA parity, and patch digest checks."""

import copy
import pytest

from eurokitty.catalog import load_catalog, phase1_engines, phase2_engines, verify_bundled_patches


def test_catalog_phases_match_plan() -> None:
    cat = load_catalog()
    p1 = set(phase1_engines(cat))
    p2 = set(phase2_engines(cat))
    assert p1 == {"faf", "crucible", "gufo", "basalt", "hyperflare", "strata", "tensorfold", "llamacpp"}
    assert p2 == {"apple_silicon_metal"}
    assert cat["engines"]["gufo"]["pinned_commit"] == "9b919a8c6f77aa2c37d90e95a7e9d35fb31ef241"
    assert cat["engines"]["gufo"]["release_tag"] == "v0.1.2"
    hf = cat["engines"]["hyperflare"]
    assert hf["pinned_commit"] == "586daf66c025da2e818fd89202c0140b381479de"
    assert hf["flashinfer_commit"] == "b7978531301278b14baefa4898de7f1cda2152c5"
    assert hf["recipes_commit"] == "d82999f0b88d4684ed0ac2ec85fc2478c4dc4811"
    assert len(hf["upstream_prs"]) == 3
    assert hf["supported_quants"] == ["3.16bpw", "3.02bpw", "2.18bpw"]


def test_all_exl3_tiers_have_paired_peft_loras() -> None:
    cat = load_catalog()
    repos = cat["huggingface_repos"]
    for bpw in ("2.18bpw", "3.02bpw", "3.16bpw"):
        assert f"exl3_{bpw}" in repos
        lora = repos[f"peft_lora_{bpw}"]
        assert lora["repo_id"].endswith(f"{bpw}-Abliteration-LoRA")
        assert len(lora["adapter_sha256"]) == 64


def test_bundled_patches_verify_and_detect_tampering() -> None:
    cat = load_catalog()
    digests = verify_bundled_patches(cat)
    assert len(digests) == 6
    vision = "patches/tensorfold/tensorfold-nemochonk-cuda-vision.patch"
    assert cat["engines"]["tensorfold"]["supports_vision"] is True
    assert digests[vision] == cat["bundled_patches"][vision]["sha256"]

    tampered = copy.deepcopy(cat)
    tampered["bundled_patches"][vision]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_bundled_patches(tampered)
