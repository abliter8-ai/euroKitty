"""Catalog schema, Phase 1/2 split, PEFT LoRA parity, and patch digest checks."""

import copy
import pytest

from eurokitty.catalog import load_catalog, phase1_engines, phase2_engines, verify_bundled_patches


def test_catalog_phases_match_plan() -> None:
    cat = load_catalog()
    p1 = set(phase1_engines(cat))
    p2 = set(phase2_engines(cat))
    assert p1 == {"faf", "crucible", "gufo", "basalt", "strata", "tensorfold", "llamacpp"}
    assert p2 == {"hyperflare", "apple_silicon_metal"}
    assert cat["engines"]["gufo"]["pinned_commit"] == "aa627d6c5fd4f6b8a6846c7be06c4164593999cb"
    assert cat["engines"]["hyperflare"]["supported_quants"] == ["3.16bpw", "3.02bpw", "2.18bpw"]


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
