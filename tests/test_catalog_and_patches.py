"""Catalog schema, Phase 1/2 split, PEFT LoRA parity, and patch digest checks."""

import copy
import re
import pytest

from eurokitty.catalog import load_catalog, phase1_engines, phase2_engines, verify_bundled_patches


def test_catalog_phases_match_plan() -> None:
    cat = load_catalog()
    p1 = set(phase1_engines(cat))
    p2 = set(phase2_engines(cat))
    assert p1 == {"faf", "crucible", "gufo", "radiance", "basalt", "hyperflare", "strata", "tensorfold", "llamacpp"}
    assert p2 == {"apple_silicon_metal"}
    rad = cat["engines"]["radiance"]
    assert rad["license"] == "Apache-2.0"
    assert rad["oci_image"] == "docker.io/stilldeadcode/radiance:2.12.0"
    assert rad["supported_quants"] == ["iq8r"]
    assert cat["engines"]["gufo"]["pinned_commit"] == "724250abc7134827b9bacc7c163972b1b2cb4b88"
    assert cat["engines"]["gufo"]["release_tag"] == "v0.1.3"
    assert cat["engines"]["gufo"]["registry_ref"] == "nemochonk_exl3@0.1.3"
    assert cat["engines"]["gufo"]["registry_digest"].startswith("sha256:")
    hf = cat["engines"]["hyperflare"]
    assert hf["pinned_commit"] == "aaa88ef12e29ae647b12abc056d957a410ab1142"
    assert hf["flashinfer_commit"] == "89f68c22b6bbf1ef986ac054f59608c49f16ede2"
    assert hf["recipes_commit"] == "b9f382b63ddace4353ee097d66b93cdefa0cb4eb"
    assert len(hf["upstream_prs"]) == 3
    assert hf["steering_v2_file"] == "steering/nemochonk-steering-v2.safetensors"
    assert hf["steering_v2_sha256"] == "3634cb98db18c44c15d7aa0b64484ef92a3c1c727d03881f45e753aaa9ead249"
    assert hf["supported_quants"] == ["3.16bpw", "3.02bpw", "2.18bpw"]


def test_all_exl3_tiers_have_paired_peft_loras() -> None:
    cat = load_catalog()
    repos = cat["huggingface_repos"]
    for bpw in ("2.18bpw", "3.02bpw", "3.16bpw"):
        assert f"exl3_{bpw}" in repos
        assert len(repos[f"exl3_{bpw}"]["revision"]) == 40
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


def test_all_hf_revisions_are_pinned_commit_shas_and_hashes_present() -> None:
    cat = load_catalog()
    repos = cat["huggingface_repos"]
    for key, info in repos.items():
        rev = info.get("revision")
        assert isinstance(rev, str) and re.fullmatch(r"[0-9a-f]{40}", rev), (
            f"huggingface_repos[{key!r}] revision must be a 40-char commit SHA, got {rev!r}"
        )

    base = repos["base_model"]
    assert len(base["tekken_sha256"]) == 64
    assert len(base["files"]) == 7
    for fname, digest in base["files"].items():
        assert re.fullmatch(r"[0-9a-f]{64}", digest), f"Invalid hash for base_model {fname}"

    faf = repos["faf"]
    for field in ("weights_sha256", "vision_sha256", "sha256sums_sha256"):
        assert re.fullmatch(r"[0-9a-f]{64}", faf[field])

    cruc = repos["crucible"]
    for field in ("draft_s125_sha256", "sha256sums_sha256"):
        assert re.fullmatch(r"[0-9a-f]{64}", cruc[field])

    gguf = repos["gguf"]
    for field in ("gguf_sha256", "mmproj_sha256", "lora_sha256", "sha256sums_sha256"):
        assert re.fullmatch(r"[0-9a-f]{64}", gguf[field])

    rad = repos["radiance"]
    for field in ("aligned_sha256", "abliter8_sha256", "sha256sums_sha256", "lora_sha256"):
        assert re.fullmatch(r"[0-9a-f]{64}", rad[field])
