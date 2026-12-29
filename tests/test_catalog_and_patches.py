"""Catalog schema, Phase 1/2 split, PEFT LoRA parity, FITQ 2.0, BreadChonk, and patch digest checks."""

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

    faf = cat["engines"]["faf"]
    assert faf["release_tag"] == "2.3.1"
    assert faf["oci_image"] == "ghcr.io/cheblan/faf:2.3.1"
    assert faf["supported_quants"] == ["speedy_ht4", "fitq2-3.15bpw"]
    assert re.fullmatch(r"[0-9a-f]{40}", faf["fitq2_fork"]["commit"])

    cruc = cat["engines"]["crucible"]
    assert cruc["upstream_release"]["tag"] == "v0.59.0"
    assert re.fullmatch(r"[0-9a-f]{64}", cruc["upstream_release"]["sha256"])
    assert cruc["supported_quants"] == ["c4", "full-k54", "stock-s125", "fitq2-3.15bpw", "fitq2-1.9bpw"]
    assert re.fullmatch(r"[0-9a-f]{40}", cruc["fitq2_fork"]["commit"])

    rad = cat["engines"]["radiance"]
    assert rad["license"] == "Apache-2.0"
    assert rad["oci_image"] == "docker.io/stilldeadcode/radiance:2.12.0"
    assert rad["supported_quants"] == ["iq8r"]

    gufo = cat["engines"]["gufo"]
    assert gufo["pinned_commit"] == "025066815f315067f93021794ffbea413a78e622"
    assert gufo["release_tag"] == "v0.1.4"
    assert gufo["registry_ref"] == "nemochonk_exl3@0.1.4"
    assert gufo["min_gufo_version"] == "0.45.0"
    assert gufo["registry_digest"].startswith("sha256:")

    basalt = cat["engines"]["basalt"]
    assert basalt["release_strategy"] == "latest"
    assert basalt["pinned_release"] == "v0.10.0-abliter8.3"
    assert basalt["pinned_commit"] == "689685de6975d84f4e5b91346d4af0c3dcb39f1f"
    assert set(basalt["release_assets"]) == {"linux-x64", "linux-arm64", "windows-x64", "windows-arm64"}
    for plat, meta in basalt["release_assets"].items():
        assert basalt["pinned_release"] in meta["filename"]
        assert plat in meta["filename"]
        assert re.fullmatch(r"[0-9a-f]{64}", meta["sha256"])
    assert basalt["supported_quants"] == ["2.18bpw", "3.02bpw", "3.16bpw", "fitq2-3.15bpw", "fitq2-1.9bpw"]

    strata = cat["engines"]["strata"]
    assert strata["upstream_release"]["tag"] == "v0.2.44"
    assert strata["upstream_release"]["engine_version"] == "0.1.96"
    assert strata["supported_quants"] == ["2.18bpw", "fitq2-1.9bpw", "fitq2-3.15bpw", "gguf-mix-d200"]
    assert len(strata["upstream_release"]["assets_sha256"]) == 9
    for digest in strata["upstream_release"]["assets_sha256"].values():
        assert re.fullmatch(r"[0-9a-f]{64}", digest)

    llama = cat["engines"]["llamacpp"]
    assert llama["lora_release"] == "b13723"
    assert len(llama["lora_release_sha256"]) == 5
    for digest in llama["lora_release_sha256"].values():
        assert re.fullmatch(r"[0-9a-f]{64}", digest)

    hf = cat["engines"]["hyperflare"]
    assert hf["pinned_commit"] == "831c301493594381c9f0ed990a9bf1f26a7c1124"
    assert hf["flashinfer_commit"] == "a4e60772221c92b139e1e9cfea167ed7b91aa699"
    assert hf["recipes_commit"] == "03fcc117a8c7479fb1679cfe394d9ea3add223f1"
    assert len(hf["upstream_prs"]) == 3
    assert hf["steering_v2_file"] == "steering/nemochonk-steering-v2.safetensors"
    assert hf["steering_v2_sha256"] == "3634cb98db18c44c15d7aa0b64484ef92a3c1c727d03881f45e753aaa9ead249"
    assert hf["supported_quants"] == [
        "3.16bpw",
        "3.02bpw",
        "2.18bpw",
        "1.94bpw",
        "1.87bpw",
        "fitq2-3.15bpw",
        "fitq2-1.9bpw",
        "fitq2-3.15bpw-loaf",
        "fitq2-1.9bpw-loaf",
    ]


def test_all_exl3_tiers_have_paired_peft_loras() -> None:
    cat = load_catalog()
    repos = cat["huggingface_repos"]
    for bpw in ("2.18bpw", "3.02bpw", "3.16bpw"):
        assert f"exl3_{bpw}" in repos
        assert len(repos[f"exl3_{bpw}"]["revision"]) == 40
        lora = repos[f"peft_lora_{bpw}"]
        assert lora["repo_id"].endswith(f"{bpw}-Abliteration-LoRA")
        assert len(lora["adapter_sha256"]) == 64
    for bpw in ("1.94bpw", "1.87bpw"):
        assert f"exl3_{bpw}" in repos
        assert len(repos[f"exl3_{bpw}"]["revision"]) == 40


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

    faf_f2 = repos["fitq2_3.15bpw_faf"]
    for field in ("weights_sha256", "sha256sums_sha256"):
        assert re.fullmatch(r"[0-9a-f]{64}", faf_f2[field])

    cruc = repos["crucible"]
    for field in ("draft_s125_sha256", "sha256sums_sha256"):
        assert re.fullmatch(r"[0-9a-f]{64}", cruc[field])

    k54 = repos["crucible_full_k54"]
    for field in ("trunk_sha256", "index_sha256"):
        assert re.fullmatch(r"[0-9a-f]{64}", k54[field])

    gguf = repos["gguf"]
    for field in ("gguf_sha256", "mmproj_sha256", "lora_sha256", "sha256sums_sha256"):
        assert re.fullmatch(r"[0-9a-f]{64}", gguf[field])

    rad = repos["radiance"]
    for field in ("aligned_sha256", "abliter8_sha256", "sha256sums_sha256", "lora_sha256"):
        assert re.fullmatch(r"[0-9a-f]{64}", rad[field])

    bc = repos["breadchonk_lora"]
    for field in ("adapter_config_sha256", "adapter_sha256"):
        assert re.fullmatch(r"[0-9a-f]{64}", bc[field])

    for tier in ("3.15bpw", "1.9bpw"):
        assert re.fullmatch(r"[0-9a-f]{64}", repos[f"fitq2_{tier}_crucible"]["runtime_tarball_sha256"])
        assert re.fullmatch(r"[0-9a-f]{64}", repos[f"fitq2_{tier}_strata"]["pack_sha256"])
        assert re.fullmatch(r"[0-9a-f]{64}", repos[f"fitq2_{tier}_strata"]["rdna_binary_sha256"])
        assert re.fullmatch(r"[0-9a-f]{64}", repos[f"fitq2_{tier}_basalt"]["pack_sha256"])
        assert re.fullmatch(r"[0-9a-f]{64}", repos[f"fitq2_{tier}_flare"]["b12x_so_sha256"])
        assert re.fullmatch(r"[0-9a-f]{64}", repos[f"fitq2_{tier}_loaf"]["breadchonk_merged_sha256"])
