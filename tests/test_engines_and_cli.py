"""Engine plan generation, CLI dry-run, doctor, and adapter view tests."""

import hashlib
import importlib
import json
from pathlib import Path
import re
import struct
import sys
import types
import zlib

import huggingface_hub
import pytest

from eurokitty.catalog import load_catalog
from eurokitty.cli import main as cli_main
from eurokitty.detect import AmdGpu, AppleSiliconInfo, HardwareProfile, IntelGpu, NvidiaGpu
from eurokitty.doctor import build_split_color_png, run_doctor
from eurokitty.engines import ENGINE_BUILDERS
from eurokitty.engines.base import materialise_install
from eurokitty.weights import (
    build_tensorfold_ablit_view,
    convert_sidecar_to_flare_v2,
    execute_downloads,
    verify_sha256sums,
)


def _hw_for_engine(engine: str) -> HardwareProfile:
    if engine in ("faf", "crucible", "radiance"):
        return HardwareProfile(
            os_name="Linux",
            arch="x86_64",
            ram_gib=128.0,
            free_disk_gib=400.0,
            amd_gpus=[AmdGpu(name="Radeon 8060S", arch="gfx1151", vram_mib=65536, is_apu=True)],
        )
    if engine == "gufo":
        return HardwareProfile(
            os_name="Linux",
            arch="x86_64",
            ram_gib=64.0,
            free_disk_gib=400.0,
            amd_gpus=[AmdGpu(name="Radeon 8060S", arch="gfx1151", vram_mib=32768, is_apu=True)],
        )
    if engine == "basalt":
        return HardwareProfile(
            os_name="Linux",
            arch="x86_64",
            ram_gib=64.0,
            free_disk_gib=400.0,
            nvidia_gpus=[NvidiaGpu(name="NVIDIA GeForce RTX 5070 Ti", vram_mib=16303, compute_cap="12.0")],
        )
    if engine == "hyperflare":
        return HardwareProfile(
            os_name="Linux",
            arch="aarch64",
            ram_gib=119.7,
            free_disk_gib=500.0,
            nvidia_gpus=[NvidiaGpu(name="NVIDIA GB10", vram_mib=122572, compute_cap="12.1")],
        )
    if engine == "strata":
        return HardwareProfile(
            os_name="Linux",
            arch="x86_64",
            ram_gib=30.7,
            free_disk_gib=400.0,
            nvidia_gpus=[NvidiaGpu(name="NVIDIA GeForce RTX 3090", vram_mib=24576, compute_cap="8.6")],
        )
    if engine == "tensorfold":
        return HardwareProfile(
            os_name="Linux",
            arch="x86_64",
            ram_gib=128.0,
            free_disk_gib=400.0,
            nvidia_gpus=[NvidiaGpu(name="NVIDIA RTX PRO 6000", vram_mib=97887, compute_cap="12.0")],
        )
    return HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        ram_gib=64.0,
        free_disk_gib=400.0,
        nvidia_gpus=[NvidiaGpu(name="NVIDIA GeForce RTX 5070 Ti", vram_mib=16303, compute_cap="12.0")],
    )


@pytest.mark.parametrize("engine", sorted(ENGINE_BUILDERS))
def test_dry_run_all_phase1_engines(engine: str, tmp_path: Path) -> None:
    cat = load_catalog()
    hw = _hw_for_engine(engine)
    plan = ENGINE_BUILDERS[engine](hw=hw, catalog=cat, prefix=tmp_path, ablate=True, vision=True)
    res = materialise_install(plan, dry_run=True, install_systemd=True)
    assert res["dry_run"] is True
    assert len(res["download_steps"]) >= 1
    assert "exec " in res["serve_script"]
    assert "ExecStart=" in res["systemd_unit"]
    flat = " ".join(res["serve_script"].replace("\\\n", " ").split())

    if engine == "basalt":
        assert "--vision dynamic" in flat
        assert "--kv fp8" in flat
        assert "--spec 6" in flat
        assert "--ablate-mode request" in flat
    elif engine == "strata":
        assert "--ctx 262144" in flat
        assert "--vision-mode gpu" in flat
        assert "NCX_EXL3_COUNTS=" in flat
        assert "pack_exl3.py" in res["post_steps"][0]
    elif engine == "tensorfold":
        assert "tensorfold-nemochonk-lora.patch" in res["engine_steps"][0]
        assert "tensorfold-nemochonk-cuda-vision.patch" in res["engine_steps"][0]
        assert "build_tensorfold_ablit_view" in res["post_steps"][0]
        assert "TF_NEMOCHONK_MTP=1" in flat
        assert "--mtp-depth" not in flat
        assert "--vision" in flat
    elif engine == "faf":
        conf = next(iter(res["config_files"].values()))
        assert "vision = on" in conf
        assert "uncensor = on" in conf
        assert "--vision" not in flat
        assert "--uncensor" not in flat
        assert any("tekken.json" in s for s in res["download_steps"])
    elif engine == "crucible":
        assert "--vision" in flat
        assert "--draft-overlay" in flat
        assert "--ablate-mode request" in flat
    elif engine == "radiance":
        assert "stilldeadcode/radiance:2.12.0" in res["engine_steps"][0]
        assert "--config /config/radiance.yaml" in flat
        cfg_txt = next(iter(res["config_files"].values()))
        assert "nemochonk-nano-iq8r-s125-abliter8.rad" in cfg_txt
        assert "max-model-len: 131072" in cfg_txt
        assert "nemochonk-nano-iq8r-s125-abliter8.rad" in res["download_steps"][0]
    elif engine == "gufo":
        assert "gufo extension install nemochonk_exl3@0.1.4" in res["engine_steps"][0]
        assert "github.com" not in res["engine_steps"][0]
        assert "gufo model install nemochonk-exl3-3.16bpw" in res["engine_steps"][1]
        assert "serve llm --model nemochonk-exl3-3.16bpw" in flat
        assert "--speculative mtp" in flat
        assert "--context 32768" in flat
        assert "--lora" in flat
        assert "adapter_model.safetensors" in res["download_steps"][0]
    elif engine == "hyperflare":
        assert "cargo build --release --manifest-path" in res["engine_steps"][0]
        assert "setup_preparation.py link --flashinfer" in res["engine_steps"][0]
        assert len(res["post_steps"]) == 1
        assert not any("convert_sidecar_to_flare_v2" in s for s in res["post_steps"])
        assert not any("OpenUncensored" in s for s in res["download_steps"])
        assert "--no-gpu-kv-codec" in res["post_steps"][0]
        assert "--gdp-quantization mxfp8" in res["post_steps"][0]
        assert "--draft-vocab-size 65536" in res["post_steps"][0]
        assert "--steering-sidecar" in res["post_steps"][0]
        assert "exl3-3.16bpw/steering/nemochonk-steering-v2.safetensors" in res["post_steps"][0]
        assert "run eurokitty/nemochonk-exl3-3.16bpw" in flat
        assert "--core-parameter steering_scale=1.0" in flat
    elif engine == "llamacpp":
        assert "GGML_CUDA_MMQ_PREC=q8" in flat
        assert "--mmproj" in flat
        assert "--n-cpu-moe 30" in flat
        assert "--lora-init-without-apply" in flat
        assert "--lora-scaled" in flat
        assert "ubuntu-cuda-13.5-x64.tar.gz" in res["engine_steps"][0]


def test_llamacpp_request_lora(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cat = load_catalog()
    eng = cat["engines"]["llamacpp"]
    assert eng["supports_ablation"] and eng["ablation_mode"] == "gguf-lora-request"
    hw = HardwareProfile(os_name="Darwin", arch="arm64", ram_gib=64, free_disk_gib=180)
    plan = ENGINE_BUILDERS["llamacpp"](hw=hw, catalog=cat, prefix=tmp_path, ablate=True, vision=False)
    adapter, base = plan.downloads
    filename = "Mistral-NanoChonk-95B-A7B-GSQ-RCO-mix-d200-abliteration-r3.gguf"
    assert adapter.repo_id == base.repo_id
    assert adapter.allow_patterns == (filename,)
    assert adapter.file_sha256 == {filename: "27a5a305b67ade26fd71cdc7c650b5c38339676c62eb81d3e7082c1634e2050a"}
    assert base.allow_patterns == (cat["huggingface_repos"]["gguf"]["gguf_file"],)
    assert "--mmproj" not in plan.serve.args
    assert plan.serve.args[-3:] == (
        "--lora-scaled", str(Path(adapter.local_dir) / filename) + ":0", "--lora-init-without-apply"
    )
    assert eng["lora_release"] in plan.serve.binary
    assert eng["lora_release_sha256"]["macos-arm64.tar.gz"] in plan.engine_install_cmds[0].cmd[-1]

    def fake_download(*, repo_id, revision, local_dir, allow_patterns):
        assert (repo_id, revision, allow_patterns) == (base.repo_id, base.revision, [filename])
        (Path(local_dir) / filename).write_bytes(b"corrupt")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        execute_downloads([adapter])


def test_llamacpp_aligned_has_no_adapter(tmp_path: Path) -> None:
    cat = load_catalog()
    eng = cat["engines"]["llamacpp"]
    plan = ENGINE_BUILDERS["llamacpp"](
        hw=_hw_for_engine("llamacpp"), catalog=cat, prefix=tmp_path, ablate=False
    )
    assert len(plan.downloads) == 1
    assert all("abliteration" not in name for name in plan.downloads[0].allow_patterns)
    assert all(not arg.startswith("--lora") for arg in plan.serve.args)
    assert "--mmproj" in plan.serve.args
    # Aligned path must also use pinned b13723 + SHA-256 verification (never releases/latest)
    install_cmd = plan.engine_install_cmds[0].cmd[-1]
    assert "releases/latest" not in install_cmd
    assert eng["lora_release"] in install_cmd
    assert eng["lora_release_sha256"]["ubuntu-cuda-13.5-x64.tar.gz"] in install_cmd
    assert eng["lora_release"] in plan.serve.binary


def test_llamacpp_apple_silicon_memory_guards(tmp_path: Path) -> None:
    cat = load_catalog()
    hw_64 = HardwareProfile(os_name="Darwin", arch="aarch64", ram_gib=64.0, free_disk_gib=180.0)
    plan_text = ENGINE_BUILDERS["llamacpp"](hw=hw_64, catalog=cat, prefix=tmp_path, vision=False)
    assert "-c" in plan_text.serve.args
    assert plan_text.serve.args[plan_text.serve.args.index("-c") + 1] == "8192"
    assert "--no-warmup" in plan_text.serve.args
    assert not any("51.84 GiB" in w for w in plan_text.warnings)

    plan_vis = ENGINE_BUILDERS["llamacpp"](hw=hw_64, catalog=cat, prefix=tmp_path, vision=True)
    assert any("51.84 GiB" in w for w in plan_vis.warnings)

    hw_96 = HardwareProfile(os_name="Darwin", arch="aarch64", ram_gib=96.0, free_disk_gib=180.0)
    plan_96 = ENGINE_BUILDERS["llamacpp"](hw=hw_96, catalog=cat, prefix=tmp_path, vision=True)
    assert plan_96.serve.args[plan_96.serve.args.index("-c") + 1] == "16384"
    assert "--no-warmup" not in plan_96.serve.args
    assert not any("51.84 GiB" in w for w in plan_96.warnings)


def test_gufo_memory_tiers_and_ablation(tmp_path: Path) -> None:
    cat = load_catalog()
    hw_32 = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        ram_gib=32.0,
        free_disk_gib=250.0,
        amd_gpus=[AmdGpu(name="Radeon 890M", arch="gfx1150", vram_mib=16384, is_apu=True)],
    )
    plan_32 = ENGINE_BUILDERS["gufo"](hw=hw_32, catalog=cat, prefix=tmp_path, ablate=False, vision=True)
    assert plan_32.quant == "2.18bpw"
    assert plan_32.downloads == ()
    assert plan_32.serve.health_url.endswith("/v1/models")
    assert plan_32.serve.args[:14] == (
        "serve",
        "llm",
        "--model",
        "nemochonk-exl3-2.18bpw",
        "--speculative",
        "mtp",
        "--context",
        "8192",
        "--sessions",
        "1",
        "--cache-ram-bytes",
        "off",
        "--dense-prefill-cache",
        "off",
    )
    assert "--lora" not in plan_32.serve.args

    hw_64 = _hw_for_engine("gufo")
    plan_64 = ENGINE_BUILDERS["gufo"](hw=hw_64, catalog=cat, prefix=tmp_path, ablate=True, vision=True)
    assert plan_64.quant == "3.16bpw"
    gufo = cat["engines"]["gufo"]
    install_cmd = plan_64.engine_install_cmds[0].cmd[-1]
    assert install_cmd.endswith(f"gufo extension install {gufo['registry_ref']}")
    assert gufo["registry_ref"] == f"nemochonk_exl3@{gufo['release_tag'].removeprefix('v')}"
    assert gufo["pinned_commit"][:9] in plan_64.engine_install_cmds[0].description
    assert "--context" in plan_64.serve.args
    assert "--cache-ram-bytes" not in plan_64.serve.args
    assert len(plan_64.downloads) == 1
    assert plan_64.downloads[0].repo_id == cat["huggingface_repos"]["peft_lora_3.16bpw"]["repo_id"]
    assert plan_64.downloads[0].file_sha256 == {
        "adapter_model.safetensors": cat["huggingface_repos"]["peft_lora_3.16bpw"]["adapter_sha256"]
    }
    assert "--context" in plan_64.serve.args
    assert plan_64.serve.args[plan_64.serve.args.index("--context") + 1] == "32768"
    assert "--lora" in plan_64.serve.args

    with pytest.raises(ValueError, match="Unsupported gufo quant"):
        ENGINE_BUILDERS["gufo"](hw=hw_64, catalog=cat, prefix=tmp_path, quant="4.0bpw")

    with pytest.raises(ValueError, match="Unsupported gufo drafter"):
        ENGINE_BUILDERS["gufo"](hw=hw_64, catalog=cat, prefix=tmp_path, drafter="dflash2")


def test_hyperflare_tiers_tp2_and_steering_v2_converter(tmp_path: Path) -> None:
    cat = load_catalog()
    hw_32_spark = HardwareProfile(
        os_name="Linux",
        arch="aarch64",
        ram_gib=31.2,
        free_disk_gib=250.0,
        nvidia_gpus=[NvidiaGpu(name="NVIDIA GB10", vram_mib=31948, compute_cap="12.1")],
    )
    plan_32 = ENGINE_BUILDERS["hyperflare"](
        hw=hw_32_spark, catalog=cat, prefix=tmp_path, ablate=False, vision=False
    )
    assert plan_32.quant == "2.18bpw"
    assert len(plan_32.downloads) == 1
    assert len(plan_32.post_download_cmds) == 1
    exp_32 = plan_32.post_download_cmds[0].cmd
    assert "--language-model-only" in exp_32
    assert "--draft-vocab-size" in exp_32
    assert "--gpus" not in exp_32
    assert "--core-parameter" not in plan_32.serve.args

    hw_dual_16 = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        ram_gib=64.0,
        free_disk_gib=400.0,
        nvidia_gpus=[
            NvidiaGpu(name="NVIDIA GeForce RTX 5070 Ti", vram_mib=16303, compute_cap="12.0"),
            NvidiaGpu(name="NVIDIA GeForce RTX 5060 Ti", vram_mib=16311, compute_cap="12.0"),
        ],
    )
    plan_tp2 = ENGINE_BUILDERS["hyperflare"](
        hw=hw_dual_16, catalog=cat, prefix=tmp_path, ablate=True, vision=True
    )
    assert plan_tp2.quant == "2.18bpw"
    assert len(plan_tp2.downloads) == 1
    hf = cat["engines"]["hyperflare"]
    assert plan_tp2.downloads[0].repo_id == cat["huggingface_repos"]["exl3_2.18bpw"]["repo_id"]
    assert plan_tp2.downloads[0].file_sha256 == {hf["steering_v2_file"]: hf["steering_v2_sha256"]}
    assert plan_32.downloads[0].file_sha256 is None
    assert len(plan_tp2.post_download_cmds) == 1
    exp_tp2 = plan_tp2.post_download_cmds[0].cmd
    steer = exp_tp2[exp_tp2.index("--steering-sidecar") + 1]
    assert steer == str(tmp_path / "models" / "exl3-2.18bpw" / hf["steering_v2_file"])
    assert "--gpus" in exp_tp2 and exp_tp2[exp_tp2.index("--gpus") + 1] == "0,1"
    assert "--draft-vocab-size" not in exp_tp2  # TP1-only optimization
    assert "--gpus" in plan_tp2.serve.args and "0,1" in plan_tp2.serve.args

    with pytest.raises(ValueError, match="Unsupported hyperflare quant"):
        ENGINE_BUILDERS["hyperflare"](hw=hw_32_spark, catalog=cat, prefix=tmp_path, quant="4.0bpw")
    with pytest.raises(ValueError, match="Unsupported hyperflare drafter"):
        ENGINE_BUILDERS["hyperflare"](hw=hw_32_spark, catalog=cat, prefix=tmp_path, drafter="dflash2")

    # Verify pure-stdlib BF16 + F32 flare-runtime-steering-v2 conversion
    # Layer 0: BF16 4x2 orthonormal columns e0=(1,0,0,0), e1=(0,1,0,0); s.0=(1.0, 0.75)
    b0_f32 = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    b0_bf16 = b"".join(struct.pack("<H", struct.unpack("<I", struct.pack("<f", v))[0] >> 16) for v in b0_f32)
    s0_f32 = struct.pack("<2f", 1.0, 0.75)
    hdr_obj = {
        "B.0": {"dtype": "BF16", "shape": [4, 2], "data_offsets": [0, len(b0_bf16)]},
        "s.0": {"dtype": "F32", "shape": [2], "data_offsets": [len(b0_bf16), len(b0_bf16) + len(s0_f32)]},
    }
    hdr_raw = json.dumps(hdr_obj).encode("utf-8")
    src_st = tmp_path / "abliteration_edit.safetensors"
    dst_st = tmp_path / "steering_v2.safetensors"
    src_st.write_bytes(struct.pack("<Q", len(hdr_raw)) + hdr_raw + b0_bf16 + s0_f32)

    convert_sidecar_to_flare_v2(src_st, dst_st, expected_hidden_size=4, expected_layer_count=2)
    out_raw = dst_st.read_bytes()
    out_hlen = struct.unpack("<Q", out_raw[:8])[0]
    assert out_hlen % 8 == 0
    out_hdr = json.loads(out_raw[8 : 8 + out_hlen].decode("utf-8"))
    assert out_hdr["__metadata__"] == {
        "format": "flare-runtime-steering-v2",
        "read_site": "post_o_proj",
        "schema_version": "2",
    }
    assert out_hdr["layers.0.basis"]["shape"] == [2, 4]
    b_start, b_end = out_hdr["layers.0.basis"]["data_offsets"]
    basis_vals = struct.unpack("<8f", out_raw[8 + out_hlen + b_start : 8 + out_hlen + b_end])
    assert basis_vals == (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0)

    # Reject out-of-range strength (> 2.0)
    bad_s = struct.pack("<2f", 1.0, 2.5)
    src_st.write_bytes(struct.pack("<Q", len(hdr_raw)) + hdr_raw + b0_bf16 + bad_s)
    with pytest.raises(ValueError, match="strengths in \\[0.0, 2.0\\]"):
        convert_sidecar_to_flare_v2(src_st, dst_st, expected_hidden_size=4, expected_layer_count=2)


def test_strata_rejects_unsupported_quant(tmp_path: Path) -> None:
    cat = load_catalog()
    with pytest.raises(ValueError, match="Unsupported strata quant"):
        ENGINE_BUILDERS["strata"](hw=_hw_for_engine("strata"), catalog=cat, prefix=tmp_path, quant="3.16bpw")


def test_new_fitq2_sub2_and_upstream_engine_paths(tmp_path: Path) -> None:
    cat = load_catalog()

    # 1. faf pure-FITQ 2.0 3.15bpw pack
    faf_f2 = ENGINE_BUILDERS["faf"](
        hw=_hw_for_engine("faf"), catalog=cat, prefix=tmp_path / "faf-f2", quant="fitq2-3.15bpw", ablate=True, vision=True
    )
    assert faf_f2.downloads[0].repo_id == "abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw-FAF"
    assert "abliter8-ai/fastasfuck" in faf_f2.engine_install_cmds[0].cmd[-1]
    assert "nemochonk-95b-fitq2-3.15bpw.faf" in " ".join(faf_f2.serve.args)
    assert "uncensor = on\n" in next(iter(faf_f2.serve.config_files.values()))

    # 2. Crucible v0.59.0 full-k54 and FITQ 2.0 3.15/1.9 bpw
    cruc_k54 = ENGINE_BUILDERS["crucible"](
        hw=_hw_for_engine("crucible"), catalog=cat, prefix=tmp_path / "k54", quant="full-k54", ablate=False, vision=True
    )
    assert "v0.59.0" in cruc_k54.engine_install_cmds[0].cmd[-1]
    assert "CRUCIBLE_NEMO_TRUNK" in cruc_k54.serve.env
    assert any(d.repo_id == "jaedynch/NemoChonk-Nano-95B-A7B-EXL3-full-k54" for d in cruc_k54.downloads)

    cruc_f2 = ENGINE_BUILDERS["crucible"](
        hw=_hw_for_engine("crucible"), catalog=cat, prefix=tmp_path / "cf2", quant="fitq2-3.15bpw", ablate=True, vision=True
    )
    assert cruc_f2.downloads[0].repo_id == "abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw-CRUCIBLE"
    assert "crucible-gfx1151.tar.gz" in cruc_f2.post_download_cmds[0].cmd[-1]
    assert "--no-vision" in cruc_f2.serve.args
    assert "--ablate-mode" in cruc_f2.serve.args
    cruc_f2_no = ENGINE_BUILDERS["crucible"](
        hw=_hw_for_engine("crucible"), catalog=cat, prefix=tmp_path / "cf2n", quant="fitq2-1.9bpw", ablate=False, vision=False
    )
    assert "--ablate" not in cruc_f2_no.serve.args
    assert "abliteration_edit.safetensors" not in cruc_f2_no.downloads[0].allow_patterns

    # 3. Basalt FITQ 2.0 (dual 16 GB Blackwell split)
    hw_dual_16 = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        ram_gib=64.0,
        free_disk_gib=400.0,
        nvidia_gpus=[
            NvidiaGpu(name="NVIDIA GeForce RTX 5070 Ti", vram_mib=16303, compute_cap="12.0"),
            NvidiaGpu(name="NVIDIA GeForce RTX 5060 Ti", vram_mib=16311, compute_cap="12.0"),
        ],
    )
    bas_f2 = ENGINE_BUILDERS["basalt"](
        hw=hw_dual_16, catalog=cat, prefix=tmp_path / "bf2", quant="fitq2-3.15bpw", ablate=True, vision=True
    )
    assert bas_f2.downloads[0].repo_id == "abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw-BASALT"
    assert "--gpu-mode" in bas_f2.serve.args and "split" in bas_f2.serve.args
    bas_cmd = bas_f2.engine_install_cmds[0].cmd[-1]
    assert "v0.10.0-abliter8.3/basalt-v0.10.0-abliter8.3-linux-x64.tar.gz" in bas_cmd
    assert "7a0956f954d80c1578f1e5f3ed941c184be4b5aa215b76100bf1f1100d64528e" in bas_cmd
    assert "--strip-components=1" in bas_cmd
    assert "uv sync" in bas_cmd
    assert ("689685de6975d84f4e5b91346d4af0c3dcb39f1f" in bas_cmd or "v0.10.0-abliter8.3" in bas_cmd)

    # 4. Hyperflare sub-2 EXL3 (1.94 / 1.87), FITQ2-FLARE, and pre-baked BreadChonk -loaf
    for sub2 in ("1.94bpw", "1.87bpw"):
        hf_s2 = ENGINE_BUILDERS["hyperflare"](
            hw=_hw_for_engine("hyperflare"), catalog=cat, prefix=tmp_path / f"hf-{sub2}", quant=sub2, ablate=True, vision=True
        )
        assert hf_s2.downloads[0].repo_id.endswith(sub2)
        assert "--steering-sidecar" in hf_s2.post_download_cmds[0].cmd

    hf_loaf = ENGINE_BUILDERS["hyperflare"](
        hw=_hw_for_engine("hyperflare"), catalog=cat, prefix=tmp_path / "hf-loaf", quant="fitq2-3.15bpw-loaf", ablate=False, vision=True
    )
    assert hf_loaf.downloads[0].repo_id == "abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw-loaf"
    assert hf_loaf.downloads[1].repo_id == "abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw-FLARE"
    assert "FITQ2_CUDA_DIR" in hf_loaf.serve.env
    assert any("flashinfer_fitq2.patch" in c.cmd[-1] for c in hf_loaf.post_download_cmds)
    assert "--language-model-only" in hf_loaf.post_download_cmds[-1].cmd

    # 5. Strata FITQ 2.0 Radeon HIP + upstream v0.2.44 GGUF (Intel Arc SYCL & Apple Metal)
    hw_radeon = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        ram_gib=64.0,
        free_disk_gib=400.0,
        amd_gpus=[AmdGpu(name="AMD Radeon RX 7900 XTX", arch="gfx1100", vram_mib=24576, is_apu=False)],
    )
    st_f2 = ENGINE_BUILDERS["strata"](
        hw=hw_radeon, catalog=cat, prefix=tmp_path / "st-f2", quant=None, ablate=False, breadchonk=True, vision=True
    )
    assert st_f2.quant == "fitq2-1.9bpw"
    assert "--breadchonk" in st_f2.serve.args
    assert "strata-nemochonk-rdna-gfx1030-gfx1100-gfx1151-gfx1200" in st_f2.serve.binary
    with pytest.raises(ValueError, match="aligned"):
        ENGINE_BUILDERS["strata"](hw=hw_radeon, catalog=cat, prefix=tmp_path / "st-f2a", quant="fitq2-1.9bpw", ablate=True)

    hw_arc = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        ram_gib=64.0,
        free_disk_gib=400.0,
        intel_gpus=[IntelGpu(name="Intel Arc B580", vram_mib=12288)],
    )
    st_arc = ENGINE_BUILDERS["strata"](hw=hw_arc, catalog=cat, prefix=tmp_path / "st-arc", quant=None, ablate=False, vision=True)
    assert st_arc.quant == "gguf-mix-d200"
    assert "linux-x86_64-sycl.tar.gz" in st_arc.engine_install_cmds[0].cmd[-1]
    assert "--mmproj" in st_arc.serve.args

    hw_mac = HardwareProfile(
        os_name="Darwin",
        arch="aarch64",
        ram_gib=64.0,
        free_disk_gib=400.0,
        apple_silicon=AppleSiliconInfo(chip="Apple M2 Max", unified_ram_gib=64.0),
    )
    st_mac = ENGINE_BUILDERS["strata"](hw=hw_mac, catalog=cat, prefix=tmp_path / "st-mac", quant=None, ablate=False, vision=True)
    assert st_mac.quant == "gguf-mix-d200"
    assert "macos-arm64-metal.tar.gz" in st_mac.engine_install_cmds[0].cmd[-1]
    assert "--mmproj" not in st_mac.serve.args
    assert st_mac.serve.vision_enabled is False

    # 6. TensorFold sub-2 bpw aligned works, ablate fails closed cleanly
    tf_s2 = ENGINE_BUILDERS["tensorfold"](
        hw=_hw_for_engine("tensorfold"), catalog=cat, prefix=tmp_path / "tf-194", quant="1.94bpw", ablate=False
    )
    assert tf_s2.downloads[0].repo_id == "abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-1.94bpw"
    with pytest.raises(ValueError, match="No paired PEFT abliteration LoRA"):
        ENGINE_BUILDERS["tensorfold"](
            hw=_hw_for_engine("tensorfold"), catalog=cat, prefix=tmp_path / "tf-194a", quant="1.94bpw", ablate=True
        )


@pytest.mark.parametrize("vision", [False, True])
@pytest.mark.parametrize("ablate", [False, True])
def test_tensorfold_vision_and_lora_patch_matrix(tmp_path: Path, vision: bool, ablate: bool) -> None:
    cat = load_catalog()
    plan = ENGINE_BUILDERS["tensorfold"](
        hw=_hw_for_engine("tensorfold"),
        catalog=cat,
        prefix=tmp_path,
        vision=vision,
        ablate=ablate,
    )
    build_script = plan.engine_install_cmds[0].cmd[-1]
    exl3 = "tensorfold_nemochonk_exl3.patch"
    vision_patch = "tensorfold-nemochonk-cuda-vision.patch"
    lora = "tensorfold-nemochonk-lora.patch"
    assert (vision_patch in build_script) is vision
    assert (lora in build_script) is ablate
    expected = [exl3] + ([vision_patch] if vision else []) + ([lora] if ablate else [])
    positions = [build_script.index(patch) for patch in expected]
    assert positions == sorted(positions)
    assert ("--vision" in plan.serve.args) is vision
    assert plan.serve.vision_enabled is vision
    assert plan.serve.env["TF_NEMOCHONK_MTP"] == "1"


def test_tensorfold_low_vram_vision_headroom(tmp_path: Path) -> None:
    cat = load_catalog()
    hw_16g = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        ram_gib=64.0,
        free_disk_gib=400.0,
        nvidia_gpus=[NvidiaGpu(name="NVIDIA GeForce RTX 5070 Ti", vram_mib=16303, compute_cap="12.0")],
    )
    vis_plan = ENGINE_BUILDERS["tensorfold"](hw=hw_16g, catalog=cat, prefix=tmp_path, vision=True)
    text_plan = ENGINE_BUILDERS["tensorfold"](hw=hw_16g, catalog=cat, prefix=tmp_path, vision=False)
    assert vis_plan.serve.env["TF_NEMOCHONK_VRAM_RESERVE_MIB"] == "3584"
    assert vis_plan.serve.env["TF_NEMOCHONK_VRAM_CAP_GIB"] == "10"
    assert "TF_NEMOCHONK_VRAM_RESERVE_MIB" not in text_plan.serve.env
    assert text_plan.serve.env["TF_NEMOCHONK_VRAM_CAP_GIB"] == "13"


def test_sha256sums_and_tensorfold_view(tmp_path: Path) -> None:
    weights = tmp_path / "weights"
    weights.mkdir()
    payload = b"test-payload-bytes"
    (weights / "model-00001.safetensors").write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    readme = b"original-readme"
    (weights / "README.md").write_bytes(readme)
    readme_digest = hashlib.sha256(readme).hexdigest()
    (weights / "SHA256SUMS").write_text(
        f"{readme_digest}  README.md\n{digest}  model-00001.safetensors\n", encoding="utf-8"
    )
    assert verify_sha256sums(weights) == ["model-00001.safetensors"]

    # Doc-file drift is ignored by default, while explicit required_files still checks it
    (weights / "README.md").write_bytes(b"updated-hf-model-card")
    assert verify_sha256sums(weights) == ["model-00001.safetensors"]
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_sha256sums(weights, required_files=["README.md"])

    (weights / "SHA256SUMS").write_text(("0" * 64) + "  model-00001.safetensors\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_sha256sums(weights)

    # Test build_tensorfold_ablit_view with minimal valid safetensors header
    idx = {"metadata": {"total_size": 100}, "weight_map": {"model.language_model.embed_tokens.weight": "model-00001.safetensors"}}
    (weights / "model.safetensors.index.json").write_text(json.dumps(idx), encoding="utf-8")

    lora = tmp_path / "lora"
    lora.mkdir()
    st_hdr = json.dumps({"base_model.model.x.lora_A.weight": {"dtype": "BF16", "shape": [3, 4], "data_offsets": [0, 24]}}).encode("utf-8")
    (lora / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(st_hdr)) + st_hdr + b"\x00" * 24)

    out_view = build_tensorfold_ablit_view(weights, lora, tmp_path / "view")
    merged = json.loads((out_view / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert merged["weight_map"]["base_model.model.x.lora_A.weight"] == "adapter_model.safetensors"
    assert merged["metadata"]["total_size"] == 124
    assert (out_view / "adapter_model.safetensors").is_symlink()


def test_doctor_and_cli_smoke(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert len(build_split_color_png()) > 32
    assert cli_main(["catalog"]) == 0
    out = capsys.readouterr().out
    assert "Phase 1 Engines" in out and "strata" in out and "hyperflare" in out

    # Explicit host_resources RAM boundary checks (16 GB Linux VMs report ~15.6 GiB)
    hw_15_6 = HardwareProfile(os_name="Linux", arch="x86_64", ram_gib=15.6, free_disk_gib=85.3)
    monkeypatch.setattr("eurokitty.doctor.detect_hardware", lambda _p=None: hw_15_6)
    rep_15_6 = run_doctor(str(tmp_path))
    assert any(c["name"] == "host_resources" and c["passed"] for c in rep_15_6["checks"])
    assert rep_15_6["passed"] is False  # Missing install-manifest.json on empty prefix

    hw_8 = HardwareProfile(os_name="Linux", arch="x86_64", ram_gib=8.0, free_disk_gib=85.3)
    monkeypatch.setattr("eurokitty.doctor.detect_hardware", lambda _p=None: hw_8)
    rep_8 = run_doctor(str(tmp_path))
    assert any(c["name"] == "host_resources" and not c["passed"] for c in rep_8["checks"])

    monkeypatch.setattr("eurokitty.doctor.detect_hardware", lambda _p=None: _hw_for_engine("basalt"))

    # Write fake binary + non-dry install using dry plan structure
    fake_bin = tmp_path / "fake-llama"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    assert cli_main(["install", "--engine", "llamacpp", "--prefix", str(tmp_path), "--dry-run", "--yes"]) == 0
    assert "DRY RUN" in capsys.readouterr().out

    # Test real serve launcher creation via materialise_install with zero commands
    cat = load_catalog()
    plan = ENGINE_BUILDERS["basalt"](hw=_hw_for_engine("basalt"), catalog=cat, prefix=tmp_path, ablate=False, vision=False)
    # Swap engine_install_cmds / downloads empty for clean offline execution test
    offline_plan = type(plan)(
        engine=plan.engine,
        quant=plan.quant,
        prefix=str(tmp_path),
        downloads=(),
        engine_install_cmds=(),
        post_download_cmds=(),
        serve=type(plan.serve)(
            binary=str(fake_bin),
            args=plan.serve.args,
            env=plan.serve.env,
            cwd=str(tmp_path),
            work_dir=str(tmp_path / "run"),
            health_url=plan.serve.health_url,
            served_model_id=plan.serve.served_model_id,
            vision_enabled=False,
        ),
    )
    materialise_install(offline_plan, dry_run=False, install_systemd=False)
    assert cli_main(["serve", "--prefix", str(tmp_path), "--dry-run"]) == 0
    serve_flat = " ".join(capsys.readouterr().out.replace("\\\n", " ").split())
    assert "--vision off" in serve_flat
    assert cli_main(["doctor", "--prefix", str(tmp_path)]) == 0


def test_strix_halo_64gb_faf_and_crucible_configs(tmp_path: Path) -> None:
    cat = load_catalog()
    hw_64 = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        ram_gib=64.0,
        free_disk_gib=400.0,
        amd_gpus=[AmdGpu(name="Radeon 8060S", arch="gfx1151", vram_mib=32768, is_apu=True)],
    )
    faf_plan = ENGINE_BUILDERS["faf"](hw=hw_64, catalog=cat, prefix=tmp_path, ablate=False, vision=True)
    faf_conf = next(iter(faf_plan.serve.config_files.values()))
    assert "low-memory = adapt" in faf_conf
    assert "prompt-cache = on" in faf_conf
    assert faf_plan.serve.args[faf_plan.serve.args.index("--total-slots") + 1] == "4"
    assert faf_plan.serve.args[faf_plan.serve.args.index("--total-capacity") + 1] == "65536"

    cruc_plan = ENGINE_BUILDERS["crucible"](hw=hw_64, catalog=cat, prefix=tmp_path, ablate=False, vision=False)
    assert "--no-vision" in cruc_plan.serve.args
    assert "--vision" not in cruc_plan.serve.args


def test_radiance_tiers_vision_and_ablation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cat = load_catalog()
    rad_repo = cat["huggingface_repos"]["radiance"]
    hw_64 = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        ram_gib=64.0,
        free_disk_gib=400.0,
        amd_gpus=[AmdGpu(name="Radeon 8060S", arch="gfx1151", vram_mib=32768, is_apu=True)],
    )
    monkeypatch.setattr("eurokitty.engines.radiance.shutil.which", lambda name: "/usr/bin/podman" if name == "podman" else None)
    plan_aligned = ENGINE_BUILDERS["radiance"](hw=hw_64, catalog=cat, prefix=tmp_path, ablate=False, vision=False)
    assert plan_aligned.quant == "iq8r"
    assert plan_aligned.serve.binary == "podman"
    assert "--security-opt=label=disable" in plan_aligned.serve.args
    assert "keep-groups" in plan_aligned.serve.args
    assert plan_aligned.serve.served_model_id == "nemochonk-nano-iq8r"
    assert plan_aligned.downloads[0].file_sha256 == {
        rad_repo["aligned_file"]: rad_repo["aligned_sha256"],
        "SHA256SUMS": rad_repo["sha256sums_sha256"],
    }
    cfg_aligned = next(iter(plan_aligned.serve.config_files.values()))
    assert "max-model-len: 16384" in cfg_aligned
    assert "max-num-seqs: 2" in cfg_aligned
    assert "vision-tower-placement: ram" in cfg_aligned
    assert any("vision-tower-placement: ram" in w for w in plan_aligned.warnings)

    hw_128 = _hw_for_engine("radiance")
    monkeypatch.setattr("eurokitty.engines.radiance.shutil.which", lambda name: "/usr/bin/docker" if name == "docker" else None)
    plan_ablit = ENGINE_BUILDERS["radiance"](hw=hw_128, catalog=cat, prefix=tmp_path, ablate=True, vision=True)
    assert plan_ablit.serve.binary == "docker"
    assert "--security-opt=label=disable" not in plan_ablit.serve.args
    assert "video" in plan_ablit.serve.args and "render" in plan_ablit.serve.args
    assert plan_ablit.serve.served_model_id == "nemochonk-nano-iq8r-abliter8"
    assert plan_ablit.downloads[0].file_sha256 == {
        rad_repo["abliter8_file"]: rad_repo["abliter8_sha256"],
        "SHA256SUMS": rad_repo["sha256sums_sha256"],
    }
    cfg_ablit = next(iter(plan_ablit.serve.config_files.values()))
    assert "max-model-len: 131072" in cfg_ablit
    assert "vision-tower-placement" not in cfg_ablit
    assert any("abliter8-r3" in w for w in plan_ablit.warnings)

    with pytest.raises(ValueError, match="Unsupported radiance quant"):
        ENGINE_BUILDERS["radiance"](hw=hw_128, catalog=cat, prefix=tmp_path, quant="iq3r")
    with pytest.raises(ValueError, match="Unsupported radiance drafter"):
        ENGINE_BUILDERS["radiance"](hw=hw_128, catalog=cat, prefix=tmp_path, drafter="dflash2")


def _normalise_plan_paths(obj, root: Path):
    s = json.dumps(obj, sort_keys=True).replace(str(root), "<PREFIX>")
    return json.loads(s)


@pytest.mark.parametrize("engine", sorted(ENGINE_BUILDERS))
def test_all_engines_ablate_vs_no_ablate_and_yes_default(
    engine: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("eurokitty.cli.detect_hardware", lambda _p=None: _hw_for_engine(engine))

    p_yes = tmp_path / "yes"
    p_no = tmp_path / "no"
    p_ab = tmp_path / "ab"

    assert cli_main(["--no-banner", "install", "--engine", engine, "--prefix", str(p_yes), "--yes", "--dry-run", "--json"]) == 0
    res_yes = json.loads(capsys.readouterr().out)["plan"]

    assert cli_main(["--no-banner", "install", "--engine", engine, "--prefix", str(p_no), "--yes", "--no-ablate", "--dry-run", "--json"]) == 0
    res_no = json.loads(capsys.readouterr().out)["plan"]

    assert cli_main(["--no-banner", "install", "--engine", engine, "--prefix", str(p_ab), "--yes", "--ablate", "--dry-run", "--json"]) == 0
    res_ab = json.loads(capsys.readouterr().out)["plan"]

    norm_yes = _normalise_plan_paths(res_yes, p_yes)
    norm_no = _normalise_plan_paths(res_no, p_no)
    norm_ab = _normalise_plan_paths(res_ab, p_ab)

    # Plain --yes must equal --no-ablate for EVERY engine (including Strata)
    assert norm_yes == norm_no
    assert norm_ab != norm_no

    no_dl_text = json.dumps(norm_no["downloads"])
    assert "Abliteration-LoRA" not in no_dl_text
    assert "Uncensored" not in no_dl_text
    assert "abliteration" not in no_dl_text.lower()

    no_args = set(norm_no["serve"]["args"])
    for flag in ("--uncensor", "--ablate", "--lora", "--lora-scaled", "--lora-init-without-apply", "steering_scale=1.0"):
        assert flag not in no_args
    assert "NemoChonk-Nano-95B-A7B-Abliter8-2.18bpw.strata" not in json.dumps(norm_no["serve"])

    if engine == "strata":
        assert str("<PREFIX>/models/strata-pack/NemoChonk-Nano-95B-A7B-Aligned-2.18bpw.strata") in norm_no["serve"]["args"]
        assert "--lora" not in json.dumps(norm_no["post_download_cmds"])
        assert len(norm_no["checksum_dirs"]) == 1
        assert norm_no["warnings"] == []
        assert str("<PREFIX>/models/strata-pack/NemoChonk-Nano-95B-A7B-Abliter8-2.18bpw.strata") in norm_ab["serve"]["args"]
        assert "--lora" in json.dumps(norm_ab["post_download_cmds"])
        assert any("Abliteration-LoRA" in d["repo_id"] for d in norm_ab["downloads"])
        assert len(norm_ab["checksum_dirs"]) == 2


@pytest.mark.parametrize("engine", sorted(ENGINE_BUILDERS))
@pytest.mark.parametrize("ablate", [False, True])
def test_all_engines_enforce_download_checksums(engine: str, ablate: bool, tmp_path: Path) -> None:
    cat = load_catalog()
    plan = ENGINE_BUILDERS[engine](
        hw=_hw_for_engine(engine),
        catalog=cat,
        prefix=tmp_path,
        ablate=ablate,
        vision=True,
    )
    for dl in plan.downloads:
        assert re.fullmatch(r"[0-9a-f]{40}", dl.revision), f"{engine}: unpinned revision {dl.revision!r}"
        literal_patterns = [p for p in dl.allow_patterns if "*" not in p and "?" not in p]
        covers_literals = bool(literal_patterns) and all(
            dl.file_sha256 and pat in dl.file_sha256 for pat in literal_patterns
        )
        assert dl.verify_sha256sums or covers_literals, (
            f"{engine}: download {dl.repo_id} lacks SHA256SUMS or complete file_sha256 verification"
        )


def test_execute_downloads_rejects_missing_sha256sums_and_corrupt_weights(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from eurokitty.weights import WeightDownload

    # Missing SHA256SUMS must fail instead of silently passing
    d_miss = tmp_path / "missing_sums"
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: Path(kw["local_dir"]).mkdir(parents=True, exist_ok=True))
    with pytest.raises(FileNotFoundError, match="Missing SHA256SUMS"):
        execute_downloads([WeightDownload(repo_id="x/y", revision="a" * 40, local_dir=str(d_miss), verify_sha256sums=True)])

    cat = load_catalog()
    for engine_name, corrupt_rel in [
        ("faf", "Mistral-NanoChonk-95B-A7B-GSQ-RCO-d5.faf"),
        ("llamacpp", "Mistral-NanoChonk-95B-A7B-GSQ-RCO-mix-d200.gguf"),
        ("crucible", "consolidated-00001-of-00004.safetensors"),
    ]:
        pdir = tmp_path / engine_name
        plan = ENGINE_BUILDERS[engine_name](
            hw=_hw_for_engine(engine_name),
            catalog=cat,
            prefix=pdir,
            ablate=False,
            vision=True,
        )

        def fake_dl(*, repo_id, revision, local_dir, allow_patterns):
            root = Path(local_dir)
            for pat in allow_patterns or []:
                if "*" in pat:
                    continue
                fp = root / pat
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_bytes(b"corrupt-bytes")

        monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_dl)
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            execute_downloads([plan.downloads[0]])


def test_pack_exl3_makes_lora_optional(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Provide lightweight compression.zstd stub when running under Python < 3.14
    fake_comp = types.ModuleType("compression")
    fake_zstd = types.ModuleType("compression.zstd")
    fake_zstd.compress = zlib.compress
    fake_comp.zstd = fake_zstd
    monkeypatch.setitem(sys.modules, "compression", fake_comp)
    monkeypatch.setitem(sys.modules, "compression.zstd", fake_zstd)

    mod = importlib.import_module("eurokitty.patches.strata.pack_exl3")
    importlib.reload(mod)
    assert mod.OUT_ALIGNED == "NemoChonk-Nano-95B-A7B-Aligned-2.18bpw.strata"
    assert mod.REV == load_catalog()["huggingface_repos"]["exl3_2.18bpw"]["revision"]

    # Confirm --lora is optional at CLI parser level (missing --model fails, missing --lora is accepted)
    monkeypatch.setattr(sys, "argv", ["pack_exl3.py", "--model", str(tmp_path), "--out", str(tmp_path)])
    with pytest.raises(FileNotFoundError):
        mod.main()


def test_faf_config_only_vision_and_ablate(tmp_path: Path) -> None:
    cat = load_catalog()
    hw = _hw_for_engine("faf")

    plan_on = ENGINE_BUILDERS["faf"](hw=hw, catalog=cat, prefix=tmp_path / "on", ablate=True, vision=True)
    conf_on = next(iter(plan_on.serve.config_files.values()))
    assert "vision = on\n" in conf_on
    assert "uncensor = on\n" in conf_on
    assert "--vision" not in plan_on.serve.args
    assert "--uncensor" not in plan_on.serve.args

    plan_off = ENGINE_BUILDERS["faf"](hw=hw, catalog=cat, prefix=tmp_path / "off", ablate=False, vision=False)
    conf_off = next(iter(plan_off.serve.config_files.values()))
    assert "vision = off\n" in conf_off
    assert "uncensor = on" not in conf_off
    assert "--vision" not in plan_off.serve.args
    assert "--uncensor" not in plan_off.serve.args


def test_basalt_prebuilt_release_arch_tar_uv_sync_and_unified_fitq2(tmp_path: Path) -> None:
    cat = load_catalog()
    eng = cat["engines"]["basalt"]
    rel = eng["pinned_release"]
    commit = eng["pinned_commit"]

    # Bug 1: arch mapping x86_64/amd64 -> linux-x64, aarch64/arm64 -> linux-arm64
    for raw_arch, plat_key in [
        ("x86_64", "linux-x64"),
        ("amd64", "linux-x64"),
        ("aarch64", "linux-arm64"),
        ("arm64", "linux-arm64"),
    ]:
        hw = HardwareProfile(
            os_name="Linux",
            arch=raw_arch,
            ram_gib=64.0,
            free_disk_gib=400.0,
            nvidia_gpus=[NvidiaGpu(name="NVIDIA GeForce RTX 5070 Ti", vram_mib=16303, compute_cap="12.0")],
        )
        exl3_plan = ENGINE_BUILDERS["basalt"](hw=hw, catalog=cat, prefix=tmp_path / raw_arch, quant="2.18bpw")
        fitq2_plan = ENGINE_BUILDERS["basalt"](hw=hw, catalog=cat, prefix=tmp_path / raw_arch, quant="fitq2-3.15bpw")
        fitq2_19_plan = ENGINE_BUILDERS["basalt"](hw=hw, catalog=cat, prefix=tmp_path / raw_arch, quant="fitq2-1.9bpw")

        # Bug 4: identical prebuilt-first install path for BOTH EXL3 and FITQ 2.0
        assert exl3_plan.engine_install_cmds == fitq2_plan.engine_install_cmds
        assert exl3_plan.engine_install_cmds == fitq2_19_plan.engine_install_cmds

        cmd = exl3_plan.engine_install_cmds[0].cmd[-1]
        asset = eng["release_assets"][plat_key]
        assert f"/releases/download/{rel}/{asset['filename']}" in cmd
        assert "releases/latest" not in cmd
        assert "linux-x86_64" not in cmd and "linux-aarch64" not in cmd
        # Bug 2: SHA-256 verification + --strip-components=1 + bin/basalt check
        assert f"{asset['sha256']}  " in cmd
        assert "sha256sum -c -" in cmd
        assert "--strip-components=1" in cmd
        assert f"test -x {tmp_path / raw_arch / 'engines' / 'basalt' / 'bin' / 'basalt'}" in cmd
        # Bug 3: uv sync inside eng_dir after unpacking
        assert f"(cd {tmp_path / raw_arch / 'engines' / 'basalt'} && uv sync)" in cmd
        # Source fallback stays pinned to release commit
        assert f"checkout --detach {commit}" in cmd


def test_basalt_resolves_latest_github_release_and_falls_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Forked engines with release_strategy='latest' resolve the newest GitHub release + SHA256SUMS and fall back on error."""
    import json
    import urllib.error
    import eurokitty.engines.base as eng_base

    cat = load_catalog()
    hw_win = HardwareProfile(
        os_name="Windows",
        arch="AMD64",
        ram_gib=64.0,
        free_disk_gib=400.0,
        nvidia_gpus=[NvidiaGpu(name="NVIDIA GeForce RTX 5070 Ti", vram_mib=16303, compute_cap="12.0")],
    )
    fake_sha = "a" * 64
    fake_release = {
        "tag_name": "v0.10.0-abliter8.9",
        "assets": [
            {
                "name": "basalt-v0.10.0-abliter8.9-windows-x64.zip",
                "browser_download_url": "https://github.com/abliter8-ai/basalt/releases/download/v0.10.0-abliter8.9/basalt-v0.10.0-abliter8.9-windows-x64.zip",
            },
            {
                "name": "SHA256SUMS",
                "browser_download_url": "https://github.com/abliter8-ai/basalt/releases/download/v0.10.0-abliter8.9/SHA256SUMS",
            },
        ],
    }

    def fake_get(url: str, *, accept: str, timeout: float) -> bytes:
        if url.endswith("/releases/latest"):
            return json.dumps(fake_release).encode("utf-8")
        if url.endswith("/SHA256SUMS"):
            return f"{fake_sha}  basalt-v0.10.0-abliter8.9-windows-x64.zip\n".encode("utf-8")
        raise AssertionError(f"unexpected url: {url}")

    monkeypatch.delenv("EUROKITTY_PINNED_RELEASES", raising=False)
    monkeypatch.delenv("EUROKITTY_OFFLINE", raising=False)
    monkeypatch.setattr(eng_base, "_github_get_bytes", fake_get)

    live_plan = ENGINE_BUILDERS["basalt"](hw=hw_win, catalog=cat, prefix=tmp_path / "live", quant="2.18bpw")
    live_cmd = live_plan.engine_install_cmds[0].cmd[-1]
    assert "v0.10.0-abliter8.9/basalt-v0.10.0-abliter8.9-windows-x64.zip" in live_cmd
    assert f"{fake_sha}  " in live_cmd
    assert "checkout --detach v0.10.0-abliter8.9" in live_cmd
    assert "github-latest" in live_plan.engine_install_cmds[0].description

    # Network failure cleanly falls back to the pinned v0.10.0-abliter8.3 asset and SHA-256
    def fail_get(url: str, *, accept: str, timeout: float) -> bytes:
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(eng_base, "_github_get_bytes", fail_get)
    fb_plan = ENGINE_BUILDERS["basalt"](hw=hw_win, catalog=cat, prefix=tmp_path / "fb", quant="2.18bpw")
    fb_cmd = fb_plan.engine_install_cmds[0].cmd[-1]
    eng = cat["engines"]["basalt"]
    assert f"{eng['pinned_release']}/{eng['release_assets']['windows-x64']['filename']}" in fb_cmd
    assert f"{eng['release_assets']['windows-x64']['sha256']}  " in fb_cmd
    assert f"checkout --detach {eng['pinned_commit']}" in fb_cmd
    assert "catalog-fallback" in fb_plan.engine_install_cmds[0].description



