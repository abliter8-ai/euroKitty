"""Unit tests for BreadChonk v3.0 CLI, projection mapping, baker guards, and engine integration."""

from __future__ import annotations

import json
from pathlib import Path

import huggingface_hub
import pytest

from eurokitty.breadchonk import (
    BREADCHONK_SUFFIXES,
    DEFAULT_HYBRID_PATTERN,
    EXPECTED_PROJECTIONS,
    MERGED_FILENAME,
    bake_breadchonk,
    build_projection_map,
    download_breadchonk_lora,
    get_breadchonk_info,
)
from eurokitty.catalog import load_catalog
from eurokitty.cli import main as cli_main
from eurokitty.detect import AmdGpu, HardwareProfile, NvidiaGpu
from eurokitty.engines import ENGINE_BUILDERS


def _make_fake_checkpoint(root: Path, *, layout: str = "fitq2", baked: bool = False) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    mapping = build_projection_map(DEFAULT_HYBRID_PATTERN)
    weight_map: dict[str, str] = {"model.language_model.embed_tokens.weight": "model-00001-of-00002.safetensors"}
    for idx, hf_stem in enumerate(mapping.values()):
        shard = "model-00001-of-00002.safetensors" if idx < 44 else "model-00002-of-00002.safetensors"
        if layout == "bf16":
            weight_map[f"{hf_stem}.weight"] = shard
        else:
            for suf in BREADCHONK_SUFFIXES:
                weight_map[f"{hf_stem}.{suf}"] = shard

    (root / "config.json").write_text(
        json.dumps({"text_config": {"hybrid_layer_pattern": DEFAULT_HYBRID_PATTERN}}),
        encoding="utf-8",
    )
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 1024}, "weight_map": weight_map}),
        encoding="utf-8",
    )
    if layout == "fitq2":
        qcfg: dict[str, object] = {"quant_method": "fitq2", "tensor_storage": {}}
        if baked:
            qcfg["breadchonk_merged_bf16_projections"] = EXPECTED_PROJECTIONS
        (root / "quantization_config.json").write_text(json.dumps(qcfg), encoding="utf-8")
    if baked:
        (root / MERGED_FILENAME).write_bytes(b"already-baked")
    return root


def test_projection_map_exact_88_targets() -> None:
    mapping = build_projection_map(DEFAULT_HYBRID_PATTERN)
    assert len(mapping) == EXPECTED_PROJECTIONS == 88
    assert len(set(mapping.values())) == 88
    attn_keys = [k for k in mapping if ".attention.w" in k]
    shared_keys = [k for k in mapping if ".shared_experts.w" in k]
    assert len(attn_keys) == 32
    assert len(shared_keys) == 56
    assert mapping["layers.5.attention.wq"] == "model.language_model.layers.3.mixer.q_proj"
    assert mapping["layers.5.shared_experts.w1"] == "model.language_model.layers.3.ffn.shared_w1"

    with pytest.raises(ValueError, match="Expected adjacent mixer"):
        build_projection_map("M-E")
    with pytest.raises(ValueError, match="Unexpected NemoChonk layout"):
        build_projection_map("ME*E")


def test_breadchonk_cli_info_and_download(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cat = load_catalog()
    info = get_breadchonk_info(cat)
    assert info["adapter_repo_id"] == "chleba/breadchonk-nano-95b-lora"
    assert info["target_projections"] == 88
    assert info["rank"] == 32 and info["alpha"] == 64 and info["use_rslora"] is True

    assert cli_main(["--no-banner", "breadchonk", "info", "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["adapter_revision"] == cat["huggingface_repos"]["breadchonk_lora"]["revision"]
    assert len(parsed["prebaked_checkpoints"]) == 2

    assert cli_main(["--no-banner", "breadchonk", "info"]) == 0
    assert "BreadChonk v3.0" in capsys.readouterr().out

    dest = tmp_path / "bc-lora"
    assert cli_main(["--no-banner", "breadchonk", "download", "--dest", str(dest), "--dry-run", "--json"]) == 0
    dl_res = json.loads(capsys.readouterr().out)
    assert dl_res["dry_run"] is True
    assert "chleba/breadchonk-nano-95b-lora" in dl_res["actions"][0]

    # Verify SHA-256 mismatch is caught during real download
    def fake_dl(*, repo_id, revision, local_dir, allow_patterns):
        d = Path(local_dir)
        for pat in allow_patterns or []:
            (d / pat).write_bytes(b"bad-bytes")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_dl)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        download_breadchonk_lora(cat, dest, dry_run=False)


def test_breadchonk_bake_dry_run_and_guards(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cat = load_catalog()
    fitq2_dir = _make_fake_checkpoint(tmp_path / "src-fitq2", layout="fitq2")
    bf16_dir = _make_fake_checkpoint(tmp_path / "src-bf16", layout="bf16")
    baked_dir = _make_fake_checkpoint(tmp_path / "src-baked", layout="fitq2", baked=True)
    out_dir = tmp_path / "out-baked"

    # Reject in-place overwrite
    with pytest.raises(ValueError, match="separate directory"):
        bake_breadchonk(model_dir=fitq2_dir, out_dir=fitq2_dir, catalog=cat, from_published_merged=True, dry_run=True)

    # Reject double-baking unless --force
    with pytest.raises(ValueError, match="Refusing to double-bake"):
        bake_breadchonk(model_dir=baked_dir, out_dir=out_dir, catalog=cat, from_published_merged=True, dry_run=True)

    # Quantized checkpoint requires --base-dir, --merged-bf16, or --from-published-merged
    with pytest.raises(ValueError, match="quantized"):
        bake_breadchonk(model_dir=fitq2_dir, out_dir=out_dir, catalog=cat, dry_run=True)

    # FITQ2 dry-run via CLI using --from-published-merged
    assert (
        cli_main(
            [
                "--no-banner",
                "breadchonk",
                "bake",
                "--model",
                str(fitq2_dir),
                "--out",
                str(out_dir),
                "--from-published-merged",
                "--dry-run",
                "--json",
            ]
        )
        == 0
    )
    res = json.loads(capsys.readouterr().out)
    assert res["source_layout"] == "fitq2"
    assert res["projections_replaced"] == 88
    assert res["tensors_stripped"] == 88 * 5
    assert "Mistral5-Nemochonk-Nano-FITQ2-3.15bpw-loaf" in res["downloads"][0]

    # BF16 dry-run needs no --base-dir
    bf16_res = bake_breadchonk(model_dir=bf16_dir, out_dir=tmp_path / "out-bf16", catalog=cat, dry_run=True)
    assert bf16_res["source_layout"] == "bf16"
    assert bf16_res["tensors_stripped"] == 88
    assert "chleba/breadchonk-nano-95b-lora" in bf16_res["downloads"][0]


def test_engine_breadchonk_support_and_guards(tmp_path: Path) -> None:
    cat = load_catalog()
    hw_halo = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        ram_gib=128.0,
        free_disk_gib=400.0,
        amd_gpus=[AmdGpu(name="Radeon 8060S", arch="gfx1151", vram_mib=65536, is_apu=True)],
    )
    hw_radeon = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        ram_gib=64.0,
        free_disk_gib=400.0,
        amd_gpus=[AmdGpu(name="Radeon RX 7900 XTX", arch="gfx1100", vram_mib=24576, is_apu=False)],
    )
    hw_workstation = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        ram_gib=128.0,
        free_disk_gib=400.0,
        nvidia_gpus=[NvidiaGpu(name="NVIDIA RTX PRO 6000", vram_mib=97887, compute_cap="12.0")],
    )
    hw_spark = HardwareProfile(
        os_name="Linux",
        arch="aarch64",
        ram_gib=128.0,
        free_disk_gib=400.0,
        nvidia_gpus=[NvidiaGpu(name="NVIDIA GB10", vram_mib=131072, compute_cap="12.1")],
    )

    # Supported runtime paths: Strata FITQ2, Gufo, TensorFold
    p_strata = ENGINE_BUILDERS["strata"](
        hw=hw_radeon, catalog=cat, prefix=tmp_path / "st", quant="fitq2-3.15bpw", breadchonk=True
    )
    assert "--breadchonk" in p_strata.serve.args
    assert any(d.repo_id == "chleba/breadchonk-nano-95b-lora" for d in p_strata.downloads)

    p_gufo = ENGINE_BUILDERS["gufo"](hw=hw_halo, catalog=cat, prefix=tmp_path / "gf", breadchonk=True)
    assert "--lora" in p_gufo.serve.args
    assert any(d.repo_id == "chleba/breadchonk-nano-95b-lora" for d in p_gufo.downloads)
    with pytest.raises(ValueError, match="single --lora"):
        ENGINE_BUILDERS["gufo"](hw=hw_halo, catalog=cat, prefix=tmp_path / "gf2", ablate=True, breadchonk=True)

    p_tf = ENGINE_BUILDERS["tensorfold"](
        hw=hw_workstation, catalog=cat, prefix=tmp_path / "tf", quant="1.94bpw", breadchonk=True
    )
    assert "tensorfold-nemochonk-lora.patch" in p_tf.engine_install_cmds[0].cmd[-1]
    assert any(d.repo_id == "chleba/breadchonk-nano-95b-lora" for d in p_tf.downloads)
    with pytest.raises(ValueError, match="single PEFT LoRA"):
        ENGINE_BUILDERS["tensorfold"](
            hw=hw_workstation, catalog=cat, prefix=tmp_path / "tf2", ablate=True, breadchonk=True
        )

    # Fail-closed engines + double-apply guard on -loaf
    for eng_name, hw_obj, q in [
        ("faf", hw_halo, "speedy_ht4"),
        ("crucible", hw_halo, "c4"),
        ("radiance", hw_halo, "iq8r"),
        ("basalt", hw_workstation, "3.16bpw"),
        ("llamacpp", hw_workstation, "mix-d200"),
        ("hyperflare", hw_spark, "3.16bpw"),
        ("hyperflare", hw_spark, "fitq2-3.15bpw-loaf"),
    ]:
        with pytest.raises(ValueError):
            ENGINE_BUILDERS[eng_name](
                hw=hw_obj, catalog=cat, prefix=tmp_path / f"err-{eng_name}-{q}", quant=q, breadchonk=True
            )
