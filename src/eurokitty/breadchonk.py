"""BreadChonk v3.0 rsLoRA inspector, downloader, and standalone checkpoint baker."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
from typing import Any

from eurokitty.weights import WeightDownload, execute_downloads, sha256_file

BREADCHONK_SUFFIXES = ("trellis", "suh", "svh", "fitq", "fitq_srow")
EXL3_SUFFIXES = ("trellis", "suh", "svh")
MERGED_FILENAME = "breadchonk-merged-bf16.safetensors"
EXPECTED_PROJECTIONS = 88
EXPECTED_AFFECTED_PARAMS = 918_552_576
DEFAULT_HYBRID_PATTERN = (
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)
COPY_METADATA_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "tekken.json",
    "special_tokens_map.json",
    "preprocessor_config.json",
    "processor_config.json",
    "configuration_nemochonk.py",
    "modeling_nemochonk.py",
    "LICENSE.md",
)


def breadchonk_download_spec(catalog: dict[str, Any], dest_dir: Path) -> WeightDownload:
    """Return the pinned, SHA-256-verified WeightDownload for BreadChonk v3.0 rsLoRA."""
    repo = catalog["huggingface_repos"]["breadchonk_lora"]
    return WeightDownload(
        repo_id=repo["repo_id"],
        revision=repo["revision"],
        local_dir=str(dest_dir),
        allow_patterns=("adapter_config.json", "adapter_model.safetensors"),
        file_sha256={
            "adapter_config.json": repo["adapter_config_sha256"],
            "adapter_model.safetensors": repo["adapter_sha256"],
        },
        description="BreadChonk v3.0 rsLoRA adapter (rank 32, alpha 64, 88 Shard-1 BF16 targets)",
    )


def merged_bf16_download_spec(catalog: dict[str, Any], dest_dir: Path) -> WeightDownload:
    """Return the pinned WeightDownload for the pre-merged 1.84 GB BreadChonk BF16 shard."""
    loaf = catalog["huggingface_repos"]["fitq2_3.15bpw_loaf"]
    return WeightDownload(
        repo_id=loaf["repo_id"],
        revision=loaf["revision"],
        local_dir=str(dest_dir),
        allow_patterns=(MERGED_FILENAME,),
        file_sha256={MERGED_FILENAME: loaf["breadchonk_merged_sha256"]},
        description="Pre-merged BreadChonk 88-projection BF16 shard (1.84 GB)",
    )


def get_breadchonk_info(catalog: dict[str, Any]) -> dict[str, Any]:
    """Return structured metadata describing BreadChonk v3.0 compatibility and checkpoints."""
    lora = catalog["huggingface_repos"]["breadchonk_lora"]
    loaf_315 = catalog["huggingface_repos"]["fitq2_3.15bpw_loaf"]
    loaf_19 = catalog["huggingface_repos"]["fitq2_1.9bpw_loaf"]
    return {
        "name": "BreadChonk v3.0",
        "adapter_repo_id": lora["repo_id"],
        "adapter_revision": lora["revision"],
        "adapter_sha256": lora["adapter_sha256"],
        "adapter_config_sha256": lora["adapter_config_sha256"],
        "rank": 32,
        "alpha": 64,
        "use_rslora": True,
        "scale": round(64.0 / math.sqrt(32.0), 6),
        "target_projections": EXPECTED_PROJECTIONS,
        "affected_parameters": EXPECTED_AFFECTED_PARAMS,
        "targets_summary": "32 Global DSA Sparse MQA (q/k/v/o across 8 global layers) + 56 Shared Experts (w1/w2 across 28 MoE layers)",
        "runtime_engines": [
            {
                "engine": "strata",
                "quants": ["fitq2-1.9bpw", "fitq2-3.15bpw"],
                "flag": "--breadchonk",
                "mode": "Native rsLoRA runtime attachment (88/88 projections)",
            },
            {
                "engine": "gufo",
                "quants": ["3.16bpw", "3.02bpw", "2.18bpw"],
                "flag": "--breadchonk",
                "mode": "PEFT --lora runtime attachment (mutually exclusive with --ablate)",
            },
            {
                "engine": "tensorfold",
                "quants": ["3.16bpw", "3.02bpw", "2.18bpw", "1.94bpw", "1.87bpw"],
                "flag": "--breadchonk",
                "mode": "Zero-copy PEFT LoRA index view (mutually exclusive with --ablate)",
            },
        ],
        "prebaked_checkpoints": [
            {
                "quant": "fitq2-3.15bpw-loaf",
                "repo_id": loaf_315["repo_id"],
                "revision": loaf_315["revision"],
                "merged_shard": MERGED_FILENAME,
                "merged_shard_sha256": loaf_315["breadchonk_merged_sha256"],
                "engines": ["hyperflare"],
            },
            {
                "quant": "fitq2-1.9bpw-loaf",
                "repo_id": loaf_19["repo_id"],
                "revision": loaf_19["revision"],
                "merged_shard": MERGED_FILENAME,
                "merged_shard_sha256": loaf_19["breadchonk_merged_sha256"],
                "engines": ["hyperflare"],
            },
        ],
        "bake_command": "eurokitty breadchonk bake --model <checkpoint-dir> --out <output-dir>",
    }


def download_breadchonk_lora(
    catalog: dict[str, Any],
    dest_dir: Path,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Download and SHA-256-verify BreadChonk v3.0 rsLoRA weights into `dest_dir`."""
    dl = breadchonk_download_spec(catalog, dest_dir)
    actions = execute_downloads([dl], dry_run=dry_run)
    return {
        "dry_run": dry_run,
        "repo_id": dl.repo_id,
        "revision": dl.revision,
        "dest_dir": str(dest_dir),
        "adapter_path": str(dest_dir / "adapter_model.safetensors"),
        "config_path": str(dest_dir / "adapter_config.json"),
        "actions": actions,
    }


def build_projection_map(hybrid_layer_pattern: str | list[str]) -> dict[str, str]:
    """Map the 88 BreadChonk Mistral-style LoRA keys to HF NemoChonk projection stems."""
    tokens = list(hybrid_layer_pattern)

    index = -1
    mapping: dict[str, str] = {}
    for step, raw_code in enumerate(tokens):
        code = raw_code.strip()
        if code in ("M", "*"):
            index += 1
        stem = f"model.language_model.layers.{index}"
        if code == "*":
            for proj in "qkvo":
                mapping[f"layers.{step}.attention.w{proj}"] = f"{stem}.mixer.{proj}_proj"
        elif code == "E":
            if step == 0 or tokens[step - 1].strip() not in ("M", "*"):
                raise ValueError(f"Expected adjacent mixer before MoE layer at step {step}")
            for proj in "12":
                mapping[f"layers.{step - 1}.shared_experts.w{proj}"] = f"{stem}.ffn.shared_w{proj}"

    if index != 39 or len(mapping) != EXPECTED_PROJECTIONS or len(set(mapping.values())) != EXPECTED_PROJECTIONS:
        raise ValueError(
            f"Unexpected NemoChonk layout: resolved {index + 1} layers and {len(mapping)} projections "
            f"(expected 40 layers and {EXPECTED_PROJECTIONS} unique projections)"
        )
    return mapping


def _detect_checkpoint_state(model_dir: Path) -> dict[str, Any]:
    idx_path = model_dir / "model.safetensors.index.json"
    if not idx_path.is_file():
        raise FileNotFoundError(
            f"Missing model.safetensors.index.json in {model_dir}. "
            "BreadChonk baking requires a sharded HF/FITQ2/EXL3 safetensors directory."
        )
    index_data = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = dict(index_data.get("weight_map", {}))

    qcfg_path = model_dir / "quantization_config.json"
    qcfg = json.loads(qcfg_path.read_text(encoding="utf-8")) if qcfg_path.is_file() else None

    already_baked = bool(
        (model_dir / MERGED_FILENAME).exists()
        or MERGED_FILENAME in weight_map.values()
        or (isinstance(qcfg, dict) and qcfg.get("breadchonk_merged_bf16_projections"))
    )

    cfg_path = model_dir / "config.json"
    pattern: str | list[str] = DEFAULT_HYBRID_PATTERN
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        pattern = cfg.get("text_config", {}).get("hybrid_layer_pattern") or cfg.get("hybrid_layer_pattern") or pattern
    mapping = build_projection_map(pattern)

    bf16_present = sum(1 for hf_stem in mapping.values() if f"{hf_stem}.weight" in weight_map)
    fitq2_present = sum(
        1 for hf_stem in mapping.values() if all(f"{hf_stem}.{suf}" in weight_map for suf in BREADCHONK_SUFFIXES)
    )
    exl3_present = sum(
        1 for hf_stem in mapping.values() if all(f"{hf_stem}.{suf}" in weight_map for suf in EXL3_SUFFIXES)
    )

    if bf16_present == EXPECTED_PROJECTIONS:
        layout = "bf16"
        strip_suffixes: tuple[str, ...] = ("weight",)
    elif fitq2_present == EXPECTED_PROJECTIONS:
        layout = "fitq2"
        strip_suffixes = BREADCHONK_SUFFIXES
    elif exl3_present == EXPECTED_PROJECTIONS:
        layout = "exl3"
        strip_suffixes = EXL3_SUFFIXES
    else:
        raise ValueError(
            f"Unsupported target layout in {model_dir}: found {bf16_present} BF16, "
            f"{fitq2_present} FITQ2, and {exl3_present} EXL3 target projections (need {EXPECTED_PROJECTIONS})."
        )

    return {
        "layout": layout,
        "strip_suffixes": strip_suffixes,
        "already_baked": already_baked,
        "mapping": mapping,
        "index_data": index_data,
        "weight_map": weight_map,
        "qcfg": qcfg,
    }


def _resolve_base_shard_map(base_dir: Path) -> dict[str, Path]:
    for idx_name in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
        idx_path = base_dir / idx_name
        if idx_path.is_file():
            wm = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
            return {k: base_dir / v for k, v in wm.items()}
    raise FileNotFoundError(
        f"Missing model.safetensors.index.json or consolidated.safetensors.index.json in --base-dir {base_dir}"
    )


def _import_bake_deps() -> tuple[Any, Any, Any, Any]:
    try:
        from safetensors import safe_open
        from safetensors.torch import load_file, save_file
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Local BreadChonk baking requires optional dependencies 'torch' and 'safetensors'. "
            "Install them with `pip install 'euroKitty[breadchonk]'` or run via "
            "`uv run --with torch --with safetensors eurokitty breadchonk bake ...`."
        ) from exc
    return torch, safe_open, load_file, save_file


def _compute_merged_bf16_tensors(
    *,
    adapter_dir: Path,
    base_dir: Path,
    mapping: dict[str, str],
    expected_adapter_sha256: str | None = None,
) -> dict[str, Any]:
    torch, safe_open, _, _ = _import_bake_deps()
    adapter_path = adapter_dir / "adapter_model.safetensors"
    cfg_path = adapter_dir / "adapter_config.json"
    if not adapter_path.is_file() or not cfg_path.is_file():
        raise FileNotFoundError(
            f"Missing BreadChonk adapter files in {adapter_dir}. Run `eurokitty breadchonk download` first."
        )
    if expected_adapter_sha256:
        actual = sha256_file(adapter_path)
        if actual != expected_adapter_sha256.lower():
            raise ValueError(f"SHA-256 mismatch for {adapter_path}: expected {expected_adapter_sha256}, got {actual}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if (
        cfg.get("peft_type") != "LORA"
        or not cfg.get("use_rslora")
        or cfg.get("use_dora")
        or cfg.get("fan_in_fan_out")
        or cfg.get("bias") != "none"
    ):
        raise ValueError(f"Unexpected BreadChonk adapter_config.json settings in {cfg_path}")
    if set(mapping.keys()) != set(cfg.get("rank_pattern", {}).keys()) or set(mapping.keys()) != set(
        cfg.get("alpha_pattern", {}).keys()
    ):
        raise ValueError("BreadChonk adapter target keys do not match expected 88 NemoChonk projections.")

    base_map = _resolve_base_shard_map(base_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("highest")

    # Group base reads by shard so each file is opened once
    shard_reads: dict[Path, list[tuple[str, str, str]]] = {}
    for mistral_key, hf_stem in mapping.items():
        hf_key = f"{hf_stem}.weight"
        raw_key = f"{mistral_key}.weight"
        if hf_key in base_map:
            shard_reads.setdefault(base_map[hf_key], []).append((mistral_key, hf_stem, hf_key))
        elif raw_key in base_map:
            shard_reads.setdefault(base_map[raw_key], []).append((mistral_key, hf_stem, raw_key))
        else:
            raise KeyError(f"Missing base BF16 tensor for {hf_key} (or {raw_key}) in {base_dir}")

    merged: dict[str, Any] = {}
    total_params = 0
    with torch.inference_mode(), safe_open(str(adapter_path), framework="pt") as lora:
        if len(lora.keys()) != EXPECTED_PROJECTIONS * 2:
            raise ValueError(f"Expected {EXPECTED_PROJECTIONS * 2} LoRA tensors, got {len(lora.keys())}")
        for shard_path, entries in shard_reads.items():
            with safe_open(str(shard_path), framework="pt") as base:
                for mistral_key, hf_stem, base_key in entries:
                    r = int(cfg["rank_pattern"][mistral_key])
                    alpha = float(cfg["alpha_pattern"][mistral_key])
                    a = lora.get_tensor(f"base_model.model.{mistral_key}.lora_A.weight").to(device=device, dtype=torch.float32)
                    b = lora.get_tensor(f"base_model.model.{mistral_key}.lora_B.weight").to(device=device, dtype=torch.float32)
                    x = base.get_tensor(base_key).to(device=device)
                    if r != a.shape[0] or r != b.shape[1] or x.dtype != torch.bfloat16 or tuple(x.shape) != (b.shape[0], a.shape[1]):
                        raise ValueError(f"Geometry or dtype mismatch for {mistral_key}: base={tuple(x.shape)} {x.dtype}")
                    z = (x.float() + (b @ a) * (alpha / math.sqrt(r))).to(torch.bfloat16)
                    if not bool(torch.isfinite(z).all()):
                        raise ValueError(f"Non-finite merged weights produced for {mistral_key}")
                    merged[f"{hf_stem}.weight"] = z.cpu()
                    total_params += int(x.numel())

    if len(merged) != EXPECTED_PROJECTIONS or total_params != EXPECTED_AFFECTED_PARAMS:
        raise ValueError(
            f"Unexpected BreadChonk merge size: {len(merged)} tensors / {total_params} params "
            f"(expected {EXPECTED_PROJECTIONS} / {EXPECTED_AFFECTED_PARAMS})"
        )
    return merged


def bake_breadchonk(
    *,
    model_dir: Path,
    out_dir: Path,
    catalog: dict[str, Any],
    adapter_dir: Path | None = None,
    base_dir: Path | None = None,
    merged_bf16_path: Path | None = None,
    from_published_merged: bool = False,
    dry_run: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Bake BreadChonk v3.0 (88 BF16 projections) into a standalone non-destructive output directory."""
    model_dir = model_dir.expanduser().resolve()
    out_dir = out_dir.expanduser().resolve()
    if model_dir == out_dir:
        raise ValueError("--out must be a separate directory from --model so source weights are never mutated in place.")

    state = _detect_checkpoint_state(model_dir)
    if state["already_baked"] and not force:
        raise ValueError(
            f"{model_dir} already contains BreadChonk merged projections ({MERGED_FILENAME} or quantization_config marker). "
            "Refusing to double-bake; pass --force only if you intentionally want to overwrite."
        )

    layout: str = state["layout"]
    mapping: dict[str, str] = state["mapping"]
    weight_map: dict[str, str] = state["weight_map"]
    strip_suffixes: tuple[str, ...] = state["strip_suffixes"]
    qcfg: dict[str, Any] | None = state["qcfg"]

    if merged_bf16_path is not None and from_published_merged:
        raise ValueError("Pass either --merged-bf16 or --from-published-merged, not both.")

    merge_source: str
    download_actions: list[str] = []
    if merged_bf16_path is not None:
        merge_source = f"pre-merged shard ({merged_bf16_path})"
    elif from_published_merged:
        merge_source = f"verified Hugging Face pre-merged shard ({catalog['huggingface_repos']['fitq2_3.15bpw_loaf']['repo_id']})"
    elif layout == "bf16":
        base_dir = base_dir or model_dir
        merge_source = f"local rsLoRA merge against {base_dir}"
    else:
        if base_dir is None:
            raise ValueError(
                f"Source checkpoint {model_dir} is quantized ({layout}); baking BreadChonk losslessly requires either "
                "--base-dir <bf16-base-checkpoint> (e.g. mistralai/NemoChonk-Nano-95B-A7B-Preview), "
                "--merged-bf16 <breadchonk-merged-bf16.safetensors>, or --from-published-merged."
            )
        merge_source = f"local rsLoRA merge against {base_dir}"

    targets_to_strip: set[str] = set()
    for hf_stem in mapping.values():
        for suf in strip_suffixes:
            targets_to_strip.add(f"{hf_stem}.{suf}")

    affected_shards = sorted({weight_map[k] for k in targets_to_strip if k in weight_map})
    untouched_shards = sorted(set(weight_map.values()) - set(affected_shards))

    plan_summary: dict[str, Any] = {
        "dry_run": dry_run,
        "model_dir": str(model_dir),
        "out_dir": str(out_dir),
        "source_layout": layout,
        "merge_source": merge_source,
        "projections_replaced": EXPECTED_PROJECTIONS,
        "tensors_stripped": len(targets_to_strip),
        "affected_shards": affected_shards,
        "untouched_shards": untouched_shards,
        "merged_shard": MERGED_FILENAME,
        "downloads": download_actions,
    }

    if dry_run:
        if from_published_merged:
            dl = merged_bf16_download_spec(catalog, out_dir)
            plan_summary["downloads"] = execute_downloads([dl], dry_run=True)
        elif merged_bf16_path is None:
            ad = (adapter_dir or (out_dir.parent / "breadchonk-lora")).expanduser()
            plan_summary["downloads"] = execute_downloads([breadchonk_download_spec(catalog, ad)], dry_run=True)
        return plan_summary

    torch, safe_open, load_file, save_file = _import_bake_deps()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Obtain the 88 merged BF16 projections
    merged_out_path = out_dir / MERGED_FILENAME
    merged_tensors: dict[str, Any]
    if from_published_merged:
        dl = merged_bf16_download_spec(catalog, out_dir)
        plan_summary["downloads"] = execute_downloads([dl], dry_run=False)
        merged_tensors = load_file(str(merged_out_path))
    elif merged_bf16_path is not None:
        src_merged = merged_bf16_path.expanduser().resolve()
        if not src_merged.is_file():
            raise FileNotFoundError(f"Missing --merged-bf16 shard: {src_merged}")
        merged_tensors = load_file(str(src_merged))
        shutil.copyfile(src_merged, merged_out_path)
    else:
        ad = (adapter_dir or (out_dir.parent / "breadchonk-lora")).expanduser()
        if not (ad / "adapter_model.safetensors").is_file():
            plan_summary["downloads"] = execute_downloads([breadchonk_download_spec(catalog, ad)], dry_run=False)
        expected_sha = catalog["huggingface_repos"]["breadchonk_lora"]["adapter_sha256"]
        merged_tensors = _compute_merged_bf16_tensors(
            adapter_dir=ad,
            base_dir=base_dir.expanduser().resolve(),  # type: ignore[union-attr]
            mapping=mapping,
            expected_adapter_sha256=expected_sha,
        )
        tmp_merged = merged_out_path.with_suffix(".partial")
        save_file(merged_tensors, str(tmp_merged), metadata={"format": "pt"})
        tmp_merged.replace(merged_out_path)

    expected_keys = {f"{hf_stem}.weight" for hf_stem in mapping.values()}
    if set(merged_tensors.keys()) != expected_keys:
        raise ValueError(
            f"Merged BreadChonk shard keys do not match expected {EXPECTED_PROJECTIONS} HF projection names."
        )

    # 2. Rewrite affected shards (stripping old target keys) and hardlink/copy untouched shards
    updated_map: dict[str, str] = {}
    for shard_name in sorted(set(weight_map.values())):
        shard_targets = {k for k in targets_to_strip if weight_map.get(k) == shard_name}
        src_shard = model_dir / shard_name
        dst_shard = out_dir / shard_name
        with safe_open(str(src_shard), framework="pt") as sd:
            keep_keys = sorted(set(sd.keys()) - shard_targets)
            if shard_targets:
                tmp_out = dst_shard.with_suffix(".partial")
                save_file({k: sd.get_tensor(k) for k in keep_keys}, str(tmp_out), metadata={"format": "pt"})
                tmp_out.replace(dst_shard)
            elif not dst_shard.exists():
                try:
                    os.link(src_shard, dst_shard)
                except OSError:
                    shutil.copyfile(src_shard, dst_shard)
        for k in keep_keys:
            updated_map[k] = shard_name

    for k in expected_keys:
        updated_map[k] = MERGED_FILENAME

    # 3. Copy tokenizer / config / license metadata files
    for fname in COPY_METADATA_FILES:
        src_file = model_dir / fname
        if src_file.is_file():
            shutil.copyfile(src_file, out_dir / fname)

    # 4. Update quantization_config.json when present (FITQ2/EXL3)
    if isinstance(qcfg, dict):
        qcfg_out = json.loads(json.dumps(qcfg))
        tensor_storage = qcfg_out.get("tensor_storage")
        if isinstance(tensor_storage, dict):
            for k, tensor in merged_tensors.items():
                stem = k.removesuffix(".weight")
                tensor_storage[stem] = {
                    "stored_tensors": {
                        k: {
                            "n_bytes": int(tensor.numel() * tensor.element_size()),
                            "shape": list(tensor.shape),
                            "dtype": str(tensor.dtype),
                        }
                    }
                }
        qcfg_out["breadchonk_merged_bf16_projections"] = EXPECTED_PROJECTIONS
        qcfg_out["breadchonk_source_layout"] = layout
        (out_dir / "quantization_config.json").write_text(json.dumps(qcfg_out, indent=2) + "\n", encoding="utf-8")

    # 5. Write updated model.safetensors.index.json
    total_bytes = sum((out_dir / fname).stat().st_size for fname in set(updated_map.values()))
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": updated_map}, indent=2) + "\n",
        encoding="utf-8",
    )

    plan_summary["total_shard_bytes"] = total_bytes
    plan_summary["total_tensors"] = len(updated_map)
    plan_summary["merged_shard_sha256"] = sha256_file(merged_out_path)
    return plan_summary
