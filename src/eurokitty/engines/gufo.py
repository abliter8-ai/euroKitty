"""Install and launch planner for Gufo (`nemochonk_exl3` extension) on AMD Ryzen AI / Strix Halo."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from eurokitty.breadchonk import breadchonk_download_spec
from eurokitty.detect import HardwareProfile
from eurokitty.engines.base import BuildCommand, InstallPlan, ServeSpec
from eurokitty.weights import WeightDownload


def build_gufo_plan(
    *,
    hw: HardwareProfile,
    catalog: dict[str, Any],
    prefix: Path,
    quant: str | None = None,
    vision: bool = True,
    drafter: str | None = None,
    ablate: bool = False,
    breadchonk: bool = False,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> InstallPlan:
    """Build an install and serve plan for Gufo with the `nemochonk_exl3` extension."""
    eng = catalog["engines"]["gufo"]
    if quant is None:
        chosen_quant = "2.18bpw" if hw.ram_gib < 56.0 else eng["default_quant"]
    else:
        chosen_quant = quant
    if chosen_quant not in eng["supported_quants"]:
        raise ValueError(f"Unsupported gufo quant {chosen_quant!r}; expected one of {eng['supported_quants']}")

    chosen_drafter = drafter or eng["default_drafter"]
    if chosen_drafter not in eng["supported_drafters"]:
        raise ValueError(
            f"Unsupported gufo drafter {chosen_drafter!r}; expected one of {eng['supported_drafters']}"
        )
    if ablate and breadchonk:
        raise ValueError("Gufo accepts a single --lora adapter; choose either --ablate or --breadchonk, not both.")

    model_id = f"nemochonk-exl3-{chosen_quant}"
    lora_dir = prefix / "models" / f"nemochonk-lora-{chosen_quant}"
    bread_dir = prefix / "models" / "breadchonk-lora"

    downloads: list[WeightDownload] = []
    if ablate:
        lora_repo = catalog["huggingface_repos"][f"peft_lora_{chosen_quant}"]
        downloads.append(
            WeightDownload(
                repo_id=lora_repo["repo_id"],
                revision=lora_repo["revision"],
                local_dir=str(lora_dir),
                allow_patterns=("adapter_config.json", "adapter_model.safetensors", "SHA256SUMS"),
                verify_sha256sums=True,
                file_sha256={"adapter_model.safetensors": lora_repo["adapter_sha256"]},
                description=f"Paired 2.3 MB rank-3 PEFT abliteration LoRA ({chosen_quant})",
            )
        )
    elif breadchonk:
        downloads.append(breadchonk_download_spec(catalog, bread_dir))

    install_ext_script = (
        "set -e; "
        "if ! command -v gufo >/dev/null 2>&1; then "
        f"echo 'gufo >= {eng['min_gufo_version']} is required "
        f"(or use {eng['oci_image']}).' >&2; exit 1; "
        "fi; "
        f"gufo extension install {eng['registry_ref']}"
    )
    engine_cmds = (
        BuildCommand(
            cwd=str(prefix),
            cmd=("bash", "-c", install_ext_script),
            description=(
                f"Install reviewed {eng['registry_ref']} from the Gufo extension registry "
                f"(commit {eng['pinned_commit'][:9]}, gufo >= {eng['min_gufo_version']})"
            ),
        ),
        BuildCommand(
            cwd=str(prefix),
            cmd=(eng["binary_default"], "model", "install", model_id),
            description=f"Pull locked {model_id} EXL3 checkpoint via Gufo",
        ),
    )

    serve_args: list[str] = ["serve", "llm", "--model", model_id]
    if chosen_drafter == "s125":
        serve_args.extend(["--speculative", "mtp"])
    elif chosen_drafter == "quant":
        serve_args.extend(["--speculative", "mtp", "--mtp-overlay", "quant"])

    if hw.ram_gib < 56.0:
        serve_args.extend(
            ["--context", "8192", "--sessions", "1", "--cache-ram-bytes", "off", "--dense-prefill-cache", "off"]
        )
    else:
        serve_args.extend(["--context", "32768"])

    if ablate:
        serve_args.extend(["--lora", str(lora_dir)])
    elif breadchonk:
        serve_args.extend(["--lora", str(bread_dir)])

    serve_args.extend(["--host", host, "--port", str(port)])

    warnings: list[str] = [
        "Built-in 6 bpw Pixtral vision is embedded natively in abliter8-ai EXL3 checkpoints (no separate mmproj needed).",
        (
            "Gufo nemochonk_exl3 keeps the full 95B model, vision encoder, and s125 MTP 100% RAM-resident at "
            "26.5 GiB (32 GB 2.18bpw) or 39.7-49.2 GiB (3.16bpw) instead of 60.6-70.5 GiB SSD-streaming deployments, "
            "saving 11-34 GiB for co-residency on 128 GB Strix Halo."
        ),
    ]
    if not (hw.is_strix_halo or hw.is_ryzen_ai_apu):
        warnings.append("Gufo nemochonk_exl3 targets AMD Ryzen AI / Strix Halo ROCm hosts (gfx1151/gfx1150).")
    if not vision:
        warnings.append("Embedded 6 bpw Pixtral vision remains resident in the locked EXL3 checkpoint.")

    return InstallPlan(
        engine="gufo",
        quant=chosen_quant,
        prefix=str(prefix),
        downloads=tuple(downloads),
        engine_install_cmds=engine_cmds,
        post_download_cmds=(),
        serve=ServeSpec(
            binary=eng["binary_default"],
            args=tuple(serve_args),
            env={},
            cwd=str(prefix),
            work_dir=str(prefix / "run"),
            health_url=f"http://{host}:{port}/v1/models",
            served_model_id=model_id,
            vision_enabled=vision,
        ),
        license_notes=(
            f"abliter8-ai/euroKitty-Gufo-extension ({eng['release_tag']}) is licensed under {eng['license']} for upstream gufo-org/gufo.",
            "Locked EXL3 checkpoints, BreadChonk rsLoRA, and paired 2.3 MB rank-3 PEFT LoRAs inherit Mistral 5 Ecosystem Open-Weight License.",
        ),
        warnings=tuple(warnings),
    )
