"""Install and launch planner for Hyperflare (`flare` + `b12x` CuTe-DSL mixed-width EXL3 & FITQ 2.0)."""

from __future__ import annotations

from pathlib import Path
import shlex
from typing import Any

from eurokitty.detect import HardwareProfile
from eurokitty.engines.base import BuildCommand, InstallPlan, ServeSpec
from eurokitty.weights import WeightDownload

_FITQ2_FLARE_QUANTS = frozenset({"fitq2-3.15bpw", "fitq2-1.9bpw"})
_FITQ2_LOAF_QUANTS = frozenset({"fitq2-3.15bpw-loaf", "fitq2-1.9bpw-loaf"})


def _choose_tp_size(hw: HardwareProfile, chosen_quant: str) -> int:
    if hw.is_dgx_spark:
        return 1
    sm120_gpus = [g for g in hw.nvidia_gpus if g.sm_num >= 120]
    if len(sm120_gpus) >= 2:
        single_floor = 28.0 if chosen_quant in ("2.18bpw", "1.94bpw", "1.87bpw", "fitq2-1.9bpw", "fitq2-1.9bpw-loaf") else 44.0
        max_single = max(g.vram_gib for g in sm120_gpus)
        if max_single < single_floor:
            return 2
    return 1


def build_hyperflare_plan(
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
    """Build an install, Ignition core-export, and `flare run` plan for Hyperflare on SM120/SM121."""
    eng = catalog["engines"]["hyperflare"]
    sm120_gpus = [g for g in hw.nvidia_gpus if g.sm_num >= 120]
    sm120_total_gib = sum(g.vram_gib for g in sm120_gpus)

    if quant is None:
        if hw.is_dgx_spark:
            chosen_quant = "2.18bpw" if (0 < hw.ram_gib < 48.0) else eng["default_quant"]
        elif sm120_gpus and 0 < sm120_total_gib < 44.0:
            chosen_quant = "2.18bpw"
        else:
            chosen_quant = eng["default_quant"]
    else:
        chosen_quant = quant

    if chosen_quant not in eng["supported_quants"]:
        raise ValueError(
            f"Unsupported hyperflare quant {chosen_quant!r}; expected one of {eng['supported_quants']}"
        )

    is_loaf = chosen_quant in _FITQ2_LOAF_QUANTS
    is_fitq2 = chosen_quant in _FITQ2_FLARE_QUANTS or is_loaf
    if breadchonk:
        if is_loaf:
            raise ValueError(
                f"{chosen_quant} already has BreadChonk v3.0 pre-baked into 88 BF16 projections; "
                "omit --breadchonk to avoid double-applying the adapter."
            )
        raise ValueError(
            "Hyperflare does not attach runtime PEFT LoRA adapters. Use pre-baked "
            "`--engine hyperflare --quant fitq2-3.15bpw-loaf` or `--quant fitq2-1.9bpw-loaf` "
            "(or `eurokitty breadchonk bake`)."
        )

    chosen_drafter = drafter or eng["default_drafter"]
    if chosen_drafter not in eng["supported_drafters"]:
        raise ValueError(
            f"Unsupported hyperflare drafter {chosen_drafter!r}; expected one of {eng['supported_drafters']}"
        )

    tp_size = _choose_tp_size(hw, chosen_quant)
    hf_root = prefix / "engines" / "hyperflare"
    core_dir = hf_root / "core"
    fi_dir = hf_root / "flashinfer"
    rec_dir = hf_root / "recipes"
    flare_bin = core_dir / "target" / "release" / "flare"
    ignition_bin = core_dir / ".venv" / "bin" / "ignition"

    downloads: list[WeightDownload] = []
    post_cmds: list[BuildCommand] = []
    checksum_dirs: list[str] = []

    if is_fitq2:
        tier = "3.15bpw" if "3.15bpw" in chosen_quant else "1.9bpw"
        flare_kit_repo = catalog["huggingface_repos"][f"fitq2_{tier}_flare"]
        if is_loaf:
            ckpt_repo = catalog["huggingface_repos"][f"fitq2_{tier}_loaf"]
            model_dir = prefix / "models" / f"fitq2-{tier}-loaf"
            b12x_dir = prefix / "models" / f"fitq2-{tier}-b12x-kit"
            core_repo_id = f"eurokitty/nemochonk-fitq2-{tier}-loaf"
            served_model_id = f"Mistral5-Nemochonk-Nano-FITQ2-{tier}-loaf"
            downloads.append(
                WeightDownload(
                    repo_id=ckpt_repo["repo_id"],
                    revision=ckpt_repo["revision"],
                    local_dir=str(model_dir),
                    verify_sha256sums=True,
                    file_sha256={"breadchonk-merged-bf16.safetensors": ckpt_repo["breadchonk_merged_sha256"]},
                    description=f"Pre-baked BreadChonk FITQ 2.0 {tier}-loaf checkpoint (88 BF16 projections merged)",
                )
            )
            kit_hashes = {
                "b12x/b12x_fitq2.so": flare_kit_repo["b12x_so_sha256"],
                "b12x/b12x_fitq2_aarch64_sm121a.so": flare_kit_repo["b12x_sm121a_so_sha256"],
                "b12x/b12x_fitq2_universal.so": flare_kit_repo["b12x_universal_so_sha256"],
                "b12x/flashinfer_fitq2.patch": flare_kit_repo["flashinfer_patch_sha256"],
                "b12x/hyperflare_recipes_fitq2.patch": flare_kit_repo["recipes_patch_sha256"],
                "b12x/mistral5_fitq2_loader.py": flare_kit_repo["loader_py_sha256"],
            }
            downloads.append(
                WeightDownload(
                    repo_id=flare_kit_repo["repo_id"],
                    revision=flare_kit_repo["revision"],
                    local_dir=str(b12x_dir),
                    allow_patterns=tuple(kit_hashes.keys()),
                    file_sha256=kit_hashes,
                    description="Hyperflare b12x FITQ 2.0 integration kit (patches, loader, CUDA .so)",
                )
            )
            kit_root = b12x_dir / "b12x"
            checksum_dirs.append(str(model_dir))
        else:
            model_dir = prefix / "models" / f"fitq2-{tier}-flare"
            core_repo_id = f"eurokitty/nemochonk-fitq2-{tier}"
            served_model_id = f"Mistral5-Nemochonk-Nano-FITQ2-{tier}-FLARE"
            patterns = [
                "SHA256SUMS",
                "*.json",
                "*.jinja",
                "*.py",
                "LICENSE.md",
                "model-*.safetensors",
                "mtp-s125-bf16-overlay.safetensors",
                "b12x/*",
            ]
            kit_hashes = {
                "b12x/b12x_fitq2.so": flare_kit_repo["b12x_so_sha256"],
                "b12x/flashinfer_fitq2.patch": flare_kit_repo["flashinfer_patch_sha256"],
                "b12x/hyperflare_recipes_fitq2.patch": flare_kit_repo["recipes_patch_sha256"],
                "b12x/mistral5_fitq2_loader.py": flare_kit_repo["loader_py_sha256"],
            }
            downloads.append(
                WeightDownload(
                    repo_id=flare_kit_repo["repo_id"],
                    revision=flare_kit_repo["revision"],
                    local_dir=str(model_dir),
                    allow_patterns=tuple(patterns),
                    verify_sha256sums=True,
                    file_sha256=kit_hashes,
                    description=f"FITQ 2.0 {tier} FLARE checkpoint + s125 MTP + b12x integration kit",
                )
            )
            kit_root = model_dir / "b12x"
            checksum_dirs.append(str(model_dir))

        steering_v2_path = model_dir / "steering" / "nemochonk-steering-v2.safetensors"
        if ablate:
            sidecar_repo = catalog["huggingface_repos"]["sidecar_ablit"]
            ablit_dir = prefix / "models" / "abliteration"
            downloads.append(
                WeightDownload(
                    repo_id=sidecar_repo["repo_id"],
                    revision=sidecar_repo["revision"],
                    local_dir=str(ablit_dir),
                    allow_patterns=(sidecar_repo["filename"],),
                    file_sha256={sidecar_repo["filename"]: sidecar_repo["sha256"]},
                    description="Rank-3 OpenUncensored abliteration sidecar for steering-v2 conversion",
                )
            )
            post_cmds.append(
                BuildCommand(
                    cwd=str(prefix),
                    cmd=(
                        "python3",
                        "-c",
                        (
                            "from pathlib import Path; from eurokitty.weights import convert_sidecar_to_flare_v2; "
                            f"convert_sidecar_to_flare_v2(Path('{ablit_dir / sidecar_repo['filename']}'), "
                            f"Path('{steering_v2_path}'))"
                        ),
                    ),
                    description="Convert rank-3 abliteration sidecar into flare-runtime-steering-v2 format",
                )
            )

        patch_script = (
            f"set -e; "
            f"if git -C {shlex.quote(str(fi_dir))} apply --check {shlex.quote(str(kit_root / 'flashinfer_fitq2.patch'))} 2>/dev/null; then "
            f"  git -C {shlex.quote(str(fi_dir))} apply {shlex.quote(str(kit_root / 'flashinfer_fitq2.patch'))}; fi; "
            f"if git -C {shlex.quote(str(rec_dir))} apply --check {shlex.quote(str(kit_root / 'hyperflare_recipes_fitq2.patch'))} 2>/dev/null; then "
            f"  git -C {shlex.quote(str(rec_dir))} apply {shlex.quote(str(kit_root / 'hyperflare_recipes_fitq2.patch'))}; fi"
        )
        post_cmds.append(
            BuildCommand(
                cwd=str(prefix),
                cmd=("bash", "-c", patch_script),
                description="Apply verified b12x FITQ 2.0 patches to FlashInfer and hyperflare-recipes",
            )
        )
    else:
        exl3_repo = catalog["huggingface_repos"][f"exl3_{chosen_quant}"]
        model_dir = prefix / "models" / f"exl3-{chosen_quant}"
        steering_v2_path = model_dir / eng["steering_v2_file"]
        core_repo_id = f"eurokitty/nemochonk-exl3-{chosen_quant}"
        served_model_id = f"NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-{chosen_quant}"
        kit_root = None

        downloads.append(
            WeightDownload(
                repo_id=exl3_repo["repo_id"],
                revision=exl3_repo["revision"],
                local_dir=str(model_dir),
                verify_sha256sums=True,
                file_sha256={eng["steering_v2_file"]: eng["steering_v2_sha256"]} if ablate else None,
                description=(
                    f"GSQ-RCO EXL3 {chosen_quant} checkpoint + embedded Pixtral vision & s125 MTP"
                    + (" + pre-converted steering-v2 abliteration sidecar" if ablate else "")
                ),
            )
        )
        checksum_dirs.append(str(model_dir))

    core_commit = eng["pinned_commit"]
    fi_commit = eng["flashinfer_commit"]
    rec_commit = eng["recipes_commit"]
    build_script = (
        f"set -e; mkdir -p {shlex.quote(str(hf_root))}; "
        f"if [ ! -d {shlex.quote(str(core_dir / '.git'))} ]; then "
        f"git clone {shlex.quote(eng['repo_url'])} {shlex.quote(str(core_dir))}; fi; "
        f"git -C {shlex.quote(str(core_dir))} fetch origin && "
        f"git -C {shlex.quote(str(core_dir))} checkout --detach {core_commit}; "
        f"if [ ! -d {shlex.quote(str(fi_dir / '.git'))} ]; then "
        f"git clone {shlex.quote(eng['flashinfer_repo_url'])} {shlex.quote(str(fi_dir))}; fi; "
        f"git -C {shlex.quote(str(fi_dir))} fetch origin && "
        f"git -C {shlex.quote(str(fi_dir))} checkout --detach {fi_commit}; "
        f"if [ ! -d {shlex.quote(str(rec_dir / '.git'))} ]; then "
        f"git clone {shlex.quote(eng['recipes_repo_url'])} {shlex.quote(str(rec_dir))}; fi; "
        f"git -C {shlex.quote(str(rec_dir))} fetch origin && "
        f"git -C {shlex.quote(str(rec_dir))} checkout --detach {rec_commit}; "
        f"cargo build --release --manifest-path {shlex.quote(str(core_dir / 'flare-cli' / 'Cargo.toml'))}; "
        f"export PATH={shlex.quote(str(core_dir / 'target' / 'release'))}:\"$PATH\"; "
        f"(cd {shlex.quote(str(core_dir))} && python3 scripts/setup_preparation.py && "
        f"python3 scripts/setup_preparation.py link --flashinfer {shlex.quote(str(fi_dir))}); "
        f"uv pip install --python {shlex.quote(str(core_dir / '.venv' / 'bin' / 'python'))} "
        f"--no-deps -e {shlex.quote(str(rec_dir))}"
    )
    engine_cmds = (
        BuildCommand(
            cwd=str(prefix),
            cmd=("bash", "-c", build_script),
            description=(
                f"Build Flare CLI ({core_commit[:9]}) + link pinned b12x FlashInfer ({fi_commit[:9]}) "
                f"& Mistral 5 EXL3 recipes ({rec_commit[:9]})"
            ),
        ),
    )

    export_cmd: list[str] = [
        str(ignition_bin),
        "export",
        str(model_dir),
        "--repo-id",
        core_repo_id,
        "--no-gpu-kv-codec",
        "--gdp-quantization",
        "mxfp8",
    ]
    if tp_size == 2:
        export_cmd.extend(["--gpus", "0,1"])
    if chosen_drafter == "none":
        export_cmd.extend(["--mtp-draft-tokens", "0"])
    else:
        export_cmd.extend(["--mtp-draft-tokens", "2"])
        if tp_size == 1:
            export_cmd.extend(["--draft-vocab-size", "65536"])
    if not vision or is_fitq2:
        export_cmd.append("--language-model-only")
    if ablate:
        export_cmd.extend(["--steering-sidecar", str(steering_v2_path)])

    export_env: dict[str, str] = {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "PATH": f"{core_dir / 'target' / 'release'}:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    }
    serve_env: dict[str, str] = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    if kit_root is not None:
        export_env["FITQ2_CUDA_DIR"] = str(kit_root)
        serve_env["FITQ2_CUDA_DIR"] = str(kit_root)

    post_cmds.append(
        BuildCommand(
            cwd=str(prefix),
            cmd=tuple(export_cmd),
            description=(
                f"Export autotuned Hyperflare runtime core ({chosen_quant}, TP={tp_size}, "
                f"48-SM compute, MXFP8 GDP"
                + (", 64K Tekken draft shortlist" if (chosen_drafter != "none" and tp_size == 1) else "")
                + (", steering-v2" if ablate else "")
                + ")"
            ),
            env=export_env,
        )
    )

    serve_args: list[str] = [
        "run",
        core_repo_id,
        "--served-model-name",
        served_model_id,
        "--host",
        host,
        "--port",
        str(port),
    ]
    if tp_size == 2:
        serve_args.extend(["--gpus", "0,1"])
    if ablate:
        serve_args.extend(["--core-parameter", "steering_scale=1.0"])

    warnings: list[str] = []
    if hw.nvidia_gpus and max(g.sm_num for g in hw.nvidia_gpus) < 120:
        warnings.append(
            "Hyperflare b12x mixed-width EXL3 / FITQ 2.0 kernels require NVIDIA Blackwell GPUs (sm_120 / sm_121)."
        )
    if hw.is_dgx_spark and 0 < hw.ram_gib < 48.0 and vision and not is_fitq2:
        warnings.append(
            "32 GB GB10 unified-memory systems fit best text-only (~23.8 GiB resident on 2.18bpw); pass --no-vision to drop Pixtral vision."
        )
    if hw.is_dgx_spark:
        warnings.append(
            "For Dual-Spark ConnectX-7 RoCEv2 TP=2 (116.4 tok/s C1, 231.3 C4, 331.6 C8, 391.4 C16, ~25.8M KV tokens with Arm 3a flags), "
            "pair peers via `flare agent install` / `flare orbit` or export with `--ranks 2 --rendezvous <RANK0_IP>:29600 --prefill-chunk-size 8192 --dual-nvfp4-decode --target-head-quantization mxfp8`."
        )
    if is_fitq2 and vision:
        warnings.append("FITQ 2.0 FLARE / -loaf checkpoints are text-only; exporting with --language-model-only.")
    if is_loaf:
        warnings.append("Pre-baked BreadChonk v3.0 (-loaf) checkpoint selected: 88 Shard-1 BF16 projections already merged.")
    if ablate:
        warnings.append(
            "Per-request steering remains dynamic with zero KV-cache bleed via `core_parameters: {\"steering_scale\": 0.0..1.0}`."
        )

    return InstallPlan(
        engine="hyperflare",
        quant=chosen_quant,
        prefix=str(prefix),
        downloads=tuple(downloads),
        engine_install_cmds=engine_cmds,
        post_download_cmds=tuple(post_cmds),
        serve=ServeSpec(
            binary=str(flare_bin),
            args=tuple(serve_args),
            env=serve_env,
            cwd=str(prefix),
            work_dir=str(prefix / "run"),
            health_url=f"http://{host}:{port}/v1/models",
            served_model_id=served_model_id,
            vision_enabled=(vision and not is_fitq2),
        ),
        license_notes=(
            f"Hyperflare Inference, FlashInfer b12x, and hyperflare-recipes are licensed under {eng['license']}.",
            f"Checkpoint ({chosen_quant}) and steering sidecar inherit Mistral 5 Ecosystem Open-Weight License.",
        ),
        warnings=tuple(warnings),
        checksum_dirs=tuple(checksum_dirs),
    )
