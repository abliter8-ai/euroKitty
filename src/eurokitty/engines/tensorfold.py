"""Install and launch planner for TensorFold CUDA (workstations & EXL3 LoRA views)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from eurokitty.detect import HardwareProfile
from eurokitty.engines.base import BuildCommand, InstallPlan, ServeSpec
from eurokitty.weights import WeightDownload


def build_tensorfold_plan(
    *,
    hw: HardwareProfile,
    catalog: dict[str, Any],
    prefix: Path,
    quant: str | None = None,
    vision: bool = True,
    drafter: str | None = None,
    ablate: bool = False,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> InstallPlan:
    eng = catalog["engines"]["tensorfold"]
    chosen_quant = quant or eng["default_quant"]
    if chosen_quant not in eng["supported_quants"]:
        raise ValueError(f"Unsupported tensorfold quant {chosen_quant!r}; expected one of {eng['supported_quants']}")

    chosen_drafter = drafter or "s125"
    if chosen_drafter not in ("s125", "dflash2-exl3-8bpw"):
        raise ValueError(f"Unsupported tensorfold drafter {chosen_drafter!r}; use 's125' or 'dflash2-exl3-8bpw'")

    exl3_repo = catalog["huggingface_repos"][f"exl3_{chosen_quant}"]
    lora_repo = catalog["huggingface_repos"][f"peft_lora_{chosen_quant}"]
    dflash_repo = catalog["huggingface_repos"]["dflash2"]

    model_dir = prefix / "models" / f"exl3-{chosen_quant}"
    lora_dir = prefix / "models" / f"peft-lora-{chosen_quant}"
    view_dir = prefix / "models" / f"tensorfold-{chosen_quant}-ablit-view"
    dflash_dir = prefix / "models" / "dflash2-exl3-8bpw"
    tf_dir = prefix / "engines" / "tensorfold"

    downloads = [
        WeightDownload(
            repo_id=exl3_repo["repo_id"],
            revision=exl3_repo["revision"],
            local_dir=str(model_dir),
            verify_sha256sums=True,
            description=f"GSQ-RCO EXL3 {chosen_quant} checkpoint + calibrated s125 MTP overlay",
        )
    ]
    if ablate:
        downloads.append(
            WeightDownload(
                repo_id=lora_repo["repo_id"],
                revision=lora_repo.get("revision", "main"),
                local_dir=str(lora_dir),
                verify_sha256sums=True,
                description=f"Rank-3 PEFT Abliteration LoRA minted for {chosen_quant}",
            )
        )
    if chosen_drafter == "dflash2-exl3-8bpw":
        downloads.append(
            WeightDownload(
                repo_id=dflash_repo["repo_id"],
                revision=dflash_repo["revision"],
                local_dir=str(dflash_dir),
                verify_sha256sums=True,
                description="8-bit EXL3 DFlash2 speculative drafter (1,009 MB)",
            )
        )

    sm = "120"
    if hw.nvidia_gpus:
        sm = str(max(g.sm_num for g in hw.nvidia_gpus))

    commit = eng["pinned_commit"]
    apply_vision_cmd = (
        f'git -C {tf_dir} apply "$PKG_DIR/patches/tensorfold/tensorfold-nemochonk-cuda-vision.patch"; '
        if vision
        else ""
    )
    apply_lora_cmd = (
        f"git -C {tf_dir} apply \"$PKG_DIR/patches/tensorfold/tensorfold-nemochonk-lora.patch\"; "
        if ablate
        else ""
    )
    build_script = (
        f"set -e; mkdir -p {tf_dir.parent}; "
        f"PKG_DIR=$(python3 -c 'import eurokitty, pathlib; print(pathlib.Path(eurokitty.__file__).resolve().parent)'); "
        f"if [ ! -d {tf_dir}/.git ]; then git clone {eng['repo_url']} {tf_dir}; fi; "
        f"git -C {tf_dir} fetch origin && git -C {tf_dir} checkout -f {commit} && git -C {tf_dir} clean -fd; "
        f"git -C {tf_dir} apply \"$PKG_DIR/patches/tensorfold/tensorfold_nemochonk_exl3.patch\"; "
        f"{apply_vision_cmd}"
        f"{apply_lora_cmd}"
        f"cd {tf_dir} && zig build nemochonk-cuda-serve -Dnemochonk-nvcc=$(command -v nvcc) "
        f"-Dnemochonk-sm={sm} -Doptimize=ReleaseFast"
    )
    engine_cmds = (
        BuildCommand(
            cwd=str(prefix),
            cmd=("bash", "-c", build_script),
            description=(
                f"Build TensorFold CUDA ({commit[:9]}, sm_{sm})"
                + (" + Pixtral vision patch" if vision else "")
                + (" + PEFT LoRA patch" if ablate else "")
            ),
        ),
    )

    post_cmds: tuple[BuildCommand, ...] = ()
    checksum_dirs = [str(model_dir)]
    serve_model_path = model_dir
    if ablate:
        checksum_dirs.append(str(lora_dir))
        serve_model_path = view_dir
        post_cmds = (
            BuildCommand(
                cwd=str(prefix),
                cmd=(
                    "python3",
                    "-c",
                    (
                        "from pathlib import Path; from eurokitty.weights import build_tensorfold_ablit_view; "
                        f"build_tensorfold_ablit_view(Path('{model_dir}'), Path('{lora_dir}'), Path('{view_dir}'))"
                    ),
                ),
                description="Stage zero-copy TensorFold model + PEFT LoRA index view",
            ),
        )
    if chosen_drafter == "dflash2-exl3-8bpw":
        checksum_dirs.append(str(dflash_dir))

    args: list[str] = [
        "serve",
        str(serve_model_path),
        "--context",
        "32768",
        "--host",
        host,
        "--port",
        str(port),
    ]
    if vision:
        args.append("--vision")
    if chosen_drafter == "dflash2-exl3-8bpw":
        args.extend(["--drafter", str(dflash_dir)])

    env: dict[str, str] = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    if chosen_drafter == "s125":
        env["TF_NEMOCHONK_MTP"] = "1"
    if hw.nvidia_gpus and not hw.is_dgx_spark and hw.max_nvidia_vram_gib < 40.0:
        cap = max(8, int(hw.max_nvidia_vram_gib) - (5 if vision else 2))
        env["TF_NEMOCHONK_VRAM_CAP_GIB"] = str(cap)
        if vision:
            env["TF_NEMOCHONK_VRAM_RESERVE_MIB"] = "3584"

    warnings: list[str] = []
    if ablate and chosen_drafter != "s125":
        warnings.append("TensorFold PEFT LoRA patch validates embedded s125 MTP alongside adapter tensors.")

    return InstallPlan(
        engine="tensorfold",
        quant=chosen_quant,
        prefix=str(prefix),
        downloads=tuple(downloads),
        engine_install_cmds=engine_cmds,
        post_download_cmds=post_cmds,
        serve=ServeSpec(
            binary=str(tf_dir / "zig-out" / "bin" / "tensorfold-nemochonk"),
            args=tuple(args),
            env=env,
            cwd=str(prefix),
            work_dir=str(prefix / "run"),
            health_url=f"http://{host}:{port}/health",
            served_model_id=f"NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-{chosen_quant}",
            vision_enabled=vision,
        ),
        license_notes=(
            f"ashhart/TensorFold is licensed under {eng['license']}.",
            f"EXL3 {chosen_quant} checkpoint and paired PEFT LoRA inherit Mistral 5 Ecosystem Open-Weight License.",
        ),
        warnings=tuple(warnings),
        checksum_dirs=tuple(checksum_dirs),
    )
