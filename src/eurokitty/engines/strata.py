"""Install and launch planner for abliter8-ai/Strata (EXL3 v2 dynamic VRAM pool)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from eurokitty.detect import HardwareProfile
from eurokitty.engines.base import BuildCommand, InstallPlan, ServeSpec
from eurokitty.weights import WeightDownload


def build_strata_plan(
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
    del drafter
    eng = catalog["engines"]["strata"]
    chosen_quant = quant or eng["default_quant"]
    if chosen_quant not in eng["supported_quants"]:
        raise ValueError(
            f"Strata EXL3 v2 verifies exact {eng['default_quant']} weights via pack_exl3.py; got {chosen_quant!r}."
        )

    exl3_repo = catalog["huggingface_repos"]["exl3_2.18bpw"]
    lora_repo = catalog["huggingface_repos"]["peft_lora_2.18bpw"]
    vis_repo = catalog["huggingface_repos"]["strata_vision"]

    exl3_dir = prefix / "models" / f"exl3-{chosen_quant}"
    lora_dir = prefix / "models" / f"peft-lora-{chosen_quant}"
    pack_dir = prefix / "models" / "strata-pack"
    vis_dir = prefix / "models" / "strata-vision"
    strata_dir = prefix / "engines" / "strata"
    tf_dir = prefix / "engines" / "tensorfold-src"

    downloads = [
        WeightDownload(
            repo_id=exl3_repo["repo_id"],
            revision=exl3_repo["revision"],
            local_dir=str(exl3_dir),
            verify_sha256sums=True,
            description="2.18bpw GSQ-RCO EXL3 checkpoint + embedded s125 MTP overlay",
        ),
    ]
    if ablate:
        downloads.append(
            WeightDownload(
                repo_id=lora_repo["repo_id"],
                revision=lora_repo["revision"],
                local_dir=str(lora_dir),
                verify_sha256sums=True,
                description="Rank-3 PEFT Abliteration LoRA minted specifically for 2.18bpw",
            )
        )
    if vision:
        downloads.append(
            WeightDownload(
                repo_id=vis_repo["repo_id"],
                revision=vis_repo["revision"],
                local_dir=str(vis_dir),
                allow_patterns=(vis_repo["filename"],),
                file_sha256={vis_repo["filename"]: vis_repo["sha256"]},
                description="Strata GPU Pixtral Vision encoder pack (1.68 GiB)",
            )
        )

    cuda_arch = "86-real"
    if hw.nvidia_gpus:
        sm = max(g.sm_num for g in hw.nvidia_gpus)
        cuda_arch = f"{sm}-real"

    strata_commit = eng["pinned_commit"]
    tf_commit = catalog["engines"]["tensorfold"]["pinned_commit"]
    patch_tf_rel = "patches/tensorfold/tensorfold_nemochonk_exl3.patch"
    patch_strata_rel = "patches/strata/strata-nemochonk-exl3.patch"
    counts_rel = "patches/strata/public_expert_counts.tsv"
    pack_rel = "patches/strata/pack_exl3.py"

    build_script = (
        f"set -e; mkdir -p {strata_dir.parent}; "
        f"PKG_DIR=$(python3 -c 'import eurokitty, pathlib; print(pathlib.Path(eurokitty.__file__).resolve().parent)'); "
        f"if [ ! -d {strata_dir}/.git ]; then git clone {eng['repo_url']} {strata_dir}; fi; "
        f"git -C {strata_dir} fetch origin && git -C {strata_dir} checkout -f {strata_commit} && git -C {strata_dir} clean -fd; "
        f"if [ ! -d {tf_dir}/.git ]; then git clone {catalog['engines']['tensorfold']['repo_url']} {tf_dir}; fi; "
        f"git -C {tf_dir} fetch origin && git -C {tf_dir} checkout -f {tf_commit} && git -C {tf_dir} clean -fd; "
        f"git -C {tf_dir} apply \"$PKG_DIR/{patch_tf_rel}\"; "
        f"git -C {strata_dir} apply \"$PKG_DIR/{patch_strata_rel}\"; "
        f"dest={strata_dir}/engine/src/nemochonk/ncx/ip586; mkdir -p \"$dest/common\"; "
        f"cuda={tf_dir}/zig/kernels/cuda; "
        f"cp \"$cuda\"/common/{{cp_async,fp_pairs,qmm_frag}}.cuh \"$dest/common/\"; "
        f"cp \"$cuda\"/exl3_{{decode,grouped}}.cuh \"$cuda\"/nemochonk/{{nc_common.cuh,nc_exl3.cu}} \"$dest/\"; "
        f"cmake -S {strata_dir}/engine/src/nemochonk -B {strata_dir}/build -DCMAKE_BUILD_TYPE=Release "
        f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}; "
        f"cmake --build {strata_dir}/build --target ncx -j2"
    )
    engine_cmds = (
        BuildCommand(
            cwd=str(prefix),
            cmd=("bash", "-c", build_script),
            description=f"Build Strata EXL3 v2 ({strata_commit[:9]}) with verified IP-586 patches",
        ),
    )

    lora_flag = f" --lora {lora_dir}" if ablate else ""
    pack_filename = (
        "NemoChonk-Nano-95B-A7B-Abliter8-2.18bpw.strata"
        if ablate
        else "NemoChonk-Nano-95B-A7B-Aligned-2.18bpw.strata"
    )
    repack_script = (
        f"set -e; "
        f"PKG_DIR=$(python3 -c 'import eurokitty, pathlib; print(pathlib.Path(eurokitty.__file__).resolve().parent)'); "
        f"mkdir -p {pack_dir}; "
        f"cp -f \"$PKG_DIR/{counts_rel}\" {pack_dir}/public_expert_counts.tsv; "
        f"python3 \"$PKG_DIR/{pack_rel}\" --model {exl3_dir}{lora_flag} --out {pack_dir}"
    )
    post_cmds = (
        BuildCommand(
            cwd=str(prefix),
            cmd=("bash", "-c", repack_script),
            description="Pack verified .strata EXL3 checkpoint + s125 drafter (requires Python 3.14 stdlib zstd)",
        ),
    )

    warnings: list[str] = []
    if hw.amd_gpus and not hw.nvidia_gpus:
        warnings.append("Radeon ROCm builds use Strata HIP path; NVIDIA CUDA builds compile with nvcc.")

    ram_gib = "12.5" if hw.max_nvidia_vram_gib <= 26.0 else "4.0"
    serve_args: list[str] = [
        "--serve",
        "--model",
        str(pack_dir / pack_filename),
        "--ctx",
        "262144",
        "--spec",
        "1",
        "--s125",
        str(pack_dir / "s125.strata"),
        "--ram-gib",
        ram_gib,
        "--host",
        host,
        "--port",
        str(port),
    ]
    if vision:
        serve_args.extend(["--vision", str(vis_dir / vis_repo["filename"]), "--vision-mode", "gpu"])

    return InstallPlan(
        engine="strata",
        quant=chosen_quant,
        prefix=str(prefix),
        downloads=tuple(downloads),
        engine_install_cmds=engine_cmds,
        post_download_cmds=post_cmds,
        serve=ServeSpec(
            binary=str(strata_dir / "build" / "ncx"),
            args=tuple(serve_args),
            env={
                "NCX_EXL3_COUNTS": str(pack_dir / "public_expert_counts.tsv"),
                "NCX_SPEC_MTP": "1",
                "NCX_TMAX": "256",
                "NCX_PP_CHUNK": "2048",
                "NCX_SPEC_MTPGATE": "0",
                "NCX_SPEC_MTPMARGIN": "-0.05",
                "NCX_RESERVE_GIB": "0.85",
            },
            cwd=str(prefix),
            work_dir=str(prefix / "run"),
            health_url=f"http://{host}:{port}/health",
            served_model_id="nemochonk-nano-95b-a7b-gsq-rco-exl3-2.18bpw",
            vision_enabled=vision,
        ),
        license_notes=(
            f"abliter8-ai/Strata is licensed under {eng['license']}; TensorFold EXL3 CUDA kernels are Apache-2.0.",
            "EXL3 checkpoint, s125, Vision.strata, and 2.18bpw PEFT LoRA inherit Mistral 5 Ecosystem Open-Weight License.",
        ),
        warnings=tuple(warnings),
        checksum_dirs=(str(exl3_dir), str(lora_dir)) if ablate else (str(exl3_dir),),
    )
