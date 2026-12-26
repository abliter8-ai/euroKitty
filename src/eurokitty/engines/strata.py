"""Install and launch planner for Strata (EXL3 v2 CUDA, FITQ 2.0 Radeon HIP, & upstream v0.2.44 GGUF)."""

from __future__ import annotations

from pathlib import Path
import shlex
from typing import Any

from eurokitty.breadchonk import breadchonk_download_spec
from eurokitty.detect import HardwareProfile
from eurokitty.engines.base import BuildCommand, InstallPlan, ServeSpec
from eurokitty.weights import WeightDownload


def _select_strata_v0244_asset(hw: HardwareProfile) -> str:
    if hw.os_name == "Darwin":
        return "macos-arm64-metal.tar.gz"
    if hw.nvidia_gpus:
        if hw.arch == "aarch64":
            return "linux-aarch64-cuda-cuda13.tar.gz"
        return "linux-x86_64-cuda-cuda13.tar.gz"
    if hw.amd_gpus:
        arch = hw.amd_gpus[0].arch.lower()
        if arch == "gfx1151":
            return "linux-x86_64-hip-halo.tar.gz"
        if arch.startswith("gfx103"):
            return "linux-x86_64-hip-rx6000.tar.gz"
        if arch.startswith("gfx110"):
            return "linux-x86_64-hip-rx7900.tar.gz"
        if arch.startswith("gfx120"):
            return "linux-x86_64-hip-rx9070.tar.gz"
        return "linux-x86_64-hip-rx7900.tar.gz"
    if hw.intel_gpus:
        return "linux-x86_64-sycl.tar.gz"
    return "linux-x86_64-sycl.tar.gz"


def build_strata_plan(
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
    del drafter
    eng = catalog["engines"]["strata"]
    if quant is None:
        if hw.hardware_class == "amd_radeon_dgpu":
            chosen_quant = "fitq2-1.9bpw"
        elif hw.hardware_class in ("intel_arc", "apple_silicon"):
            chosen_quant = "gguf-mix-d200"
        else:
            chosen_quant = eng["default_quant"]
    else:
        chosen_quant = quant

    if chosen_quant not in eng["supported_quants"]:
        raise ValueError(
            f"Unsupported strata quant {chosen_quant!r}; expected one of {eng['supported_quants']} "
            f"(default {eng['default_quant']})."
        )

    # --- Mode 1: Upstream Niko1221/Strata v0.2.44 native GGUF (CUDA / HIP / Intel Arc SYCL / Apple Metal) ---
    if chosen_quant == "gguf-mix-d200":
        if ablate:
            raise ValueError(
                "Upstream Strata v0.2.44 GGUF mode does not support GGUF LoRA abliteration. "
                "Use `--engine llamacpp --ablate` for per-request rank-3 GGUF LoRA, or "
                "`--engine strata --quant 2.18bpw --ablate` on CUDA."
            )
        if breadchonk:
            raise ValueError(
                "Strata GGUF mode does not attach PEFT rsLoRA adapters. Use "
                "`--engine strata --quant fitq2-1.9bpw --breadchonk` on Radeon or `--engine gufo --breadchonk`."
            )

        rel = eng["upstream_release"]
        asset_suffix = _select_strata_v0244_asset(hw)
        archive_name = f"strata-nemochonk-{rel['engine_version']}-{asset_suffix}"
        archive_sha = rel["assets_sha256"][asset_suffix]
        archive_url = f"https://github.com/Niko1221/Strata/releases/download/{rel['tag']}/{archive_name}"
        check_cmd = "shasum -a 256" if hw.os_name == "Darwin" else "sha256sum"

        gguf_repo = catalog["huggingface_repos"]["gguf"]
        models_dir = prefix / "models" / "gguf"
        eng_dir = prefix / "engines" / f"strata-{rel['tag']}"
        is_metal = hw.os_name == "Darwin"
        use_vision = bool(vision and not is_metal)

        patterns = [gguf_repo["gguf_file"]]
        hashes = {gguf_repo["gguf_file"]: gguf_repo["gguf_sha256"]}
        if use_vision:
            patterns.append(gguf_repo["mmproj_file"])
            hashes[gguf_repo["mmproj_file"]] = gguf_repo["mmproj_sha256"]

        downloads = (
            WeightDownload(
                repo_id=gguf_repo["repo_id"],
                revision=gguf_repo["revision"],
                local_dir=str(models_dir),
                allow_patterns=tuple(patterns),
                file_sha256=hashes,
                description="GSQ-RCO mix-d200 GGUF" + (" + BF16 Pixtral projector" if use_vision else ""),
            ),
        )

        install_script = (
            f"set -eu; mkdir -p {shlex.quote(str(eng_dir / 'bin'))}; "
            f"cd {shlex.quote(str(eng_dir))}; "
            f"curl -fsSL {shlex.quote(archive_url)} -o {shlex.quote(archive_name)}; "
            f"echo '{archive_sha}  {archive_name}' | {check_cmd} -c -; "
            f"tar -xzf {shlex.quote(archive_name)} -C {shlex.quote(str(eng_dir))}; "
            f"BIN=$(find {shlex.quote(str(eng_dir))} -name 'strata-nemochonk' -type f | head -n 1); "
            f"chmod +x \"$BIN\"; ln -sf \"$BIN\" {shlex.quote(str(eng_dir / 'bin' / 'strata-nemochonk'))}"
        )
        engine_cmds = (
            BuildCommand(
                cwd=str(prefix),
                cmd=("bash", "-c", install_script),
                description=f"Install verified Niko1221/Strata {rel['tag']} ({archive_name})",
            ),
        )

        ctx = "16384" if (0 < hw.ram_gib < 80.0) else "65536"
        serve_args: list[str] = [
            "--model",
            str(models_dir / gguf_repo["gguf_file"]),
            "--ctx",
            ctx,
            "--host",
            host,
            "--port",
            str(port),
            "--served-model-name",
            "Mistral-NanoChonk-95B-A7B-GSQ-RCO",
        ]
        if use_vision:
            serve_args.extend(["--mmproj", str(models_dir / gguf_repo["mmproj_file"])])

        warnings: list[str] = []
        if is_metal and vision:
            warnings.append("Strata macOS Metal binary does not accept --mmproj; serving text-only.")

        return InstallPlan(
            engine="strata",
            quant=chosen_quant,
            prefix=str(prefix),
            downloads=downloads,
            engine_install_cmds=engine_cmds,
            post_download_cmds=(),
            serve=ServeSpec(
                binary=str(eng_dir / "bin" / "strata-nemochonk"),
                args=tuple(serve_args),
                env={},
                cwd=str(prefix),
                work_dir=str(prefix / "run"),
                health_url=f"http://{host}:{port}/v1/models",
                served_model_id="Mistral-NanoChonk-95B-A7B-GSQ-RCO",
                vision_enabled=use_vision,
            ),
            license_notes=(
                f"Niko1221/Strata ({rel['tag']}) is licensed under {eng['license']}.",
                "GGUF and mmproj-BF16 inherit Mistral 5 Ecosystem Open-Weight License.",
            ),
            warnings=tuple(warnings),
        )

    # --- Mode 2: FITQ 2.0 Radeon HIP (fitq2-1.9bpw / fitq2-3.15bpw) with native --breadchonk ---
    if chosen_quant in ("fitq2-1.9bpw", "fitq2-3.15bpw"):
        if ablate:
            raise ValueError(
                "Strata FITQ 2.0 .strata packs run aligned (the FITQ 2.0 reader skips built-in rank-3 PEFT). "
                "For abliterated serving, use `--engine crucible --quant fitq2-3.15bpw --ablate` (Strix Halo), "
                "`--engine llamacpp --ablate`, or `--engine strata --quant 2.18bpw --ablate` (CUDA)."
            )

        tier_key = chosen_quant.replace("-", "_") + "_strata"
        fitq2_repo = catalog["huggingface_repos"][tier_key]
        vis_repo = catalog["huggingface_repos"]["strata_vision"]

        pack_dir = prefix / "models" / f"strata-{chosen_quant}"
        vis_dir = prefix / "models" / "strata-vision"
        bread_dir = prefix / "models" / "breadchonk-lora"
        rdna_bin_rel = fitq2_repo["rdna_binary_file"]
        pack_file = fitq2_repo["pack_file"]
        s125_file = fitq2_repo["s125_file"]

        downloads_list = [
            WeightDownload(
                repo_id=fitq2_repo["repo_id"],
                revision=fitq2_repo["revision"],
                local_dir=str(pack_dir),
                allow_patterns=(pack_file, s125_file, rdna_bin_rel, "SHA256SUMS"),
                verify_sha256sums=True,
                file_sha256={
                    pack_file: fitq2_repo["pack_sha256"],
                    s125_file: fitq2_repo["s125_sha256"],
                    rdna_bin_rel: fitq2_repo["rdna_binary_sha256"],
                },
                description=f"Strata FITQ 2.0 {chosen_quant} pack + s125 drafter + prebuilt RDNA HIP binary",
            )
        ]
        if vision:
            downloads_list.append(
                WeightDownload(
                    repo_id=vis_repo["repo_id"],
                    revision=vis_repo["revision"],
                    local_dir=str(vis_dir),
                    allow_patterns=(vis_repo["filename"],),
                    file_sha256={vis_repo["filename"]: vis_repo["sha256"]},
                    description="Strata GPU Pixtral Vision encoder pack (1.68 GiB)",
                )
            )
        if breadchonk:
            downloads_list.append(breadchonk_download_spec(catalog, bread_dir))

        bin_path = pack_dir / rdna_bin_rel
        counts_rel = "patches/strata/public_expert_counts.tsv"
        stage_script = (
            f"set -e; "
            f"PKG_DIR=$(python3 -c 'import eurokitty, pathlib; print(pathlib.Path(eurokitty.__file__).resolve().parent)'); "
            f"cp -f \"$PKG_DIR/{counts_rel}\" {shlex.quote(str(pack_dir / 'public_expert_counts.tsv'))}; "
            f"chmod +x {shlex.quote(str(bin_path))}"
        )
        post_cmds = (
            BuildCommand(
                cwd=str(prefix),
                cmd=("bash", "-c", stage_script),
                description="Stage expert routing prior and mark prebuilt multi-arch RDNA binary executable",
            ),
        )

        ram_gib = "33" if hw.ram_gib >= 48.0 else "12"
        serve_args = [
            "serve",
            "--model",
            str(pack_dir / pack_file),
            "--ctx",
            "131072",
            "--spec",
            "1",
            "--s125",
            str(pack_dir / s125_file),
            "--ram-gib",
            ram_gib,
        ]
        if breadchonk:
            serve_args.extend(["--breadchonk", str(bread_dir / "adapter_model.safetensors")])
        if vision:
            serve_args.extend(["--vision", str(vis_dir / vis_repo["filename"]), "--vision-mode", "gpu"])

        warnings = [
            "Strata FITQ 2.0 `strata-nemochonk serve` uses the Strata line protocol (stdin/stdout); "
            f"source build & benchmark harness live at {eng['fitq2_radeon_repo']['repo_url']} "
            f"(@ {eng['fitq2_radeon_repo']['commit'][:9]})."
        ]
        if not hw.amd_gpus:
            warnings.append(
                "Prebuilt multi-arch RDNA binary targets AMD ROCm GPUs (gfx1030/gfx1100/gfx1151/gfx1200)."
            )

        return InstallPlan(
            engine="strata",
            quant=chosen_quant,
            prefix=str(prefix),
            downloads=tuple(downloads_list),
            engine_install_cmds=(),
            post_download_cmds=post_cmds,
            serve=ServeSpec(
                binary=str(bin_path),
                args=tuple(serve_args),
                env={
                    "NCX_EXL3_COUNTS": str(pack_dir / "public_expert_counts.tsv"),
                    "NCX_S125_DEPTH": "2",
                    "NCX_S125_PCUT": "0",
                    "NCX_PP_CHUNK": "0",
                },
                cwd=str(prefix),
                work_dir=str(prefix / "run"),
                health_url=f"http://{host}:{port}/health",
                served_model_id=f"mistral5-nemochonk-nano-{chosen_quant}-strata",
                vision_enabled=vision,
            ),
            license_notes=(
                f"abliter8-ai/strata-fitq2-radeon and abliter8-ai/Strata are licensed under {eng['license']}.",
                "FITQ 2.0 .strata packs, s125, Vision.strata, and BreadChonk rsLoRA inherit Mistral 5 Ecosystem Open-Weight License.",
            ),
            warnings=tuple(warnings),
            checksum_dirs=(str(pack_dir),),
        )

    # --- Mode 3: EXL3 v2 CUDA (2.18bpw, RTX 3090/4090) ---
    if breadchonk:
        raise ValueError(
            "Strata EXL3 2.18bpw CUDA does not attach runtime BreadChonk rsLoRA. "
            "Use `--engine strata --quant fitq2-1.9bpw --breadchonk` on Radeon, "
            "`--engine tensorfold --breadchonk` on CUDA, or `eurokitty breadchonk bake`."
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

    downloads_list = [
        WeightDownload(
            repo_id=exl3_repo["repo_id"],
            revision=exl3_repo["revision"],
            local_dir=str(exl3_dir),
            verify_sha256sums=True,
            description="2.18bpw GSQ-RCO EXL3 checkpoint + embedded s125 MTP overlay",
        ),
    ]
    if ablate:
        downloads_list.append(
            WeightDownload(
                repo_id=lora_repo["repo_id"],
                revision=lora_repo["revision"],
                local_dir=str(lora_dir),
                verify_sha256sums=True,
                description="Rank-3 PEFT Abliteration LoRA minted specifically for 2.18bpw",
            )
        )
    if vision:
        downloads_list.append(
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

    warnings = []
    if hw.amd_gpus and not hw.nvidia_gpus:
        warnings.append("Radeon ROCm builds use Strata HIP path (--quant fitq2-1.9bpw); NVIDIA CUDA builds compile with nvcc.")

    ram_gib = "12.5" if hw.max_nvidia_vram_gib <= 26.0 else "4.0"
    serve_args = [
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
        downloads=tuple(downloads_list),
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
