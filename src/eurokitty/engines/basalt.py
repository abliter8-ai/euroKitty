"""Install and launch planner for abliter8-ai/basalt (Blackwell EXL3 & native FITQ 2.0 runtime)."""

from __future__ import annotations

from pathlib import Path
import shlex
from typing import Any

from eurokitty.detect import HardwareProfile
from eurokitty.engines.base import BuildCommand, InstallPlan, ServeSpec
from eurokitty.weights import WeightDownload


def build_basalt_plan(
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
    eng = catalog["engines"]["basalt"]
    low_mem_spark = hw.is_dgx_spark and 0 < hw.ram_gib < 48.0
    low_vram_dgpu = not hw.is_dgx_spark and 0 < hw.max_nvidia_vram_gib < 20.0
    default_q = "2.18bpw" if (low_mem_spark or low_vram_dgpu) else eng["default_quant"]
    chosen_quant = quant or default_q
    if chosen_quant not in eng["supported_quants"]:
        raise ValueError(f"Unsupported basalt quant {chosen_quant!r}; expected one of {eng['supported_quants']}")
    if breadchonk:
        raise ValueError(
            "Basalt .basalt packs do not load runtime PEFT LoRA adapters. For BreadChonk v3.0, use "
            "`--engine strata --quant fitq2-1.9bpw --breadchonk`, `--engine hyperflare --quant fitq2-3.15bpw-loaf`, "
            "`--engine tensorfold --breadchonk`, or `eurokitty breadchonk bake`."
        )

    is_fitq2 = chosen_quant.startswith("fitq2-")
    commit = eng["pinned_commit"]
    eng_dir = prefix / "engines" / "basalt"
    ablit_dir = prefix / "models" / "abliteration"
    sidecar_repo = catalog["huggingface_repos"]["sidecar_ablit"]

    downloads: list[WeightDownload] = []
    if is_fitq2:
        tier_key = chosen_quant.replace("-", "_") + "_basalt"
        fitq2_repo = catalog["huggingface_repos"][tier_key]
        pack_name = fitq2_repo["pack_file"]
        meta_name = fitq2_repo["meta_file"]
        models_dir = prefix / "models" / f"basalt-{chosen_quant}"
        patterns = [pack_name, meta_name, "SHA256SUMS"]
        hashes = {
            pack_name: fitq2_repo["pack_sha256"],
            meta_name: fitq2_repo["meta_sha256"],
        }
        if ablate:
            ablit_file = fitq2_repo["abliteration_edit_file"]
            patterns.append(ablit_file)
            hashes[ablit_file] = fitq2_repo["abliteration_edit_sha256"]
            ablit_path = models_dir / ablit_file
        else:
            ablit_path = ablit_dir / sidecar_repo["filename"]

        downloads.append(
            WeightDownload(
                repo_id=fitq2_repo["repo_id"],
                revision=fitq2_repo["revision"],
                local_dir=str(models_dir),
                allow_patterns=tuple(patterns),
                verify_sha256sums=True,
                file_sha256=hashes,
                description=f"Basalt native FITQ 2.0 {chosen_quant} vision pack"
                + (" + per-request abliteration sidecar" if ablate else ""),
            )
        )
        # FITQ 2.0 requires the native feat/fitq2-sm121-kernels source build pinned at commit
        install_script = (
            f"set -e; mkdir -p {shlex.quote(str(eng_dir / 'bin'))}; "
            f"if [ ! -d {shlex.quote(str(eng_dir / 'src' / '.git'))} ]; then "
            f"git clone {shlex.quote(eng['repo_url'])} {shlex.quote(str(eng_dir / 'src'))}; fi; "
            f"git -C {shlex.quote(str(eng_dir / 'src'))} fetch origin && "
            f"git -C {shlex.quote(str(eng_dir / 'src'))} checkout --detach {commit}; "
            f"cmake -S {shlex.quote(str(eng_dir / 'src'))} -B {shlex.quote(str(eng_dir / 'src' / 'build'))} "
            f"-DCMAKE_BUILD_TYPE=Release; "
            f"cmake --build {shlex.quote(str(eng_dir / 'src' / 'build'))} -j --target basalt; "
            f"cp -f {shlex.quote(str(eng_dir / 'src' / 'build' / 'basalt'))} {shlex.quote(str(eng_dir / 'bin' / 'basalt'))} "
            f"|| cp -f {shlex.quote(str(eng_dir / 'src' / 'bin' / 'basalt'))} {shlex.quote(str(eng_dir / 'bin' / 'basalt'))}"
        )
        served_model_id = f"Mistral5-Nemochonk-Nano-{chosen_quant.upper()}-BASALT"
    else:
        basalt_repo = catalog["huggingface_repos"]["basalt"]
        pack_meta = basalt_repo["files"][chosen_quant]
        pack_name = pack_meta["filename"]
        models_dir = prefix / "models" / "basalt"
        ablit_path = ablit_dir / sidecar_repo["filename"]
        downloads.append(
            WeightDownload(
                repo_id=basalt_repo["repo_id"],
                revision=basalt_repo["revision"],
                local_dir=str(models_dir),
                allow_patterns=(pack_name, "SHA256SUMS"),
                verify_sha256sums=True,
                file_sha256={pack_name: pack_meta["sha256"]},
                description=f"Basalt v8 native EXL3 pack ({chosen_quant}, 5-draft MTP + Pixtral vision)",
            )
        )
        if ablate:
            downloads.append(
                WeightDownload(
                    repo_id=sidecar_repo["repo_id"],
                    revision=sidecar_repo["revision"],
                    local_dir=str(ablit_dir),
                    allow_patterns=(sidecar_repo["filename"],),
                    file_sha256={sidecar_repo["filename"]: sidecar_repo["sha256"]},
                    description="Rank-3 OpenUncensored per-request sidecar (1.03 MB)",
                )
            )

        arch = hw.arch
        install_script = (
            f"set -e; mkdir -p {eng_dir}/bin; "
            f"ASSET_URL=$(curl -fsSL https://api.github.com/repos/abliter8-ai/basalt/releases/latest 2>/dev/null "
            f"| python3 -c \"import json,sys; d=json.load(sys.stdin); print(next((a['browser_download_url'] for a in d.get('assets',[]) if 'linux-{arch}' in a['name'] and a['name'].endswith('.tar.gz')), ''))\" 2>/dev/null || true); "
            f"if [ -n \"$ASSET_URL\" ]; then "
            f"  curl -fsSL \"$ASSET_URL\" -o {eng_dir}/basalt.tar.gz && tar -xzf {eng_dir}/basalt.tar.gz -C {eng_dir}; "
            f"  exit 0; "
            f"fi; "
            f"if [ ! -d {eng_dir}/src/.git ]; then git clone {eng['repo_url']} {eng_dir}/src; fi; "
            f"git -C {eng_dir}/src fetch origin && git -C {eng_dir}/src checkout --detach {commit}; "
            f"cmake -S {eng_dir}/src -B {eng_dir}/src/build -DCMAKE_BUILD_TYPE=Release; "
            f"cmake --build {eng_dir}/src/build -j --target basalt; "
            f"cp -f {eng_dir}/src/build/basalt {eng_dir}/bin/basalt || cp -f {eng_dir}/src/bin/basalt {eng_dir}/bin/basalt"
        )
        served_model_id = f"NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-{chosen_quant}"

    engine_cmds = (
        BuildCommand(
            cwd=str(prefix),
            cmd=("bash", "-c", install_script),
            description=(
                f"Build Basalt FITQ 2.0 binary at pinned commit {commit[:9]}"
                if is_fitq2
                else f"Install Basalt binary (GitHub Release or pinned commit {commit[:9]})"
            ),
        ),
    )

    bin_path = str(eng_dir / "bin" / "basalt")
    args: list[str] = ["serve", str(models_dir / pack_name)]
    if is_fitq2 and len(hw.nvidia_gpus) >= 2 and not hw.is_dgx_spark and hw.max_nvidia_vram_gib < 32.0:
        args.extend(["--gpu", "0,1", "--gpu-mode", "split"])
    args.extend(
        [
            "--vision",
            "dynamic" if vision else "off",
            "--max-context",
            "8192" if is_fitq2 and hw.max_nvidia_vram_gib < 32.0 else "131072",
            "--kv",
            "fp8",
            "--spec",
            "6",
            "--host",
            host,
            "--port",
            str(port),
        ]
    )
    if ablate:
        args.extend(["--ablate", str(ablit_path), "--ablate-mode", "request"])

    warnings: list[str] = []
    if hw.nvidia_gpus and max(g.sm_num for g in hw.nvidia_gpus) < 120:
        warnings.append("Basalt targets Blackwell GPUs (sm_120/sm_121); consider Strata or llama.cpp for Ampere/Ada.")

    return InstallPlan(
        engine="basalt",
        quant=chosen_quant,
        prefix=str(prefix),
        downloads=tuple(downloads),
        engine_install_cmds=engine_cmds,
        post_download_cmds=(),
        serve=ServeSpec(
            binary=bin_path,
            args=tuple(args),
            env={"CUDA_DEVICE_ORDER": "PCI_BUS_ID"},
            cwd=str(prefix),
            work_dir=str(prefix / "run"),
            health_url=f"http://{host}:{port}/health",
            served_model_id=served_model_id,
            vision_enabled=vision,
        ),
        license_notes=(
            f"abliter8-ai/basalt is licensed under {eng['license']}.",
            "Basalt EXL3/FITQ 2.0 packs and abliteration sidecar inherit Mistral 5 Ecosystem Open-Weight License.",
        ),
        warnings=tuple(warnings),
        checksum_dirs=(str(models_dir),),
    )
