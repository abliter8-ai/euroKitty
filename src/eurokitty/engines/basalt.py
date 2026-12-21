"""Install and launch planner for abliter8-ai/basalt (Blackwell EXL3 runtime)."""

from __future__ import annotations

from pathlib import Path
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

    basalt_repo = catalog["huggingface_repos"]["basalt"]
    sidecar_repo = catalog["huggingface_repos"]["sidecar_ablit"]
    pack_name = f"nemochonk-nano-gsq-rco-exl3-{chosen_quant}.basalt"
    models_dir = prefix / "models" / "basalt"
    ablit_dir = prefix / "models" / "abliteration"
    eng_dir = prefix / "engines" / "basalt"

    downloads = [
        WeightDownload(
            repo_id=basalt_repo["repo_id"],
            revision=basalt_repo.get("revision", "main"),
            local_dir=str(models_dir),
            allow_patterns=(pack_name, "SHA256SUMS"),
            verify_sha256sums=True,
            description=f"Basalt v8 native EXL3 pack ({chosen_quant}, 5-draft MTP + Pixtral vision)",
        )
    ]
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

    commit = eng["pinned_commit"]
    arch = hw.arch
    # Prefer published GitHub Release tarball matching `linux-<arch>` when present;
    # otherwise fall back cleanly to commit-pinned source build at d801dcab6.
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
    engine_cmds = (
        BuildCommand(
            cwd=str(prefix),
            cmd=("bash", "-c", install_script),
            description=f"Install Basalt binary (GitHub Release or pinned commit {commit[:9]})",
        ),
    )

    bin_path = str(eng_dir / "bin" / "basalt")
    args: list[str] = [
        "serve",
        str(models_dir / pack_name),
        "--vision",
        "dynamic" if vision else "off",
        "--max-context",
        "131072",
        "--kv",
        "fp8",
        "--spec",
        "6",
        "--host",
        host,
        "--port",
        str(port),
    ]
    if ablate:
        args.extend(["--ablate", str(ablit_dir / sidecar_repo["filename"]), "--ablate-mode", "request"])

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
            served_model_id=f"NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-{chosen_quant}",
            vision_enabled=vision,
        ),
        license_notes=(
            f"abliter8-ai/basalt is licensed under {eng['license']}.",
            "Basalt EXL3 packs and abliteration sidecar inherit Mistral 5 Ecosystem Open-Weight License.",
        ),
        warnings=tuple(warnings),
        checksum_dirs=(str(models_dir),),
    )
