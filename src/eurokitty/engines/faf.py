"""Install and launch planner for Cheblan/faf and pure-FITQ 2.0 faf on AMD Strix Halo."""

from __future__ import annotations

from pathlib import Path
import shlex
from typing import Any

from eurokitty.detect import HardwareProfile
from eurokitty.engines.base import BuildCommand, InstallPlan, ServeSpec
from eurokitty.weights import WeightDownload


def build_faf_plan(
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
    eng = catalog["engines"]["faf"]
    chosen_quant = quant or eng["default_quant"]
    if chosen_quant not in eng["supported_quants"]:
        raise ValueError(f"Unsupported faf quant {chosen_quant!r}; expected one of {eng['supported_quants']}")
    if breadchonk:
        raise ValueError(
            "faf .faf packs do not load runtime PEFT LoRA adapters. For BreadChonk v3.0, use "
            "`--engine strata --quant fitq2-3.15bpw --breadchonk`, `--engine gufo --breadchonk`, "
            "`--engine hyperflare --quant fitq2-3.15bpw-loaf`, or `eurokitty breadchonk bake`."
        )

    base_repo = catalog["huggingface_repos"]["base_model"]
    faf_repo = catalog["huggingface_repos"]["faf"]
    is_fitq2 = chosen_quant == "fitq2-3.15bpw"
    models_dir = prefix / "models" / ("faf-fitq2-3.15bpw" if is_fitq2 else "faf")
    config_path = prefix / "config" / ("faf-fitq2-server.conf" if is_fitq2 else "faf-server.conf")

    downloads: list[WeightDownload] = []
    if is_fitq2:
        fitq2_repo = catalog["huggingface_repos"]["fitq2_3.15bpw_faf"]
        weights_file = fitq2_repo["weights_file"]
        downloads.append(
            WeightDownload(
                repo_id=fitq2_repo["repo_id"],
                revision=fitq2_repo["revision"],
                local_dir=str(models_dir),
                allow_patterns=(weights_file, "SHA256SUMS"),
                verify_sha256sums=True,
                file_sha256={
                    weights_file: fitq2_repo["weights_sha256"],
                    "SHA256SUMS": fitq2_repo["sha256sums_sha256"],
                },
                description="Pure-FITQ 2.0 3.15bpw .faf pack (37.99 GiB, -12.35 GiB vs speedy_ht4)",
            )
        )
        if vision:
            downloads.append(
                WeightDownload(
                    repo_id=faf_repo["repo_id"],
                    revision=faf_repo["revision"],
                    local_dir=str(models_dir),
                    allow_patterns=(faf_repo["vision_file"],),
                    file_sha256={faf_repo["vision_file"]: faf_repo["vision_sha256"]},
                    description="Pixtral vision.faf encoder for faf-server",
                )
            )
    else:
        weights_file = faf_repo["weights_file"]
        patterns = [weights_file]
        faf_hashes = {weights_file: faf_repo["weights_sha256"]}
        if vision:
            patterns.append(faf_repo["vision_file"])
            faf_hashes[faf_repo["vision_file"]] = faf_repo["vision_sha256"]
        downloads.append(
            WeightDownload(
                repo_id=faf_repo["repo_id"],
                revision=faf_repo["revision"],
                local_dir=str(models_dir),
                allow_patterns=tuple(patterns),
                file_sha256=faf_hashes,
                description="faf quantized weights and optional vision encoder",
            )
        )

    downloads.append(
        WeightDownload(
            repo_id=base_repo["repo_id"],
            revision=base_repo["revision"],
            local_dir=str(models_dir),
            allow_patterns=("tekken.json",),
            file_sha256={"tekken.json": base_repo["tekken_sha256"]},
            description="Mistral 5 tekken.json tokenizer for faf-server",
        )
    )

    if is_fitq2:
        fork = eng["fitq2_fork"]
        faf_src = prefix / "engines" / "faf-fitq2"
        bin_path = str(faf_src / "build" / "faf-server")
        build_script = (
            f"set -e; mkdir -p {shlex.quote(str(faf_src.parent))}; "
            f"if [ ! -d {shlex.quote(str(faf_src / '.git'))} ]; then "
            f"git clone {shlex.quote(fork['repo_url'])} {shlex.quote(str(faf_src))}; fi; "
            f"git -C {shlex.quote(str(faf_src))} fetch origin && "
            f"git -C {shlex.quote(str(faf_src))} checkout --detach {fork['commit']}; "
            f"cmake -S {shlex.quote(str(faf_src))} -B {shlex.quote(str(faf_src / 'build'))} -G Ninja "
            f"-DCMAKE_BUILD_TYPE=Release; "
            f"cmake --build {shlex.quote(str(faf_src / 'build'))} --target faf-server -j"
        )
        engine_cmds = (
            BuildCommand(
                cwd=str(prefix),
                cmd=("bash", "-c", build_script),
                description=f"Build abliter8-ai/fastasfuck FITQ 2.0 HIP/WMMA fork @ {fork['commit'][:9]} ({eng['license']})",
            ),
        )
        served_model_id = "nemochonk-fitq2-3.15bpw"
        checksum_dirs: tuple[str, ...] = (str(models_dir),)
    else:
        tag = eng["release_tag"]
        bin_path = eng["binary_default"]
        install_script = (
            f"set -e; "
            f"if command -v faf-server >/dev/null 2>&1; then exit 0; fi; "
            f"TMP=$(mktemp -d); trap 'rm -rf \"$TMP\"' EXIT; cd \"$TMP\"; "
            f"curl -fsSL https://github.com/Cheblan/faf/releases/download/{tag}/SHA256SUMS -o SHA256SUMS; "
            f"if command -v dpkg >/dev/null 2>&1; then "
            f"  PKG=faf_{tag}_amd64.deb; curl -fsSL https://github.com/Cheblan/faf/releases/download/{tag}/$PKG -o $PKG; "
            f"  grep \"$PKG\" SHA256SUMS | sha256sum -c -; sudo dpkg -i $PKG; "
            f"elif command -v rpm >/dev/null 2>&1; then "
            f"  PKG=faf-{tag}-1.x86_64.rpm; curl -fsSL https://github.com/Cheblan/faf/releases/download/{tag}/$PKG -o $PKG; "
            f"  grep \"$PKG\" SHA256SUMS | sha256sum -c -; sudo rpm -Uvh $PKG; "
            f"elif command -v pacman >/dev/null 2>&1; then "
            f"  PKG=faf-{tag}-1-x86_64.pkg.tar.zst; curl -fsSL https://github.com/Cheblan/faf/releases/download/{tag}/$PKG -o $PKG; "
            f"  grep \"$PKG\" SHA256SUMS | sha256sum -c -; sudo pacman -U --noconfirm $PKG; "
            f"else "
            f"  echo 'Install faf {tag} OCI image: {eng['oci_image']}' >&2; exit 1; "
            f"fi"
        )
        engine_cmds = (
            BuildCommand(
                cwd=str(prefix),
                cmd=("bash", "-c", install_script),
                description=f"Install upstream Cheblan/faf {tag} package ({eng['license']})",
            ),
        )
        served_model_id = "nemochonk-gsq-rco"
        checksum_dirs = ()

    is_64g_tier = 0 < hw.ram_gib < 96.0
    total_slots = "4" if is_64g_tier else "8"
    total_capacity = "65536" if is_64g_tier else "131072"

    conf_lines = [
        "# Generated by eurokitty for Cheblan/faf",
        f"vision = {'on' if vision else 'off'}",
        "kv-cache = q8",
        "mtp = on",
        "low-memory = adapt",
    ]
    if is_64g_tier:
        conf_lines.append("prompt-cache = on")
    if ablate:
        conf_lines.append("uncensor = on")

    args: list[str] = [
        "--config",
        str(config_path),
        "--host",
        host,
        "--port",
        str(port),
        "--model-id",
        served_model_id,
        "--weights",
        str(models_dir / weights_file),
        "--tokenizer",
        str(models_dir / "tekken.json"),
        "--total-slots",
        total_slots,
        "--slot-capacity",
        "16384",
        "--total-capacity",
        total_capacity,
    ]

    warnings: list[str] = []
    if not hw.is_strix_halo:
        warnings.append("faf targets AMD Strix Halo (gfx1151) Linux hosts.")
    if is_fitq2:
        warnings.append(
            "Pure-FITQ 2.0 3.15bpw .faf (37.99 GiB, -12.35 GiB vs speedy_ht4) requires ROCm clang++ (FAF_ROCM_ROOT) "
            "to compile abliter8-ai/fastasfuck feat/fitq2-wmma."
        )

    return InstallPlan(
        engine="faf",
        quant=chosen_quant,
        prefix=str(prefix),
        downloads=tuple(downloads),
        engine_install_cmds=engine_cmds,
        post_download_cmds=(),
        serve=ServeSpec(
            binary=bin_path,
            args=tuple(args),
            env={},
            cwd=str(prefix),
            work_dir=str(prefix / "run"),
            health_url=f"http://{host}:{port}/health",
            served_model_id=served_model_id,
            vision_enabled=vision,
            config_files={str(config_path): "\n".join(conf_lines) + "\n"},
        ),
        license_notes=(
            f"Cheblan/faf (and abliter8-ai/fastasfuck) is licensed under {eng['license']} (copyleft applies if modified and served over a network).",
            "Weights & vision.faf inherit Mistral 5 Ecosystem Open-Weight License (Attribution: 2026 - Mistral).",
        ),
        warnings=tuple(warnings),
        checksum_dirs=checksum_dirs,
    )
