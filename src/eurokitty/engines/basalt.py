"""Install and launch planner for abliter8-ai/basalt (Blackwell EXL3 & native FITQ 2.0 runtime)."""

from __future__ import annotations

from pathlib import Path
import shlex
from typing import Any

from eurokitty.detect import HardwareProfile
from eurokitty.engines.base import (
    BuildCommand,
    InstallPlan,
    ResolvedReleaseAsset,
    ServeSpec,
    resolve_github_latest_release,
)
from eurokitty.weights import WeightDownload

_ARCH_MAP = {
    "x86_64": "x64",
    "amd64": "x64",
    "x64": "x64",
    "aarch64": "arm64",
    "arm64": "arm64",
}


def _basalt_platform_key(hw: HardwareProfile) -> str | None:
    arch = _ARCH_MAP.get(hw.arch.lower())
    if not arch:
        return None
    os_name = hw.os_name.lower()
    if os_name.startswith("win"):
        return f"windows-{arch}"
    if os_name == "linux":
        return f"linux-{arch}"
    return None


def _build_basalt_install_script(
    eng: dict[str, Any], hw: HardwareProfile, eng_dir: Path
) -> tuple[str, str, str]:
    commit = eng["pinned_commit"]
    release_tag = eng["pinned_release"]
    repo_url = eng["repo_url"]
    repo_base = repo_url.removesuffix(".git")
    q_eng = shlex.quote(str(eng_dir))
    q_bin_dir = shlex.quote(str(eng_dir / "bin"))
    q_bin = shlex.quote(str(eng_dir / "bin" / "basalt"))
    q_src = shlex.quote(str(eng_dir / "src"))
    q_build = shlex.quote(str(eng_dir / "src" / "build"))
    q_repo = shlex.quote(repo_url)

    platform_key = _basalt_platform_key(hw)
    asset = eng.get("release_assets", {}).get(platform_key) if platform_key else None
    resolved: ResolvedReleaseAsset | None = None
    if asset and platform_key:
        if eng.get("release_strategy") == "latest":
            resolved = resolve_github_latest_release(
                repo_url=repo_url,
                platform_key=platform_key,
                fallback_tag=release_tag,
                fallback_filename=asset["filename"],
                fallback_sha256=asset["sha256"],
                asset_prefix="basalt-",
            )
        else:
            resolved = ResolvedReleaseAsset(
                tag=release_tag,
                filename=asset["filename"],
                url=f"{repo_base}/releases/download/{release_tag}/{asset['filename']}",
                sha256=asset["sha256"],
                source="catalog-fallback",
            )

    prebuilt_block = ""
    if resolved:
        asset_name = resolved.filename
        asset_sha256 = resolved.sha256
        asset_url = resolved.url
        q_archive = shlex.quote(str(eng_dir / asset_name))
        q_url = shlex.quote(asset_url)
        if asset_name.endswith(".tar.gz"):
            prebuilt_block = (
                f"if curl -fsSL {q_url} -o {q_archive}; then "
                f"echo '{asset_sha256}  '{q_archive} | sha256sum -c -; "
                f"tar -xzf {q_archive} -C {q_eng} --strip-components=1; "
                f"rm -f {q_archive}; "
                f"test -x {q_bin}; "
                f"(cd {q_eng} && uv sync); "
                f"exit 0; "
                f"fi; "
            )
        elif asset_name.endswith(".zip"):
            unpack_py = shlex.quote(
                "import pathlib, shutil, sys, zipfile; "
                "arc, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]); "
                "zf = zipfile.ZipFile(arc); "
                "roots = {pathlib.PurePosixPath(m).parts[0] for m in zf.namelist() if m and not m.startswith('/')}; "
                "strip = len(roots) == 1; "
                "[("
                "dst.joinpath(*pathlib.PurePosixPath(i.filename).parts[1:] if strip else pathlib.PurePosixPath(i.filename).parts).mkdir(parents=True, exist_ok=True) "
                "if i.is_dir() else ("
                "p := dst.joinpath(*pathlib.PurePosixPath(i.filename).parts[1:] if strip else pathlib.PurePosixPath(i.filename).parts), "
                "p.parent.mkdir(parents=True, exist_ok=True), "
                "p.write_bytes(zf.read(i))"
                ")) for i in zf.infolist() if (not strip or len(pathlib.PurePosixPath(i.filename).parts) > 1)]"
            )
            prebuilt_block = (
                f"if curl -fsSL {q_url} -o {q_archive}; then "
                f"echo '{asset_sha256}  '{q_archive} | sha256sum -c -; "
                f"python3 -c {unpack_py} {q_archive} {q_eng}; "
                f"rm -f {q_archive}; "
                f"test -f {q_bin} || test -f {shlex.quote(str(eng_dir / 'bin' / 'basalt.exe'))}; "
                f"(cd {q_eng} && uv sync); "
                f"exit 0; "
                f"fi; "
            )

    checkout_ref = shlex.quote(resolved.tag) if (resolved and resolved.source == "github-latest") else commit
    source_fallback = (
        f"if [ ! -d {shlex.quote(str(eng_dir / 'src' / '.git'))} ]; then "
        f"git clone {q_repo} {q_src}; fi; "
        f"git -C {q_src} fetch --tags origin && git -C {q_src} checkout --detach {checkout_ref}; "
        f"cmake -S {q_src} -B {q_build} -DCMAKE_BUILD_TYPE=Release; "
        f"cmake --build {q_build} -j --target basalt; "
        f"cp -f {shlex.quote(str(eng_dir / 'src' / 'build' / 'basalt'))} {q_bin} "
        f"|| cp -f {shlex.quote(str(eng_dir / 'src' / 'bin' / 'basalt'))} {q_bin}"
    )
    resolved_tag = resolved.tag if resolved else release_tag
    resolved_source = resolved.source if resolved else "catalog-fallback"
    return f"set -eu; mkdir -p {q_bin_dir}; {prebuilt_block}{source_fallback}", resolved_tag, resolved_source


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
    release_tag = eng["pinned_release"]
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
        served_model_id = f"NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-{chosen_quant}"

    # Unified prebuilt-first install (resolves latest abliter8-ai/basalt release + SHA256SUMS, falling back to pinned)
    install_script, resolved_tag, resolved_source = _build_basalt_install_script(eng, hw, eng_dir)

    engine_cmds = (
        BuildCommand(
            cwd=str(prefix),
            cmd=("bash", "-c", install_script),
            description=f"Install Basalt {resolved_tag} binary ({resolved_source}, SHA-256 verified, fallback {commit[:9]})",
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
