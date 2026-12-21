"""Install and launch planner for Crucible Strix Halo (upstream & C4 fork)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from eurokitty.detect import HardwareProfile
from eurokitty.engines.base import BuildCommand, InstallPlan, ServeSpec
from eurokitty.weights import WeightDownload


def build_crucible_plan(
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
    eng = catalog["engines"]["crucible"]
    chosen_quant = quant or eng["default_quant"]
    if chosen_quant not in eng["supported_quants"]:
        raise ValueError(f"Unsupported crucible quant {chosen_quant!r}; expected one of {eng['supported_quants']}")

    cruc_repo = catalog["huggingface_repos"]["crucible"]
    base_repo = catalog["huggingface_repos"]["base_model"]
    sidecar_repo = catalog["huggingface_repos"]["sidecar_ablit"]

    base_dir = prefix / "models" / "nemochonk-preview"
    overlay_dir = prefix / "models" / "crucible-overlays"
    ablit_dir = prefix / "models" / "abliteration"
    eng_dir = prefix / "engines" / "crucible"

    base_files = dict(base_repo["files"])
    downloads = [
        WeightDownload(
            repo_id=base_repo["repo_id"],
            revision=base_repo["revision"],
            local_dir=str(base_dir),
            allow_patterns=tuple(base_files.keys()),
            file_sha256=base_files,
            description="Mistral base NemoChonk-Nano-95B-A7B-Preview (includes BF16 Pixtral vision)",
        ),
        WeightDownload(
            repo_id=cruc_repo["repo_id"],
            revision=cruc_repo["revision"],
            local_dir=str(overlay_dir),
            allow_patterns=("SHA256SUMS", "overlays/c4/*", "drafters/c4-mtp-d5-s125.safetensors"),
            verify_sha256sums=True,
            file_sha256={
                "SHA256SUMS": cruc_repo["sha256sums_sha256"],
                "drafters/c4-mtp-d5-s125.safetensors": cruc_repo["draft_s125_sha256"],
            },
            description="Crucible C4 overlay and calibrated s125 depth-5 MTP drafter",
        ),
    ]
    if ablate:
        downloads.append(
            WeightDownload(
                repo_id=sidecar_repo["repo_id"],
                revision=sidecar_repo["revision"],
                local_dir=str(ablit_dir),
                allow_patterns=(sidecar_repo["filename"],),
                file_sha256={sidecar_repo["filename"]: sidecar_repo["sha256"]},
                description="Rank-3 OpenUncensored residual abliteration sidecar (1.03 MB)",
            )
        )

    draft_overlay = overlay_dir / "drafters" / "c4-mtp-d5-s125.safetensors"
    draft_sha = cruc_repo["draft_s125_sha256"]

    if chosen_quant == "stock-s125":
        rel = eng["upstream_release"]
        install_script = (
            f"set -e; mkdir -p {eng_dir}; "
            f"curl -fsSL {rel['url']} -o {eng_dir}/crucible.tar.gz; "
            f"curl -fsSL {rel['sha256sums_url']} -o {eng_dir}/SHA256SUMS; "
            f"(cd {eng_dir} && grep {rel['asset']} SHA256SUMS | sha256sum -c -); "
            f"tar -xzf {eng_dir}/crucible.tar.gz -C {eng_dir} --strip-components=1 || "
            f"tar -xzf {eng_dir}/crucible.tar.gz -C {eng_dir}"
        )
        engine_cmds = (
            BuildCommand(
                cwd=str(prefix),
                cmd=("bash", "-c", install_script),
                description=f"Fetch upstream Crucible {rel['tag']} gfx1151 tarball",
            ),
        )
        bin_path = str(eng_dir / "crucible")
        serve_args: list[str] = [
            "serve",
            str(base_dir),
            "--host",
            host,
            "--port",
            str(port),
            "--draft-overlay",
            str(draft_overlay),
            "--draft-overlay-sha256",
            draft_sha,
        ]
        serve_args.append("--vision" if vision else "--no-vision")
        serve_env: dict[str, str] = {}
    else:
        fork = eng["c4_fork"]
        build_script = (
            f"set -e; mkdir -p {eng_dir.parent}; "
            f"if [ ! -d {eng_dir}/.git ]; then git clone {fork['repo_url']} {eng_dir}; fi; "
            f"git -C {eng_dir} fetch origin && git -C {eng_dir} checkout --detach {fork['commit']}; "
            f"cmake -S {eng_dir} -B {eng_dir}/build -G Ninja -DCMAKE_BUILD_TYPE=Release "
            f"-DGPU_ARCH=gfx1151 -DCMAKE_POSITION_INDEPENDENT_CODE=ON; "
            f"cmake --build {eng_dir}/build -j"
        )
        engine_cmds = (
            BuildCommand(
                cwd=str(prefix),
                cmd=("bash", "-c", build_script),
                description=f"Build pinned abliter8-ai/crucible-strix-halo C4 fork @ {fork['commit'][:9]}",
            ),
        )
        bin_path = str(eng_dir / "build" / "bin" / "crucible")
        serve_args = [
            "serve",
            str(base_dir),
            "--host",
            host,
            "--port",
            str(port),
            "--draft-overlay",
            str(draft_overlay),
            "--draft-overlay-sha256",
            draft_sha,
        ]
        serve_args.append("--vision" if vision else "--no-vision")
        serve_env = {
            "IP575_GSQ_DIR": str(overlay_dir / "overlays" / "c4"),
            "IP575_DRAFT_OVERLAY": str(draft_overlay),
        }

    if ablate:
        serve_args.extend(["--ablate", str(ablit_dir / sidecar_repo["filename"]), "--ablate-mode", "request"])

    warnings: list[str] = []
    if not hw.is_strix_halo:
        warnings.append("Crucible gfx1151 binaries target AMD Strix Halo ROCm hosts.")

    return InstallPlan(
        engine="crucible",
        quant=chosen_quant,
        prefix=str(prefix),
        downloads=tuple(downloads),
        engine_install_cmds=engine_cmds,
        post_download_cmds=(),
        serve=ServeSpec(
            binary=bin_path,
            args=tuple(serve_args),
            env=serve_env,
            cwd=str(prefix),
            work_dir=str(prefix / "run"),
            health_url=f"http://{host}:{port}/health",
            served_model_id="nemochonk-c4" if chosen_quant == "c4" else "nemochonk-s125",
            vision_enabled=vision,
        ),
        license_notes=(
            f"Crucible Strix Halo is licensed under {eng['license']}.",
            "Base model and Crucible overlays inherit Mistral 5 Ecosystem Open-Weight License.",
        ),
        warnings=tuple(warnings),
        checksum_dirs=(str(overlay_dir),),
    )
