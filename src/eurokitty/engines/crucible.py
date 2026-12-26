"""Install and launch planner for Crucible Strix Halo (upstream v0.59.0, C4, full-k54, & FITQ 2.0)."""

from __future__ import annotations

from pathlib import Path
import shlex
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
    breadchonk: bool = False,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> InstallPlan:
    del drafter
    eng = catalog["engines"]["crucible"]
    chosen_quant = quant or eng["default_quant"]
    if chosen_quant not in eng["supported_quants"]:
        raise ValueError(f"Unsupported crucible quant {chosen_quant!r}; expected one of {eng['supported_quants']}")
    if breadchonk:
        raise ValueError(
            "Crucible does not load runtime PEFT LoRA adapters. For BreadChonk v3.0, use "
            "`--engine strata --quant fitq2-3.15bpw --breadchonk`, `--engine gufo --breadchonk`, "
            "`--engine hyperflare --quant fitq2-3.15bpw-loaf`, or `eurokitty breadchonk bake`."
        )

    warnings: list[str] = []
    if not hw.is_strix_halo:
        warnings.append("Crucible gfx1151 binaries target AMD Strix Halo ROCm hosts.")

    # --- Pure FITQ 2.0 Wave32 (OutMode=1) Crucible path ---
    if chosen_quant in ("fitq2-3.15bpw", "fitq2-1.9bpw"):
        tier_key = chosen_quant.replace("-", "_") + "_crucible"
        fitq2_repo = catalog["huggingface_repos"][tier_key]
        model_dir = prefix / "models" / f"crucible-{chosen_quant}"
        eng_dir = prefix / "engines" / "crucible-fitq2"
        tarball = fitq2_repo["runtime_tarball"]
        tarball_sha = fitq2_repo["runtime_tarball_sha256"]

        patterns = [
            "SHA256SUMS",
            "*.json",
            "*.jinja",
            "*.py",
            "LICENSE.md",
            "model-*.safetensors",
            "mtp-s125-bf16-overlay.safetensors",
            tarball,
        ]
        file_hashes: dict[str, str] = {tarball: tarball_sha}
        if ablate:
            ablit_file = fitq2_repo["abliteration_edit_file"]
            patterns.append(ablit_file)
            file_hashes[ablit_file] = fitq2_repo["abliteration_edit_sha256"]

        downloads = (
            WeightDownload(
                repo_id=fitq2_repo["repo_id"],
                revision=fitq2_repo["revision"],
                local_dir=str(model_dir),
                allow_patterns=tuple(patterns),
                verify_sha256sums=True,
                file_sha256=file_hashes,
                description=(
                    f"Crucible FITQ 2.0 {chosen_quant} safetensors + s125 MTP + prebuilt gfx1151 runtime"
                    + (" + per-request abliteration sidecar" if ablate else "")
                ),
            ),
        )

        extract_script = (
            f"set -e; mkdir -p {shlex.quote(str(eng_dir))}; "
            f"tar -xzf {shlex.quote(str(model_dir / tarball))} -C {shlex.quote(str(eng_dir))}; "
            f"chmod +x {shlex.quote(str(eng_dir / 'bin' / 'crucible'))}"
        )
        post_cmds = (
            BuildCommand(
                cwd=str(prefix),
                cmd=("bash", "-c", extract_script),
                description=f"Extract verified {tarball} (feat/fitq2-gfx1151 @ {eng['fitq2_fork']['commit'][:9]})",
            ),
        )

        is_64g_tier = 0 < hw.ram_gib < 96.0
        streams = "4" if is_64g_tier else "16"
        serve_args: list[str] = [
            "serve",
            str(model_dir),
            "--host",
            host,
            "--port",
            str(port),
            "--no-update-check",
            "--no-vision",
            "--streams",
            streams,
            "--ctx",
            "16384",
            "--mtp-window",
            "131072",
            "--lookup",
            "7",
            "--fit",
            "auto",
            "--conversation-cache-mib",
            "2048",
            "--memory-reserve-gib",
            "8",
            "--model-id",
            f"nemochonk-{chosen_quant}-crucible",
        ]
        if ablate:
            serve_args.extend(
                [
                    "--ablate",
                    str(model_dir / fitq2_repo["abliteration_edit_file"]),
                    "--ablate-mode",
                    "request",
                ]
            )
        if vision:
            warnings.append(
                "Crucible FITQ 2.0 checkpoints are text-only; serving with --no-vision "
                "(use --quant c4 or --quant full-k54 for BF16 Pixtral vision)."
            )
        warnings.append(
            f"Prebuilt {tarball} targets Fedora/ROCm gfx1151; source build available on "
            f"{eng['fitq2_fork']['repo_url']} ({eng['fitq2_fork']['branch']} @ {eng['fitq2_fork']['commit'][:9]})."
        )

        return InstallPlan(
            engine="crucible",
            quant=chosen_quant,
            prefix=str(prefix),
            downloads=downloads,
            engine_install_cmds=(),
            post_download_cmds=post_cmds,
            serve=ServeSpec(
                binary=str(eng_dir / "bin" / "crucible"),
                args=tuple(serve_args),
                env={},
                cwd=str(prefix),
                work_dir=str(prefix / "run"),
                health_url=f"http://{host}:{port}/health",
                served_model_id=f"nemochonk-{chosen_quant}-crucible",
                vision_enabled=False,
            ),
            license_notes=(
                f"Crucible Strix Halo (feat/fitq2-gfx1151) is licensed under {eng['license']}.",
                "FITQ 2.0 weights and abliteration sidecar inherit Mistral 5 Ecosystem Open-Weight License.",
            ),
            warnings=tuple(warnings),
            checksum_dirs=(str(model_dir),),
        )

    # --- Base + Overlay Crucible paths (c4, full-k54, stock-s125) ---
    cruc_repo = catalog["huggingface_repos"]["crucible"]
    base_repo = catalog["huggingface_repos"]["base_model"]
    sidecar_repo = catalog["huggingface_repos"]["sidecar_ablit"]

    base_dir = prefix / "models" / "nemochonk-preview"
    overlay_dir = prefix / "models" / "crucible-overlays"
    trunk_dir = prefix / "models" / "crucible-full-k54"
    ablit_dir = prefix / "models" / "abliteration"
    eng_dir = prefix / "engines" / "crucible"

    base_files = dict(base_repo["files"])
    downloads_list = [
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
    if chosen_quant == "full-k54":
        k54_repo = catalog["huggingface_repos"]["crucible_full_k54"]
        downloads_list.append(
            WeightDownload(
                repo_id=k54_repo["repo_id"],
                revision=k54_repo["revision"],
                local_dir=str(trunk_dir),
                allow_patterns=("trunk.safetensors", "trunk.safetensors.index.json", "SHA256SUMS"),
                verify_sha256sums=True,
                file_sha256={
                    "trunk.safetensors": k54_repo["trunk_sha256"],
                    "trunk.safetensors.index.json": k54_repo["index_sha256"],
                },
                description="Crucible full-k54 calibrated EXL3 trunk sidecar (1.88 GB)",
            )
        )
    if ablate:
        downloads_list.append(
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

    if chosen_quant in ("stock-s125", "full-k54"):
        rel = eng["upstream_release"]
        install_script = (
            f"set -e; mkdir -p {eng_dir}; "
            f"curl -fsSL {rel['url']} -o {eng_dir}/{rel['asset']}; "
            f"echo '{rel['sha256']}  {eng_dir}/{rel['asset']}' | sha256sum -c -; "
            f"tar -xzf {eng_dir}/{rel['asset']} -C {eng_dir} --strip-components=1 || "
            f"tar -xzf {eng_dir}/{rel['asset']} -C {eng_dir}"
        )
        engine_cmds = (
            BuildCommand(
                cwd=str(prefix),
                cmd=("bash", "-c", install_script),
                description=f"Fetch upstream Crucible {rel['tag']} gfx1151 tarball (SHA-256 verified)",
            ),
        )
        bin_path = str(eng_dir / "crucible")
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
        serve_env: dict[str, str] = {"CRUCIBLE_NEMO_TRUNK": str(trunk_dir)} if chosen_quant == "full-k54" else {}
        served_id = "nemochonk-full-k54" if chosen_quant == "full-k54" else "nemochonk-s125"
        checksum_dirs = (str(overlay_dir), str(trunk_dir)) if chosen_quant == "full-k54" else (str(overlay_dir),)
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
        served_id = "nemochonk-c4"
        checksum_dirs = (str(overlay_dir),)

    if ablate:
        serve_args.extend(["--ablate", str(ablit_dir / sidecar_repo["filename"]), "--ablate-mode", "request"])

    return InstallPlan(
        engine="crucible",
        quant=chosen_quant,
        prefix=str(prefix),
        downloads=tuple(downloads_list),
        engine_install_cmds=engine_cmds,
        post_download_cmds=(),
        serve=ServeSpec(
            binary=bin_path,
            args=tuple(serve_args),
            env=serve_env,
            cwd=str(prefix),
            work_dir=str(prefix / "run"),
            health_url=f"http://{host}:{port}/health",
            served_model_id=served_id,
            vision_enabled=vision,
        ),
        license_notes=(
            f"Crucible Strix Halo is licensed under {eng['license']}.",
            "Base model and Crucible overlays inherit Mistral 5 Ecosystem Open-Weight License.",
        ),
        warnings=tuple(warnings),
        checksum_dirs=checksum_dirs,
    )
