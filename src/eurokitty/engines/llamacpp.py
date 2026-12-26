"""Install and launch planner for universal ggml-org/llama.cpp fallback (pinned b13723)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from eurokitty.detect import HardwareProfile
from eurokitty.engines.base import BuildCommand, InstallPlan, ServeSpec
from eurokitty.weights import WeightDownload


def estimate_n_cpu_moe(hw: HardwareProfile) -> int | None:
    """Estimate --n-cpu-moe layer offload count for discrete NVIDIA GPUs < 52 GiB."""
    if not hw.nvidia_gpus or hw.is_dgx_spark:
        return None
    vram = hw.total_nvidia_vram_gib
    if vram >= 52.0:
        return None
    if vram >= 28.0:
        return 23
    return 30


def build_llamacpp_plan(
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
    eng = catalog["engines"]["llamacpp"]
    chosen_quant = quant or eng["default_quant"]
    if chosen_quant not in eng["supported_quants"]:
        raise ValueError(f"Unsupported llamacpp quant {chosen_quant!r}; expected one of {eng['supported_quants']}")
    if breadchonk:
        raise ValueError(
            "llama.cpp requires GGUF-format LoRA adapters and cannot load raw PEFT safetensors directly. "
            "Use `--engine strata --quant fitq2-1.9bpw --breadchonk`, `--engine gufo --breadchonk`, "
            "`--engine tensorfold --breadchonk`, or `--engine hyperflare --quant fitq2-3.15bpw-loaf`."
        )

    gguf_repo = catalog["huggingface_repos"]["gguf"]
    models_dir = prefix / "models" / "gguf"
    eng_dir = prefix / "engines" / "llamacpp"

    patterns = [gguf_repo["gguf_file"]]
    main_hashes = {gguf_repo["gguf_file"]: gguf_repo["gguf_sha256"]}
    if vision:
        patterns.append(gguf_repo["mmproj_file"])
        main_hashes[gguf_repo["mmproj_file"]] = gguf_repo["mmproj_sha256"]

    downloads: tuple[WeightDownload, ...] = (
        WeightDownload(
            repo_id=gguf_repo["repo_id"],
            revision=gguf_repo["revision"],
            local_dir=str(models_dir),
            allow_patterns=tuple(patterns),
            file_sha256=main_hashes,
            description="GSQ-RCO mix-d200 GGUF + BF16 Pixtral projector",
        ),
    )

    if hw.os_name == "Darwin":
        asset_filter = "macos-arm64.tar.gz"
    elif hw.nvidia_gpus and hw.arch == "aarch64":
        asset_filter = "ubuntu-cuda-13.5-arm64.tar.gz"
    elif hw.nvidia_gpus and hw.arch == "x86_64":
        asset_filter = "ubuntu-cuda-13.5-x64.tar.gz"
    elif hw.arch == "aarch64":
        asset_filter = "ubuntu-arm64.tar.gz"
    else:
        asset_filter = "ubuntu-x64.tar.gz"

    # Always pin a verified build release (releases/latest on ggml-org/llama.cpp can point to non-binary tags like v1.2.0).
    tag = eng["lora_release"]
    archive = f"llama-{tag}-bin-{asset_filter}"
    url = f"{eng['repo_url'].removesuffix('.git')}/releases/download/{tag}/{archive}"
    checksum = eng["lora_release_sha256"][asset_filter]
    check = "shasum -a 256" if hw.os_name == "Darwin" else "sha256sum"
    install_script = (
        f"set -eu; curl -fsSL {url} -o {archive}; "
        f"echo '{checksum}  {archive}' | {check} -c -; "
        f"tar -xzf {archive}"
    )
    server = eng_dir / f"llama-{tag}" / "llama-server"

    adapter = gguf_repo["lora_file"]
    if ablate:
        downloads = (
            WeightDownload(
                repo_id=gguf_repo["repo_id"],
                revision=gguf_repo["revision"],
                local_dir=str(models_dir),
                allow_patterns=(adapter,),
                file_sha256={adapter: gguf_repo["lora_sha256"]},
                description="mix-d200 rank-3 GGUF abliteration LoRA",
            ),
            *downloads,
        )

    engine_cmds = (
        BuildCommand(
            cwd=str(eng_dir),
            cmd=("bash", "-c", install_script),
            description=f"Install SHA-256 verified ggml-org/llama.cpp {tag} binary ({eng['license']})",
        ),
    )

    n_cpu_moe = estimate_n_cpu_moe(hw)
    low_mem_mac = hw.os_name == "Darwin" and hw.ram_gib < 80.0
    ctx = "8192" if (n_cpu_moe is not None or low_mem_mac) else "16384"
    args: list[str] = [
        "-m",
        str(models_dir / gguf_repo["gguf_file"]),
        "-c",
        ctx,
        "-ngl",
        "99",
        "-fa",
        "on",
    ]
    if low_mem_mac:
        args.append("--no-warmup")
    args.extend(
        [
            "--host",
            host,
            "--port",
            str(port),
        ]
    )
    if vision:
        args.extend(["--mmproj", str(models_dir / gguf_repo["mmproj_file"])])
    if n_cpu_moe is not None:
        args.extend(["--n-cpu-moe", str(n_cpu_moe), "-t", "8"])

    env: dict[str, str] = {}
    if hw.nvidia_gpus:
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        if max(g.sm_num for g in hw.nvidia_gpus) >= 120:
            env["GGML_CUDA_MMQ_PREC"] = "q8"

    warnings: list[str] = []
    if low_mem_mac and vision:
        warnings.append(
            "64 GB Apple Silicon Metal caps wired GPU memory near 51.84 GiB; 48.10 GiB GGUF + "
            "3.14 GiB BF16 projector + KV can exceed that limit unless --no-vision or higher "
            "iogpu.wired_limit_mb is used."
        )
    if ablate:
        # --lora-init-without-apply alone leaves the server request default at 1.
        args.extend(["--lora-scaled", f"{models_dir / adapter}:0", "--lora-init-without-apply"])
        warnings.append(
            'Aligned by default. Add "lora": [{"id": 0, "scale": 1.0}] to the request body '
            "on /completion or /v1/chat/completions to apply the adapter."
        )

    return InstallPlan(
        engine="llamacpp",
        quant=chosen_quant,
        prefix=str(prefix),
        downloads=downloads,
        engine_install_cmds=engine_cmds,
        post_download_cmds=(),
        serve=ServeSpec(
            binary=str(server),
            args=tuple(args),
            env=env,
            cwd=str(prefix),
            work_dir=str(prefix / "run"),
            health_url=f"http://{host}:{port}/health",
            served_model_id="Mistral-NanoChonk-95B-A7B-GSQ-RCO",
            vision_enabled=vision,
        ),
        license_notes=(
            f"ggml-org/llama.cpp ({tag}) is licensed under {eng['license']}.",
            "GGUF and mmproj-BF16 inherit Mistral 5 Ecosystem Open-Weight License.",
        ),
        warnings=tuple(warnings),
    )
