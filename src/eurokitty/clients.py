"""Optional install and endpoint wiring helpers for omp (`omp.sh`) and Open WebUI."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import subprocess
from typing import Any, Callable
import urllib.parse
import urllib.request

OMP_INSTALL_CMD = "curl -fsSL https://omp.sh/install | sh"
_MARKER_BEGIN = "  # BEGIN eurokitty"
_MARKER_END = "  # END eurokitty"


@dataclass(frozen=True)
class EndpointInfo:
    base_url: str
    model_id: str
    vision_enabled: bool = True
    ablit_model_id: str | None = None
    context_window: int = 131072
    source: str = "defaults"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_v1_url(url: str) -> str:
    clean = url.strip().rstrip("/")
    parsed = urllib.parse.urlsplit(clean)
    host = parsed.hostname or "127.0.0.1"
    if host == "0.0.0.0":
        netloc = f"127.0.0.1:{parsed.port}" if parsed.port else "127.0.0.1"
        parsed = parsed._replace(netloc=netloc)
    path = parsed.path.rstrip("/")
    if not path.endswith("/v1"):
        path = f"{path}/v1" if path else "/v1"
    return urllib.parse.urlunsplit(parsed._replace(path=path, query="", fragment=""))


def rewrite_docker_host(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    host = (parsed.hostname or "").lower()
    if host in {"127.0.0.1", "localhost", "0.0.0.0"}:
        netloc = f"host.docker.internal:{parsed.port}" if parsed.port else "host.docker.internal"
        return urllib.parse.urlunsplit(parsed._replace(netloc=netloc))
    return url


def _infer_context_window(
    args: list[str],
    *,
    default_ctx: int = 131072,
    config_files: dict[str, str] | None = None,
) -> int:
    ctx_flags = {"--max-context", "--ctx", "--context", "-c", "--total-capacity"}
    for idx, tok in enumerate(args):
        if tok in ctx_flags and idx + 1 < len(args) and str(args[idx + 1]).isdigit():
            return int(args[idx + 1])
    if config_files:
        for text in config_files.values():
            m = re.search(r"(?m)^\s*max-model-len:\s*(\d+)\b", text)
            if m:
                return int(m.group(1))
    return default_ctx


def resolve_endpoint(
    prefix: Path,
    *,
    base_url: str | None = None,
    model_id: str | None = None,
) -> EndpointInfo:
    manifest_path = Path(prefix).expanduser() / "install-manifest.json"
    resolved_url = "http://127.0.0.1:8080/v1"
    resolved_model = "NemoChonk-Nano-95B-A7B-GSQ-RCO"
    vision = True
    ablit_model: str | None = None
    ctx = 131072
    source = "defaults"

    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        serve = manifest.get("serve", {})
        health = str(serve.get("health_url", "")).strip()
        if health:
            parts = urllib.parse.urlsplit(health)
            resolved_url = normalize_v1_url(f"{parts.scheme}://{parts.netloc}")
        if serve.get("served_model_id"):
            resolved_model = str(serve["served_model_id"])
        vision = bool(serve.get("vision_enabled", True))
        args = [str(a) for a in serve.get("args", [])]
        default_ctx = 1048576 if manifest.get("engine") == "hyperflare" else 131072
        ctx = _infer_context_window(args, default_ctx=default_ctx, config_files=serve.get("config_files"))
        for i in range(len(args) - 1):
            if args[i] == "--ablate-mode" and args[i + 1] == "request":
                ablit_model = f"{resolved_model}-ablit"
                break
        source = str(manifest_path)

    if base_url:
        resolved_url = normalize_v1_url(base_url)
    if model_id:
        resolved_model = model_id.strip()
        if ablit_model is not None:
            ablit_model = f"{resolved_model}-ablit"

    return EndpointInfo(
        base_url=resolved_url,
        model_id=resolved_model,
        vision_enabled=vision,
        ablit_model_id=ablit_model,
        context_window=ctx,
        source=source,
    )


def _format_omp_model(model_id: str, label: str, endpoint: EndpointInfo) -> list[str]:
    inputs = ["text", "image"] if endpoint.vision_enabled else ["text"]
    lines = [
        f"      - id: {json.dumps(model_id)}",
        f"        name: {json.dumps(label)}",
        "        reasoning: true",
        "        input:",
    ]
    for kind in inputs:
        lines.append(f"          - {kind}")
    lines.extend(
        [
            f"        contextWindow: {endpoint.context_window}",
            "        maxTokens: 16384",
        ]
    )
    return lines


def render_omp_provider_block(endpoint: EndpointInfo) -> str:
    lines = [
        _MARKER_BEGIN,
        "  eurokitty:",
        f"    baseUrl: {endpoint.base_url}",
        "    api: openai-completions",
        "    auth: none",
        "    discovery:",
        "      type: openai-models-list",
        "    models:",
    ]
    lines.extend(_format_omp_model(endpoint.model_id, f"{endpoint.model_id} (euroKitty)", endpoint))
    if endpoint.ablit_model_id:
        lines.extend(
            _format_omp_model(
                endpoint.ablit_model_id,
                f"{endpoint.ablit_model_id} (euroKitty abliterated)",
                endpoint,
            )
        )
    lines.append(_MARKER_END)
    return "\n".join(lines)


def merge_omp_models_yml(existing_text: str, provider_block: str) -> str:
    marker_rx = re.compile(
        r"^[ \t]*# BEGIN eurokitty\n.*?^[ \t]*# END eurokitty\n?",
        flags=re.M | re.S,
    )
    block = provider_block.rstrip("\n") + "\n"
    if not existing_text.strip():
        merged = "providers:\n" + block
    elif marker_rx.search(existing_text):
        merged = marker_rx.sub(block, existing_text, count=1)
    else:
        prov_rx = re.compile(r"^providers:[ \t]*\n?", flags=re.M)
        m = prov_rx.search(existing_text)
        if m:
            merged = existing_text[: m.end()] + block + existing_text[m.end() :]
        else:
            sep = "" if existing_text.endswith("\n") else "\n"
            merged = existing_text + sep + "\nproviders:\n" + block

    try:
        import yaml  # type: ignore

        yaml.safe_load(merged)
    except ModuleNotFoundError:
        pass
    except Exception as exc:
        raise ValueError(f"Generated invalid models.yml YAML: {exc}") from exc
    return merged


def connect_omp(
    endpoint: EndpointInfo,
    *,
    omp_config: Path = Path("~/.omp/agent/models.yml"),
    install: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    cfg_path = Path(omp_config).expanduser()
    existing = cfg_path.read_text(encoding="utf-8") if cfg_path.is_file() else ""
    block = render_omp_provider_block(endpoint)
    merged = merge_omp_models_yml(existing, block)

    actions: list[str] = []
    if install:
        if shutil.which("omp"):
            actions.append("omp already installed; skipping install script")
        else:
            actions.append(OMP_INSTALL_CMD)
            if not dry_run:
                subprocess.run(["sh", "-c", OMP_INSTALL_CMD], check=True)

    backup_path: str | None = None
    actions.append(f"write {cfg_path}")
    if not dry_run:
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        if cfg_path.is_file():
            bak = cfg_path.with_name(cfg_path.name + ".bak")
            shutil.copy2(cfg_path, bak)
            backup_path = str(bak)
        cfg_path.write_text(merged, encoding="utf-8")

    return {
        "client": "omp",
        "dry_run": dry_run,
        "omp_config": str(cfg_path),
        "backup_path": backup_path,
        "actions": actions,
        "models_yml": merged,
        "next_commands": [
            "omp models eurokitty",
            f"omp --model eurokitty/{endpoint.model_id}",
        ],
    }


def merge_openwebui_openai_config(
    cfg: dict[str, Any],
    endpoint: EndpointInfo,
    *,
    docker_host: bool = False,
) -> dict[str, Any]:
    target_url = rewrite_docker_host(endpoint.base_url) if docker_host else endpoint.base_url
    urls = list(cfg.get("OPENAI_API_BASE_URLS", []))
    keys = list(cfg.get("OPENAI_API_KEYS", []))
    confs = {str(k): dict(v) for k, v in dict(cfg.get("OPENAI_API_CONFIGS", {})).items()}

    while len(keys) < len(urls):
        keys.append("")

    match_idx: int | None = None
    for idx, url in enumerate(urls):
        conf = confs.get(str(idx), {})
        if conf.get("prefix_id") == "eurokitty" or url.rstrip("/") == target_url.rstrip("/"):
            match_idx = idx
            break

    entry_conf = {
        "enable": True,
        "prefix_id": "eurokitty",
        "tags": [{"name": "eurokitty"}],
    }
    if match_idx is not None:
        urls[match_idx] = target_url
        if not keys[match_idx]:
            keys[match_idx] = "sk-eurokitty-local"
        existing_conf = dict(confs.get(str(match_idx), {}))
        existing_conf.update(entry_conf)
        confs[str(match_idx)] = existing_conf
    else:
        new_idx = len(urls)
        urls.append(target_url)
        keys.append("sk-eurokitty-local")
        confs[str(new_idx)] = entry_conf

    return {
        "ENABLE_OPENAI_API": True,
        "OPENAI_API_BASE_URLS": urls,
        "OPENAI_API_KEYS": keys,
        "OPENAI_API_CONFIGS": confs,
    }


def _owui_http(
    base_url: str,
    path: str,
    token: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + path
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=body,
        method="POST" if body is not None else "GET",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def connect_openwebui_existing(
    endpoint: EndpointInfo,
    *,
    owui_url: str,
    owui_token: str | None = None,
    docker_host: bool = False,
    dry_run: bool = False,
    http_call: Callable[[str, str, str, dict[str, Any] | None], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    token = (owui_token or os.environ.get("OWUI_API_KEY", "")).strip()
    if not token:
        raise ValueError("Open WebUI admin API key required via --owui-token or OWUI_API_KEY environment variable.")
    caller = http_call or _owui_http
    current = caller(owui_url, "/openai/config", token, None)
    updated = merge_openwebui_openai_config(current, endpoint, docker_host=docker_host)
    if not dry_run:
        caller(owui_url, "/openai/config/update", token, updated)
    return {
        "client": "openwebui",
        "mode": "existing",
        "dry_run": dry_run,
        "owui_url": owui_url.rstrip("/"),
        "configured_url": rewrite_docker_host(endpoint.base_url) if docker_host else endpoint.base_url,
        "total_connections": len(updated["OPENAI_API_BASE_URLS"]),
        "updated_config": updated,
    }


def install_openwebui(
    endpoint: EndpointInfo,
    *,
    prefix: Path,
    method: str = "docker",
    variant: str = "slim",
    owui_port: int = 3000,
    dry_run: bool = False,
) -> dict[str, Any]:
    prefix_path = Path(prefix).expanduser()
    env_file = prefix_path / "config" / "openwebui.env"
    existing_secret = None
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("WEBUI_SECRET_KEY="):
                existing_secret = line.split("=", 1)[1].strip()
                break

    if method == "docker":
        tag = "slim" if variant == "slim" else "main"
        target_url = rewrite_docker_host(endpoint.base_url)
        cmd = [
            "docker",
            "run",
            "-d",
            "-p",
            f"{owui_port}:8080",
            "--add-host=host.docker.internal:host-gateway",
            "-v",
            "open-webui:/app/backend/data",
            "--env-file",
            str(env_file),
            "-e",
            f"OPENAI_API_BASE_URL={target_url}",
            "-e",
            "OPENAI_API_KEY=sk-eurokitty-local",
            "--name",
            "open-webui",
            "--restart",
            "always",
            f"ghcr.io/open-webui/open-webui:{tag}",
        ]
        if not dry_run:
            secret = existing_secret or secrets.token_hex(32)
            env_file.parent.mkdir(parents=True, exist_ok=True)
            env_file.write_text(f"WEBUI_SECRET_KEY={secret}\n", encoding="utf-8")
            env_file.chmod(0o600)
            subprocess.run(cmd, check=True)
        return {
            "client": "openwebui",
            "mode": "install-docker",
            "dry_run": dry_run,
            "owui_url": f"http://127.0.0.1:{owui_port}",
            "openai_api_base_url": target_url,
            "env_file": str(env_file),
            "command": " ".join(shlex.quote(c) for c in cmd),
        }

    if method == "uvx":
        data_dir = prefix_path / "open-webui-data"
        serve_sh = prefix_path / "bin" / "serve-openwebui.sh"
        script = "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                f"export OPENAI_API_BASE_URL={shlex.quote(endpoint.base_url)}",
                "export OPENAI_API_KEY=sk-eurokitty-local",
                f"export DATA_DIR={shlex.quote(str(data_dir))}",
                f"export PORT={owui_port}",
                'exec uvx --python 3.12 open-webui@latest serve "$@"',
                "",
            ]
        )
        if not dry_run:
            data_dir.mkdir(parents=True, exist_ok=True)
            serve_sh.parent.mkdir(parents=True, exist_ok=True)
            serve_sh.write_text(script, encoding="utf-8")
            serve_sh.chmod(0o755)
        return {
            "client": "openwebui",
            "mode": "install-uvx",
            "dry_run": dry_run,
            "owui_url": f"http://127.0.0.1:{owui_port}",
            "openai_api_base_url": endpoint.base_url,
            "launcher_path": str(serve_sh),
            "launcher_script": script,
        }

    raise ValueError(f"Unsupported Open WebUI install method {method!r}; use 'docker' or 'uvx'.")
