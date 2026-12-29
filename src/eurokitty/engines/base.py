"""Shared install-plan dataclasses, script rendering, and execution helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
from typing import Any
import urllib.error
import urllib.request

from eurokitty.weights import WeightDownload, execute_downloads

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_GITHUB_REPO_RE = re.compile(r"^https?://github\.com/([^/]+/[^/]+?)(?:\.git)?/?$")


@dataclass(frozen=True)
class ResolvedReleaseAsset:
    tag: str
    filename: str
    url: str
    sha256: str
    source: str  # "github-latest" | "catalog-fallback"


def _github_get_bytes(url: str, *, accept: str, timeout: float) -> bytes:
    headers = {"Accept": accept, "User-Agent": "euroKitty"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _parse_sha256sums(text: str, filename: str) -> str | None:
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        digest, name = parts[0], parts[1].lstrip("*")
        if (name == filename or Path(name).name == filename) and _SHA256_RE.fullmatch(digest):
            return digest.lower()
    return None


def resolve_github_latest_release(
    *,
    repo_url: str,
    platform_key: str,
    fallback_tag: str,
    fallback_filename: str,
    fallback_sha256: str,
    asset_prefix: str = "",
    timeout: float = 5.0,
) -> ResolvedReleaseAsset:
    """Resolve the latest GitHub release archive and SHA-256 for a forked engine, falling back to the catalog pin."""
    repo_base = repo_url.removesuffix(".git").rstrip("/")
    fallback = ResolvedReleaseAsset(
        tag=fallback_tag,
        filename=fallback_filename,
        url=f"{repo_base}/releases/download/{fallback_tag}/{fallback_filename}",
        sha256=fallback_sha256,
        source="catalog-fallback",
    )
    if os.environ.get("EUROKITTY_OFFLINE") == "1" or os.environ.get("EUROKITTY_PINNED_RELEASES") == "1":
        return fallback
    match = _GITHUB_REPO_RE.match(repo_url.strip())
    if not match:
        return fallback
    slug = match.group(1)
    try:
        raw = _github_get_bytes(
            f"https://api.github.com/repos/{slug}/releases/latest",
            accept="application/vnd.github+json",
            timeout=timeout,
        )
        payload = json.loads(raw.decode("utf-8"))
        tag = payload.get("tag_name")
        if not isinstance(tag, str) or not tag:
            return fallback
        assets = payload.get("assets") or []
        suffixes = (f"-{platform_key}.tar.gz", f"-{platform_key}.zip")
        target = next(
            (
                a
                for a in assets
                if isinstance(a, dict)
                and isinstance(a.get("name"), str)
                and a["name"].startswith(asset_prefix)
                and a["name"].endswith(suffixes)
                and isinstance(a.get("browser_download_url"), str)
            ),
            None,
        )
        if not target:
            return fallback
        sums_asset = next((a for a in assets if isinstance(a, dict) and a.get("name") == "SHA256SUMS"), None)
        manifest_asset = next((a for a in assets if isinstance(a, dict) and a.get("name") == "release.json"), None)
        sha256: str | None = None
        if sums_asset and isinstance(sums_asset.get("browser_download_url"), str):
            sums_text = _github_get_bytes(
                sums_asset["browser_download_url"],
                accept="application/octet-stream",
                timeout=timeout,
            ).decode("utf-8", errors="replace")
            sha256 = _parse_sha256sums(sums_text, target["name"])
        if sha256 is None and manifest_asset and isinstance(manifest_asset.get("browser_download_url"), str):
            manifest = json.loads(
                _github_get_bytes(
                    manifest_asset["browser_download_url"],
                    accept="application/octet-stream",
                    timeout=timeout,
                ).decode("utf-8")
            )
            for item in manifest.get("assets", []):
                if item.get("name") == target["name"] and _SHA256_RE.fullmatch(str(item.get("sha256", ""))):
                    sha256 = str(item["sha256"]).lower()
                    break
        if sha256 is None:
            return fallback
        return ResolvedReleaseAsset(
            tag=tag,
            filename=target["name"],
            url=target["browser_download_url"],
            sha256=sha256,
            source="github-latest",
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError, urllib.error.URLError):
        return fallback


@dataclass(frozen=True)
class BuildCommand:
    cwd: str
    cmd: tuple[str, ...]
    description: str
    env: dict[str, str] = field(default_factory=dict)

    def shell_line(self) -> str:
        prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(self.env.items()))
        body = " ".join(shlex.quote(arg) for arg in self.cmd)
        return f"{prefix} {body}".strip() if prefix else body


@dataclass(frozen=True)
class ServeSpec:
    binary: str
    args: tuple[str, ...]
    env: dict[str, str]
    cwd: str
    work_dir: str
    health_url: str
    served_model_id: str
    vision_enabled: bool = True
    config_files: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class InstallPlan:
    engine: str
    quant: str
    prefix: str
    downloads: tuple[WeightDownload, ...]
    engine_install_cmds: tuple[BuildCommand, ...]
    post_download_cmds: tuple[BuildCommand, ...]
    serve: ServeSpec
    license_notes: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    checksum_dirs: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "quant": self.quant,
            "prefix": self.prefix,
            "downloads": [asdict(d) for d in self.downloads],
            "engine_install_cmds": [
                {"description": c.description, "cwd": c.cwd, "cmd": list(c.cmd), "env": dict(c.env)}
                for c in self.engine_install_cmds
            ],
            "post_download_cmds": [
                {"description": c.description, "cwd": c.cwd, "cmd": list(c.cmd), "env": dict(c.env)}
                for c in self.post_download_cmds
            ],
            "serve": {
                "binary": self.serve.binary,
                "args": list(self.serve.args),
                "env": dict(self.serve.env),
                "cwd": self.serve.cwd,
                "work_dir": self.serve.work_dir,
                "health_url": self.serve.health_url,
                "served_model_id": self.serve.served_model_id,
                "vision_enabled": self.serve.vision_enabled,
                "config_files": dict(self.serve.config_files),
            },
            "license_notes": list(self.license_notes),
            "warnings": list(self.warnings),
            "checksum_dirs": list(self.checksum_dirs),
        }


def render_serve_script(serve: ServeSpec) -> str:
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"cd {shlex.quote(serve.cwd)}",
    ]
    for key in sorted(serve.env):
        lines.append(f"export {key}={shlex.quote(serve.env[key])}")
    quoted_args = " \\\n  ".join(shlex.quote(a) for a in serve.args)
    if quoted_args:
        lines.append(f"exec {shlex.quote(serve.binary)} \\\n  {quoted_args} \"$@\"")
    else:
        lines.append(f"exec {shlex.quote(serve.binary)} \"$@\"")
    lines.append("")
    return "\n".join(lines)


def render_systemd_unit(serve_script: str) -> str:
    return "\n".join(
        [
            "[Unit]",
            "Description=euroKitty Mistral 5 NemoChonk-Nano 95B-A7B Inference Server",
            "After=network-online.target",
            "",
            "[Service]",
            "Type=simple",
            f"ExecStart={serve_script}",
            "Restart=on-failure",
            "RestartSec=5",
            "LimitNOFILE=524288",
            "",
            "[Install]",
            "WantedBy=default.target",
            "",
        ]
    )


def _run_commands(cmds: tuple[BuildCommand, ...], dry_run: bool) -> list[str]:
    recorded: list[str] = []
    for item in cmds:
        recorded.append(f"({item.cwd}) {item.shell_line()}")
        if dry_run:
            continue
        Path(item.cwd).mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update(item.env)
        subprocess.run(list(item.cmd), cwd=item.cwd, env=env, check=True)
    return recorded


def materialise_install(
    plan: InstallPlan,
    *,
    dry_run: bool = False,
    install_systemd: bool = False,
) -> dict[str, Any]:
    """Execute or render all install steps, write config/launcher, and save manifest."""
    prefix = Path(plan.prefix).expanduser()
    bin_dir = prefix / "bin"
    serve_script_path = bin_dir / "serve.sh"
    manifest_path = prefix / "install-manifest.json"
    systemd_path = Path("~/.config/systemd/user/eurokitty.service").expanduser()

    engine_steps = _run_commands(plan.engine_install_cmds, dry_run=dry_run)
    download_steps = execute_downloads(plan.downloads, dry_run=dry_run)
    post_steps = _run_commands(plan.post_download_cmds, dry_run=dry_run)

    serve_script = render_serve_script(plan.serve)
    systemd_text = render_systemd_unit(str(serve_script_path)) if install_systemd else None

    if not dry_run:
        prefix.mkdir(parents=True, exist_ok=True)
        bin_dir.mkdir(parents=True, exist_ok=True)
        Path(plan.serve.work_dir).mkdir(parents=True, exist_ok=True)
        for file_path, content in plan.serve.config_files.items():
            fp = Path(file_path)
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")
        serve_script_path.write_text(serve_script, encoding="utf-8")
        serve_script_path.chmod(0o755)
        manifest_path.write_text(json.dumps(plan.to_dict(), indent=2) + "\n", encoding="utf-8")
        if systemd_text is not None:
            systemd_path.parent.mkdir(parents=True, exist_ok=True)
            systemd_path.write_text(systemd_text, encoding="utf-8")

    return {
        "dry_run": dry_run,
        "engine": plan.engine,
        "quant": plan.quant,
        "prefix": str(prefix),
        "serve_script_path": str(serve_script_path),
        "manifest_path": str(manifest_path),
        "systemd_path": str(systemd_path) if install_systemd else None,
        "engine_steps": engine_steps,
        "download_steps": download_steps,
        "post_steps": post_steps,
        "serve_script": serve_script,
        "systemd_unit": systemd_text,
        "config_files": dict(plan.serve.config_files),
    }
