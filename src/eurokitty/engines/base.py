"""Shared install-plan dataclasses, script rendering, and execution helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import shlex
import subprocess
from typing import Any

from eurokitty.weights import WeightDownload, execute_downloads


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
