"""Tests for optional omp and Open WebUI install and connection helpers."""

import json
from pathlib import Path

import pytest

from eurokitty.cli import main as cli_main
from eurokitty.clients import (
    EndpointInfo,
    connect_omp,
    connect_openwebui_existing,
    install_openwebui,
    merge_omp_models_yml,
    merge_openwebui_openai_config,
    render_omp_provider_block,
    resolve_endpoint,
)


def test_resolve_endpoint_from_manifest_and_overrides(tmp_path: Path) -> None:
    manifest = {
        "engine": "basalt",
        "quant": "2.18bpw",
        "serve": {
            "health_url": "http://0.0.0.0:8090/health",
            "served_model_id": "NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw",
            "vision_enabled": True,
            "args": ["--max-context", "131072", "--ablate-mode", "request"],
        },
    }
    (tmp_path / "install-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    ep = resolve_endpoint(tmp_path)
    assert ep.base_url == "http://127.0.0.1:8090/v1"
    assert ep.model_id == "NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw"
    assert ep.ablit_model_id == "NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw-ablit"
    assert ep.vision_enabled is True
    assert ep.context_window == 131072

    ep_over = resolve_endpoint(tmp_path / "missing", base_url="http://127.0.0.1:9001", model_id="custom-id")
    assert ep_over.base_url == "http://127.0.0.1:9001/v1"
    assert ep_over.model_id == "custom-id"
    assert ep_over.ablit_model_id is None

    hf_dir = tmp_path / "hf"
    hf_dir.mkdir()
    (hf_dir / "install-manifest.json").write_text(
        json.dumps(
            {
                "engine": "hyperflare",
                "quant": "3.16bpw",
                "serve": {
                    "health_url": "http://127.0.0.1:8080/v1/models",
                    "served_model_id": "NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.16bpw",
                    "vision_enabled": True,
                    "args": ["run", "eurokitty/nemochonk-exl3-3.16bpw", "--host", "127.0.0.1", "--port", "8080"],
                },
            }
        ),
        encoding="utf-8",
    )
    ep_hf = resolve_endpoint(hf_dir)
    assert ep_hf.context_window == 1048576

    rad_dir = tmp_path / "rad"
    rad_dir.mkdir()
    (rad_dir / "install-manifest.json").write_text(
        json.dumps(
            {
                "engine": "radiance",
                "quant": "iq8r",
                "serve": {
                    "health_url": "http://127.0.0.1:8080/v1/models",
                    "served_model_id": "nemochonk-nano-iq8r",
                    "vision_enabled": False,
                    "args": ["run", "--config", "/config/radiance.yaml"],
                    "config_files": {"radiance.yaml": "models:\n  nemochonk-nano-iq8r:\n    max-model-len: 16384\n"},
                },
            }
        ),
        encoding="utf-8",
    )
    ep_rad = resolve_endpoint(rad_dir)
    assert ep_rad.context_window == 16384
    assert ep_rad.vision_enabled is False
    assert ep_rad.ablit_model_id is None


def test_omp_merge_and_idempotent_write(tmp_path: Path) -> None:
    ep = EndpointInfo(
        base_url="http://127.0.0.1:8080/v1",
        model_id="NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw",
        vision_enabled=True,
        ablit_model_id="NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw-ablit",
        context_window=131072,
    )
    existing = """# User existing omp models
providers:
  other-local:
    baseUrl: http://127.0.0.1:11434/v1
    api: openai-completions
"""
    cfg = tmp_path / "models.yml"
    cfg.write_text(existing, encoding="utf-8")

    dry = connect_omp(ep, omp_config=cfg, install=True, dry_run=True)
    assert dry["dry_run"] is True
    assert "other-local:" in dry["models_yml"]
    assert "eurokitty:" in dry["models_yml"]
    assert "NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw-ablit" in dry["models_yml"]
    assert cfg.read_text(encoding="utf-8") == existing

    res1 = connect_omp(ep, omp_config=cfg, install=False, dry_run=False)
    assert res1["backup_path"].endswith("models.yml.bak")
    first_txt = cfg.read_text(encoding="utf-8")
    assert first_txt.count("# BEGIN eurokitty") == 1

    # Re-running updates in place without duplicating blocks or losing other providers
    ep2 = EndpointInfo(base_url="http://127.0.0.1:9999/v1", model_id="model-v2", vision_enabled=False)
    connect_omp(ep2, omp_config=cfg, install=False, dry_run=False)
    second_txt = cfg.read_text(encoding="utf-8")
    assert second_txt.count("# BEGIN eurokitty") == 1
    assert "http://127.0.0.1:9999/v1" in second_txt
    assert "http://127.0.0.1:8080/v1" not in second_txt
    assert "other-local:" in second_txt

    fresh = merge_omp_models_yml("", render_omp_provider_block(ep))
    assert fresh.startswith("providers:\n")


def test_openwebui_existing_merge_and_install(tmp_path: Path) -> None:
    ep = EndpointInfo(base_url="http://127.0.0.1:8080/v1", model_id="nemochonk")
    initial = {
        "ENABLE_OPENAI_API": True,
        "OPENAI_API_BASE_URLS": ["https://api.example.com/v1"],
        "OPENAI_API_KEYS": ["sk-existing"],
        "OPENAI_API_CONFIGS": {"0": {"enable": True, "prefix_id": "other"}},
    }
    posts: list[dict] = []

    def fake_http(_url: str, path: str, _token: str, body: dict | None = None) -> dict:
        if path == "/openai/config":
            return initial
        assert path == "/openai/config/update"
        assert body is not None
        posts.append(body)
        return {"status": True}

    res = connect_openwebui_existing(
        ep,
        owui_url="http://127.0.0.1:3000",
        owui_token="test-token",
        docker_host=True,
        dry_run=False,
        http_call=fake_http,
    )
    assert res["configured_url"] == "http://host.docker.internal:8080/v1"
    assert len(posts) == 1
    assert posts[0]["OPENAI_API_BASE_URLS"] == [
        "https://api.example.com/v1",
        "http://host.docker.internal:8080/v1",
    ]

    # Updating again updates index 1 in place
    twice = merge_openwebui_openai_config(posts[0], EndpointInfo(base_url="http://127.0.0.1:8085/v1", model_id="nemochonk"), docker_host=True)
    assert len(twice["OPENAI_API_BASE_URLS"]) == 2
    assert twice["OPENAI_API_BASE_URLS"][1] == "http://host.docker.internal:8085/v1"

    docker_res = install_openwebui(ep, prefix=tmp_path, method="docker", variant="slim", owui_port=3000, dry_run=True)
    assert "ghcr.io/open-webui/open-webui:slim" in docker_res["command"]
    assert "--add-host=host.docker.internal:host-gateway" in docker_res["command"]
    assert "http://host.docker.internal:8080/v1" in docker_res["command"]

    uvx_res = install_openwebui(ep, prefix=tmp_path, method="uvx", owui_port=3001, dry_run=False)
    launcher = Path(uvx_res["launcher_path"])
    assert launcher.is_file()
    txt = launcher.read_text(encoding="utf-8")
    assert "uvx --python 3.12 open-webui@latest serve" in txt
    assert "PORT=3001" in txt


def test_cli_connect_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = tmp_path / "omp" / "models.yml"
    assert cli_main(["connect", "omp", "--omp-config", str(cfg), "--base-url", "http://127.0.0.1:8080/v1", "--dry-run"]) == 0
    assert "DRY RUN: omp" in capsys.readouterr().out

    assert cli_main(["connect", "openwebui", "--prefix", str(tmp_path), "--install", "--method", "docker", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "DRY RUN: Open WebUI" in out and "open-webui:slim" in out
