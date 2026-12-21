"""Declarative catalog loading and bundled patch SHA-256 verification."""

from __future__ import annotations

from importlib import resources
import json
from pathlib import Path
from typing import Any

from eurokitty.weights import sha256_file


def package_root() -> Path:
    return Path(str(resources.files("eurokitty")))


def load_catalog() -> dict[str, Any]:
    raw = resources.files("eurokitty.catalog").joinpath("catalog.json").read_text(encoding="utf-8")
    return json.loads(raw)


def verify_bundled_patches(catalog: dict[str, Any] | None = None) -> dict[str, str]:
    """Verify SHA-256 and byte length of every bundled patch/script file."""
    cat = catalog or load_catalog()
    root = package_root()
    results: dict[str, str] = {}
    for rel_path, meta in cat.get("bundled_patches", {}).items():
        fpath = root / rel_path
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing bundled patch artifact: {fpath}")
        actual_size = fpath.stat().st_size
        expected_size = int(meta["bytes"])
        if actual_size != expected_size:
            raise ValueError(f"Size mismatch for {rel_path}: expected {expected_size}, got {actual_size}")
        actual_sha = sha256_file(fpath)
        expected_sha = str(meta["sha256"]).lower()
        if actual_sha != expected_sha:
            raise ValueError(f"SHA-256 mismatch for {rel_path}: expected {expected_sha}, got {actual_sha}")
        results[rel_path] = actual_sha
    return results


def phase1_engines(catalog: dict[str, Any] | None = None) -> dict[str, Any]:
    cat = catalog or load_catalog()
    return {k: v for k, v in cat["engines"].items() if v.get("phase") == 1}


def phase2_engines(catalog: dict[str, Any] | None = None) -> dict[str, Any]:
    cat = catalog or load_catalog()
    return {k: v for k, v in cat["engines"].items() if v.get("phase") == 2}


__all__ = [
    "load_catalog",
    "package_root",
    "phase1_engines",
    "phase2_engines",
    "verify_bundled_patches",
]
