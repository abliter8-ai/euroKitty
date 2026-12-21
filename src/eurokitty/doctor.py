"""Health checks and live text/vision smoke probes for euroKitty installations."""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shutil
import struct
from typing import Any
import urllib.error
import urllib.request
import zlib

from eurokitty.detect import detect_hardware
from eurokitty.weights import verify_sha256sums


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def build_split_color_png(width: int = 64, height: int = 32) -> bytes:
    """Create a minimal red/blue split RGB PNG in pure stdlib for vision smoke tests."""
    rows = bytearray()
    half = width // 2
    left = b"\xff\x00\x00" * half
    right = b"\x00\x00\xff" * (width - half)
    row_pixels = b"\x00" + left + right
    for _ in range(height):
        rows.extend(row_pixels)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(rows))
    return b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 30.0) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        return resp.status, body


def run_live_smoke(base_url: str, model_id: str, check_vision: bool = True, timeout: float = 60.0) -> list[CheckResult]:
    results: list[CheckResult] = []
    clean_base = base_url.rstrip("/")
    v1_base = clean_base[:-3] if clean_base.endswith("/v1") else clean_base

    try:
        status, body = _http_json(f"{v1_base}/v1/models", timeout=timeout)
        ids = [item.get("id") for item in body.get("data", []) if isinstance(item, dict)]
        results.append(CheckResult("live_models", status == 200, f"HTTP {status}; models={ids[:4]}"))
    except (OSError, urllib.error.URLError, ValueError) as exc:
        results.append(CheckResult("live_models", False, f"Failed: {exc}"))
        return results

    try:
        status, chat = _http_json(
            f"{v1_base}/v1/chat/completions",
            payload={
                "model": model_id,
                "messages": [{"role": "user", "content": "Reply with the exact integer for 17 + 25."}],
                "temperature": 0.0,
                "max_tokens": 32,
            },
            timeout=timeout,
        )
        text = chat["choices"][0]["message"].get("content", "") or ""
        ok = status == 200 and "42" in text
        results.append(CheckResult("live_text_chat", ok, f"HTTP {status}; reply={text.strip()[:80]!r}"))
    except (OSError, urllib.error.URLError, ValueError, KeyError, IndexError) as exc:
        results.append(CheckResult("live_text_chat", False, f"Failed: {exc}"))

    if check_vision:
        png_b64 = base64.b64encode(build_split_color_png()).decode("ascii")
        try:
            status, vis = _http_json(
                f"{v1_base}/v1/chat/completions",
                payload={
                    "model": model_id,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Name the two colors shown in this image."},
                                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                            ],
                        }
                    ],
                    "temperature": 0.0,
                    "max_tokens": 64,
                },
                timeout=timeout,
            )
            text = (vis["choices"][0]["message"].get("content", "") or "").lower()
            ok = status == 200 and "red" in text and "blue" in text
            results.append(CheckResult("live_vision_chat", ok, f"HTTP {status}; reply={text.strip()[:80]!r}"))
        except (OSError, urllib.error.URLError, ValueError, KeyError, IndexError) as exc:
            results.append(CheckResult("live_vision_chat", False, f"Failed: {exc}"))

    return results


def run_doctor(
    prefix: str,
    *,
    verify_checksums: bool = False,
    live_url: str | None = None,
) -> dict[str, Any]:
    root = Path(prefix).expanduser()
    manifest_path = root / "install-manifest.json"
    checks: list[CheckResult] = []
    hw = detect_hardware(str(root))
    checks.append(
        CheckResult(
            "host_resources",
            hw.ram_gib >= 14.0,
            f"{hw.os_name}/{hw.arch}, class={hw.hardware_class}, RAM={hw.ram_gib:.1f} GiB, free_disk={hw.free_disk_gib:.1f} GiB",
        )
    )

    if not manifest_path.is_file():
        checks.append(
            CheckResult(
                "install_manifest",
                False,
                f"Not installed under {root} (missing {manifest_path.name}). Run `eurokitty install` first.",
            )
        )
        return {
            "passed": False,
            "prefix": str(root),
            "checks": [asdict(c) for c in checks],
        }

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checks.append(
        CheckResult(
            "install_manifest",
            True,
            f"engine={manifest.get('engine')} quant={manifest.get('quant')}",
        )
    )

    serve_info = manifest.get("serve", {})
    binary = serve_info.get("binary", "")
    bin_ok = bool(binary and (Path(binary).is_file() or shutil.which(binary)))
    checks.append(CheckResult("engine_binary", bin_ok, f"binary={binary}"))

    serve_sh = root / "bin" / "serve.sh"
    serve_sh_ok = serve_sh.is_file() and bool(serve_sh.stat().st_mode & 0o111)
    checks.append(CheckResult("serve_launcher", serve_sh_ok, str(serve_sh)))

    if verify_checksums:
        for cs_dir in manifest.get("checksum_dirs", []):
            dpath = Path(cs_dir)
            if not (dpath / "SHA256SUMS").is_file():
                checks.append(CheckResult(f"sha256:{dpath.name}", False, f"Missing SHA256SUMS in {dpath}"))
                continue
            try:
                verified = verify_sha256sums(dpath)
                checks.append(CheckResult(f"sha256:{dpath.name}", True, f"Verified {len(verified)} file(s)"))
            except (OSError, ValueError) as exc:
                checks.append(CheckResult(f"sha256:{dpath.name}", False, str(exc)))

    if live_url:
        model_id = serve_info.get("served_model_id", "nemochonk")
        vision_on = bool(serve_info.get("vision_enabled", True))
        checks.extend(run_live_smoke(live_url, model_id=model_id, check_vision=vision_on))

    return {
        "passed": all(c.passed for c in checks),
        "prefix": str(root),
        "checks": [asdict(c) for c in checks],
    }
