"""Weight download, SHA-256 verification, and TensorFold adapter view builders."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import struct
from typing import Iterable


CHUNK_BYTES = 4 * 1024 * 1024
NON_MODEL_DOC_FILES = frozenset({"README.md", "LICENSE", "LICENSE.md", ".gitattributes"})
_B_KEY_RE = re.compile(r"\AB\.(\d+)\Z")
_S_KEY_RE = re.compile(r"\As\.(\d+)\Z")


@dataclass(frozen=True)
class WeightDownload:
    repo_id: str
    local_dir: str
    allow_patterns: tuple[str, ...] = ()
    revision: str = "main"
    verify_sha256sums: bool = False
    file_sha256: dict[str, str] | None = None
    description: str = ""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_sha256sums(text: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        digest, fname = parts[0].strip().lower(), parts[1].strip().lstrip("*").removeprefix("./")
        if len(digest) == 64:
            mapping[fname] = digest
    return mapping


def verify_sha256sums(directory: Path, required_files: Iterable[str] | None = None) -> list[str]:
    """Verify SHA256SUMS entries inside `directory`; raises ValueError on mismatch."""
    sums_path = directory / "SHA256SUMS"
    if not sums_path.is_file():
        raise FileNotFoundError(f"Missing SHA256SUMS in {directory}")
    expected = parse_sha256sums(sums_path.read_text(encoding="utf-8"))
    targets = list(required_files) if required_files is not None else [
        k for k in expected if k not in NON_MODEL_DOC_FILES and (directory / k).exists()
    ]
    if not targets:
        raise ValueError(f"No matching files found to verify against {sums_path}")
    verified: list[str] = []
    for rel in targets:
        clean = rel.removeprefix("./")
        if clean not in expected:
            raise ValueError(f"{clean} missing from {sums_path}")
        target = directory / clean
        if not target.is_file():
            raise FileNotFoundError(f"Missing file to verify: {target}")
        actual = sha256_file(target)
        if actual != expected[clean]:
            raise ValueError(f"SHA-256 mismatch for {target}: expected {expected[clean]}, got {actual}")
        verified.append(clean)
    return verified


def execute_downloads(downloads: Iterable[WeightDownload], dry_run: bool = False) -> list[str]:
    """Execute Hugging Face Hub downloads (or format dry-run commands)."""
    actions: list[str] = []
    for dl in downloads:
        patterns = list(dl.allow_patterns)
        dest = Path(dl.local_dir)
        pat_args = " ".join(patterns) if patterns else "<full-repo>"
        cmd_repr = (
            f"hf download {dl.repo_id} --revision {dl.revision} "
            f"--local-dir {dest}" + (f" {pat_args}" if patterns else "")
        )
        actions.append(cmd_repr)
        if dry_run:
            continue
        from huggingface_hub import snapshot_download

        dest.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=dl.repo_id,
            revision=dl.revision,
            local_dir=str(dest),
            allow_patterns=patterns or None,
        )
        if dl.file_sha256:
            for rel, expected in dl.file_sha256.items():
                fp = dest / rel
                if not fp.is_file():
                    raise FileNotFoundError(f"Expected downloaded file missing: {fp}")
                actual = sha256_file(fp)
                if actual != expected.lower():
                    raise ValueError(f"SHA-256 mismatch for {fp}: expected {expected}, got {actual}")
        if dl.verify_sha256sums and (dest / "SHA256SUMS").is_file():
            verify_sha256sums(dest)
    return actions


def build_tensorfold_ablit_view(model_dir: Path, lora_dir: Path, out_dir: Path) -> Path:
    """Create a zero-copy symlink view merging rank-3 PEFT LoRA tensors into index JSON."""
    index_name = "model.safetensors.index.json"
    idx_path = model_dir / index_name
    index_data = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = dict(index_data["weight_map"])

    adapter_path = lora_dir / "adapter_model.safetensors"
    if not adapter_path.is_file():
        raise FileNotFoundError(f"Missing PEFT adapter_model.safetensors at {adapter_path}")
    with adapter_path.open("rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        tensors = json.loads(fh.read(hdr_len))
    tensors.pop("__metadata__", None)

    out_dir.mkdir(parents=True, exist_ok=True)
    for item in model_dir.iterdir():
        if item.name in (index_name, "SHA256SUMS", "model.safetensors.index.quant_mtp.json"):
            continue
        link = out_dir / item.name
        if not link.exists():
            link.symlink_to(item.resolve())

    adapter_link = out_dir / adapter_path.name
    if not adapter_link.exists():
        adapter_link.symlink_to(adapter_path.resolve())

    for tensor_name in tensors:
        weight_map[tensor_name] = adapter_path.name
    index_data["weight_map"] = weight_map
    if "total_size" in index_data.get("metadata", {}):
        extra = sum(t["data_offsets"][1] - t["data_offsets"][0] for t in tensors.values())
        index_data["metadata"]["total_size"] += extra
    (out_dir / index_name).write_text(json.dumps(index_data, indent=2) + "\n", encoding="utf-8")
    return out_dir


def _decode_safetensors_floats(buf: memoryview, dtype: str, start: int, end: int) -> tuple[float, ...]:
    raw_slice = buf[start:end]
    nbytes = end - start
    if dtype == "F32":
        if nbytes % 4 != 0:
            raise ValueError(f"Invalid F32 byte span {nbytes}")
        return struct.unpack(f"<{nbytes // 4}f", raw_slice)
    if dtype == "BF16":
        if nbytes % 2 != 0:
            raise ValueError(f"Invalid BF16 byte span {nbytes}")
        count = nbytes // 2
        u16s = struct.unpack(f"<{count}H", raw_slice)
        f32_bytes = struct.pack(f"<{count}I", *(u << 16 for u in u16s))
        return struct.unpack(f"<{count}f", f32_bytes)
    raise ValueError(f"Unsupported safetensors dtype {dtype!r}; expected 'BF16' or 'F32'")


def convert_sidecar_to_flare_v2(
    src_path: Path,
    dst_path: Path,
    *,
    read_site: str = "post_o_proj",
    expected_hidden_size: int | None = 3072,
    expected_layer_count: int | None = 40,
) -> Path:
    """Convert `abliteration_edit.safetensors` (`B.<i>`, `s.<i>`) to `flare-runtime-steering-v2` in pure stdlib."""
    if read_site not in ("post_o_proj", "pre_o_proj"):
        raise ValueError(f"Unsupported read_site: {read_site!r}")

    blob = src_path.read_bytes()
    if len(blob) < 8:
        raise ValueError(f"Truncated safetensors file: {src_path}")
    hdr_len = struct.unpack("<Q", blob[:8])[0]
    if 8 + hdr_len > len(blob):
        raise ValueError(f"Corrupt safetensors header length in {src_path}")
    header = json.loads(blob[8 : 8 + hdr_len].decode("utf-8"))
    data_view = memoryview(blob)[8 + hdr_len :]

    b_layers: dict[int, tuple[list[int], tuple[float, ...]]] = {}
    s_layers: dict[int, tuple[list[int], tuple[float, ...]]] = {}
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        dtype = str(meta["dtype"])
        shape = [int(x) for x in meta["shape"]]
        start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        vals = _decode_safetensors_floats(data_view, dtype, start, end)
        mb = _B_KEY_RE.match(key)
        if mb is not None:
            b_layers[int(mb.group(1))] = (shape, vals)
            continue
        ms = _S_KEY_RE.match(key)
        if ms is not None:
            s_layers[int(ms.group(1))] = (shape, vals)
            continue
        raise ValueError(f"Unexpected tensor key in source sidecar: {key!r}")

    if not b_layers or set(b_layers.keys()) != set(s_layers.keys()):
        raise ValueError(f"Mismatched B/s layer sets: B={sorted(b_layers)}, s={sorted(s_layers)}")

    out_entries: list[tuple[str, list[int], bytes]] = []
    for layer_idx in sorted(b_layers):
        if expected_layer_count is not None and not (0 <= layer_idx < expected_layer_count):
            raise ValueError(f"Layer {layer_idx} outside [0, {expected_layer_count})")
        b_shape, b_vals = b_layers[layer_idx]
        s_shape, s_vals = s_layers[layer_idx]
        if len(b_shape) != 2:
            raise ValueError(f"B.{layer_idx}: expected 2D tensor, got shape {b_shape}")
        hidden_size, rank = b_shape[0], b_shape[1]
        if expected_hidden_size is not None and hidden_size != expected_hidden_size:
            raise ValueError(f"B.{layer_idx}: expected hidden_size={expected_hidden_size}, got {hidden_size}")
        if not (1 <= rank <= 3):
            raise ValueError(f"B.{layer_idx}: rank {rank} exceeds SteeringSidecarV2 max rank 3")
        if len(s_shape) != 1 or s_shape[0] != rank:
            raise ValueError(f"s.{layer_idx}: expected shape [{rank}], got {s_shape}")

        if not (all(math.isfinite(v) for v in b_vals) and all(math.isfinite(v) for v in s_vals)):
            raise ValueError(f"Layer {layer_idx} contains non-finite values")
        if any(v < 0.0 or v > 2.0 for v in s_vals):
            raise ValueError(f"s.{layer_idx}: schema v2 requires strengths in [0.0, 2.0], got {list(s_vals)}")

        # Transpose [hidden_size, rank] -> [rank, hidden_size] contiguous F32 rows
        rows = [b_vals[r::rank] for r in range(rank)]
        for r1 in range(rank):
            row1 = rows[r1]
            for r2 in range(r1, rank):
                dot = math.fsum(a * b for a, b in zip(row1, rows[r2]))
                target = 1.0 if r1 == r2 else 0.0
                err = abs(dot - target)
                if err >= 2e-3:
                    raise ValueError(
                        f"B.{layer_idx}: basis rows are not orthonormal (|{dot:.6f} - {target:.1f}| = {err:.6e})"
                    )

        flat_basis = [val for row in rows for val in row]
        basis_bytes = struct.pack(f"<{len(flat_basis)}f", *flat_basis)
        strength_bytes = struct.pack(f"<{len(s_vals)}f", *s_vals)
        out_entries.append((f"layers.{layer_idx}.basis", [rank, hidden_size], basis_bytes))
        out_entries.append((f"layers.{layer_idx}.strength", [rank], strength_bytes))

    out_header: dict[str, object] = {
        "__metadata__": {
            "format": "flare-runtime-steering-v2",
            "read_site": read_site,
            "schema_version": "2",
        }
    }
    payload = bytearray()
    for name, shape, raw_bytes in out_entries:
        start = len(payload)
        payload.extend(raw_bytes)
        out_header[name] = {
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [start, len(payload)],
        }

    hdr_bytes = json.dumps(out_header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with dst_path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        fh.write(payload)
    return dst_path
