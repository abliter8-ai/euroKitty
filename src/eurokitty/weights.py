"""Weight download, SHA-256 verification, and TensorFold adapter view builders."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct
from typing import Iterable


CHUNK_BYTES = 4 * 1024 * 1024
NON_MODEL_DOC_FILES = frozenset({"README.md", "LICENSE", "LICENSE.md", ".gitattributes"})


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
