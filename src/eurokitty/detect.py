"""Hardware probing and ranking of Phase 1 engines and quantizations."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
import platform
import re
import shutil
import subprocess
from typing import Any


@dataclass(frozen=True)
class NvidiaGpu:
    name: str
    vram_mib: int
    compute_cap: str  # e.g. "12.0", "12.1", "8.6"

    @property
    def sm_tag(self) -> str:
        parts = self.compute_cap.strip().split(".")
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            return f"sm_{parts[0]}{parts[1]}"
        return f"sm_{re.sub(r'[^0-9]', '', self.compute_cap)}"

    @property
    def sm_num(self) -> int:
        parts = self.compute_cap.strip().split(".")
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            return int(parts[0]) * 10 + int(parts[1])
        digits = re.sub(r"[^0-9]", "", self.compute_cap)
        return int(digits) if digits else 0

    @property
    def vram_gib(self) -> float:
        return round(self.vram_mib / 1024.0, 2)


@dataclass(frozen=True)
class AmdGpu:
    name: str
    arch: str  # e.g. "gfx1151", "gfx1201"
    vram_mib: int = 0
    is_apu: bool = False

    @property
    def vram_gib(self) -> float:
        return round(self.vram_mib / 1024.0, 2)


@dataclass(frozen=True)
class IntelGpu:
    name: str
    vram_mib: int = 0

    @property
    def vram_gib(self) -> float:
        return round(self.vram_mib / 1024.0, 2)


@dataclass(frozen=True)
class AppleSiliconInfo:
    chip: str
    unified_ram_gib: float


@dataclass
class HardwareProfile:
    os_name: str
    arch: str
    ram_gib: float
    free_disk_gib: float
    nvidia_gpus: list[NvidiaGpu] = field(default_factory=list)
    amd_gpus: list[AmdGpu] = field(default_factory=list)
    intel_gpus: list[IntelGpu] = field(default_factory=list)
    apple_silicon: AppleSiliconInfo | None = None
    has_vulkan: bool = False

    @property
    def total_nvidia_vram_gib(self) -> float:
        return round(sum(g.vram_mib for g in self.nvidia_gpus) / 1024.0, 2)

    @property
    def max_nvidia_vram_gib(self) -> float:
        if not self.nvidia_gpus:
            return 0.0
        return round(max(g.vram_mib for g in self.nvidia_gpus) / 1024.0, 2)

    @property
    def is_strix_halo(self) -> bool:
        return any(g.arch.lower() == "gfx1151" for g in self.amd_gpus)

    @property
    def is_ryzen_ai_apu(self) -> bool:
        return any(g.arch.lower() == "gfx1150" for g in self.amd_gpus)

    @property
    def is_dgx_spark(self) -> bool:
        if any(g.sm_num == 121 or "GB10" in g.name.upper() for g in self.nvidia_gpus):
            return True
        return False

    @property
    def hardware_class(self) -> str:
        if self.is_strix_halo:
            return "strix_halo"
        if self.is_dgx_spark:
            return "dgx_spark"
        if self.nvidia_gpus:
            max_sm = max(g.sm_num for g in self.nvidia_gpus)
            if self.max_nvidia_vram_gib >= 44.0 or (len(self.nvidia_gpus) > 1 and self.total_nvidia_vram_gib >= 44.0):
                return "nvidia_workstation"
            if max_sm >= 120:
                return "blackwell_dgpu"
            return "nvidia_dgpu"
        if self.is_ryzen_ai_apu:
            return "ryzen_ai_apu"
        if self.amd_gpus:
            return "amd_radeon_dgpu"
        if self.intel_gpus:
            return "intel_arc"
        if self.apple_silicon is not None:
            return "apple_silicon"
        return "cpu_or_vulkan"

    def to_dict(self) -> dict[str, Any]:
        return {
            "os_name": self.os_name,
            "arch": self.arch,
            "ram_gib": self.ram_gib,
            "free_disk_gib": self.free_disk_gib,
            "hardware_class": self.hardware_class,
            "nvidia_gpus": [
                {**asdict(g), "sm_tag": g.sm_tag, "vram_gib": g.vram_gib}
                for g in self.nvidia_gpus
            ],
            "amd_gpus": [{**asdict(g), "vram_gib": g.vram_gib} for g in self.amd_gpus],
            "intel_gpus": [{**asdict(g), "vram_gib": g.vram_gib} for g in self.intel_gpus],
            "apple_silicon": asdict(self.apple_silicon) if self.apple_silicon else None,
            "has_vulkan": self.has_vulkan,
        }


@dataclass(frozen=True)
class Recommendation:
    rank: int
    engine: str
    quant: str
    reason: str
    vision_default: bool = True
    drafter_default: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Phase2Notice:
    engine: str
    title: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_nvidia_smi(output: str) -> list[NvidiaGpu]:
    gpus: list[NvidiaGpu] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        name, mem_str, cc = parts[0], parts[1], parts[2]
        m_num = re.search(r"(\d+)", mem_str)
        vram_mib = int(m_num.group(1)) if m_num else 0
        gpus.append(NvidiaGpu(name=name, vram_mib=vram_mib, compute_cap=cc))
    return gpus


def parse_nvidia_dgx_spark_mem(mem_gib: float, nvidia_gpus: list[NvidiaGpu]) -> list[NvidiaGpu]:
    """nvidia-smi reports '[N/A]' memory on GB10 UMA systems; synthesize effective pool."""
    updated: list[NvidiaGpu] = []
    for gpu in nvidia_gpus:
        if gpu.vram_mib == 0 and (gpu.sm_num == 121 or "GB10" in gpu.name.upper()):
            updated.append(
                NvidiaGpu(
                    name=gpu.name,
                    vram_mib=int(round(mem_gib * 1024)),
                    compute_cap=gpu.compute_cap,
                )
            )
        else:
            updated.append(gpu)
    return updated


def parse_rocminfo(output: str) -> list[AmdGpu]:
    """Extract AMD GPU agents (skipping CPU agents) from `rocminfo` text."""
    gpus: list[AmdGpu] = []
    blocks = re.split(r"Agent\s+\d+", output)
    for blk in blocks[1:]:
        if "Device Type:" in blk and not re.search(r"Device Type:\s*GPU", blk):
            continue
        name_m = re.search(r"Marketing Name:\s*(.+)", blk)
        gfx_m = re.search(r"Name:\s*(gfx[0-9a-fA-F]+)", blk)
        if not gfx_m:
            continue
        arch = gfx_m.group(1).strip().lower()
        name = name_m.group(1).strip() if name_m else f"AMD Radeon ({arch})"
        mem_m = re.search(r"Size:\s*(\d+)\s*(?:\(|KB|MiB|MB)", blk)
        vram_mib = 0
        if mem_m:
            kb = int(mem_m.group(1))
            vram_mib = kb // 1024 if kb > 65536 else kb
        gpus.append(AmdGpu(name=name, arch=arch, vram_mib=vram_mib, is_apu=(arch in {"gfx1151", "gfx1150"})))
    return gpus


def parse_intel_lspci(output: str) -> list[IntelGpu]:
    """Extract discrete Intel Arc GPUs (Battlemage / Alchemist) from `lspci` output."""
    gpus: list[IntelGpu] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if not any(tag in line for tag in ("VGA compatible controller", "Display controller", "3D controller")):
            continue
        if "Intel" not in line:
            continue
        if any(marker in line for marker in ("Arc", "Battlemage", "DG2", "BMG")):
            name = line.split(":", 2)[-1].strip() if ":" in line else line
            gpus.append(IntelGpu(name=name))
    return gpus


def parse_meminfo(output: str) -> float:
    m = re.search(r"MemTotal:\s*(\d+)\s*kB", output)
    if not m:
        return 0.0
    return round(int(m.group(1)) / (1024.0 * 1024.0), 2)


def _run_text(cmd: list[str], timeout: float = 5.0) -> str:
    try:
        p = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout, check=False)
        return p.stdout if p.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def detect_hardware(prefix_path: str | None = None) -> HardwareProfile:
    os_name = platform.system() or "Linux"
    machine = platform.machine().lower()
    arch_map = {"amd64": "x86_64", "x86_64": "x86_64", "arm64": "aarch64", "aarch64": "aarch64"}
    arch = arch_map.get(machine, machine)

    ram_gib = 0.0
    apple_info: AppleSiliconInfo | None = None
    if os_name == "Linux" and os.path.isfile("/proc/meminfo"):
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            ram_gib = parse_meminfo(fh.read())
    elif os_name == "Darwin":
        mem_bytes = _run_text(["sysctl", "-n", "hw.memsize"]).strip()
        if mem_bytes.isdigit():
            ram_gib = round(int(mem_bytes) / (1024.0 ** 3), 2)
        if arch == "aarch64":
            brand = _run_text(["sysctl", "-n", "machdep.cpu.brand_string"]).strip() or "Apple Silicon"
            apple_info = AppleSiliconInfo(chip=brand, unified_ram_gib=ram_gib)

    probe_dir = os.path.expanduser(prefix_path or "~")
    if not os.path.exists(probe_dir):
        probe_dir = os.path.expanduser("~")
    free_disk_gib = round(shutil.disk_usage(probe_dir).free / (1024.0 ** 3), 2)

    nvidia_gpus: list[NvidiaGpu] = []
    if shutil.which("nvidia-smi"):
        out = _run_text(
            ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"]
        )
        nvidia_gpus = parse_nvidia_dgx_spark_mem(ram_gib, parse_nvidia_smi(out))

    amd_gpus: list[AmdGpu] = []
    if shutil.which("rocminfo"):
        amd_gpus = parse_rocminfo(_run_text(["rocminfo"]))

    intel_gpus: list[IntelGpu] = []
    if os_name == "Linux" and shutil.which("lspci"):
        intel_gpus = parse_intel_lspci(_run_text(["lspci"]))

    has_vulkan = os_name == "Linux" and (shutil.which("vulkaninfo") is not None or os.path.isdir("/dev/dri"))

    return HardwareProfile(
        os_name=os_name,
        arch=arch,
        ram_gib=ram_gib,
        free_disk_gib=free_disk_gib,
        nvidia_gpus=nvidia_gpus,
        amd_gpus=amd_gpus,
        intel_gpus=intel_gpus,
        apple_silicon=apple_info,
        has_vulkan=has_vulkan,
    )


def recommend(hw: HardwareProfile, catalog: dict[str, Any] | None = None) -> tuple[list[Recommendation], list[Phase2Notice]]:
    """Return ranked Phase 1 engine recommendations plus applicable Phase 2 notices."""
    del catalog  # Reserved for dynamic catalog weighting extensions.
    cls = hw.hardware_class
    recs: list[Recommendation] = []
    p2: list[Phase2Notice] = []

    if cls == "strix_halo" and hw.ram_gib >= 56.0:
        is_64g = hw.ram_gib < 96.0
        recs.append(
            Recommendation(
                rank=1,
                engine="faf",
                quant="speedy_ht4",
                drafter_default="mtp-d2",
                notes=(
                    "64 GB UMA uses low-memory=adapt + NVMe prompt-cache spill (50.3 GiB text / 53.5 GiB + vision.faf); "
                    "for 12.35 GiB extra KV headroom, try --quant fitq2-3.15bpw (37.99 GiB, 38/40 4x10, 52.6/81.0 tok/s)."
                    if is_64g
                    else ""
                ),
                reason=(
                    "Max solo Strix Halo performance: faf 2.3.1 fits 64 GB UMA cleanly via low-memory=adapt + NVMe prompt cache (~75-81 tok/s, vision.faf); also supports compact fitq2-3.15bpw (37.99 GiB)."
                    if is_64g
                    else "Max solo Strix Halo performance: upstream faf 2.3.1 ships native packages/containers with vision.faf and ~75-81 tok/s (optional fitq2-3.15bpw saves 12.35 GiB)."
                ),
            )
        )
        recs.append(
            Recommendation(
                rank=2,
                engine="crucible",
                quant="c4",
                vision_default=not is_64g,
                drafter_default="c4-mtp-d5-s125",
                notes=(
                    "64 GB UMA defaults to --no-vision (56.6 GiB) + SSD KV spill; pass --vision on 96-128 GB UMA (60.2 GiB + 68.9 GiB free)."
                    if is_64g
                    else ""
                ),
                reason=(
                    "Max solo Strix Halo performance: Crucible C4 (83-89 tok/s) runs cleanly on 64 GB UMA text-only (--no-vision, 56.6 GiB) with SSD KV spill; also supports v0.59.0 full-k54 and FITQ2 3.15/1.9 bpw (270.6-288.2 tok/s B=16, 38/40 4x10)."
                    if is_64g
                    else "Crucible unlocks 83-89 tok/s on Strix Halo (C4), v0.59.0 full-k54, or FITQ2 3.15/1.9 bpw (270.6-288.2 tok/s B=16, 38/40 4x10) with per-request --ablate support."
                ),
            )
        )
        recs.append(
            Recommendation(
                rank=3,
                engine="gufo",
                quant="3.16bpw",
                drafter_default="s125",
                reason=(
                    "Optional if you prefer Gufo, already run it for other models, or want 15-24 GiB RAM headroom with built-in Pixtral vision on 64 GB / "
                    "11-34 GiB co-residency savings on 128 GB (39.7-49.2 GiB, 46-58 tok/s solo, 385-458 tok/s C=8, 2.3 MB --lora)."
                ),
            )
        )
        recs.append(
            Recommendation(
                rank=4,
                engine="radiance",
                quant="iq8r",
                drafter_default="s125",
                notes=(
                    "55.13 GiB .rad OCI container (55.71 GiB VRAM resident) leaves ~8 GiB headroom on 64 GB UMA; defaults to 16K context (set kv-cache-dtype: fp8 in radiance.yaml to extend)."
                    if is_64g
                    else ""
                ),
                reason=(
                    "Single-file .rad OCI container (stilldeadcode/radiance:2.12.0, Apache-2.0): native lossless MXFP4 routed experts, IQ8R trunk, BF16 Pixtral vision, and s125 MTP at 59.0-69.6 tok/s on Strix Halo (tight 55.7 GiB VRAM footprint on 64 GB)."
                    if is_64g
                    else "Single-file .rad OCI container (stilldeadcode/radiance:2.12.0, Apache-2.0): native lossless MXFP4 routed experts, IQ8R trunk, BF16 Pixtral vision, and s125 MTP (45-48% accept, 59.0-69.6 tok/s on Strix Halo)."
                ),
            )
        )
        recs.append(
            Recommendation(
                rank=5,
                engine="llamacpp",
                quant="mix-d200",
                reason="Portable Vulkan/ROCm GGUF fallback with BF16 Pixtral projector.",
            )
        )
    elif cls in ("strix_halo", "ryzen_ai_apu"):
        if cls == "ryzen_ai_apu":
            gufo_reason = (
                "AMD Strix Point (gfx1150 Radeon 890M): Gufo nemochonk_exl3 v0.1.2 packs weights into 64 MiB GTT "
                "slabs so 2.18bpw + built-in 6 bpw Pixtral vision + s125 MTP fits in 26.5-28.3 GiB inside the "
                "stock 28.7 GiB GTT pool (proven proof of concept at 205-214 tok/s prefill and 6.3-11.8 tok/s MTP code)."
            )
        else:
            gufo_reason = (
                "32 GB Strix Halo unified memory cannot hold 50.3-56.6 GiB native 4-bit 95B packs without swap; "
                "Gufo nemochonk_exl3 at 2.18bpw (26.5 GiB) keeps the full 95B model, built-in 6 bpw Pixtral "
                "vision, and s125 MTP 100% RAM-resident at 46-58 tok/s with optional 2.3 MB --lora abliteration."
            )
        recs.append(
            Recommendation(
                rank=1,
                engine="gufo",
                quant="2.18bpw",
                drafter_default="s125",
                reason=gufo_reason,
            )
        )
        recs.append(
            Recommendation(
                rank=2,
                engine="llamacpp",
                quant="mix-d200",
                reason="Portable Vulkan/ROCm GGUF fallback with BF16 Pixtral projector.",
            )
        )
    elif cls == "dgx_spark":
        is_windows = hw.os_name == "Windows"
        win_note = (
            "Windows RTX Spark laptops (24/32/64/128 GB GB10) lack ConnectX-7 (TP=1 only, no RoCE TP=2) "
            "and require WSL2/Linux for Hyperflare/Basalt or native Windows llama.cpp."
        )
        if 0 < hw.ram_gib < 48.0:
            is_24g = hw.ram_gib < 26.5
            hf_note = (
                "24 GB RTX Spark lacks headroom for full 2.18bpw residency (~23.8 GiB weights + OS/KV); "
                "use WSL2 text-only or GGUF with NVMe streaming."
                if is_24g
                else (
                    f"{win_note} Defaults to 2.18bpw text-only (~23.8 GiB) so all 95B experts fit 32 GB."
                    if is_windows
                    else "32 GB GB10 unified-memory hosts default to text-only (~23.8 GiB resident) so all 95B experts stay in LPDDR5X."
                )
            )
            recs.append(
                Recommendation(
                    rank=1,
                    engine="hyperflare",
                    quant="2.18bpw",
                    vision_default=False,
                    drafter_default="s125",
                    notes=hf_note,
                    reason=(
                        "32 GB GB10 Spark / RTX Spark laptop (sm_121 UMA): 48-SM Hyperflare b12x 2.18bpw text-only "
                        "(~23.8 GiB resident with MXFP8 GDP + 64K draft shortlist) keeps NemoChonk 95B 100% resident without NVMe swap."
                    ),
                )
            )
            recs.append(
                Recommendation(
                    rank=2,
                    engine="basalt",
                    quant="2.18bpw",
                    vision_default=False,
                    drafter_default="nextn-5",
                    notes=win_note if is_windows else "",
                    reason="Single-file Basalt v8 2.18bpw pack (30.36 GiB; text-only --vision off recommended on 32 GB unified memory).",
                )
            )
            recs.append(
                Recommendation(
                    rank=3,
                    engine="llamacpp",
                    quant="mix-d200",
                    vision_default=False,
                    notes="48.1 GiB mix-d200 exceeds 32 GB unified memory without swap; prefer 2.18bpw EXL3 above.",
                    reason="Portable CUDA GGUF fallback with automatic GGML_CUDA_MMQ_PREC=q8 precision fix.",
                )
            )
        else:
            hf_reason = (
                "Windows RTX Spark laptop (sm_121, 64-128 GB UMA, no CX7): 48-SM Hyperflare b12x via WSL2/Linux "
                "fits 3.16bpw (~38 GiB) & 2.18bpw (~26 GiB) 100% resident at 55.2-60.8 tok/s c=1, 123.8-150.9 c=4, "
                "234.8-272.2 c=16, and 1M ctx (TP=1 only; lacks ConnectX-7 for RoCE TP=2)."
                if is_windows
                else (
                    "NVIDIA GB10 ($4,999 64 GB / 128 GB DGX Spark, sm_121 UMA): 48-SM Hyperflare b12x + Helios keeps "
                    "3.16bpw (~38 GiB, 0.0104 KLD) & 2.18bpw (~26 GiB) 100% resident at 55.2-60.8 tok/s c=1, "
                    "123.8-150.9 c=4, 234.8-272.2 c=16, 4.2-4.3K 32K prefill, and 1M ctx (scales to 104.1 c=1 / "
                    "251.6 c=4 / 457.5 c=16 across 2x CX7 Sparks over RoCE)."
                )
            )
            recs.append(
                Recommendation(
                    rank=1,
                    engine="hyperflare",
                    quant="3.16bpw",
                    drafter_default="s125",
                    notes=win_note if is_windows else "",
                    reason=hf_reason,
                )
            )
            recs.append(
                Recommendation(
                    rank=2,
                    engine="basalt",
                    quant="3.16bpw",
                    drafter_default="nextn-5",
                    reason="Single-file Basalt v8 3.16bpw pack (41.3 GiB) with zero-compile startup, 5-draft MTP, Pixtral vision, and per-request --ablate.",
                )
            )
            recs.append(
                Recommendation(
                    rank=3,
                    engine="tensorfold",
                    quant="3.16bpw",
                    drafter_default="s125",
                    reason="Direct EXL3 3.16bpw checkpoint with s125 MTP or 8-bit DFlash2 and paired 2.22 MiB PEFT LoRA.",
                )
            )
            recs.append(
                Recommendation(
                    rank=4,
                    engine="llamacpp",
                    quant="mix-d200",
                    reason="Portable CUDA GGUF fallback with automatic GGML_CUDA_MMQ_PREC=q8 precision fix.",
                )
            )
    elif cls == "blackwell_dgpu":
        quant = "2.18bpw" if hw.max_nvidia_vram_gib < 20.0 else "3.16bpw"
        sm120_gpus = [g for g in hw.nvidia_gpus if g.sm_num >= 120]
        sm120_total = sum(g.vram_gib for g in sm120_gpus)
        recs.append(
            Recommendation(
                rank=1,
                engine="basalt",
                quant=quant,
                drafter_default="nextn-5",
                reason=(
                    f"Blackwell dGPU ({hw.max_nvidia_vram_gib:.1f} GiB VRAM): Basalt v8 achieves 107.0 tok/s (2.18bpw) / 78.1 tok/s (3.16bpw) "
                    "on a 16 GB RTX 5070 Ti with Pixtral vision and per-request --ablate."
                ),
            )
        )
        if len(sm120_gpus) >= 2 and sm120_total >= 30.0:
            hf_q = "2.18bpw" if sm120_total < 44.0 else "3.16bpw"
            recs.append(
                Recommendation(
                    rank=len(recs) + 1,
                    engine="hyperflare",
                    quant=hf_q,
                    drafter_default="s125",
                    reason=(
                        f"Multi-GPU Blackwell TP=2 ({sm120_total:.1f} GiB combined VRAM): Hyperflare b12x shards {hf_q} "
                        "in VRAM across dual GPUs (~13.7 GiB/rank planned footprint on 2x 16 GB SM120 with host-mapped embeddings, lm_head, and Pixtral vision; zero expert PCIe offload)."
                    ),
                )
            )
        elif hw.max_nvidia_vram_gib >= 28.0:
            recs.append(
                Recommendation(
                    rank=len(recs) + 1,
                    engine="hyperflare",
                    quant="2.18bpw",
                    drafter_default="s125",
                    reason="32 GB Blackwell dGPU: Hyperflare b12x fits 2.18bpw (~26 GiB with MXFP8 GDP + Pixtral vision + s125 MTP) 100% in VRAM.",
                )
            )
        if hw.ram_gib >= 36.0:
            recs.append(
                Recommendation(
                    rank=len(recs) + 1,
                    engine="tensorfold",
                    quant="2.18bpw",
                    drafter_default="s125",
                    reason="TensorFold CUDA with TF_NEMOCHONK_VRAM_CAP_GIB UVA spill + PEFT LoRA.",
                )
            )
        recs.append(
            Recommendation(
                rank=len(recs) + 1,
                engine="llamacpp",
                quant="mix-d200",
                reason="Portable GGUF fallback with GGML_CUDA_MMQ_PREC=q8 and automatic --n-cpu-moe offload.",
            )
        )
    elif cls == "nvidia_workstation":
        recs.append(
            Recommendation(
                rank=1,
                engine="tensorfold",
                quant="3.16bpw",
                drafter_default="dflash2-exl3-8bpw",
                reason="48-96 GiB NVIDIA workstation: TensorFold CUDA holds all 14,848 experts in VRAM at 176-260+ tok/s with s125/DFlash2 and PEFT LoRA.",
            )
        )
        if any(g.sm_num >= 120 for g in hw.nvidia_gpus):
            recs.append(
                Recommendation(
                    rank=2,
                    engine="hyperflare",
                    quant="3.16bpw",
                    drafter_default="s125",
                    reason="Native Blackwell CuTe-DSL b12x + Helios server (~38 GiB 3.16bpw resident, 1M ctx, MXFP8 KV + GDP, Pixtral vision, and zero-bleed steering-v2).",
                )
            )
            recs.append(
                Recommendation(
                    rank=3,
                    engine="basalt",
                    quant="3.16bpw",
                    drafter_default="nextn-5",
                    reason="Single-file Basalt v8 pack with native Pixtral vision and zero-duplication per-request --ablate.",
                )
            )
        recs.append(
            Recommendation(
                rank=len(recs) + 1,
                engine="strata",
                quant="2.18bpw",
                drafter_default="s125",
                reason="Strata EXL3 v2 with routing-prior LRU VRAM pool and GPU Pixtral vision.",
            )
        )
        recs.append(
            Recommendation(
                rank=len(recs) + 1,
                engine="llamacpp",
                quant="mix-d200",
                reason="Portable GGUF fallback with BF16 vision projector.",
            )
        )
    elif cls == "nvidia_dgpu":
        recs.append(
            Recommendation(
                rank=1,
                engine="strata",
                quant="2.18bpw",
                drafter_default="s125",
                reason=(
                    f"Discrete NVIDIA GPU ({hw.max_nvidia_vram_gib:.1f} GiB VRAM): Strata EXL3 v2 keeps compressed trunk in 2.70 GiB, "
                    "hitting 89.3 tok/s, 256K ctx, GPU Pixtral vision, and rank-3 PEFT LoRA on an RTX 3090."
                ),
            )
        )
        if hw.ram_gib >= 30.0:
            recs.append(
                Recommendation(
                    rank=2,
                    engine="tensorfold",
                    quant="2.18bpw",
                    drafter_default="s125",
                    reason="TensorFold CUDA with hot-first VRAM placement + UVA host RAM spillover.",
                )
            )
        recs.append(
            Recommendation(
                rank=len(recs) + 1,
                engine="llamacpp",
                quant="mix-d200",
                reason="Portable GGUF fallback with automatic --n-cpu-moe offload.",
            )
        )
    elif cls == "amd_radeon_dgpu":
        recs.append(
            Recommendation(
                rank=1,
                engine="strata",
                quant="fitq2-1.9bpw",
                drafter_default="s125",
                reason=(
                    "Discrete AMD Radeon dGPU (RX 6000/7900/9070): Strata FITQ2 1.9bpw ships a prebuilt multi-arch RDNA HIP binary "
                    "(73 tok/s, 46/48 on RX 7900 XTX, 97.6% VRAM hit rate; optional fitq2-3.15bpw and --breadchonk rsLoRA)."
                ),
            )
        )
        recs.append(
            Recommendation(
                rank=2,
                engine="llamacpp",
                quant="mix-d200",
                reason="Portable Vulkan/ROCm GGUF fallback with BF16 Pixtral projector.",
            )
        )
    elif cls == "intel_arc":
        recs.append(
            Recommendation(
                rank=1,
                engine="strata",
                quant="gguf-mix-d200",
                reason=(
                    "Intel Arc GPU: upstream Strata v0.2.44 ships a verified prebuilt Linux x86_64 SYCL binary "
                    "for GSQ-RCO mix-d200 GGUF + BF16 Pixtral vision with dynamic VRAM/RAM expert pooling."
                ),
            )
        )
        recs.append(
            Recommendation(
                rank=2,
                engine="llamacpp",
                quant="mix-d200",
                reason="Portable Vulkan/SYCL GGUF fallback with BF16 Pixtral projector and per-request rank-3 LoRA.",
            )
        )
    elif cls == "apple_silicon":
        vision_ok = hw.ram_gib >= 80.0
        notes = (
            ""
            if vision_ok
            else "64 GB Apple Silicon Metal caps wired GPU memory near ~51.8 GiB; mix-d200 (48.1 GiB) runs best text-only here (pass --vision on 96 GB+ Macs)."
        )
        recs.append(
            Recommendation(
                rank=1,
                engine="llamacpp",
                quant="mix-d200",
                vision_default=vision_ok,
                notes=notes,
                reason="Apple Silicon Metal fallback via llama.cpp b13723 (64 GB+ unified memory recommended for full GPU offload).",
            )
        )
        recs.append(
            Recommendation(
                rank=2,
                engine="strata",
                quant="gguf-mix-d200",
                vision_default=False,
                notes="Upstream Strata v0.2.44 ships a prebuilt macOS arm64 Metal binary (text-only; no --mmproj on Metal).",
                reason="Native Strata v0.2.44 Metal binary for GSQ-RCO mix-d200 GGUF with dynamic unified-memory expert pooling.",
            )
        )
        p2.append(
            Phase2Notice(
                engine="apple_silicon_metal",
                title="Apple Silicon Metal (TensorFold Metal)",
                reason="Phase 2: dedicated Apple Silicon mixed-width NemoChonk engine support follows Phase 1 Linux/CUDA/ROCm targets.",
            )
        )
    else:
        recs.append(
            Recommendation(
                rank=1,
                engine="llamacpp",
                quant="mix-d200",
                reason="Universal llama.cpp Vulkan / CPU fallback with BF16 Pixtral projector.",
            )
        )

    return recs, p2
