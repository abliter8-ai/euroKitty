"""Unit tests for hardware detection and engine/quant ranking."""

from eurokitty.detect import (
    AmdGpu,
    AppleSiliconInfo,
    HardwareProfile,
    IntelGpu,
    NvidiaGpu,
    parse_intel_lspci,
    parse_meminfo,
    parse_nvidia_dgx_spark_mem,
    parse_nvidia_smi,
    parse_rocminfo,
    recommend,
)


def test_parsers() -> None:
    n_out = "NVIDIA GeForce RTX 5070 Ti, 16303, 12.0\n"
    gpus = parse_nvidia_smi(n_out)
    assert len(gpus) == 1
    assert gpus[0].sm_tag == "sm_120"
    assert gpus[0].sm_num == 120
    assert abs(gpus[0].vram_gib - 15.92) < 0.05

    spark_raw = parse_nvidia_smi("NVIDIA GB10, [N/A], 12.1\n")
    spark_fixed = parse_nvidia_dgx_spark_mem(119.7, spark_raw)
    assert spark_fixed[0].sm_tag == "sm_121"
    assert spark_fixed[0].vram_gib > 119.0

    rocm = """
Agent 1
  Name:                    AMD Ryzen AI Max+ 395
  Device Type:             CPU
Agent 2
  Name:                    gfx1151
  Marketing Name:          AMD Radeon 8060S Graphics
  Device Type:             GPU
  Pool 1
    Size:                    134217728 (0x8000000) KB
"""
    amd = parse_rocminfo(rocm)
    assert len(amd) == 1
    assert amd[0].arch == "gfx1151"
    assert amd[0].is_apu is True

    rocm_strix_point = """
Agent 1
  Name:                    gfx1150
  Marketing Name:          AMD Radeon 890M Graphics
  Device Type:             GPU
  Pool 1
    Size:                    33554432 KB
"""
    amd_300 = parse_rocminfo(rocm_strix_point)
    assert len(amd_300) == 1
    assert amd_300[0].arch == "gfx1150"
    assert amd_300[0].is_apu is True

    assert abs(parse_meminfo("MemTotal:       131800000 kB\n") - 125.69) < 0.05

    lspci_out = (
        "00:02.0 VGA compatible controller: Intel Corporation UHD Graphics 770\n"
        "03:00.0 VGA compatible controller: Intel Corporation Battlemage G21 [Arc B580]\n"
    )
    intel = parse_intel_lspci(lspci_out)
    assert len(intel) == 1
    assert "Arc B580" in intel[0].name


def test_strix_halo_recommendations() -> None:
    hw = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        ram_gib=128.0,
        free_disk_gib=500.0,
        amd_gpus=[AmdGpu(name="Radeon 8060S", arch="gfx1151", vram_mib=65536, is_apu=True)],
    )
    assert hw.hardware_class == "strix_halo"
    recs, p2 = recommend(hw)
    assert [r.engine for r in recs] == ["faf", "crucible", "gufo", "radiance", "llamacpp"]
    assert recs[0].quant == "speedy_ht4"
    assert recs[2].quant == "3.16bpw"
    assert "11-34 GiB" in recs[2].reason
    assert recs[3].quant == "iq8r"
    assert recs[3].drafter_default == "s125"
    assert p2 == []


def test_strix_halo_64gb_prefers_faf_and_crucible() -> None:
    hw = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        ram_gib=64.0,
        free_disk_gib=500.0,
        amd_gpus=[AmdGpu(name="Radeon 8060S", arch="gfx1151", vram_mib=32768, is_apu=True)],
    )
    assert hw.hardware_class == "strix_halo"
    recs, p2 = recommend(hw)
    assert [r.engine for r in recs] == ["faf", "crucible", "gufo", "radiance", "llamacpp"]
    assert recs[0].quant == "speedy_ht4"
    assert "low-memory=adapt" in recs[0].notes
    assert recs[1].engine == "crucible"
    assert recs[1].vision_default is False
    assert "--no-vision" in recs[1].notes
    assert recs[2].engine == "gufo"
    assert recs[2].quant == "3.16bpw"
    assert recs[2].drafter_default == "s125"
    assert recs[3].quant == "iq8r"
    assert "55.71 GiB" in recs[3].notes
    assert p2 == []


def test_ryzen_ai_32gb_prefers_gufo_218bpw() -> None:
    hw = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        ram_gib=32.0,
        free_disk_gib=250.0,
        amd_gpus=[AmdGpu(name="Radeon 890M", arch="gfx1150", vram_mib=16384, is_apu=True)],
    )
    assert hw.hardware_class == "ryzen_ai_apu"
    recs, p2 = recommend(hw)
    assert [r.engine for r in recs] == ["gufo", "llamacpp"]
    assert recs[0].quant == "2.18bpw"
    assert recs[0].drafter_default == "s125"
    assert "26.5-28.3 GiB" in recs[0].reason
    assert "gfx1150" in recs[0].reason
    assert p2 == []


def test_dgx_spark_recommendations() -> None:
    hw = HardwareProfile(
        os_name="Linux",
        arch="aarch64",
        ram_gib=119.7,
        free_disk_gib=500.0,
        nvidia_gpus=[NvidiaGpu(name="NVIDIA GB10", vram_mib=122572, compute_cap="12.1")],
    )
    assert hw.hardware_class == "dgx_spark"
    recs, p2 = recommend(hw)
    assert [r.engine for r in recs] == ["hyperflare", "basalt", "tensorfold", "llamacpp"]
    assert recs[0].quant == "3.16bpw"
    assert recs[0].drafter_default == "s125"
    assert "251.6" in recs[0].reason
    assert p2 == []

    hw_64 = HardwareProfile(
        os_name="Linux",
        arch="aarch64",
        ram_gib=61.8,
        free_disk_gib=500.0,
        nvidia_gpus=[NvidiaGpu(name="NVIDIA GB10", vram_mib=63283, compute_cap="12.1")],
    )
    recs_64, p2_64 = recommend(hw_64)
    assert [r.engine for r in recs_64] == ["hyperflare", "basalt", "tensorfold", "llamacpp"]
    assert recs_64[0].quant == "3.16bpw"
    assert recs_64[0].vision_default is True
    assert p2_64 == []

    hw_32 = HardwareProfile(
        os_name="Linux",
        arch="aarch64",
        ram_gib=31.2,
        free_disk_gib=250.0,
        nvidia_gpus=[NvidiaGpu(name="NVIDIA GB10", vram_mib=31948, compute_cap="12.1")],
    )
    recs_32, p2_32 = recommend(hw_32)
    assert [r.engine for r in recs_32] == ["hyperflare", "basalt", "llamacpp"]
    assert recs_32[0].quant == "2.18bpw"
    assert recs_32[0].vision_default is False
    assert "23.8 GiB" in recs_32[0].reason
    assert p2_32 == []

    hw_win_rtx_spark = HardwareProfile(
        os_name="Windows",
        arch="amd64",
        ram_gib=64.0,
        free_disk_gib=500.0,
        nvidia_gpus=[NvidiaGpu(name="NVIDIA GB10", vram_mib=65536, compute_cap="12.1")],
    )
    recs_win, p2_win = recommend(hw_win_rtx_spark)
    assert recs_win[0].engine == "hyperflare"
    assert recs_win[0].quant == "3.16bpw"
    assert "ConnectX-7" in recs_win[0].notes
    assert "lacks ConnectX-7" in recs_win[0].reason
    assert p2_win == []

    hw_win_24 = HardwareProfile(
        os_name="Windows",
        arch="amd64",
        ram_gib=24.0,
        free_disk_gib=500.0,
        nvidia_gpus=[NvidiaGpu(name="NVIDIA GB10", vram_mib=24576, compute_cap="12.1")],
    )
    recs_24, _ = recommend(hw_win_24)
    assert recs_24[0].quant == "2.18bpw"
    assert "24 GB RTX Spark" in recs_24[0].notes


def test_blackwell_5070ti_16gb_recommendations() -> None:
    hw = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        ram_gib=64.0,
        free_disk_gib=400.0,
        nvidia_gpus=[NvidiaGpu(name="NVIDIA GeForce RTX 5070 Ti", vram_mib=16303, compute_cap="12.0")],
    )
    assert hw.hardware_class == "blackwell_dgpu"
    recs, _ = recommend(hw)
    assert recs[0].engine == "basalt"
    assert recs[0].quant == "2.18bpw"

    hw_dual = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        ram_gib=64.0,
        free_disk_gib=400.0,
        nvidia_gpus=[
            NvidiaGpu(name="NVIDIA GeForce RTX 5070 Ti", vram_mib=16303, compute_cap="12.0"),
            NvidiaGpu(name="NVIDIA GeForce RTX 5060 Ti", vram_mib=16311, compute_cap="12.0"),
        ],
    )
    assert hw_dual.hardware_class == "blackwell_dgpu"
    recs_dual, p2_dual = recommend(hw_dual)
    assert [r.engine for r in recs_dual[:2]] == ["basalt", "hyperflare"]
    assert recs_dual[1].quant == "2.18bpw"
    assert p2_dual == []


def test_rtx_3090_recommendations() -> None:
    hw = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        ram_gib=30.7,
        free_disk_gib=400.0,
        nvidia_gpus=[NvidiaGpu(name="NVIDIA GeForce RTX 3090", vram_mib=24576, compute_cap="8.6")],
    )
    assert hw.hardware_class == "nvidia_dgpu"
    recs, _ = recommend(hw)
    assert recs[0].engine == "strata"
    assert recs[0].quant == "2.18bpw"


def test_workstation_96gb_recommendations() -> None:
    hw = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        ram_gib=128.0,
        free_disk_gib=500.0,
        nvidia_gpus=[NvidiaGpu(name="NVIDIA RTX PRO 6000 Blackwell Workstation", vram_mib=97887, compute_cap="12.0")],
    )
    assert hw.hardware_class == "nvidia_workstation"
    recs, p2 = recommend(hw)
    assert [r.engine for r in recs[:3]] == ["tensorfold", "hyperflare", "basalt"]
    assert recs[0].quant == "3.16bpw"
    assert recs[0].drafter_default == "dflash2-exl3-8bpw"
    assert recs[1].quant == "3.16bpw"
    assert p2 == []


def test_radeon_dgpu_recommendations() -> None:
    hw = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        ram_gib=64.0,
        free_disk_gib=400.0,
        amd_gpus=[AmdGpu(name="AMD Radeon RX 9070 XT", arch="gfx1201", vram_mib=16384, is_apu=False)],
    )
    assert hw.hardware_class == "amd_radeon_dgpu"
    recs, _ = recommend(hw)
    assert [r.engine for r in recs] == ["strata", "llamacpp"]
    assert recs[0].quant == "fitq2-1.9bpw"


def test_intel_arc_recommendations() -> None:
    hw = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        ram_gib=64.0,
        free_disk_gib=400.0,
        intel_gpus=[IntelGpu(name="Intel Corporation Battlemage G21 [Arc B580]", vram_mib=12288)],
    )
    assert hw.hardware_class == "intel_arc"
    recs, p2 = recommend(hw)
    assert [r.engine for r in recs] == ["strata", "llamacpp"]
    assert recs[0].quant == "gguf-mix-d200"
    assert "SYCL" in recs[0].reason
    assert p2 == []


def test_apple_silicon_and_cpu_fallback() -> None:
    mac = HardwareProfile(
        os_name="Darwin",
        arch="aarch64",
        ram_gib=64.0,
        free_disk_gib=400.0,
        apple_silicon=AppleSiliconInfo(chip="Apple M1 Max", unified_ram_gib=64.0),
    )
    assert mac.hardware_class == "apple_silicon"
    recs_mac, p2_mac = recommend(mac)
    assert [r.engine for r in recs_mac] == ["llamacpp", "strata"]
    assert recs_mac[0].vision_default is False
    assert "51.8 GiB" in recs_mac[0].notes
    assert recs_mac[1].quant == "gguf-mix-d200"
    assert recs_mac[1].vision_default is False
    assert [n.engine for n in p2_mac] == ["apple_silicon_metal"]

    mac_96 = HardwareProfile(
        os_name="Darwin",
        arch="aarch64",
        ram_gib=96.0,
        free_disk_gib=400.0,
        apple_silicon=AppleSiliconInfo(chip="Apple M2 Max", unified_ram_gib=96.0),
    )
    recs_mac_96, _ = recommend(mac_96)
    assert recs_mac_96[0].vision_default is True
    assert recs_mac_96[0].notes == ""

    cpu = HardwareProfile(os_name="Linux", arch="x86_64", ram_gib=128.0, free_disk_gib=400.0)
    assert cpu.hardware_class == "cpu_or_vulkan"
    recs_cpu, p2_cpu = recommend(cpu)
    assert [r.engine for r in recs_cpu] == ["llamacpp"]
    assert p2_cpu == []
