"""Unit tests for hardware detection and engine/quant ranking."""

from eurokitty.detect import (
    AmdGpu,
    AppleSiliconInfo,
    HardwareProfile,
    NvidiaGpu,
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

    assert abs(parse_meminfo("MemTotal:       131800000 kB\n") - 125.69) < 0.05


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
    assert [r.engine for r in recs] == ["faf", "crucible", "llamacpp"]
    assert recs[0].quant == "speedy_ht4"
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
    assert [r.engine for r in recs] == ["basalt", "tensorfold", "llamacpp"]
    assert recs[0].quant == "3.16bpw"
    assert [n.engine for n in p2] == ["hyperflare"]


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
    assert recs[0].engine == "tensorfold"
    assert recs[0].quant == "3.16bpw"
    assert recs[0].drafter_default == "dflash2-exl3-8bpw"
    assert [n.engine for n in p2] == ["hyperflare"]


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
    assert [r.engine for r in recs_mac] == ["llamacpp"]
    assert [n.engine for n in p2_mac] == ["apple_silicon_metal"]

    cpu = HardwareProfile(os_name="Linux", arch="x86_64", ram_gib=128.0, free_disk_gib=400.0)
    assert cpu.hardware_class == "cpu_or_vulkan"
    recs_cpu, p2_cpu = recommend(cpu)
    assert [r.engine for r in recs_cpu] == ["llamacpp"]
    assert p2_cpu == []
