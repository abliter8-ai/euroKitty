**Agents** · Read [AGENTS.md](https://github.com/abliter8-ai/euroKitty/blob/main/AGENTS.md) before setup. [Project data](https://github.com/abliter8-ai/euroKitty/blob/main/docs/abliter8/repo.json)

![euroKitty hardware-matched installer and catalogue for Mistral 5 NemoChonk Nano 95B-A7B across 9 Phase 1 engines.](https://raw.githubusercontent.com/abliter8-ai/euroKitty/main/docs/abliter8/hero.png)

# euroKitty

euroKitty probes your GPU, APU, and memory pool, selects a verified inference engine and quantisation tier for Mistral 5 NemoChonk-Nano 95B-A7B (GSQ-RCO, mixed-width EXL3, and pure FITQ 2.0), verifies SHA-256 digests, and generates a ready-to-run launcher, health check, client wiring, and BreadChonk v3.0 tooling.

A 16 GB graphics card or 32 GB laptop can run the full 95.2B model locally, but total system RAM, NVMe bandwidth, context length, and optional vision weights still bound usable throughput. Preview every plan with --dry-run before downloading multi-gigabyte checkpoints.

## Quick start

Requires **Python 3.10 or later**. Releases are alphas, so PyPI installs pass `--prerelease=allow`.

```sh
# Install from PyPI (alpha) or GitHub main
uv tool install --prerelease=allow --with hf-xet euroKitty
# or from GitHub: uv tool install --with hf-xet --from git+https://github.com/abliter8-ai/euroKitty.git eurokitty
# or bootstrap with: curl -fsSL https://raw.githubusercontent.com/abliter8-ai/euroKitty/main/install.sh | sh
```

Python 3.10 or newer with `euroKitty` installed (`uv tool install --prerelease=allow --with hf-xet euroKitty`, or editable checkout via `pip install -e '.[dev]'`). No GPU or weight download is needed for planning.

```sh
eurokitty detect
eurokitty install --dry-run
eurokitty breadchonk info
```

Prints detected accelerator/memory profile, ranked Phase 1 engine and quantisation options, SHA-256-pinned download plan (zero files fetched), and BreadChonk v3.0 runtime/bake targets. [Check the source](https://github.com/abliter8-ai/euroKitty/blob/main/tests/test_engines_and_cli.py)

Once the dry run looks right, run the install and launch flow:

```sh
eurokitty install --yes --ablate
eurokitty serve
eurokitty doctor --live-url http://127.0.0.1:8080
```

`eurokitty install` writes `bin/serve.sh` and `install-manifest.json` under the prefix (default `~/.local/share/eurokitty`), plus a user `systemd` unit when you pass `--systemd`. Override auto-selection with `--engine`, `--quant`, `--breadchonk`, `--vision` / `--no-vision`, and `--port`.

### Connect `omp` or Open WebUI

Wire your running endpoint straight into [`omp`](https://omp.sh/docs/quickstart) or [`Open WebUI`](https://docs.openwebui.com/getting-started/quick-start) (see also [scripts/connect-clients.sh](https://github.com/abliter8-ai/euroKitty/blob/main/scripts/connect-clients.sh)):

```sh
eurokitty connect omp --install
eurokitty connect openwebui --install --method docker
eurokitty connect openwebui --owui-url http://127.0.0.1:3000 --owui-token "$OWUI_API_KEY"
```

## BreadChonk v3.0 tooling

`eurokitty breadchonk` inspects, downloads (SHA-256 verified), and bakes [`chleba/breadchonk-nano-95b-lora`](https://huggingface.co/chleba/breadchonk-nano-95b-lora) (`rank=32`, `alpha=64`, `use_rslora=true`, `88` Shard-1 BF16 targets: 32 Global DSA projections + 56 Shared Experts):

```sh
# Inspect supported runtime engines and pre-baked -loaf checkpoints
eurokitty breadchonk info

# Attach at runtime on Strata FITQ 2.0 (Radeon), Gufo (Strix Halo), or TensorFold (CUDA)
eurokitty install --engine strata --quant fitq2-1.9bpw --breadchonk --dry-run

# Or deploy a pre-baked standalone -loaf checkpoint on Hyperflare (zero runtime LoRA overhead)
eurokitty install --engine hyperflare --quant fitq2-3.15bpw-loaf --dry-run

# Or bake BreadChonk into any local FITQ 2.0 / EXL3 / BF16 checkpoint without mutating source files
# (requires optional extra: pip install 'euroKitty[breadchonk]' or uv run --with torch --with safetensors)
eurokitty breadchonk bake --model ./Mistral5-Nemochonk-Nano-FITQ2-3.15bpw --out ./nemochonk-baked --from-published-merged --dry-run
```

## Supported hardware and engines

| Hardware class | Engines & pinned releases | Supported weights, vision, drafters & adapters | Status |
| --- | --- | --- | --- |
| **AMD Strix Halo** (`gfx1151`, `64–128 GB` UMA) | **`faf`** (`Cheblan/faf 2.3.1` &amp; `feat/fitq2-wmma`), **`Crucible`** (`v0.59.0` `full-k54`/`stock-s125`, `C4`, `feat/fitq2-gfx1151`), **`Radiance`** (`2.12.0` OCI) | [`speedy_ht4`](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-faf) (`50.3–53.5 GiB`) &amp; [`FITQ2-3.15bpw-FAF`](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw-FAF) (`37.99 GiB`, `38/40 = 95.0%`); Crucible `C4`, [`full-k54`](https://huggingface.co/jaedynch/NemoChonk-Nano-95B-A7B-EXL3-full-k54), &amp; [`FITQ2-3.15/1.9bpw-CRUCIBLE`](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw-CRUCIBLE) (`270.6–288.2 tok/s` `B=16`); [`Radiance IQ8R`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-Radiance-IQ8R) (`55.13 GiB` `.rad`, `59.0–69.6 tok/s`) | Phase 1 |
| **AMD Ryzen AI &amp; Strix Halo** (`32–128 GB` UMA, `gfx1151` / `gfx1150`) | [**`Gufo`** (`nemochonk_exl3 v0.1.4`, Gufo `0.45.0`)](https://github.com/abliter8-ai/euroKitty-Gufo-extension) | `2.18` / `3.02` / `3.16 bpw` EXL3 + built-in 6 bpw Pixtral vision + `s125` MTP + `--lora` abliteration or `--breadchonk` (`26.5 GiB` on 32 GB, `39.7–49.2 GiB` on `3.16 bpw`, `385–458 tok/s` `C=8`; `64 MiB` GTT slabs on `gfx1150` 890M PoC) | Phase 1 |
| **AMD Radeon dGPUs** (`RX 6000 / 7900 / 9070`, `16–24 GB`) | **`Strata` FITQ 2.0** ([`strata-fitq2-radeon`](https://github.com/abliter8-ai/strata-fitq2-radeon)) &amp; upstream `v0.2.44` GGUF | [`FITQ2-1.9/3.15bpw-STRATA`](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-1.9bpw-STRATA) + prebuilt multi-arch RDNA binary + `s125` + native `--breadchonk` (`73.0 tok/s`, `46/48` on `24 GB RX 7900 XTX`, `97.6%` VRAM hit rate) | Phase 1 |
| **NVIDIA GB10 Sparks, RTX Spark Laptops &amp; Dual Blackwell** (`sm_120`/`sm_121`) | **`Hyperflare`** (`flare` + `b12x`: [`core#1302`](https://github.com/NVIDIA/hyperflare-inference/pull/1302) · [`flashinfer#644`](https://github.com/local-inference-lab/flashinfer/pull/644) · [`recipes#596`](https://github.com/local-inference-lab/hyperflare-recipes/pull/596)) | EXL3 (`3.16`, `3.02`, `2.18`, [`1.94`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-1.94bpw), [`1.87 bpw`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-1.87bpw)), [`FITQ2-3.15/1.9bpw-FLARE`](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw-FLARE), &amp; pre-baked BreadChonk [`-loaf`](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw-loaf) + zero-bleed `steering-v2` (Dual-Spark Arm 3a: `116.4` `C=1`, `231.3` `C=4`, `391.4` `C=16`, `5,588 pp/s` `51K`, `25.8M` KV) | Phase 1 |
| **NVIDIA Blackwell Desktops &amp; DGX Spark** (`RTX 5060 Ti`–`5090`, `sm_120`/`sm_121`) | **`Basalt`** ([`abliter8-ai/basalt`](https://github.com/abliter8-ai/basalt/releases/latest) latest prebuilt, fallback `v0.10.0-abliter8.3`) | [`EXL3-Basalt`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-Basalt) (`2.18`/`3.02`/`3.16 bpw`, `107.0`/`78.1 tok/s` on `16 GB RTX 5070 Ti`) &amp; native [`FITQ2-3.15/1.9bpw-BASALT`](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw-BASALT) (unified prebuilt binary: EXL3 + FITQ 2.0 + `--vision dynamic`, multi-GPU `--gpu-mode split`, per-request `--ablate`) | Phase 1 |
| **Discrete NVIDIA (`RTX 3090`/`4090`) &amp; Workstations (`48–96 GB`)** | **`Strata` EXL3 v2** (`1503ce9f`) &amp; **`TensorFold` CUDA** (`324472fb`) | Strata `2.18bpw` (`89.3 tok/s`, `256K` ctx, `0.62 s` GPU vision on `RTX 3090`); TensorFold EXL3 (`3.16` down to `1.87 bpw`, `224–277 tok/s` on `96 GB` RTX PRO 6000) + `s125` / [`DFlash2`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-DFlash2-EXL3-8bpw) + PEFT LoRA or `--breadchonk` | Phase 1 |
| **Intel Arc SYCL, Apple Silicon Metal, CPU / Vulkan** | **`Strata v0.2.44`** (`gguf-mix-d200`) &amp; **`llama.cpp`** (pinned `b13723`) | [`Mistral-NanoChonk-95B-A7B-GSQ-RCO`](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO) (`mix-d200` GGUF + `mmproj-BF16.gguf` + `4.62 MB` per-request rank-3 GGUF LoRA on `llama.cpp`; prebuilt `Strata v0.2.44` binaries for SYCL, Metal, CUDA, and HIP) | Phase 1 |
| **Apple Silicon Native EXL3** (`64 GB+` UMA) | **`TensorFold Metal`** | Dedicated Apple Silicon Metal mixed-width EXL3 kernel target (`llama.cpp b13723` and `Strata v0.2.44` Metal are active in Phase 1 today) | Phase 2 |

## How fast does one reply stream run?

Six complete hardware and engine builds running Mistral 5 NemoChonk Nano 95B locally with speculative drafting enabled. Engines, quantisations, prompt sets, and memory tiers differ; compare each row as a tested end-to-end system.

![Six measured single-stream setups span 73.0 to 116.4 tokens per second, from a 24 GB RX 7900 XTX to dual DGX Sparks.](https://raw.githubusercontent.com/abliter8-ai/euroKitty/main/docs/abliter8/results.png)

| Hardware | One user (tok/s) | Engine & Quant |
| --- | --- | --- |
| Two DGX Sparks · TP=2 | 116.4 | Hyperflare Arm 3a · 3.16 EXL3 |
| DGX Spark · 128 GB | 110.5 | Basalt v8 · 2.18 EXL3 |
| RTX 5070 Ti · 16 GB | 107.0 | Basalt v8 · 2.18 EXL3 |
| RTX 3090 · 24 GB | 89.3 | Strata EXL3 v2 · 2.18 EXL3 |
| Strix Halo · 128 GB | 83.0 | Crucible C4 · s125 |
| RX 7900 XTX · 24 GB | 73.0 | Strata HIP · FITQ2 1.90 |

A single 16 GB RTX 5070 Ti (107.0 tok/s on Basalt v8) lands within 3.5 tok/s of a 128 GB DGX Spark solo, while a 24 GB RX 7900 XTX reaches 73.0 tok/s with FITQ 2.0 1.90 bpw on Strata HIP. [abliter8.ai benchmark reports](https://artifacts.abliter8.ai/reports/nemochonk-nano-exl3-gsq-rco-results.html)

## What changes with several users?

Combined generation throughput across 1, 4, and 8 concurrent requests at 2K context on a 16 GB RTX 5070 Ti with host DDR4 expert streaming. Separate workload from the P1–P6 solo ladder above.

![At four simultaneous requests the 2.18 bpw pack reached 92.2 tokens per second total, while 3.16 bpw reached 66.8 tokens per second.](https://raw.githubusercontent.com/abliter8-ai/euroKitty/main/docs/abliter8/scaling.png)

| Concurrent requests | 2.18 bpw total (tokens/s) | 3.16 bpw total (tokens/s) |
| --- | --- | --- |
| 1 | 86.7 | 72.1 |
| 4 | 92.2 | 66.8 |
| 8 | 80.4 | 58.6 |

On a 16 GB desktop GPU, 2.18 bpw peaks at 92.2 tok/s aggregate across 4 streams before PCIe transfer overhead lowers 8-stream total throughput to 80.4 tok/s. [Source](https://artifacts.abliter8.ai/reports/nemochonk-nano-exl3-gsq-rco-results.html)

## Strix Halo: FITQ 2.0 vs `speedy-ht4`

Measured 16-stream concurrent aggregate throughput on AMD Radeon 8060S (128 GB LPDDR5X-8533) comparing Wave32 Crucible FITQ 2.0 (1.9 and 3.15 bpw), Cheblan speedy-ht4 (50.34 GiB), and pure-FITQ 2.0 faf (37.99 GiB). Solo B=1 decode and prefill still favour speedy-ht4.

![At B=16 concurrency on Strix Halo, Crucible FITQ 2.0 reaches 288.2 tok/s at 1.9 bpw and 270.6 tok/s at 3.15 bpw, compared with 212.6 tok/s on speedy-ht4 and 176.3 tok/s on faf FITQ 2.0.](https://raw.githubusercontent.com/abliter8-ai/euroKitty/main/docs/abliter8/halo_fitq2.png)

| Engine & Pack | B=16 total (tok/s) | Size / 4x10 |
| --- | --- | --- |
| Crucible FITQ2 1.9 bpw | 288.2 | 35/40 (87.5%) |
| Crucible FITQ2 3.15 bpw | 270.6 | 38/40 (95.0%) |
| faf speedy-ht4 | 212.6 | 50.34 GiB |
| faf FITQ2 3.15 bpw | 176.3 | 37.99 GiB · 38/40 |

Pure-FITQ 2.0 saves 12.35 GiB in .faf (37.99 GiB) and scales to 270.6–288.2 tok/s at B=16 in Wave32 Crucible (38/40 = 95.0% 4x10 at 3.15 bpw), while speedy-ht4 remains fastest for single-stream Strix Halo decode and prefill. [FITQ 2.0 NemoChonk report](https://artifacts.abliter8.ai/reports/fitq2-nemochonk-nano-95b.html)

### Why memory-tiered EXL3 and FITQ 2.0 matter

- **64 GB Sparks (`$4,999` tier) and `24–128 GB` Windows RTX Spark laptops:** Rising memory costs have pushed `128 GB` DGX Sparks toward `$7,000+` while shifting hardware toward `64 GB` GB10 systems and Windows RTX Spark laptops (which share GB10 silicon without ConnectX-7). Stock MXFP4 NemoChonk needs `~64.5 GiB`, locking out `64 GB` and `32 GB` GB10 systems. Our mixed-width EXL3 (`3.16` down to `1.87 bpw`) and FITQ 2.0 (`3.15` / `1.9 bpw`) checkpoints stay 100% resident in LPDDR5X (`23.8–38 GiB`) and shard cleanly across `2x 16 GB` Blackwell desktops.
- **AMD unified memory across `32`, `64`, and `128 GB`:** Pick `faf 2.3.1` or `Crucible C4` / `full-k54` for peak single-stream Strix Halo speed (`81–103 tok/s`); pick `faf` / `Crucible` **FITQ 2.0** (`37.99 GiB` `.faf`, `270.6–288.2 tok/s` `B=16`, `38/40 = 95.0%` 4x10) when you want `-12.35 GiB` RAM headroom on `64 GB` or peak `B=16` throughput; pick `Gufo v0.1.4` for existing Gufo users, `32 GB` laptops (`26.5 GiB` full 95B + vision), or `128 GB` co-residency; pick `Radiance 2.12.0` for a zero-compile `.rad` OCI container (`55.13 GiB`, `59.0–69.6 tok/s`).
- **Phase 2 roadmap (`kittyCart` &amp; Apple Silicon Metal):** `kittyCart` (snap-in SSD knowledge cartridges with no vector database and no weight changes) is a separate Phase 2 project under active development; `eurokitty` has no cartridge command yet.

## Contributing and verification

```sh
git clone https://github.com/abliter8-ai/euroKitty.git
cd euroKitty
python3 -m venv .venv && .venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m pytest -q
.venv/bin/python -c "from eurokitty.catalog import load_catalog, verify_bundled_patches; cat = load_catalog(); verify_bundled_patches(cat); print('Catalog OK:', len(cat['engines']), 'engines')"
```

CI runs the test suite and catalogue digest check on Python 3.10 and 3.12, then verifies `python -m build` and `twine check --strict dist/*`. Every engine release tag, commit SHA, Hugging Face revision, and SHA-256 digest lives in [`src/eurokitty/catalog/catalog.json`](https://github.com/abliter8-ai/euroKitty/blob/main/src/eurokitty/catalog/catalog.json).

## Support, licensing and acknowledgements

- **Installer &amp; catalogue (`abliter8-ai/euroKitty`):** Licensed under **MIT + NO CLAUDE (`LicenseRef-MITNC-1.0`)** — see [`LICENSE`](https://github.com/abliter8-ai/euroKitty/blob/main/LICENSE).
- **Third-party engines, patches &amp; model weights:** Upstream engines (`MIT`, `Apache-2.0`, `AGPL-3.0`) and Mistral 5 NemoChonk Nano weights/adapters (`Mistral 5 Ecosystem Open-Weight License`, Attribution: `2026 - Mistral`) remain under their own licences in [`THIRD_PARTY_LICENSES.md`](https://github.com/abliter8-ai/euroKitty/blob/main/THIRD_PARTY_LICENSES.md).
- **Upstream credits:** [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), [Morrowmake (`fitq`)](https://github.com/Morrowmake/fitq), [chleba (`breadchonk-nano-95b-lora`)](https://huggingface.co/chleba/breadchonk-nano-95b-lora), [`Cheblan/faf`](https://github.com/Cheblan/faf), [`jaedync/crucible-strix-halo`](https://github.com/jaedync/crucible-strix-halo), [`StillDeadcode/radiance`](https://codeberg.org/StillDeadcode/radiance), [`gufo-org/gufo`](https://github.com/gufo-org/gufo), [`Niko1221/Strata`](https://github.com/Niko1221/Strata), [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold), [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3), [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference), [`local-inference-lab/flashinfer`](https://github.com/local-inference-lab/flashinfer), [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp), ISTA-DASLab (GSQ [arXiv:2604.18556](https://arxiv.org/abs/2604.18556), RCO [arXiv:2605.00649](https://arxiv.org/abs/2605.00649)), and [abliter8.ai Showcase](https://artifacts.abliter8.ai/reports/nemochonk-nano-exl3-gsq-rco-results.html).
