<div align="center">

<img src="https://abliter8-ai.b-cdn.net/a8-github/AE657BCC-C186-45DF-A981-98EF121167AB.png" alt="euroKitty banner" width="700" />

<br/>

<img src="https://abliter8-ai.b-cdn.net/a8-github/E7EC19F0-E1A4-4BCA-90EC-50905F933ECA.png" alt="euroKitty badge" width="96" />

# euroKitty

**Multi-platform installer and configurator for Mistral 5 NemoChonk-Nano 95B-A7B with GSQ-RCO and mixed-width EXL3 weights, Pixtral vision, speculative drafters, and abliteration adapters.**

<sub>Repository initialized — installer CLI is currently in design (Phase 1 covers Strix Halo, DGX Spark, consumer Blackwell dGPUs, and portable llama.cpp).</sub>

<br/>

![License](https://img.shields.io/badge/Licence-MITNC--1.0-FF093A?style=for-the-badge)
![Status](https://img.shields.io/badge/status-initializing-FF093A?style=for-the-badge&labelColor=0D0D0D)
![Model](https://img.shields.io/badge/NemoChonk_Nano-95B--A7B-FF093A?style=for-the-badge&labelColor=0D0D0D)
![Vision](https://img.shields.io/badge/Pixtral_Vision-included-FF093A?style=for-the-badge&labelColor=0D0D0D)

</div>

---

> [!NOTE]
> **Early repository setup:** This repository currently holds licensing, upstream license notices, and project scope while the installer CLI is built. Executable installer packages and prebuilt Basalt release artifacts are tracked for Phase 1. For manual multi-engine setup instructions and benchmarks in the meantime, see the [euroKitty Showcase](https://artifacts.abliter8.ai/reports/nemochonk-nano-exl3-gsq-rco-results.html) and [`abliter8-ai-Mistral-NanoChonk-95B-A7B-GSQ-RCO`](https://github.com/abliter8-ai/abliter8-ai-Mistral-NanoChonk-95B-A7B-GSQ-RCO).

<a name="overview"></a>
## <img src="https://get.abliter8.ai/doc-assets/overview-intro.png" alt="Overview" height="58">

Running [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (`95.2B` total / `6.7B` active, `1M` native context) locally at peak speed means matching your exact hardware to the right engine, fork or upstream release, quant tier, Pixtral vision weights, speculative drafter (`s125` MTP or `DFlash2`), and optional abliteration adapter (`1.03 MB` per-request sidecar or `2.3 MB` PEFT LoRA).

`euroKitty` turns that manual multi-repo stitch-up into one guided tool:

1. **Detects local hardware** (GPU architecture, VRAM, unified/system RAM, free disk) and recommends a compatible runtime + quant tier.
2. **Installs or configures the target engine** from prebuilt releases or containers first, with commit-pinned fork/patch builds when an engine needs unmerged patches.
3. **Downloads verified weights and add-ons directly from Hugging Face** with SHA-256 verification — Vision (`images=on`), Drafters (`s125` MTP / `DFlash2-EXL3-8bpw`), and Abliteration adapters — then generates a ready-to-launch command and smoke test.

<a name="where-it-works"></a>
## <img src="https://get.abliter8.ai/doc-assets/compatible-architecture.png" alt="Where it works" height="58">

| Hardware Class | Target Engines | Weights, Vision, Drafters &amp; Adapters | Rollout |
|---|---|---|---|
| <img src="https://get.abliter8.ai/doc-assets/other_icons/amd.png" width="18"> **AMD Strix Halo** (`gfx1151`, 96–128 GB UMA) | **`faf`** (`Cheblan/faf` `2.1.0+`)<br>**`Crucible`** (`v0.51.4+` or `C4` fork) | [`Mistral-NanoChonk-95B-A7B-GSQ-RCO-faf`](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-faf) + `vision.faf`<br>[`Mistral-NanoChonk-95B-A7B-GSQ-RCO-cruc`](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-cruc) + base BF16 vision &amp; sidecar | ![](https://img.shields.io/badge/Phase_1-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/nvidia-cuda.png" width="18"> **NVIDIA DGX Spark** (`sm_121`, 128 GB UMA) | **`Basalt`** (`abliter8-ai/basalt`)<br>**`Hyperflare`** (`flare`) &middot; **`TensorFold`** | [`NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-Basalt`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-Basalt) (`2.18` / `3.16 bpw`, `images=on`, `nextn=5`, `--ablate` sidecar) | ![](https://img.shields.io/badge/Phase_1_Basalt-FF093A?style=flat-square)<br>![](https://img.shields.io/badge/Phase_2_Flare%2FTF-666?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/abliter8-nvidia.png" width="18"> **Consumer Blackwell dGPUs** (`RTX 5060 Ti` / `5070 Ti` / `5080` / `5090`, 16–32 GB) | **`Basalt`** (`abliter8-ai/basalt`) | `.basalt` `2.18` / `3.16 bpw` (`16 GB+` VRAM + RAM spillover) + Pixtral vision + `--ablate` sidecar | ![](https://img.shields.io/badge/Phase_1-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/binary.png" width="18"> **Portable Fallback** (`llama.cpp` CUDA / Vulkan / CPU / ARM64) | **`llama.cpp`** | [`Mistral-NanoChonk-95B-A7B-GSQ-RCO`](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO) (`mix-d200` GGUF + `mmproj-BF16.gguf`, Blackwell `q8` MMQ precision fix) | ![](https://img.shields.io/badge/Phase_1-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/nvidia-cuda.png" width="18"> **Workstations &amp; Older/Radeon dGPUs** (`48–96 GB` Blackwell, `RTX 3090`/`4090`, Radeon) | **`Hyperflare` (`flare`)** &middot; **`TensorFold`** &middot; **`Strata`** | Direct EXL3 checkpoints (`3.16` / `3.02` / `2.18 bpw`), `DFlash2-EXL3-8bpw`, `2.3 MB` PEFT LoRAs, and dual-GPU/dual-Spark `TP=2` | ![](https://img.shields.io/badge/Phase_2-666?style=flat-square) |

<a name="licence"></a>
## <img src="https://get.abliter8.ai/doc-assets/licence.png" alt="Licence" height="58">

- **This repository (`abliter8-ai/euroKitty`):** Licensed under the **MIT + NO CLAUDE License (`LicenseRef-MITNC-1.0`)** — see [`LICENSE`](LICENSE). This governs only `euroKitty`'s installer scripts, manifests, configuration templates, and documentation.
- **Third-party engines &amp; model weights:** Not bundled here and not relicensed under `MITNC-1.0`. Engines (`MIT`, `Apache-2.0`, `AGPL-3.0`) and NemoChonk Nano weights/adapters (`Mistral 5 Ecosystem Open-Weight License`, Attribution: `2026 - Mistral`) remain under their respective upstream licenses listed in [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).

<a name="acknowledgements"></a>
## <img src="https://get.abliter8.ai/doc-assets/acknowledgements.png" alt="Acknowledgements" height="58">

- **[Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** — NemoChonk-Nano-95B-A7B-Preview foundation model and Pixtral vision encoder.
- **[`Cheblan`](https://github.com/Cheblan/faf)** — Upstream `faf` engine (`AGPL-3.0`) and `vision.faf` / `weights_speedy_ht4.faf` baseline packs.
- **[`jaedync`](https://github.com/jaedync/crucible-strix-halo)** — Upstream `crucible-strix-halo` engine (`Apache-2.0`).
- **[`abliter8-ai/basalt`](https://github.com/abliter8-ai/basalt)** — Native EXL3 Blackwell runtime (`MIT`).
- **[`turboderp`](https://github.com/turboderp-org/exllamav3)** (`ExLlamaV3`), **[`ashhart`](https://github.com/ashhart/TensorFold)** (`TensorFold`), **[`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference)** &amp; **[`local-inference-lab`](https://github.com/local-inference-lab/flashinfer)** (`b12x`), **[`Niko1221/Strata`](https://github.com/Niko1221/Strata)**, and **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)**.
- **ISTA-DASLab** — GSQ ([arXiv:2604.18556](https://arxiv.org/abs/2604.18556)) and RCO ([arXiv:2605.00649](https://arxiv.org/abs/2605.00649)).
- **The Shop** — [`MITNC-1.0`](https://github.com/the-shop/mitnc/blob/main/LICENSE) license text.

---

<div align="center">
<img src="https://get.abliter8.ai/doc-assets/a8-icon.png" alt="" width="44"><br/>
<sub>euroKitty installer &amp; catalog · <a href="https://github.com/abliter8-ai/euroKitty">github.com/abliter8-ai/euroKitty</a> · <a href="https://artifacts.abliter8.ai/reports/nemochonk-nano-exl3-gsq-rco-results.html">Showcase</a></sub>
</div>
