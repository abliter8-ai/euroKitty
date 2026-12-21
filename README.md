<div align="center">

<img src="https://abliter8-ai.b-cdn.net/a8-github/AE657BCC-C186-45DF-A981-98EF121167AB.png" alt="euroKitty banner" width="700" />

<br/>

# euroKitty

**Multi-platform installer and configurator for Mistral 5 NemoChonk-Nano 95B-A7B with GSQ-RCO and mixed-width EXL3 weights, Pixtral vision, speculative drafters, and abliteration adapters.**

<sub>Phase 1 live across AMD Ryzen AI &amp; Strix Halo (`Gufo`, `faf`, `Crucible`), NVIDIA GB10 Sparks / RTX Spark laptops &amp; multi-GPU Blackwell (`Hyperflare`, `Basalt`), discrete `RTX 3090`/`4090` &amp; workstations (`Strata`, `TensorFold`), and portable `llama.cpp`.</sub>

<br/>

![License](https://img.shields.io/badge/Licence-MITNC--1.0-FF093A?style=for-the-badge)
![Status](https://img.shields.io/badge/Phase_1-ready-FF093A?style=for-the-badge&labelColor=0D0D0D)
![Model](https://img.shields.io/badge/NemoChonk_Nano-95B--A7B-FF093A?style=for-the-badge&labelColor=0D0D0D)
![Vision](https://img.shields.io/badge/Pixtral_Vision-included-FF093A?style=for-the-badge&labelColor=0D0D0D)

<br/><br/>

<img src="https://abliter8-ai.b-cdn.net/assets/runtimes/fastasfuck.png" alt="faf" title="faf" height="76" />&nbsp;&nbsp;&nbsp;<img src="https://abliter8-ai.b-cdn.net/assets/runtimes/crucible-inf.png" alt="Crucible" title="Crucible" height="76" />&nbsp;&nbsp;&nbsp;<img src="https://abliter8-ai.b-cdn.net/assets/runtimes/basalt.png" alt="Basalt" title="Basalt" height="76" />&nbsp;&nbsp;&nbsp;<img src="https://abliter8-ai.b-cdn.net/assets/runtimes/strata.png" alt="Strata" title="Strata" height="76" />&nbsp;&nbsp;&nbsp;<img src="https://abliter8-ai.b-cdn.net/assets/runtimes/tensorfold.png" alt="TensorFold" title="TensorFold" height="76" />&nbsp;&nbsp;&nbsp;<img src="https://abliter8-ai.b-cdn.net/assets/runtimes/hyperflare.png" alt="Hyperflare" title="Hyperflare" height="76" />

</div>

---

> [!NOTE]
> **Direct hardware-matched installs:** `eurokitty` detects your GPU/APU and memory topology, verifies bundled engine patches (`SHA-256`), fetches prebuilt releases or commit-pinned builds, downloads only the weights and add-ons your runtime needs from Hugging Face, and writes a ready-to-run launcher plus health check (`eurokitty doctor`).

<a name="overview"></a>
## <img src="https://get.abliter8.ai/doc-assets/overview-intro.png" alt="Overview" height="58">

Running [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (`95.2B` total / `6.7B` active, `1M` native context) locally at peak speed means matching your exact hardware to the right engine, fork or upstream release, quant tier, Pixtral vision weights, speculative drafter (`s125` MTP or `DFlash2`), and optional abliteration adapter (`1.03 MB` per-request sidecar, `4.62 MB` per-request rank-3 GGUF LoRA, or paired `2.22 MiB` PEFT LoRA).

`euroKitty` turns that manual multi-repo stitch-up into four commands:

1. **`eurokitty detect`** — probes NVIDIA/AMD GPUs, unified/system RAM, and free disk, then ranks Phase 1 engine + quant combinations.
2. **`eurokitty install`** — installs or builds the target engine from prebuilt releases first (or commit-pinned SHA + verified bundled patches), pulls selected weights/vision/drafters/adapters from Hugging Face with `SHA256SUMS` checks, and generates `bin/serve.sh` (plus optional user `systemd` service).
3. **`eurokitty serve`** — launches the server with hardware-matched flags (`--vision dynamic`, `--vision-mode gpu`, `--ablate-mode request`, `GGML_CUDA_MMQ_PREC=q8`, `NCX_EXL3_COUNTS`, etc.).
4. **`eurokitty doctor`** — validates local files/checksums and optionally sends a live text + synthetic PNG vision smoke probe against the server.

<a name="quickstart"></a>
## <img src="https://get.abliter8.ai/doc-assets/quickstart.png" alt="Quickstart" height="58">

```bash
# Install from PyPI (alpha) or GitHub main
uv tool install --prerelease=allow --with hf-xet euroKitty
# or from GitHub: uv tool install --with hf-xet --from git+https://github.com/abliter8-ai/euroKitty.git eurokitty
# or bootstrap with: curl -fsSL https://raw.githubusercontent.com/abliter8-ai/euroKitty/main/install.sh | sh

eurokitty detect
eurokitty install --yes --ablate
eurokitty serve
eurokitty doctor --live-url http://127.0.0.1:8080
```

### Optional: Connect `omp` (`omp.sh`) or Open WebUI

Wire your running `euroKitty` endpoint directly into the terminal coding agent [`omp`](https://omp.sh/docs/quickstart) or [`Open WebUI`](https://docs.openwebui.com/getting-started/quick-start) (either installing fresh or connecting an existing setup; see also [scripts/connect-clients.sh](scripts/connect-clients.sh)):

```bash
# Install omp and add the eurokitty provider to ~/.omp/agent/models.yml (or omit --install if already installed)
eurokitty connect omp --install

# Launch Open WebUI wired to euroKitty via Docker (:slim) or Python uvx
eurokitty connect openwebui --install --method docker
eurokitty connect openwebui --install --method uvx

# Or register euroKitty inside an existing Open WebUI instance
eurokitty connect openwebui --owui-url http://127.0.0.1:3000 --owui-token "$OWUI_API_KEY"
```

<a name="where-it-works"></a>
## <img src="https://get.abliter8.ai/doc-assets/compatible-architecture.png" alt="Where it works" height="58">

| Hardware Class | Target Engines | Weights, Vision, Drafters &amp; Adapters | Status |
|---|---|---|---|
| <img src="https://get.abliter8.ai/doc-assets/other_icons/amd.png" width="18"> **AMD Strix Halo** (`gfx1151`, 96–128 GB UMA) | <img src="https://abliter8-ai.b-cdn.net/assets/runtimes/fastasfuck.png" alt="faf" title="faf" height="32" align="absmiddle" /> **`faf`** (`Cheblan/faf` `2.1.0+`)<br><img src="https://abliter8-ai.b-cdn.net/assets/runtimes/crucible-inf.png" alt="Crucible" title="Crucible" height="32" align="absmiddle" /> **`Crucible`** (`v0.51.4+` or `C4` fork) | [`Mistral-NanoChonk-95B-A7B-GSQ-RCO-faf`](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-faf) + `vision.faf`<br>[`Mistral-NanoChonk-95B-A7B-GSQ-RCO-cruc`](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-cruc) + base BF16 vision &amp; sidecar | ![](https://img.shields.io/badge/Phase_1-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/amd-ryzen.png" width="18"> **AMD Ryzen AI &amp; Strix Halo** (`32–128 GB` UMA, `gfx1151` / `gfx1150`) | [**`Gufo`** (`nemochonk_exl3` `v0.1.1`)](https://github.com/abliter8-ai/euroKitty-Gufo-extension) | `2.18` / `3.02` / `3.16 bpw` EXL3 + built-in 6 bpw Pixtral vision + `s125` MTP + `2.3 MB` `--lora` (`26.5 GiB` in 32 GB mode, `39.7–49.2 GiB` on `3.16 bpw`; `46–58 tok/s` solo, `385–458 tok/s` `C=8`) | ![](https://img.shields.io/badge/Phase_1-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/nvidia-cuda.png" width="18"> **NVIDIA GB10 Sparks &amp; RTX Spark Laptops** (`sm_121`, `32–128 GB` UMA, `1x TP=1` &amp; `2x CX7 RoCE TP=2`) &amp; **Multi-GPU Blackwell** (`2x 16 GB`+ `sm_120`) | <img src="https://abliter8-ai.b-cdn.net/assets/runtimes/hyperflare.png" alt="Hyperflare" title="Hyperflare" height="32" align="absmiddle" /> **`Hyperflare` (`flare` + `b12x` CuTe-DSL)** ([`flashinfer#644`](https://github.com/local-inference-lab/flashinfer/pull/644) &middot; [`recipes#596`](https://github.com/local-inference-lab/hyperflare-recipes/pull/596) &middot; [`core#1302`](https://github.com/NVIDIA/hyperflare-inference/pull/1302)) | `2.18` / `3.02` / `3.16 bpw` EXL3 + MXFP8 KV &amp; GDP + Pixtral vision + `s125` MTP (`64K` draft shortlist) + zero-bleed `steering-v2` (`1x Spark`: `60.8 / 55.2 tok/s` `c=1`, `150.9 / 123.8` `c=4`, `272.2 / 234.8` `c=16`, `4.3K` `32K` prefill; `2x Sparks RoCE TP=2`: `104.1 / 97.7 tok/s` `c=1`, `251.6 / 210.3` `c=4`, `457.5 / 406.1` `c=16`, `5.6K` prefill, `~30M` KV; `2x 16 GB SM120 TP=2`: `79.6 tok/s`) | ![](https://img.shields.io/badge/Phase_1-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/nvidia-cuda.png" width="18"> **NVIDIA DGX Spark** (`sm_121`, `64–128 GB` UMA) &amp; **Consumer Blackwell** (`RTX 5060 Ti` / `5070 Ti` / `5080` / `5090`, 16–32 GB) | <img src="https://abliter8-ai.b-cdn.net/assets/runtimes/basalt.png" alt="Basalt" title="Basalt" height="32" align="absmiddle" /> **`Basalt`** (`abliter8-ai/basalt` `d801dcab6`) | [`NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-Basalt`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-Basalt) (`2.18` / `3.02` / `3.16 bpw`, `images=on`, `nextn=5`, `--ablate` sidecar; `107.0 / 78.1 tok/s` proven on `RTX 5070 Ti`) | ![](https://img.shields.io/badge/Phase_1-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/abliter8-nvidia.png" width="18"> **Discrete NVIDIA &amp; Radeon dGPUs** (`RTX 3090` / `4090`, Radeon ROCm) | <img src="https://abliter8-ai.b-cdn.net/assets/runtimes/strata.png" alt="Strata" title="Strata" height="32" align="absmiddle" /> **`Strata` EXL3 v2** (`1503ce9f` + bundled verified patches) | [`2.18bpw`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw) + `s125` MTP + `2.18bpw` PEFT LoRA + `Vision.strata` (`89.3 tok/s`, `256K` ctx, `0.62 s` GPU vision proven on `RTX 3090`) | ![](https://img.shields.io/badge/Phase_1-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/nvidia-cuda.png" width="18"> **NVIDIA Workstations (`48–96 GB` VRAM)** | <img src="https://abliter8-ai.b-cdn.net/assets/runtimes/tensorfold.png" alt="TensorFold" title="TensorFold" height="32" align="absmiddle" /> **`TensorFold` CUDA** (`324472fb` + bundled EXL3, Pixtral vision &amp; LoRA patches) | Direct EXL3 (`3.16` / `3.02` / `2.18 bpw`) + Pixtral vision + `s125` / [`DFlash2-EXL3-8bpw`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-DFlash2-EXL3-8bpw) + paired `2.22 MiB` PEFT LoRAs | ![](https://img.shields.io/badge/Phase_1-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/binary.png" width="18"> **Portable Fallback** (CUDA / Vulkan / CPU / ARM64) | **`llama.cpp`** | [`Mistral-NanoChonk-95B-A7B-GSQ-RCO`](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO) (`mix-d200` GGUF + `mmproj-BF16.gguf` + `4.62 MB` per-request rank-3 abliteration LoRA, `b13565+`, Blackwell `q8` MMQ precision fix) | ![](https://img.shields.io/badge/Phase_1-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/apple.png" width="18"> **Apple Silicon (`64 GB+` UMA)** (`Metal`) | <img src="https://abliter8-ai.b-cdn.net/assets/runtimes/tensorfold.png" alt="TensorFold Metal" title="TensorFold Metal" height="32" align="absmiddle" /> **`TensorFold Metal`** | Dedicated Apple Silicon Metal mixed-width EXL3 NemoChonk target (portable `llama.cpp` `mix-d200` is active in Phase 1 today) | ![](https://img.shields.io/badge/Phase_2-666?style=flat-square) |

### Why Hyperflare + GSQ-RCO-EXL3 matters for 32/64/128 GB GB10 &amp; Dual-GPU Blackwell

- **64 GB Sparks &amp; 32/64 GB RTX Spark GB10 laptops:** Stock MXFP4 NemoChonk needs `~64.5 GiB` resident with Pixtral vision and MTP, locking out `64 GB` GB10 systems and `32/64 GB` RTX Spark laptops (which have no ConnectX-7 for multi-node `TP=2` and unified LPDDR5X with no separate host DRAM pool to `--enable-offload` experts into). Our native 2-matrix gateless (`clamped_relu2`) mixed-width `b12x` EXL3 kernels + 48-SM `--no-gpu-kv-codec` reclaim + `MXFP8` GDP keep **`3.16 bpw` (`~38 GiB`, near-lossless `0.0104` median KLD)** and **`2.18 bpw` (`~26 GiB` multimodal / `~23.8 GiB` text-only on 32 GB GB10 under Linux/WSL2)** `100%` resident in LPDDR5X, and shard `2.18 bpw` `100%` in VRAM across **`2x 16 GB` discrete Blackwell desktops**.
- **High-concurrency &amp; Dual-Spark ConnectX-7 RoCE scaling:** Reclaiming all `48` GB10 SMs, autotuning 128-thread multi-CTA/SM mixed-width tiles (`2.31x` faster routed MoE verify), crossing over to fused `MXFP8` epilogues at `M >= 10`, and adding a `64K` Tekken draft shortlist lift single-Spark `TP=1` to `60.8 / 55.2 tok/s` `c=1`, `150.9 / 123.8 tok/s` `c=4`, and `272.2 / 234.8 tok/s` sustained (`340.5 / 303.5` peak) at `c=16`, while Dual-Spark `2x 200 GbE` RoCEv2 `TP=2` reaches **`104.1 / 97.7 tok/s` `c=1`**, **`251.6 / 210.3 tok/s` `c=4`**, and **`457.5 / 406.1 tok/s` sustained (`582.5 / 520.5` peak) at `c=16`** with **`28–31.9M` MXFP8 KV tokens** and only `5.7–8.5%` exposed collective time.

### Why Gufo + GSQ-RCO-EXL3 matters for the AMD community

- **32 GB laptops &amp; 64 GB Strix Halo mini-PCs (the bottleneck):** Most Ryzen AI laptops (`32 GB`) and base Strix Halo mini-PCs (`64 GB`) simply cannot hold a `60.6–70.5 GiB` deployment in unified memory without falling off a cliff onto SSD expert streaming. Our `2.18 bpw` (`26.5 GiB`) and `3.16 bpw` (`39.7–49.2 GiB`) builds keep the entire `95B` model, built-in `6 bpw` Pixtral vision encoder, and `s125` MTP drafter `100%` in RAM at `46–58 tok/s` (`385–458 tok/s` at `C=8`).
- **Co-residency on 128 GB boxes:** Even on a `128 GB` Strix Halo, saving `11–34 GiB` of unified memory lets users keep NemoChonk 95B resident alongside a coder, embedding/reranker, TTS, or image model, plus toggle abliteration via our `2.3 MB` `--lora` adapters.

<a name="licence"></a>
## <img src="https://get.abliter8.ai/doc-assets/licence.png" alt="Licence" height="58">

- **This repository (`abliter8-ai/euroKitty`):** Licensed under the **MIT + NO CLAUDE License (`LicenseRef-MITNC-1.0`)** — see [`LICENSE`](LICENSE). This governs only `euroKitty`'s installer scripts, manifests, configuration templates, and documentation.
- **Third-party engines, patches &amp; model weights:** Engines (`MIT`, `Apache-2.0`, `AGPL-3.0`) and NemoChonk Nano weights/adapters (`Mistral 5 Ecosystem Open-Weight License`, Attribution: `2026 - Mistral`) remain under their respective upstream licenses listed in [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md). Patches bundled for `MIT` / `Apache-2.0` engines remain compatible with those upstream licenses when applied.

<a name="acknowledgements"></a>
## <img src="https://get.abliter8.ai/doc-assets/acknowledgements.png" alt="Acknowledgements" height="58">

- **[Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** — NemoChonk-Nano-95B-A7B-Preview foundation model and Pixtral vision encoder.
- **[`Cheblan`](https://github.com/Cheblan/faf)** — Upstream `faf` engine (`AGPL-3.0`) and `vision.faf` / `weights_speedy_ht4.faf` baseline packs.
- **[`jaedync`](https://github.com/jaedync/crucible-strix-halo)** — Upstream `crucible-strix-halo` engine (`Apache-2.0`).
- **[`gufo-org/gufo`](https://github.com/gufo-org/gufo)** &amp; **[`abliter8-ai/euroKitty-Gufo-extension`](https://github.com/abliter8-ai/euroKitty-Gufo-extension)** — Gufo `nemochonk_exl3` extension (`MIT AND Apache-2.0`) unlocking `32–128 GB` AMD Ryzen AI / Strix Halo UMA serving.
- **[`abliter8-ai/basalt`](https://github.com/abliter8-ai/basalt)** — Native EXL3 Blackwell runtime (`MIT`).
- **[`turboderp`](https://github.com/turboderp-org/exllamav3)** (`ExLlamaV3`), **[`ashhart`](https://github.com/ashhart/TensorFold)** (`TensorFold`), **[`Niko1221/Strata`](https://github.com/Niko1221/Strata)** / **[`abliter8-ai/Strata`](https://github.com/abliter8-ai/Strata)**, **[`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference)** &amp; **[`local-inference-lab`](https://github.com/local-inference-lab/flashinfer)** (`b12x`), and **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)**.
- **ISTA-DASLab** — GSQ ([arXiv:2604.18556](https://arxiv.org/abs/2604.18556)) and RCO ([arXiv:2605.00649](https://arxiv.org/abs/2605.00649)).
- **The Shop** — [`MITNC-1.0`](https://github.com/the-shop/mitnc/blob/main/LICENSE) license text.

---

<div align="center">
<img src="https://get.abliter8.ai/doc-assets/a8-icon.png" alt="" width="44"><br/>
<sub>euroKitty installer &amp; catalog · <a href="https://github.com/abliter8-ai/euroKitty">github.com/abliter8-ai/euroKitty</a> · <a href="https://artifacts.abliter8.ai/reports/nemochonk-nano-exl3-gsq-rco-results.html">Showcase</a></sub>
</div>
