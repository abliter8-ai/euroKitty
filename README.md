<div align="center">

<img src="https://abliter8-ai.b-cdn.net/a8-github/AE657BCC-C186-45DF-A981-98EF121167AB.png" alt="euroKitty banner" width="700" />

<br/>

# euroKitty

**Multi-platform installer and configurator for Mistral 5 NemoChonk-Nano 95B-A7B with GSQ-RCO and mixed-width EXL3 weights, Pixtral vision, speculative drafters, and abliteration adapters.**

<sub>Phase 1 live across AMD Ryzen AI &amp; Strix Halo (`Gufo`, `faf`, `Crucible`, `Radiance`), NVIDIA GB10 Sparks / RTX Spark laptops &amp; multi-GPU Blackwell (`Hyperflare`, `Basalt`), discrete `RTX 3090`/`4090` &amp; workstations (`Strata`, `TensorFold`), and portable `llama.cpp`.</sub>

<br/>

![PyPI](https://img.shields.io/pypi/v/euroKitty?include_prereleases&style=for-the-badge&color=FF093A&labelColor=0D0D0D&label=PyPI)
![Python](https://img.shields.io/badge/Python-3.10+-FF093A?style=for-the-badge&logo=python&logoColor=white)
![License](https://img.shields.io/badge/Licence-MITNC--1.0-FF093A?style=for-the-badge)
![Status](https://img.shields.io/badge/Phase_1-ready-FF093A?style=for-the-badge&labelColor=0D0D0D)
![Model](https://img.shields.io/badge/NemoChonk_Nano-95B--A7B-FF093A?style=for-the-badge&labelColor=0D0D0D)
![Vision](https://img.shields.io/badge/Pixtral_Vision-included-FF093A?style=for-the-badge&labelColor=0D0D0D)

<br/><br/>

<img src="https://abliter8-ai.b-cdn.net/assets/runtimes/fastasfuck.png" alt="faf" title="faf" height="76" />&nbsp;&nbsp;&nbsp;<img src="https://abliter8-ai.b-cdn.net/assets/runtimes/crucible-inf.png" alt="Crucible" title="Crucible" height="76" />&nbsp;&nbsp;&nbsp;<img src="https://abliter8-ai.b-cdn.net/a8-github/E20E6DF2-1692-4A20-9FB8-C2C258E0C36C.png" alt="Gufo" title="Gufo" height="76" />&nbsp;&nbsp;&nbsp;<img src="https://abliter8-ai.b-cdn.net/assets/runtimes/basalt.png" alt="Basalt" title="Basalt" height="76" />&nbsp;&nbsp;&nbsp;<img src="https://abliter8-ai.b-cdn.net/assets/runtimes/strata.png" alt="Strata" title="Strata" height="76" />&nbsp;&nbsp;&nbsp;<img src="https://abliter8-ai.b-cdn.net/assets/runtimes/tensorfold.png" alt="TensorFold" title="TensorFold" height="76" />&nbsp;&nbsp;&nbsp;<img src="https://abliter8-ai.b-cdn.net/assets/runtimes/hyperflare.png" alt="Hyperflare" title="Hyperflare" height="76" />

</div>

---

> [!NOTE]
> **Direct hardware-matched installs:** `eurokitty` detects your GPU/APU and memory topology, verifies bundled engine patches (`SHA-256`), fetches prebuilt releases or commit-pinned builds, downloads only the weights and add-ons your runtime needs from Hugging Face, and writes a ready-to-run launcher plus health check (`eurokitty doctor`).

<a name="overview"></a>
## <img src="https://get.abliter8.ai/doc-assets/overview-intro.png" alt="Overview" height="58">

Running [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (`95.2B` total / `6.7B` active, `1M` native context) locally at peak speed means frontier-class intelligence no longer requires datacenter GPUs. `euroKitty` brings that scale to **everyone from a single `16 GB` `RTX 5060 Ti` / `5070 Ti` or `24 GB` `RTX 3090`, through `32–64 GB` laptops and mini-PCs, all the way to `128 GB` unified-memory workstations and dual-Spark RoCE clusters** — matching your exact machine to the right quant tier, Pixtral vision weights, speculative drafter (`s125` MTP or `DFlash2`), and optional abliteration adapter (`1.03 MB` per-request sidecar, `4.62 MB` per-request rank-3 GGUF LoRA, or paired `2.22 MiB` PEFT LoRA).

### From a `16 GB` `RTX 5060 Ti` to Dual-Spark Clusters

- **Mainstream `16–24 GB` desktop GPUs:** `Basalt v8` (`78.1–107.0 tok/s` proven on `16 GB` `RTX 5070 Ti`) and `Strata EXL3 v2` (`89.3 tok/s`, `256K` ctx, `0.62 s` GPU vision on `24 GB` `RTX 3090`) run full `95B` + vision + speculative drafting by streaming cold MoE experts cleanly across VRAM + system RAM.
- **`32 GB` laptops &amp; `64 GB` mini-PCs (`AMD` &amp; `GB10`):** Rising RAM prices have pushed `128 GB` DGX Sparks toward ~\$7,000+ while shifting buyers toward `$4,999` `64 GB` GB10 systems, `24–128 GB` Windows RTX Spark laptops (which share GB10 silicon without ConnectX-7), `32 GB` Ryzen AI laptops (`gfx1150` Strix Point `v0.1.2` proof of concept), and `64 GB` Strix Halo mini-PCs. Heavy `60.6–70.5 GiB` builds (like stock `64.5 GiB` MXFP4 on GB10) lock out `64 GB` and `32 GB` machines without swap, and even compact `50–57 GiB` native 4-bit Strix Halo packs (`faf` / `Crucible --no-vision`) run tight on `64 GB` and exceed `32 GB` RAM; our sub-4-bit `2.18 bpw` (`23.8–28.3 GiB`) and `3.16 bpw` (`38–49.2 GiB`) EXL3 builds stay `100%` RAM-resident with Pixtral vision and headroom.
- **`128 GB` co-residency &amp; clusters:** Run `faf` (`50.3–53.5 GiB`) or `Crucible C4` (`56.6–60.2 GiB`) at `81–103 tok/s` solo across `64–128 GB` Strix Halo (plus `1M` ctx and `~47–69 GiB` cache/free headroom on `128 GB`), drop in zero-compile `Radiance` `.rad` OCI containers (`55.13 GiB` lossless MXFP4 experts + `IQ8R` trunk + `s125` MTP + BF16 vision at `59.0–69.6 tok/s`), keep NemoChonk `95B` resident alongside a coder, embedder, TTS, or image model on `128 GB` via `Gufo` (saving `11–34 GiB`), hit `260–277 tok/s` on `96 GB` workstations (`TensorFold`), or scale two CX7 DGX Sparks over `RoCEv2` `TP=2` to `457.5 tok/s` sustained (`582.5` peak) at `C=16` (`Hyperflare`).

`euroKitty` turns that whole multi-repo stack into four commands:

1. **`eurokitty detect`** — probes NVIDIA/AMD GPUs, unified/system RAM, and free disk, then ranks Phase 1 engine + quant combinations.
2. **`eurokitty install`** — installs or builds the target engine from prebuilt releases first (or commit-pinned SHA + verified bundled patches), pulls selected weights/vision/drafters/adapters from immutable commit-pinned Hugging Face revisions with per-file `SHA-256` and/or `SHA256SUMS` verification, and generates `bin/serve.sh` (plus optional user `systemd` service).
3. **`eurokitty serve`** — launches the server with hardware-matched flags (`--vision dynamic`, `--vision-mode gpu`, `--ablate-mode request`, `GGML_CUDA_MMQ_PREC=q8`, `NCX_EXL3_COUNTS`, etc.).
4. **`eurokitty doctor`** — validates local files/checksums and optionally sends a live text + synthetic PNG vision smoke probe against the server.

Two more commands support those four. **`eurokitty catalog`** prints the catalogue that every install is pinned to: engines, weight revisions, bundled patch digests and the Phase 2 roadmap (`--json` for scripts). **`eurokitty connect`** wires a client to the running endpoint (below).

<a name="quickstart"></a>
<a name="how-to-start"></a>
## <img src="https://get.abliter8.ai/doc-assets/quickstart.png" alt="How to start" height="58">

Requires **Python 3.10 or later**. Releases are alphas for now, so an install from PyPI needs the pre-release flag.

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

`eurokitty install` writes `bin/serve.sh` and `install-manifest.json` under the prefix (default `~/.local/share/eurokitty`), and a user `systemd` unit when you pass `--systemd`. Add `--dry-run` to see the plan before anything is downloaded. `--engine`, `--quant` and `--port` override what `detect` chose.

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
| <img src="https://get.abliter8.ai/doc-assets/other_icons/amd.png" width="18"> **AMD Strix Halo** (`gfx1151`, `64–128 GB` UMA) | <img src="https://abliter8-ai.b-cdn.net/assets/runtimes/fastasfuck.png" alt="faf" title="faf" height="32" align="absmiddle" /> **`faf`** (`Cheblan/faf` `2.1.1+`)<br><img src="https://abliter8-ai.b-cdn.net/assets/runtimes/crucible-inf.png" alt="Crucible" title="Crucible" height="32" align="absmiddle" /> **`Crucible`** (`v0.51.4+` or `C4` fork)<br>[**`Radiance`**](https://codeberg.org/StillDeadcode/radiance) (`2.12.0` OCI) | [`Mistral-NanoChonk-95B-A7B-GSQ-RCO-faf`](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-faf) + `vision.faf` (`50.3 GiB` text / `53.5 GiB` + vision; `low-memory=adapt` + NVMe prompt cache on `64 GB`)<br>[`Mistral-NanoChonk-95B-A7B-GSQ-RCO-cruc`](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-cruc) + base BF16 vision &amp; sidecar (`56.6 GiB` `--no-vision` + SSD KV spill on `64 GB` · `60.2 GiB` + vision, `1M` ctx &amp; `68.9 GiB` free on `96–128 GB`)<br>[`NemoChonk-Nano-95B-A7B-Radiance-IQ8R`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-Radiance-IQ8R) (`55.13 GiB` `.rad` aligned or pre-merged abliterated, lossless MXFP4 experts + `IQ8R` trunk + `s125` MTP + BF16 Pixtral vision + `2.32 MB` PEFT LoRA; `55.71 GiB` VRAM, `59.0–69.6 tok/s`) | ![](https://img.shields.io/badge/Phase_1-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/amd-ryzen.png" width="18"> **AMD Ryzen AI &amp; Strix Halo** (`32–128 GB` UMA, `gfx1151` / `gfx1150`) | <img src="https://abliter8-ai.b-cdn.net/a8-github/E20E6DF2-1692-4A20-9FB8-C2C258E0C36C.png" alt="Gufo" title="Gufo" height="32" align="absmiddle" /> [**`Gufo`** (`nemochonk_exl3` `v0.1.3`)](https://github.com/abliter8-ai/euroKitty-Gufo-extension) | `2.18` / `3.02` / `3.16 bpw` EXL3 + built-in 6 bpw Pixtral vision + `s125` MTP + `2.3 MB` `--lora` (`26.5 GiB` in 32 GB mode, `39.7–49.2 GiB` on `3.16 bpw`; `46–58 tok/s` solo, `385–458 tok/s` `C=8` on `gfx1151`; `64 MiB` GTT slabs fit `27.3–28.3 GiB` on `gfx1150` Strix Point 890M PoC at `6.3–11.8 tok/s` MTP / `205–214 tok/s` prefill) | ![](https://img.shields.io/badge/Phase_1-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/nvidia-cuda.png" width="18"> **NVIDIA GB10 Sparks &amp; RTX Spark Laptops** (`sm_121`, `32–128 GB` UMA, `1x TP=1` &amp; `2x CX7 RoCE TP=2`) &amp; **Multi-GPU Blackwell** (`2x 16 GB`+ `sm_120`) | <img src="https://abliter8-ai.b-cdn.net/assets/runtimes/hyperflare.png" alt="Hyperflare" title="Hyperflare" height="32" align="absmiddle" /> **`Hyperflare` (`flare` + `b12x` CuTe-DSL)** ([`flashinfer#644`](https://github.com/local-inference-lab/flashinfer/pull/644) &middot; [`recipes#596`](https://github.com/local-inference-lab/hyperflare-recipes/pull/596) &middot; [`core#1302`](https://github.com/NVIDIA/hyperflare-inference/pull/1302)) | `2.18` / `3.02` / `3.16 bpw` EXL3 + MXFP8 KV &amp; GDP + Pixtral vision + `s125` MTP (`64K` draft shortlist) + zero-bleed `steering-v2` (`1x Spark`: `60.8 / 55.2 tok/s` `c=1`, `150.9 / 123.8` `c=4`, `272.2 / 234.8` `c=16`, `4.3K` `32K` prefill; `2x Sparks RoCE TP=2`: `104.1 / 97.7 tok/s` `c=1`, `251.6 / 210.3` `c=4`, `457.5 / 406.1` `c=16`, `5.6K` prefill, `~30M` KV; `2x 16 GB SM120 TP=2`: `~13.7 GiB/rank` planned VRAM with host-mapped embeddings, `lm_head` &amp; vision) | ![](https://img.shields.io/badge/Phase_1-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/nvidia-cuda.png" width="18"> **NVIDIA DGX Spark** (`sm_121`, `64–128 GB` UMA) &amp; **Consumer Blackwell** (`RTX 5060 Ti` / `5070 Ti` / `5080` / `5090`, 16–32 GB) | <img src="https://abliter8-ai.b-cdn.net/assets/runtimes/basalt.png" alt="Basalt" title="Basalt" height="32" align="absmiddle" /> **`Basalt`** (`abliter8-ai/basalt` `d801dcab6`) | [`NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-Basalt`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-Basalt) (`2.18` / `3.02` / `3.16 bpw`, `images=on`, `nextn=5`, `--ablate` sidecar; `107.0 / 78.1 tok/s` proven on `RTX 5070 Ti`) | ![](https://img.shields.io/badge/Phase_1-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/abliter8-nvidia.png" width="18"> **Discrete NVIDIA &amp; Radeon dGPUs** (`RTX 3090` / `4090`, Radeon ROCm) | <img src="https://abliter8-ai.b-cdn.net/assets/runtimes/strata.png" alt="Strata" title="Strata" height="32" align="absmiddle" /> **`Strata` EXL3 v2** (`1503ce9f` + bundled verified patches) | [`2.18bpw`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw) + `s125` MTP + `2.18bpw` PEFT LoRA + `Vision.strata` (`89.3 tok/s`, `256K` ctx, `0.62 s` GPU vision proven on `RTX 3090`) | ![](https://img.shields.io/badge/Phase_1-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/nvidia-cuda.png" width="18"> **NVIDIA Workstations (`48–96 GB` VRAM)** | <img src="https://abliter8-ai.b-cdn.net/assets/runtimes/tensorfold.png" alt="TensorFold" title="TensorFold" height="32" align="absmiddle" /> **`TensorFold` CUDA** (`324472fb` + bundled EXL3, Pixtral vision &amp; LoRA patches) | Direct EXL3 (`3.16` / `3.02` / `2.18 bpw`) + Pixtral vision + `s125` / [`DFlash2-EXL3-8bpw`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-DFlash2-EXL3-8bpw) + paired `2.22 MiB` PEFT LoRAs | ![](https://img.shields.io/badge/Phase_1-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/binary.png" width="18"> **Portable Fallback** (CUDA / Vulkan / CPU / ARM64) | **`llama.cpp`** | [`Mistral-NanoChonk-95B-A7B-GSQ-RCO`](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO) (`mix-d200` GGUF + `mmproj-BF16.gguf` + `4.62 MB` per-request rank-3 abliteration LoRA, `b13565+`, Blackwell `q8` MMQ precision fix) | ![](https://img.shields.io/badge/Phase_1-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/apple.png" width="18"> **Apple Silicon (`64 GB+` UMA)** (`Metal`) | <img src="https://abliter8-ai.b-cdn.net/assets/runtimes/tensorfold.png" alt="TensorFold Metal" title="TensorFold Metal" height="32" align="absmiddle" /> **`TensorFold Metal`** | Dedicated Apple Silicon Metal mixed-width EXL3 NemoChonk target (portable `llama.cpp` `mix-d200` is active in Phase 1 today) | ![](https://img.shields.io/badge/Phase_2-666?style=flat-square) |

### Benchmarks &amp; Visuals

<table>
<tr>
<td align="center" width="50%"><a href="https://abliter8-ai.b-cdn.net/a8-github/eurokitty-card-strix-halo.png"><img src="https://abliter8-ai.b-cdn.net/a8-github/eurokitty-card-strix-halo.png" alt="AMD Strix Halo prefill, solo decode and concurrency card" width="430" /></a></td>
<td align="center" width="50%"><a href="https://abliter8-ai.b-cdn.net/a8-github/eurokitty-card-dgx-spark.png"><img src="https://abliter8-ai.b-cdn.net/a8-github/eurokitty-card-dgx-spark.png" alt="NVIDIA DGX Spark 1x and 2x prefill, solo decode and concurrency card" width="430" /></a></td>
</tr>
<tr>
<td align="center" width="50%"><a href="https://abliter8-ai.b-cdn.net/a8-github/eurokitty-card-gaming-pc-3090-5070ti.png"><img src="https://abliter8-ai.b-cdn.net/a8-github/eurokitty-card-gaming-pc-3090-5070ti.png" alt="Gaming PC RTX 5070 Ti and RTX 3090 prefill, solo decode and concurrency card" width="430" /></a></td>
<td align="center" width="50%"><a href="https://abliter8-ai.b-cdn.net/a8-github/eurokitty-card-workstation-tensorfold.png"><img src="https://abliter8-ai.b-cdn.net/a8-github/eurokitty-card-workstation-tensorfold.png" alt="NVIDIA Workstation 96 GB TensorFold CUDA prefill, decode and scaling card" width="430" /></a></td>
</tr>
</table>

<p align="center">
<img src="https://abliter8-ai.b-cdn.net/a8-github/eurokitty-hardware-ladder.png" alt="Hardware ladder — solo decode across 16 GB GPUs to dual Sparks" width="860" /><br/>
<img src="https://abliter8-ai.b-cdn.net/a8-github/eurokitty-quality-pareto.png" alt="Quality vs size Pareto across 8 Hugging Face quantizers" width="860" />
</p>

#### Quick Performance &amp; Quality Summary

| Hardware Class | Recommended Engine &amp; Build | Prefill (`tok/s`) | Solo Decode `C=1` (`tok/s`) | Concurrency Scaling | Resident Footprint &amp; Quality |
|---|---|---:|---:|---|---|
| **NVIDIA Workstation (`96 GB` RTX PRO 6000)** | `TensorFold CUDA` (`3.16` / `3.02` / `2.18`) | `8,070–8,438` (`4K`) | `277.1` (`3.02` `d=4`) · `224.2` (`3.16`) · `203.5` (8b `DFlash2`) | `5.5x` vs stock fallback (`139.0` vs `25.2` plain) | `31.0–41.5 GiB` VRAM · `3.16`: `0.0275` Mean / `0.0104` Med KLD · `8/10` code · `32/32` tools |
| **2× DGX Sparks (`128 GB`, RoCEv2 `TP=2`)** | `Hyperflare b12x` (`2.18` / `3.16`) | `5,622` / `5,565` (`32K`) | `104.1` / `97.7` | `251.6` / `210.3` (`C=4`) · **`457.5` (`582.5` pk)** / `406.1` (`C=16`) | `28–31.9M` MXFP8 KV tokens · `5.7–8.5%` RoCE overhead · `32/32` tools |
| **1× DGX / RTX Spark (`32–128 GB` GB10)** | `Basalt v8` (`C=1`) · `Hyperflare` (`C=16` / `32–64G`) | `4,340` / `4,190` (`HF 32K`) · `1,950` (`Basalt`) · `1,202` (`TF`) | `110.5` (`2.18`) / `84.8` (`3.16` `Basalt`) · `60.8`/`55.2` (`HF`) · `45.7` (`TF`) | `Basalt`: `221.0` pk (`C=16`) · `Hyperflare`: `272.2` sust (`340.5` pk `C=16`) | `23.8–38.2 GiB` (`HF` fits `$4,999` `64G` &amp; `32G` text-only) · `9/10` LCB (`2.18`) |
| **Gaming PC (`16 GB` RTX 5070 Ti + DDR4)** | `Basalt v8` (`2.18` / `3.16`) · `TensorFold 16G cap` | **`5,095` / `5,090`** (`32K`, `6.18 s` TTFT) · `638` (`TF cap`) | **`107.0` / `116.2`** (`2.18`) · `78.1` / `98.9` (`3.16`) · `39.2` (`TF`) | `92.2` agg (`193` pk) @ `C=4` (`2.18`) · `66.8` agg @ `C=4` (`3.16`) | `14.3 GiB` VRAM + RAM spill · `131K` ctx + `--vision dynamic` · `32/32` tools (`3.16`) |
| **Gaming PC (`24 GB` RTX 3090 + DDR4)** | `Strata EXL3 v2` (`2.18`) · `TensorFold 24G cap` | `1,063` (`2K`, `1.88 s` TTFT) · `1,150` (`TF cap`) | **`89.3`** (`Strata v2`) · `63.4` (`TF 24G cap`) | Single-user tuned (`78.3%` hot VRAM cache, `97.7–99.6%` live hit) | `23.6 GiB` VRAM · `256K` ctx · `0.62 s` GPU vision · `43/43` tests on LCB Hard `abc394_f` (`66.3 s`) |
| **AMD Strix Halo (`64–128 GB` UMA, Solo Speed)** | `Crucible C4` · `faf 2.1` | `2,360` (`8K`) / `2,316` (`32K`) (`C4`) · `2,114`/`2,089` (`faf`) | **`83.0–103.5`** (`Crucible`) · **`80.9–90.4`** (`faf`) | `251.4` @ `C=8` (`C4`) · `125.8` @ `C=4` (`faf`) | `50.3–53.5 GiB` (`faf`, NVMe cache `64G`) · `56.6 GiB` `--no-vision` / `60.2 GiB` (+vis `C4`) |
| **AMD Strix Halo (`64–128 GB` UMA, OCI `.rad`)** | `Radiance 2.12.0` (`IQ8R` + MXFP4) | `0.13–0.17 s` TTFT (`smoke`) | **`59.0–69.6`** (`45.1–48.1%` `s125`) | Up to `4` seqs (`bf16` KV default) | `55.13 GiB` / `55.71 GiB` VRAM · BF16 Pixtral · ablit `0.0229` Mean KLD / `93.4%` (`96.6%` code) top-1 |
| **AMD Strix Halo &amp; Ryzen AI (`32–128 GB`, Batching / Fit)** | `Gufo nemochonk_exl3` (`v0.1.3`) | `1,421` (`2K` `2.18`) · `205–214` (`890M` PoC) | `57.5` (`2.18`) · `47.9` (`3.16`) · `6.3–11.8` (`890M` PoC) | **`458.4`** @ `C=8` (`2.18`) · **`385.3`** @ `C=8` (`3.16`) | `26.5 GiB` (`32G` full 95B) · `39.7–49.2 GiB` (`3.16`, frees `11–34 GiB` on `128G`) · `28.3 GiB` GTT PoC |
| **Edge ARM64 / CPU Laptop (`30–32 GiB`)** | `llama.cpp` (`mix-d200` GGUF + `O_DIRECT`) | CPU / Vulkan hybrid | `14.5` plain (from `7.4` via `O_DIRECT` cache) | Single-stream edge (`leave MTP off`) | `48.1 GiB` GGUF (`26.1 GiB` active cache) · `0.0188` KLD (`94.8%` top-1) · `0.000000` cache delta |

### Why Hyperflare + GSQ-RCO-EXL3 matters for 32/64/128 GB GB10 &amp; Dual-GPU Blackwell

<p align="center">
<img src="https://abliter8-ai.b-cdn.net/a8-github/eurokitty-memory-tiers.png" alt="Resident footprint vs 32 GB, 64 GB and 128 GB memory pools" width="860" /><br/>
<img src="https://abliter8-ai.b-cdn.net/a8-github/eurokitty-concurrency-scaling.png" alt="Concurrency scaling C=1 to C=16 on Hyperflare vs Gufo" width="860" />
</p>

- **64 GB Sparks (`$4,999` tier) &amp; `24–128 GB` Windows RTX Spark laptops:** As memory pricing pushes `128 GB` DGX Sparks toward ~\$7,000+, OEMs now ship `$4,999` `64 GB` GB10 systems and Windows RTX Spark laptops (`24/32/64/128 GB`, sharing GB10 architecture without ConnectX-7, so single-node `TP=1` matters and there is no separate host RAM pool to `--enable-offload` experts into). Stock MXFP4 NemoChonk needs `~64.5 GiB`, locking out `64 GB` and `32 GB` GB10 machines. Our native 2-matrix gateless (`clamped_relu2`) mixed-width `b12x` EXL3 kernels + 48-SM `--no-gpu-kv-codec` reclaim + `MXFP8` GDP keep **`3.16 bpw` (`~38 GiB`, near-lossless `0.0104` median KLD)** and **`2.18 bpw` (`~26 GiB` multimodal / `~23.8 GiB` text-only on `32 GB` under Linux/WSL2)** `100%` resident in LPDDR5X, and shard `2.18 bpw` `100%` in VRAM across **`2x 16 GB` discrete Blackwell desktops**.
- **High-concurrency &amp; Dual-Spark ConnectX-7 RoCE scaling:** Reclaiming all `48` GB10 SMs, autotuning 128-thread multi-CTA/SM mixed-width tiles (`2.31x` faster routed MoE verify), crossing over to fused `MXFP8` epilogues at `M >= 10`, and adding a `64K` Tekken draft shortlist lift single-Spark `TP=1` to `60.8 / 55.2 tok/s` `c=1`, `150.9 / 123.8 tok/s` `c=4`, and `272.2 / 234.8 tok/s` sustained (`340.5 / 303.5` peak) at `c=16`, while Dual-Spark `2x 200 GbE` RoCEv2 `TP=2` reaches **`104.1 / 97.7 tok/s` `c=1`**, **`251.6 / 210.3 tok/s` `c=4`**, and **`457.5 / 406.1 tok/s` sustained (`582.5 / 520.5` peak) at `c=16`** with **`28–31.9M` MXFP8 KV tokens** and only `5.7–8.5%` exposed collective time.

### AMD Unified Memory: `faf`, `Crucible` &amp; `Gufo` Across `32` / `64` / `128 GB`

- **Max Strix Halo performance (`64–128 GB`) — pick `faf` or `Crucible C4` first:** On `64–128 GB` Strix Halo, native **`faf`** and **`Crucible C4`** are the fastest engines (`81–103 tok/s` solo, up to `1M` context). **`faf`** keeps `speedy_ht4` at `50.3 GiB` text-only (`53.5 GiB` with `vision.faf`), using `low-memory = adapt`, `kv-cache = q8`, and its `O_DIRECT` NVMe `prompt-cache` on `64 GB` while holding `~46.8 GiB` of hot KV snapshots in RAM on `128 GB`. **`Crucible C4`** runs at `56.6 GiB` (`--no-vision`, automatically disabling Pixtral if UMA cannot fit the `3.89 GB` tower + scratch) with unified dynamic GPU KV pooling and SSD spill on `64 GB`, expanding to full BF16 vision (`60.2 GiB`), `1M` context, and `68.9 GiB` free RAM on `128 GB` (smaller models like `Qwen4-35B-A3B` also fit `32 GB`, whereas native 4-bit `95B` `50.3–56.6 GiB` exceeds `32 GB` physical RAM).
- **`Gufo` (`nemochonk_exl3`) — for existing Gufo users, `32 GB` `95B` fit, `128 GB` co-residency, or `C=8` batching:** Use **`Gufo`** on Strix Halo if Gufo is your preferred stack / already running for other models, when you need `15–24 GiB` full-vision headroom on `64 GB` or `11–34 GiB` co-residency savings on `128 GB` (`3.16 bpw` = `39.7–49.2 GiB`, `47.9 tok/s` solo, `385 tok/s` `C=8` with `2.3 MB` `--lora` ablation), or on `32 GB` laptops (`2.18 bpw` = `26.5 GiB`, `57.5 tok/s` solo / `458 tok/s` `C=8`; `v0.1.2`'s `64 MiB` GTT slabs even fit `27.3–28.3 GiB` inside stock `28.735 GiB` Linux GTT on `gfx1150` Strix Point Radeon 890M at `205–214 tok/s` prefill, `6.3–11.8 tok/s` MTP code).
- **`Radiance` (`stilldeadcode/radiance:2.12.0`) — zero-compile OCI `.rad` container on `64–128 GB` Strix Halo:** Bundles lossless native MXFP4 routed experts, an `IQ8R` (`fwht128`, `group=128`) rotated trunk and `i8` output head, calibrated `s125` MTP (`45.1–48.1%` 3-token acceptance), and the BF16 Pixtral vision encoder in a single `55.13 GiB` file (`55.71 GiB` VRAM, `59.02 tok/s` aligned / `69.58 tok/s` pre-merged abliterated decode; `0.0229` mean KLD / `93.4%` top-1 overall and `96.6%` on code vs aligned `IQ8R`). Because stock Radiance `2.12.0` blocks runtime `--lora` on `fwht128` native MXFP4 `mistrallarge5` checkpoints, [`NemoChonk-Nano-95B-A7B-Radiance-IQ8R`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-Radiance-IQ8R) ships both the standalone `2.32 MB` PEFT adapter (`lora/abliter8-r3/`) and the full-speed pre-merged container selected automatically by `--ablate`.

### Discrete NVIDIA &amp; Workstations: Basalt, Strata EXL3 v2 &amp; TensorFold CUDA

- **`Basalt v8` (`16–32 GB` Blackwell desktops &amp; `128 GB` DGX Spark solo):** Streams cold MoE experts cleanly across VRAM + system RAM to hit `107–116 tok/s` (`2.18 bpw`, `9/10` LCB) and `78–99 tok/s` (`3.16 bpw`, `32/32` audited tools, `5.1K/s` `32K` prefill) on a single `16 GB RTX 5070 Ti` + DDR4, plus `110.5 tok/s` solo on DGX Spark with built-in `--vision dynamic` and zero-bleed per-request `--ablate`.
- **`Strata EXL3 v2` (`24 GB` RTX 3090 / 4090 &amp; discrete Radeon HIP):** Brings mixed-width EXL3 to Ampere, Ada, and discrete Radeon cards without requiring Blackwell — proven on a `24 GB RTX 3090` at `89.3 tok/s`, `256K` context, `0.62 s` GPU Pixtral vision, and passing `43/43` test cases on LiveCodeBench v6 Hard problem `abc394_f` (*Alkane*, `5,617` tokens @ `86.32 tok/s`) in `66.3 s`, with aligned default packs or optional (`--ablate`) `2.3 MB` PEFT LoRA support.
- **`TensorFold CUDA` (`48–96 GB` NVIDIA workstations):** Full-VRAM grouped-tile mixed-width `mul1` kernel hitting `204–277 tok/s` (`s125` MTP) and `203.5 tok/s` with our `1,009 MB` 8-bit EXL3 `DFlash2` drafter (`2.08x` vs uniform `3.12`), plus hot-first VRAM caps and UVA pinned-RAM spillover.

### Portable Fallback (`llama.cpp`) &amp; Phase 2 Roadmap (`kittyCart` &amp; Apple Silicon)

- **`llama.cpp` (`mix-d200` GGUF):** Cross-platform CUDA, Vulkan, CPU, ARM64, and macOS fallback (`48.1 GiB` native `MXFP4` experts + GSQ-RCO trunk, `0.0188` KLD / `94.8%` top-1, companion `mmproj-BF16.gguf`, `4.62 MB` per-request rank-3 GGUF LoRA, Blackwell `q8` MMQ precision fix, and `14.5 tok/s` on `30 GiB` ARM64 laptops via `O_DIRECT` expert cache).
- **Phase 2 Roadmap (`kittyCart` &amp; Apple Silicon):** **`kittyCart`** (in development, not released) adds snap-in knowledge and behaviour cartridges to a `euroKitty` endpoint: curated reference records and subsystem maps that a small runtime reads from SSD and adds to a request only when that request needs them, with no vector database and no change to the model weights. `eurokitty` has no cartridge command yet; dedicated Apple Silicon Metal EXL3 stays Phase 2 (portable `llama.cpp` `mix-d200` and community `mlx-community` `oQ4e-mtp` are the recommended Mac paths today).

<table>
<tr>
<td align="center" width="50%">
<img src="https://abliter8-ai.b-cdn.net/a8-github/BB8E23CF-2554-4AFB-B1C2-A21C84E21ACF.png" alt="Engine-Kitty kittyCart" width="160" /><br/>
<b>Engine-Kitty · <code>kittyCart</code> (Phase 2 WIP)</b><br/>
<sub>Knowledge cartridge for local inference runtimes, tuning and hardware pitfalls.</sub>
</td>
<td align="center" width="50%">
<img src="https://abliter8-ai.b-cdn.net/a8-github/EAF6F63F-B453-4CAB-BFAA-DFD4433A3F7B.png" alt="Agent-Kitty kittyCart" width="160" /><br/>
<b>Agent-Kitty · <code>kittyCart</code> (Phase 2 WIP)</b><br/>
<sub>Knowledge cartridge for agent configuration, tool use and failure recovery.</sub>
</td>
</tr>
</table>

<a name="contributing"></a>
## <img src="https://get.abliter8.ai/doc-assets/contributing.png" alt="Contributing" height="58">

```bash
git clone https://github.com/abliter8-ai/euroKitty.git
cd euroKitty
python3 -m venv .venv && .venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m pytest -q
.venv/bin/python -c "from eurokitty.catalog import load_catalog, verify_bundled_patches; cat = load_catalog(); verify_bundled_patches(cat); print('Catalog OK:', len(cat['engines']), 'engines')"
```

CI runs the tests and the catalogue check on Python 3.10 and 3.12, then builds the distribution. Every engine commit, weight revision and patch digest lives in [`src/eurokitty/catalog/catalog.json`](https://github.com/abliter8-ai/euroKitty/blob/main/src/eurokitty/catalog/catalog.json): a pin changes there, not in engine code. [`AGENTS.md`](https://github.com/abliter8-ai/euroKitty/blob/main/AGENTS.md) holds the conventions for contributors and coding agents.

<a name="licence"></a>
## <img src="https://get.abliter8.ai/doc-assets/licence.png" alt="Licence" height="58">

- **This repository (`abliter8-ai/euroKitty`):** Licensed under the **MIT + NO CLAUDE License (`LicenseRef-MITNC-1.0`)** — see [`LICENSE`](LICENSE). This governs only `euroKitty`'s installer scripts, manifests, configuration templates, and documentation.
- **Third-party engines, patches &amp; model weights:** Engines (`MIT`, `Apache-2.0`, `AGPL-3.0`) and NemoChonk Nano weights/adapters (`Mistral 5 Ecosystem Open-Weight License`, Attribution: `2026 - Mistral`) remain under their respective upstream licenses listed in [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md). Patches bundled for `MIT` / `Apache-2.0` engines remain compatible with those upstream licenses when applied.

<a name="acknowledgements"></a>
## <img src="https://get.abliter8.ai/doc-assets/acknowledgements.png" alt="Acknowledgements" height="58">

- **[Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** — NemoChonk-Nano-95B-A7B-Preview foundation model and Pixtral vision encoder.
- **[`Cheblan`](https://github.com/Cheblan/faf)** — Upstream `faf` engine (`AGPL-3.0`) and `vision.faf` / `weights_speedy_ht4.faf` baseline packs.
- **[`jaedync`](https://github.com/jaedync/crucible-strix-halo)** — Upstream `crucible-strix-halo` engine (`Apache-2.0`).
- **[`StillDeadcode/radiance`](https://codeberg.org/StillDeadcode/radiance)** — Upstream `radiance` `.rad` inference engine (`Apache-2.0`).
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
