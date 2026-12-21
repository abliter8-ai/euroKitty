# Third-Party Licenses & Upstream Attributions

The **MIT + NO CLAUDE License (`LicenseRef-MITNC-1.0`)** in [`LICENSE`](LICENSE) governs `abliter8-ai/euroKitty`'s own installer code, manifest definitions, helper scripts, and documentation. Bundled patch files targeting upstream `MIT` or `Apache-2.0` engines remain compatible with those engines' respective upstream licenses when applied during build or installation.

**No model weights or inference engine binaries are bundled in this repository.** When you use `euroKitty`, you download engines, base models, quantized checkpoints, vision encoders, speculative drafters, and adapters directly from their respective upstream sources under each project's own license. Make sure your use complies with the applicable licenses below.

---

## 1. Supported Inference Engines & Kernels

| Component | Upstream Repository / Source | License (SPDX) | Scope Notes |
|---|---|---|---|
| **Basalt** (`abliter8-ai` fork) | [`abliter8-ai/basalt`](https://github.com/abliter8-ai/basalt) | `MIT` | Phase 1: Native EXL3 Blackwell runtime (`sm_120`/`sm_121`), per-request `--ablate`, 5-draft MTP, and Pixtral vision unpacking |
| **Crucible Strix Halo** (upstream & fork) | [`jaedync/crucible-strix-halo`](https://github.com/jaedync/crucible-strix-halo) · [`abliter8-ai/crucible-strix-halo`](https://github.com/abliter8-ai/crucible-strix-halo) | `Apache-2.0` | Phase 1: AMD Strix Halo (`gfx1151`) engine; `--draft-overlay` merged in upstream `v0.51.2+` |
| **Gufo `nemochonk_exl3`** (`euroKitty-Gufo-extension` `v0.1.1` / `v0.1.2`) | [`abliter8-ai/euroKitty-Gufo-extension`](https://github.com/abliter8-ai/euroKitty-Gufo-extension) · [`gufo-org/gufo`](https://github.com/gufo-org/gufo) | `MIT AND Apache-2.0` | Phase 1: AMD Ryzen AI &amp; Strix Halo (`gfx1151`/`gfx1150`) extension for `32–128 GB` UMA, `64 MiB` GTT slabs (`gfx1150` PoC), built-in Pixtral vision, `s125` MTP, and `--lora` |
| **faf** (formerly `fastasfuck`) | [`Cheblan/faf`](https://github.com/Cheblan/faf) | `AGPL-3.0` | Phase 1: AMD Strix Halo (`gfx1151`) serving engine; note AGPL-3.0 copyleft applies if modifying/serving `faf` as a network service |
| **Strata** (`abliter8-ai` fork) | [`abliter8-ai/Strata`](https://github.com/abliter8-ai/Strata) · [`Niko1221/Strata`](https://github.com/Niko1221/Strata) | `MIT` | Phase 1: Dynamic LRU VRAM expert-pool engine for `RTX 3090`/`4090` (`sm_86`/`sm_89`) and Radeon dGPUs |
| **TensorFold** (pinned CUDA build) | [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) | `Apache-2.0` | Phase 1: CUDA mixed-width EXL3 workstation engine (`s125`, `DFlash2`, PEFT LoRA) |
| **llama.cpp** | [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) | `MIT` | Phase 1: Portable CPU / CUDA / Vulkan / Apple Metal GGUF fallback |
| **Hyperflare Inference** (`flare` / `Helios`) &amp; **`b12x`** | [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference) ([PR #1302](https://github.com/NVIDIA/hyperflare-inference/pull/1302)) · [`local-inference-lab/flashinfer`](https://github.com/local-inference-lab/flashinfer) ([PR #644](https://github.com/local-inference-lab/flashinfer/pull/644)) · [`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes) ([PR #596](https://github.com/local-inference-lab/hyperflare-recipes/pull/596)) | `Apache-2.0` | Phase 1: Blackwell CuTe-DSL `b12x` mixed-width EXL3 `MUL1` MoE kernels, 48-SM GB10 `TP=1`, Dual-Spark CX7 RoCE `TP=2`, and `SM120` `TP=2` (pinned `abliter8-ai` commits until upstream PRs merge) |
| **TensorFold Metal** | [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) | `Apache-2.0` | Phase 2: Apple Silicon `Metal` mixed-width NemoChonk engine target |
| **ExLlamaV3** | [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3) | `MIT` | EXL3 `mul1` quantization framework |

---

## 2. Models, Quantizations, Drafters & Adapters

| Asset | Hugging Face Repository | License | Attribution / Notes |
|---|---|---|---|
| **Base Model** (`NemoChonk-Nano-95B-A7B-Preview`) | [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | `mistral-5-ecosystem-open-weight-license` (`other`) | Foundation weights, Pixtral vision tower, and architecture (`Attribution: 2026 - Mistral`) |
| **EXL3 Checkpoints** (`3.16bpw`, `3.02bpw`, `2.18bpw`) | [`abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.16bpw`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.16bpw) · [`3.02bpw`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.02bpw) · [`2.18bpw`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw) | `mistral-5-ecosystem-open-weight-license` (`other`) | Derivative quantizations inherit the Mistral 5 Ecosystem Open-Weight License |
| **Basalt `v8` EXL3 Packs** | [`abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-Basalt`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-Basalt) | `mistral-5-ecosystem-open-weight-license` (`other`) | Packed native EXL3 `.basalt` weights with `nextn=5` MTP and unpacked BF16/F32 vision |
| **Strata GPU Pixtral Vision Pack** | [`strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata`](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata) | `mistral-5-ecosystem-open-weight-license` (`other`) | `NemoChonk-Nano-95B-A7B-Vision.strata` encoder (`1,742,110,720` B) |
| **Portable GGUF + `mmproj-BF16`** | [`abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO`](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO) | `mistral-5-ecosystem-open-weight-license` (`other`) | Mixed-precision GGUF (`mix-d200`) and BF16 Pixtral projector |
| **Crucible Overlays & `s125` Drafters** | [`abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-cruc`](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-cruc) | `mistral-5-ecosystem-open-weight-license` (`other`) | Dense/MTP overlays designed to pair with base `mistralai/NemoChonk-Nano-95B-A7B-Preview` |
| **faf Pack + `vision.faf`** | [`abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-faf`](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-faf) · [`Cheblan/NemoChonk-Nano-95B-A7B-Preview-faf`](https://huggingface.co/Cheblan/NemoChonk-Nano-95B-A7B-Preview-faf) | `mistral-5-ecosystem-open-weight-license` (`other`) | Built on Cheblan's `weights_speedy_ht4.faf` and `vision.faf` |
| **8-bit EXL3 `DFlash2` Drafter** | [`abliter8-ai/NemoChonk-Nano-95B-A7B-DFlash2-EXL3-8bpw`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-DFlash2-EXL3-8bpw) · [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) | `mistral-5-ecosystem-open-weight-license` (`other`) | Derivative quantization of TensorFold's DFlash2 drafter |
| **Abliteration Sidecar & PEFT LoRAs (`2.18` / `3.02` / `3.16 bpw`)** | [`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) · [`2.18bpw LoRA`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw-Abliteration-LoRA) · [`3.02bpw LoRA`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.02bpw-Abliteration-LoRA) · [`3.16bpw LoRA`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.16bpw-Abliteration-LoRA) | `mistral-5-ecosystem-open-weight-license` (`other`) | Rank-3 refusal-direction adapters derived under the base license |
