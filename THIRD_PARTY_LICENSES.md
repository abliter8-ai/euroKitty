# Third-Party Licenses & Upstream Attributions

The **MIT + NO CLAUDE License (`LicenseRef-MITNC-1.0`)** in [`LICENSE`](LICENSE) governs only `abliter8-ai/euroKitty`'s own installer code, manifest definitions, helper scripts, and documentation.

**No model weights or inference engine binaries are bundled in this repository.** When you use `euroKitty`, you download engines, patches, base models, quantized checkpoints, vision towers, speculative drafters, and adapters directly from their respective upstream sources under each project's own license. Make sure your use complies with the applicable licenses below.

---

## 1. Supported Inference Engines & Kernels

| Component | Upstream Repository / Source | License (SPDX) | Scope Notes |
|---|---|---|---|
| **Basalt** (`abliter8-ai` fork) | [`abliter8-ai/basalt`](https://github.com/abliter8-ai/basalt) | `MIT` | Native EXL3 Blackwell runtime (`sm_120`/`sm_121`), per-request `--ablate`, 5-draft MTP, and Pixtral vision unpacking |
| **Crucible Strix Halo** (upstream & fork) | [`jaedync/crucible-strix-halo`](https://github.com/jaedync/crucible-strix-halo) · [`abliter8-ai/crucible-strix-halo`](https://github.com/abliter8-ai/crucible-strix-halo) | `Apache-2.0` | AMD Strix Halo (`gfx1151`) engine; `--draft-overlay` merged in upstream `v0.51.2+` |
| **faf** (formerly `fastasfuck`) | [`Cheblan/faf`](https://github.com/Cheblan/faf) | `AGPL-3.0` | AMD Strix Halo (`gfx1151`) serving engine; note AGPL-3.0 copyleft applies if modifying/serving `faf` as a network service |
| **llama.cpp** | [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) | `MIT` | Portable CPU / CUDA / Vulkan GGUF runtime |
| **Hyperflare Inference** (`flare` / `Helios`) | [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference) | `Apache-2.0` | Blackwell server & compiler runtime (Phase 2 target) |
| **FlashInfer / `b12x` & Recipes** | [`local-inference-lab/flashinfer`](https://github.com/local-inference-lab/flashinfer) · [`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes) | `Apache-2.0` | CuTe-DSL `W4A16` MoE kernels and Mistral 5 recipes (Phase 2 target) |
| **TensorFold** | [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) | `Apache-2.0` | CUDA / Metal hybrid-MoE engine (Phase 2 target) |
| **Strata** | [`Niko1221/Strata`](https://github.com/Niko1221/Strata) | `MIT` | Cross-vendor CUDA + HIP GPU engine (Phase 2 target) |
| **ExLlamaV3** | [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3) | `MIT` | EXL3 `mul1` quantization framework |

---

## 2. Models, Quantizations, Drafters & Adapters

| Asset | Hugging Face Repository | License | Attribution / Notes |
|---|---|---|---|
| **Base Model** (`NemoChonk-Nano-95B-A7B-Preview`) | [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | `mistral-5-ecosystem-open-weight-license` (`other`) | Foundation weights, Pixtral vision tower, and architecture (`Attribution: 2026 - Mistral`) |
| **EXL3 Checkpoints** (`3.16bpw`, `3.02bpw`, `2.18bpw`) | [`abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.16bpw`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.16bpw) · [`3.02bpw`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.02bpw) · [`2.18bpw`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw) | `mistral-5-ecosystem-open-weight-license` (`other`) | Derivative quantizations inherit the Mistral 5 Ecosystem Open-Weight License |
| **Basalt `v8` EXL3 Packs** | [`abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-Basalt`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-Basalt) | `mistral-5-ecosystem-open-weight-license` (`other`) | Packed native EXL3 `.basalt` weights with `nextn=5` MTP and unpacked BF16/F32 vision |
| **Portable GGUF + `mmproj-BF16`** | [`abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO`](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO) | `mistral-5-ecosystem-open-weight-license` (`other`) | Mixed-precision GGUF (`mix-d200`) and BF16 Pixtral projector |
| **Crucible Overlays & `s125` Drafters** | [`abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-cruc`](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-cruc) | `mistral-5-ecosystem-open-weight-license` (`other`) | Dense/MTP overlays designed to pair with base `mistralai/NemoChonk-Nano-95B-A7B-Preview` |
| **faf Pack + `vision.faf`** | [`abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-faf`](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-faf) · [`Cheblan/NemoChonk-Nano-95B-A7B-Preview-faf`](https://huggingface.co/Cheblan/NemoChonk-Nano-95B-A7B-Preview-faf) | `mistral-5-ecosystem-open-weight-license` (`other`) | Built on Cheblan's `weights_speedy_ht4.faf` and `vision.faf` |
| **8-bit EXL3 `DFlash2` Drafter** | [`abliter8-ai/NemoChonk-Nano-95B-A7B-DFlash2-EXL3-8bpw`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-DFlash2-EXL3-8bpw) · [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) | `mistral-5-ecosystem-open-weight-license` (`other`) | Derivative quantization of TensorFold's DFlash2 drafter |
| **Abliteration Sidecars & PEFT LoRAs** | [`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) · [`abliter8-ai` 2.18bpw LoRA](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw-Abliteration-LoRA) · [`3.02bpw LoRA`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.02bpw-Abliteration-LoRA) | `mistral-5-ecosystem-open-weight-license` (`other`) | Rank-3 refusal-direction adapters derived under the base license |
