---
title: Qwen Image 2.1 Uncensored
emoji: 🖼️
colorFrom: pink
colorTo: purple
sdk: gradio
sdk_version: 6.28.0
python_version: "3.12"
app_file: app.py
short_description: Uncensored Qwen-Image-2.1 generate + edit
startup_duration_timeout: 1h
license: other
license_name: qwen-research
---

# Qwen-Image-2.1 Uncensored (ZeroGPU)

Demo of [abenzerps/Qwen-Image-2.1-Uncensored-GGUF](https://huggingface.co/abenzerps/Qwen-Image-2.1-Uncensored-GGUF) on Hugging Face Spaces.

The repo’s **GGUF files are for ComfyUI** (`Unet Loader (GGUF)` + `leejet/ComfyUI-GGUF`). Spaces ZeroGPU runs **PyTorch / Diffusers**, so this app:

1. Loads the official Diffusers weights [`Qwen/Qwen-Image-2.1`](https://huggingface.co/Qwen/Qwen-Image-2.1)
2. Applies [`qwen-image-2.1-uncensored-lora.safetensors`](https://huggingface.co/abenzerps/Qwen-Image-2.1-Uncensored-GGUF/blob/main/qwen-image-2.1-uncensored-lora.safetensors) from the same repo

No safety checker. Adult / NSFW prompts are allowed. You must be 18+.

For local low-VRAM use (RTX 1000 Ada 6 GB), the TUI launches `app_lowvram.py`: it keeps this Gradio UI and runs a local ComfyUI backend with `qwen-image-2.1-UC-Q4_K_M.gguf`, `qwen3vl_8b_int8_convrot.safetensors` on CPU, the BF16 VAE and the uncensored LoRA. The original `app.py` remains the ZeroGPU/Diffusers version.

- Base: [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1)
- Quant / LoRA: [abenzerps/Qwen-Image-2.1-Uncensored-GGUF](https://huggingface.co/abenzerps/Qwen-Image-2.1-Uncensored-GGUF)
- License: Qwen Research
