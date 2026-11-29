import atexit
import io
import os
import random
import subprocess
import time
import uuid
from pathlib import Path

import gradio as gr
import requests
from PIL import Image

COMFY_DIR = Path(os.environ.get("COMFY_DIR", "/home/pablo/ComfyUI"))
COMFY_HOST = os.environ.get("COMFY_HOST", "127.0.0.1")
COMFY_PORT = int(os.environ.get("COMFY_PORT", "8188"))
COMFY_PYTHON = os.environ.get(
    "COMFY_PYTHON", str(COMFY_DIR / "venv" / "bin" / "python")
)
BASE_URL = f"http://{COMFY_HOST}:{COMFY_PORT}"

UNET = os.environ.get("COMFY_UNET", "qwen-image-2.1-UC-Q4_K_M.gguf")
CLIP = os.environ.get("COMFY_CLIP", "qwen3vl_8b_int8_convrot.safetensors")
VAE = os.environ.get("COMFY_VAE", "qwen_image_2.1_vae_bf16.safetensors")
LORA = os.environ.get("COMFY_LORA", "qwen-image-2.1-uncensored-lora.safetensors")

SIZE_PRESETS = {
    "1024x1024 (1:1)": (1024, 1024),
    "1344x768 (16:9)": (1344, 768),
    "768x1344 (9:16)": (768, 1344),
    "1184x864 (4:3)": (1184, 864),
    "864x1184 (3:4)": (864, 1184),
}

_server = None


def reachable() -> bool:
    try:
        return requests.get(f"{BASE_URL}/system_stats", timeout=2).ok
    except requests.RequestException:
        return False


def start_server() -> None:
    global _server
    if reachable():
        return
    cmd = [
        COMFY_PYTHON,
        str(COMFY_DIR / "main.py"),
        "--listen",
        COMFY_HOST,
        "--port",
        str(COMFY_PORT),
        "--disable-auto-launch",
    ]
    if os.environ.get("COMFY_LOWVRAM", "1") == "1":
        cmd.append("--lowvram")
    log = COMFY_DIR / "comfy-lowvram.log"
    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    _server = subprocess.Popen(
        cmd,
        cwd=str(COMFY_DIR),
        env=env,
        stdout=log.open("ab"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    atexit.register(_server.terminate)
    for _ in range(120):
        if reachable():
            return
        if _server.poll() is not None:
            raise RuntimeError(f"ComfyUI terminó al arrancar; revisa {log}")
        time.sleep(1)
    raise RuntimeError(f"ComfyUI no respondió en {BASE_URL}; revisa {log}")


start_server()


def api_post(path: str, payload: dict) -> dict:
    response = requests.post(f"{BASE_URL}{path}", json=payload, timeout=30)
    response.raise_for_status()
    return response.json()


def api_get(path: str) -> dict:
    response = requests.get(f"{BASE_URL}{path}", timeout=30)
    response.raise_for_status()
    return response.json()


def make_graph(
    prompt: str,
    width: int,
    height: int,
    steps: int,
    seed: int,
    lora_scale: float,
    images: list[str] | None = None,
) -> dict:
    graph = {
        "1": {
            "class_type": "UnetLoaderGGUF",
            "inputs": {"unet_name": UNET},
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": CLIP, "type": "qwen_image", "device": "cpu"},
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": VAE},
        },
    }

    model_ref = ["1", 0]
    clip_ref = ["2", 0]
    if lora_scale > 0 and (COMFY_DIR / "models" / "loras" / LORA).is_file():
        graph["9"] = {
            "class_type": "LoraLoader",
            "inputs": {
                "model": ["1", 0],
                "clip": ["2", 0],
                "lora_name": LORA,
                "strength_model": float(lora_scale),
                "strength_clip": float(lora_scale),
            },
        }
        model_ref = ["9", 0]
        clip_ref = ["9", 1]

    graph["11"] = {
        "class_type": "QwenImage21Cache",
        "inputs": {"model": model_ref, "device": "cpu", "dtype": "int8"},
    }
    model_ref = ["11", 0]

    encode_inputs = {
        "clip": clip_ref,
        "prompt": prompt.strip(),
        "negative_prompt": "",
        "vae": ["3", 0],
        "resolution": 1024 if images else 0,
    }
    for index, filename in enumerate(images or [], start=1):
        load_id = str(20 + index)
        graph[load_id] = {
            "class_type": "LoadImage",
            "inputs": {"image": filename},
        }
        encode_inputs[f"images.image_{index}"] = [load_id, 0]

    graph["4"] = {
        "class_type": "TextEncodeQwenImage21",
        "inputs": encode_inputs,
    }
    if images:
        latent_ref = ["4", 2]
    else:
        graph["5"] = {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": int(width), "height": int(height), "batch_size": 1},
        }
        latent_ref = ["5", 0]

    graph["6"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_ref,
            "seed": int(seed),
            "steps": int(steps),
            "cfg": 1.0,
            "sampler_name": "euler",
            "scheduler": "simple",
            "positive": ["4", 0],
            "negative": ["4", 1],
            "latent_image": latent_ref,
            "denoise": 1.0,
        },
    }
    graph["7"] = {
        "class_type": "VAEDecodeTiled",
        "inputs": {
            "samples": ["6", 0],
            "vae": ["3", 0],
            "tile_size": 768,
            "overlap": 64,
            "temporal_size": 64,
            "temporal_overlap": 8,
        },
    }
    graph["8"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["7", 0], "filename_prefix": "qwen_uc_lowvram"},
    }
    return graph


def submit(graph: dict) -> Image.Image:
    result = api_post("/prompt", {"prompt": graph, "client_id": uuid.uuid4().hex})
    if "prompt_id" not in result:
        raise gr.Error(str(result.get("error") or result))
    prompt_id = result["prompt_id"]
    for _ in range(900):
        history = api_get(f"/history/{prompt_id}")
        entry = history.get(prompt_id)
        if entry and entry.get("outputs", {}).get("8", {}).get("images"):
            image = entry["outputs"]["8"]["images"][0]
            response = requests.get(
                f"{BASE_URL}/view",
                params={
                    "filename": image["filename"],
                    "subfolder": image.get("subfolder", ""),
                    "type": image.get("type", "output"),
                },
                timeout=60,
            )
            response.raise_for_status()
            return Image.open(io.BytesIO(response.content)).convert("RGB")
        status = (entry or {}).get("status", {})
        if status.get("status_str") == "error":
            raise gr.Error(str(status.get("messages", status)))
        time.sleep(1)
    raise gr.Error("_timeout esperando a ComfyUI")


def seed_for(seed: int, randomize: bool) -> int:
    return random.randint(0, 2**32 - 1) if randomize or seed < 0 else int(seed)


def upload(images: list) -> list[str]:
    names = []
    input_dir = COMFY_DIR / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    for item in images:
        if item is None:
            continue
        if isinstance(item, (list, tuple)):
            item = item[0]
        name = f"qwen_edit_{uuid.uuid4().hex}.png"
        if isinstance(item, Image.Image):
            item.convert("RGB").save(input_dir / name)
        else:
            Image.open(item).convert("RGB").save(input_dir / name)
        names.append(name)
    return names


def generate(prompt, size, steps, seed, randomize, lora_scale):
    if not prompt or not prompt.strip():
        raise gr.Error("Escribe un prompt.")
    width, height = SIZE_PRESETS.get(size, (1024, 1024))
    used_seed = seed_for(seed, randomize)
    graph = make_graph(prompt, width, height, steps, used_seed, lora_scale)
    return submit(graph), used_seed


def edit(prompt, input_image, extra_images, steps, seed, randomize, lora_scale):
    if not prompt or not prompt.strip():
        raise gr.Error("Escribe una instrucción de edición.")
    if input_image is None:
        raise gr.Error("Sube una imagen principal.")
    names = upload([input_image] + list(extra_images or []))
    used_seed = seed_for(seed, randomize)
    graph = make_graph(prompt, 1024, 1024, steps, used_seed, lora_scale, names)
    return submit(graph), used_seed


with gr.Blocks(title="Qwen-Image-2.1 Uncensored · low VRAM") as demo:
    gr.Markdown(
        """
# Qwen-Image-2.1 Uncensored — generate & edit (low VRAM)

Interfaz Gradio original con backend ComfyUI + GGUF: ~4,6 GB en VRAM y text encoder en RAM.

**18+.** Sin filtro de seguridad.
"""
    )
    with gr.Tabs():
        with gr.Tab("Generate"):
            with gr.Row():
                with gr.Column():
                    g_prompt = gr.Textbox(label="Prompt", lines=4)
                    g_size = gr.Dropdown(choices=list(SIZE_PRESETS), value="1024x1024 (1:1)", label="Size")
                    g_steps = gr.Slider(8, 50, value=28, step=1, label="Steps")
                    g_seed = gr.Number(value=0, label="Seed", precision=0)
                    g_rand = gr.Checkbox(value=True, label="Randomize seed")
                    g_lora = gr.Slider(0.0, 1.5, value=1.0, step=0.05, label="LoRA scale")
                    g_btn = gr.Button("Generate", variant="primary")
                with gr.Column():
                    g_out = gr.Image(type="pil", label="Image")
                    g_out_seed = gr.Number(label="Used seed", precision=0)
            g_btn.click(
                generate,
                inputs=[g_prompt, g_size, g_steps, g_seed, g_rand, g_lora],
                outputs=[g_out, g_out_seed],
            )

        with gr.Tab("Edit"):
            with gr.Row():
                with gr.Column():
                    e_image = gr.Image(type="pil", label="Main image")
                    e_extra = gr.Gallery(label="Extra refs (optional)", type="filepath", columns=3)
                    e_prompt = gr.Textbox(label="Edit instruction", lines=3)
                    e_steps = gr.Slider(8, 50, value=28, step=1, label="Steps")
                    e_seed = gr.Number(value=0, label="Seed", precision=0)
                    e_rand = gr.Checkbox(value=True, label="Randomize seed")
                    e_lora = gr.Slider(0.0, 1.5, value=1.0, step=0.05, label="LoRA scale")
                    e_btn = gr.Button("Edit", variant="primary")
                with gr.Column():
                    e_out = gr.Image(type="pil", label="Edited")
                    e_out_seed = gr.Number(label="Used seed", precision=0)
            e_btn.click(
                edit,
                inputs=[e_prompt, e_image, e_extra, e_steps, e_seed, e_rand, e_lora],
                outputs=[e_out, e_out_seed],
            )


if __name__ == "__main__":
    demo.launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
                server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")))
