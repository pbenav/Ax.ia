#!/usr/bin/env bash
# ==============================================================================
# AX.IA · instalador completo de la instalación local
# ==============================================================================
# Clona/reconstruye: llama.cpp + CUDA, modelos GGUF, ComfyUI, sus nodos y el
# Space Qwen-Image-2.1. Los archivos grandes NO están en Git: se descargan
# desde Hugging Face con reanudación y verificación SHA256.
#
# Uso rápido:
#   ./install.sh --yes                 # instalación completa
#   ./install.sh --no-models --yes     # solo software, sin ~125 GB de modelos
#   ./install.sh --print               # imprime todos los comandos, sin ejecutar
#   ./install.sh --model Meta-Llama-3.1-8B-Instruct-Q4_K_M --yes
# ==============================================================================

set -Eeuo pipefail
shopt -s nullglob

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_USER="${AXIA_USER:-${SUDO_USER:-$(id -un)}}"
TARGET_GROUP="$(id -gn "$TARGET_USER" 2>/dev/null || id -gn)"
TARGET_HOME="$(getent passwd "$TARGET_USER" 2>/dev/null | cut -d: -f6 || echo "$HOME")"

LLAMA_DIR="${AXIA_LLAMA_DIR:-$ROOT/llama.cpp}"
COMFY_DIR="${AXIA_COMFY_DIR:-$TARGET_HOME/ComfyUI}"
MODELS_DIR="$ROOT/models"
SPACE_DIR="$ROOT/spaces/qwen-image-21-uncensored"

# --- Revisiones fijadas (idénticas a esta instalación) ------------------------
LLAMA_URL="https://github.com/ggml-org/llama.cpp.git"
LLAMA_COMMIT="571d0d540df04f25298d0e159e520d9fc62ed121"

COMFY_URL="https://github.com/comfyanonymous/ComfyUI.git"
COMFY_COMMIT="7c78b5641ab2d6cb7f7766a183a8a43a59de0a8b"

NODE_GGUF_URL="https://github.com/leejet/ComfyUI-GGUF.git"
NODE_GGUF_COMMIT="ff8d48666758866bcc9e93b22e1e07cb636e084f"

SPACE_SOURCE_URL="https://huggingface.co/spaces/rdata92/qwen-image-21-uncensored"
SPACE_COMMIT="cdd6922e7d31b8322105986f420c6f149eb59294"
DIFFUSERS_COMMIT="16eb5cc4fd8262fd33b3c9119a12977c25cc4985"

PY_BASE="python3"
PY_COMFY="$COMFY_DIR/venv/bin/python"
PY_SPACE="$SPACE_DIR/venv/bin/python"
HF="https://huggingface.co"

CUDA_ARCH="${CUDA_ARCH:-}"
JOBS="${JOBS:-$(nproc)}"

# --- Opciones -----------------------------------------------------------------
DO_APT=1
DO_LLAMA=1
DO_MODELS=1
DO_COMFY=1
DO_SPACE=1
DO_SERVICE=0
REFRESH_SPACE=0
ASSUME_YES=0
PRINT=0
MODEL_FILTER=()

usage() {
    cat <<'EOF'
Uso: ./install.sh [opciones]

Instalación completa por defecto. Opciones:

  -y, --yes             No preguntar confirmación.
      --print           Imprimir los comandos exactos sin ejecutarlos.
      --no-apt          No instalar paquetes del sistema (CUDA incluido).
      --no-llama        No clonar/compilar llama.cpp.
      --no-models       No descargar modelos (~125 GB).
      --no-comfy        No instalar ComfyUI ni sus nodos.
      --no-space        No crear el venv del Space.
      --install-service Instalar /etc/systemd/system/llama-server.service.
      --refresh-space   Actualizar app.py desde el Space de Hugging Face.
      --model NOMBRE    Descargar solo ese modelo (repetible).
      --cuda-arch N     Arquitectura CUDA, p. ej. 89 para Ada (por defecto: detectar).
      --jobs N          Trabajos paralelos de compilación (por defecto: nproc).
  -h, --help            Esta ayuda.

Variables de entorno útiles:
  AXIA_USER, AXIA_LLAMA_DIR, AXIA_COMFY_DIR
  CUDA_ARCH, JOBS, HF_TOKEN (para repos privados o con gating)
EOF
}

while (($#)); do
    case "$1" in
        -y|--yes) ASSUME_YES=1; shift ;;
        --print|--print-commands) PRINT=1; shift ;;
        --no-apt) DO_APT=0; shift ;;
        --no-llama) DO_LLAMA=0; shift ;;
        --no-models) DO_MODELS=0; shift ;;
        --no-comfy) DO_COMFY=0; shift ;;
        --no-space) DO_SPACE=0; shift ;;
        --install-service) DO_SERVICE=1; shift ;;
        --refresh-space) REFRESH_SPACE=1; shift ;;
        --model)
            [[ $# -ge 2 ]] || { echo "Falta valor para --model" >&2; exit 2; }
            MODEL_FILTER+=("$2"); shift 2 ;;
        --cuda-arch)
            [[ $# -ge 2 ]] || { echo "Falta valor para --cuda-arch" >&2; exit 2; }
            CUDA_ARCH="$2"; shift 2 ;;
        --jobs)
            [[ $# -ge 2 ]] || { echo "Falta valor para --jobs" >&2; exit 2; }
            JOBS="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Opción desconocida: $1" >&2; usage >&2; exit 2 ;;
    esac
done

# --- Utilidades ---------------------------------------------------------------
log()  { printf '\033[1;36m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33mAVISO:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }

maybe_run() {
    if (( PRINT )); then
        printf '%q ' "$@"
        printf '\n'
    else
        "$@"
    fi
}

sudo_run() {
    if (( EUID == 0 )); then
        "$@"
    else
        sudo "$@"
    fi
}

file_sha() { sha256sum "$1" | awk '{print $1}'; }
sha_ok()   { [[ -z "$2" || "$(file_sha "$1")" == "$2" ]]; }

ask_confirm() {
    (( PRINT || ASSUME_YES )) && return 0
    printf '%s [y/N] ' "$1"
    if [[ ! -t 0 ]]; then
        printf '\n'
        die "Entrada no interactiva: usa --yes para confirmar."
    fi
    local answer
    read -r answer || answer=""
    [[ "$answer" == [sSyY]* ]] || { echo "Cancelado."; exit 0; }
}

clone_pin() {
    local url="$1" dir="$2" commit="$3" label="$4"
    if (( PRINT )); then
        [[ -d "$dir/.git" ]] || printf 'git clone %q %q\n' "$url" "$dir"
        printf 'git -C %q checkout -q %q\n' "$dir" "$commit"
        return 0
    fi
    if [[ ! -d "$dir/.git" ]]; then
        mkdir -p "$(dirname "$dir")"
        git clone "$url" "$dir"
    fi
    local current
    current="$(git -C "$dir" rev-parse HEAD)"
    if [[ "$current" != "$commit" ]]; then
        if [[ -n "$(git -C "$dir" status --porcelain)" ]]; then
            warn "$label tiene cambios locales; se conserva $current (esperado $commit)."
            return 0
        fi
        git -C "$dir" fetch --quiet origin 2>/dev/null || true
        git -C "$dir" checkout --quiet "$commit" || die "No se puede fijar $label en $commit"
    fi
    log "$label fijado en ${commit:0:12}"
}

ensure_venv() {
    local py="$1" dir
    dir="$(dirname "$py")"
    if (( PRINT )); then
        [[ -x "$py" ]] || printf 'python3 -m venv %q\n' "$dir"
        printf '%q -m pip install --upgrade pip setuptools wheel\n' "$py"
        return 0
    fi
    if [[ ! -x "$py" ]]; then
        mkdir -p "$dir"
        "$PY_BASE" -m venv "$dir"
    fi
    "$py" -m pip install --quiet --upgrade pip setuptools wheel
}

download_one() {
    local url="$1" dest="$2" sha="$3" label="$4"
    mkdir -p "$(dirname "$dest")"

    if [[ -f "$dest" ]] && sha_ok "$dest" "$sha"; then
        (( PRINT )) || log "Ya existe: $label"
        return 0
    fi

    if (( PRINT )); then
        if [[ -n "${HF_TOKEN:-}" ]]; then
            printf 'curl -fL --retry 5 -H %q -C - -o %q %q\n' \
                "Authorization: Bearer ${HF_TOKEN}" "${dest}.incomplete" "$url"
        else
            printf 'curl -fL --retry 5 -C - -o %q %q\n' "${dest}.incomplete" "$url"
        fi
        return 0
    fi

    local tmp="${dest}.incomplete"
    if [[ -f "$tmp" ]] && sha_ok "$tmp" "$sha"; then
        mv "$tmp" "$dest"
        log "Reanudado y verificado: $label"
        return 0
    fi

    local -a curl_args=(-fL --retry 5 --retry-delay 3 --connect-timeout 30 --silent --show-error -o "$tmp")
    [[ -n "${HF_TOKEN:-}" ]] && curl_args+=(-H "Authorization: Bearer ${HF_TOKEN}")
    [[ -s "$tmp" ]] && curl_args+=(-C -)

    log "Descargando: $label"
    if ! curl "${curl_args[@]}" "$url"; then
        if [[ -s "$tmp" ]]; then
            local bad="${tmp}.bad.$(date +%s)"
            warn "La reanudación falló; se conserva el parcial como $bad"
            mv "$tmp" "$bad"
            curl_args=(-fL --retry 5 --retry-delay 3 --connect-timeout 30 --silent --show-error -o "$tmp")
            [[ -n "${HF_TOKEN:-}" ]] && curl_args+=(-H "Authorization: Bearer ${HF_TOKEN}")
            if ! curl "${curl_args[@]}" "$url"; then
                die "No se pudo descargar $label"
            fi
        else
            die "No se pudo descargar $label"
        fi
    fi

    if [[ -n "$sha" ]] && ! sha_ok "$tmp" "$sha"; then
        die "SHA256 incorrecto para $label (se conserva $tmp para inspección)"
    fi
    mv "$tmp" "$dest"
    log "Descargado y verificado: $label"
}

# --- Paso 1: sistema y CUDA ---------------------------------------------------
step_apt() {
    local -a packages=(
        build-essential cmake git pkg-config ccache curl wget ca-certificates
        python3 python3-venv python3-dev python3-pip
        linux-headers-amd64 dkms libcurl4-openssl-dev
        nvidia-driver nvidia-smi nvidia-kernel-dkms nvidia-cuda-toolkit
        firmware-nvidia-gsp libgl1 libglib2.0-0
    )
    if (( PRINT )); then
        printf 'sudo apt-get update\n'
        printf 'sudo apt-get install -y %s\n' "${packages[*]}"
        return 0
    fi
    log "Instalando dependencias del sistema y CUDA..."
    sudo_run apt-get update
    sudo_run apt-get install -y "${packages[@]}"
    command -v nvcc >/dev/null 2>&1 || die "nvcc no está disponible después de instalar nvidia-cuda-toolkit."
    nvcc --version | tail -n 1
}

# --- Paso 2: llama.cpp --------------------------------------------------------
step_llama() {
    clone_pin "$LLAMA_URL" "$LLAMA_DIR" "$LLAMA_COMMIT" "llama.cpp"

    if [[ -z "$CUDA_ARCH" ]]; then
        if (( PRINT )); then
            CUDA_ARCH=89
        elif command -v nvidia-smi >/dev/null 2>&1; then
            CUDA_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '.')"
        fi
        [[ "$CUDA_ARCH" =~ ^[0-9]+$ ]] || CUDA_ARCH=89
    fi
    log "Arquitectura CUDA: $CUDA_ARCH · trabajos: $JOBS"

    local -a cmake_args=(
        -S "$LLAMA_DIR" -B "$LLAMA_DIR/build"
        -DCMAKE_BUILD_TYPE=Release
        -DGGML_CUDA=ON
        -DGGML_CUDA_FA=ON
        -DGGML_CUDA_GRAPHS=ON
        -DGGML_CUDA_NCCL=ON
        -DGGML_AVX=ON
        -DGGML_AVX2=ON
        -DGGML_AVX_VNNI=ON
        -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH"
        -DLLAMA_CURL=ON
        -DBUILD_SHARED_LIBS=ON
    )

    if (( PRINT )); then
        printf 'cmake %s\n' "${cmake_args[*]}"
        printf 'cmake --build %q --parallel %q\n' "$LLAMA_DIR/build" "$JOBS"
        return 0
    fi

    if ! cmake "${cmake_args[@]}"; then
        warn "La configuración con NCCL falló; se reintenta sin GGML_CUDA_NCCL."
        cmake "${cmake_args[@]/GGML_CUDA_NCCL=ON/GGML_CUDA_NCCL=OFF}"
    fi
    cmake --build "$LLAMA_DIR/build" --parallel "$JOBS"
    [[ -x "$LLAMA_DIR/build/bin/llama-server" ]] || die "No se generó llama-server."
    [[ -x "$LLAMA_DIR/build/bin/llama-cli" ]] || die "No se generó llama-cli."
    log "llama.cpp compilado correctamente."
}

# --- Paso 3: modelos y recursos del Space ------------------------------------
# nombre | URL | destino | SHA256
MODEL_LABELS=(
    "DeepSeek-Coder-V2-Lite-Instruct.IQ4_NL.gguf"
    "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
    "NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q5_K_XL.gguf"
    "Qwen2.5-Coder-32B-Instruct-IQ4_NL.gguf"
    "Qwen3.5-35B-A3B-UD-IQ4_XS-MTP.gguf"
    "Qwen3.5-35B-A3B-UD-IQ4_XS.gguf"
    "Qwen3.6-35B-A3B-UD-IQ4_NL.gguf"
    "google_gemma-3-27b-it-IQ4_NL.gguf"
    "google_gemma-4-E4B-it-IQ4_XS.gguf"
    "mmproj-Q8_0.gguf"
    "mmproj-BF16-mtp.gguf"
    "mmproj-F32.gguf"
    "qwen-image-2.1-UC-Q4_K_M.gguf"
    "qwen3vl_8b_int8_convrot.safetensors"
    "qwen_image_2.1_vae_bf16.safetensors"
    "qwen-image-2.1-uncensored-lora.safetensors"
)

MODEL_URLS=(
    "$HF/RichardErkhov/deepseek-ai_-_DeepSeek-Coder-V2-Lite-Instruct-gguf/resolve/main/DeepSeek-Coder-V2-Lite-Instruct.IQ4_NL.gguf?download=true"
    "$HF/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf?download=true"
    "$HF/unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF/resolve/main/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q5_K_XL.gguf?download=true"
    "$HF/bartowski/Qwen2.5-Coder-32B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-32B-Instruct-IQ4_NL.gguf?download=true"
    "$HF/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/resolve/main/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf?download=true"
    "$HF/unsloth/Qwen3.5-35B-A3B-GGUF/resolve/main/Qwen3.5-35B-A3B-UD-IQ4_XS.gguf?download=true"
    "$HF/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/main/Qwen3.6-35B-A3B-UD-IQ4_NL.gguf?download=true"
    "$HF/bartowski/google_gemma-3-27b-it-GGUF/resolve/main/google_gemma-3-27b-it-IQ4_NL.gguf?download=true"
    "$HF/bartowski/google_gemma-4-E4B-it-GGUF/resolve/main/google_gemma-4-E4B-it-IQ4_XS.gguf?download=true"
    "$HF/unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF/resolve/main/mmproj-Q8_0.gguf?download=true"
    "$HF/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/resolve/main/mmproj-BF16.gguf?download=true"
    "$HF/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/main/mmproj-F32.gguf?download=true"
    "$HF/KasugaiSakura/Qwen-Image-2.1-Uncensored-Abenzerps-GGUF/resolve/main/qwen-image-2.1-UC-Q4_K_M.gguf?download=true"
    "$HF/KasugaiSakura/Qwen-Image-2.1-Uncensored-Abenzerps-GGUF/resolve/main/text_encoders/qwen3vl_8b_int8_convrot.safetensors?download=true"
    "$HF/KasugaiSakura/Qwen-Image-2.1-Uncensored-Abenzerps-GGUF/resolve/main/vae/qwen_image_2.1_vae_bf16.safetensors?download=true"
    "$HF/KasugaiSakura/Qwen-Image-2.1-Uncensored-Abenzerps-GGUF/resolve/main/qwen-image-2.1-uncensored-lora.safetensors?download=true"
)

MODEL_DESTS=(
    "$MODELS_DIR/DeepSeek-Coder-V2-Lite-Instruct.IQ4_NL.gguf"
    "$MODELS_DIR/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
    "$MODELS_DIR/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q5_K_XL.gguf"
    "$MODELS_DIR/Qwen2.5-Coder-32B-Instruct-IQ4_NL.gguf"
    "$MODELS_DIR/Qwen3.5-35B-A3B-UD-IQ4_XS-MTP.gguf"
    "$MODELS_DIR/Qwen3.5-35B-A3B-UD-IQ4_XS.gguf"
    "$MODELS_DIR/Qwen3.6-35B-A3B-UD-IQ4_NL.gguf"
    "$MODELS_DIR/google_gemma-3-27b-it-IQ4_NL.gguf"
    "$MODELS_DIR/google_gemma-4-E4B-it-IQ4_XS.gguf"
    "$MODELS_DIR/mmproj-Q8_0.gguf"
    "$MODELS_DIR/mmproj-BF16-mtp.gguf"
    "$MODELS_DIR/mmproj-F32.gguf"
    "$COMFY_DIR/models/unet/qwen-image-2.1-UC-Q4_K_M.gguf"
    "$COMFY_DIR/models/text_encoders/qwen3vl_8b_int8_convrot.safetensors"
    "$COMFY_DIR/models/vae/qwen_image_2.1_vae_bf16.safetensors"
    "$COMFY_DIR/models/loras/qwen-image-2.1-uncensored-lora.safetensors"
)

MODEL_SHAS=(
    "7cbcbd5f97e87250629fd9ebe7f82d7f5dcc61c7842816e3cc01cc2a1d7339f9"
    "7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c"
    "e79fc43c104cd127626b5ed6b4a6d9a3ac108518bb3842c580d399a849cd0cb6"
    "6f838cb11b6d59486db5ba67e4e86db2dd462a07c41e5ce3e013ef9cc9eed2fc"
    "df27a780435b7b45c2597536112ea3cb091f8544c3d0c3318d9f4258b31f7adf"
    "745def087c9ec34d12a94eb9b31eb52dba958b36def510b7e8f6f2e6bf1be123"
    "0d17e255dc257a11f398ed4bc8d62412d8ce9ca24b3fce2947d962e4bfed5758"
    "b558d312c8e692d9d367a176efa7d6c8cce07da89cb47cd8b3458bc425d80d89"
    "a24429604e6f680e7bdf087b863a6cecc90f80b3d908f95d888f4f05003fdee3"
    "6e0602540b342560e0ec62b182e8ea3bf54cc8e352b5e912f20cbb7a847cf23d"
    "da63cb47a76763c712393f8a017070188a304fa39f8aeea6edc629ed7b975cfa"
    "0a1c1cd2772ae6de5e87e023cea454720924675f11fe2b0e7bb7648e48debdc0"
    "e79c8a009f2ecbdb6c70fd663d9aea9ee304a0d91f347e4169a756b8ad141b41"
    "8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f"
    "bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9"
    "00ee2cb7f00a37b097640c1880ed0d17e368e30599f34bb348fee0e8c2cc4ca1"
)

step_models() {
    local -a indexes=()
    if ((${#MODEL_FILTER[@]} == 0)); then
        for i in "${!MODEL_LABELS[@]}"; do indexes+=("$i"); done
        ask_confirm "Esto descargará/verificará ~125 GB de modelos. ¿Continuar?"
    else
        for wanted in "${MODEL_FILTER[@]}"; do
            local found=0
            for i in "${!MODEL_LABELS[@]}"; do
                if [[ "${MODEL_LABELS[$i]}" == *"$wanted"* ]]; then
                    indexes+=("$i"); found=1
                fi
            done
            (( found )) || die "No se reconoce el modelo: $wanted"
        done
    fi

    for i in "${indexes[@]}"; do
        download_one "${MODEL_URLS[$i]}" "${MODEL_DESTS[$i]}" "${MODEL_SHAS[$i]}" "${MODEL_LABELS[$i]}"
    done
    log "Modelos y recursos del Space listos."
}

# --- Paso 4: ComfyUI ----------------------------------------------------------
install_torch() {
    local py="$1"
    maybe_run "$py" -m pip install --upgrade \
        "torch==2.9.1" "torchvision==0.24.1" "torchaudio==2.9.1" \
        --index-url https://download.pytorch.org/whl/cu128
}

step_comfy() {
    clone_pin "$COMFY_URL" "$COMFY_DIR" "$COMFY_COMMIT" "ComfyUI"
    clone_pin "$NODE_GGUF_URL" "$COMFY_DIR/custom_nodes/ComfyUI-GGUF" "$NODE_GGUF_COMMIT" "ComfyUI-GGUF"

    ensure_venv "$PY_COMFY"
    install_torch "$PY_COMFY"
    maybe_run "$PY_COMFY" -m pip install --upgrade -r "$COMFY_DIR/requirements.txt"
    maybe_run "$PY_COMFY" -m pip install --upgrade "gguf==0.19.0" "protobuf"
    for req in "$COMFY_DIR"/custom_nodes/*/requirements.txt; do
        maybe_run "$PY_COMFY" -m pip install --upgrade -r "$req"
    done
    log "ComfyUI y nodos listos en $COMFY_DIR"
}

# --- Paso 5: Space Gradio -----------------------------------------------------
step_space() {
    [[ -f "$SPACE_DIR/app_lowvram.py" ]] || die "Falta $SPACE_DIR/app_lowvram.py; clona primero este repositorio Ax.ia."

    if (( REFRESH_SPACE )); then
        local tmp
        if (( PRINT )); then
            printf 'git clone %q /tmp/ax-ia-space && git -C /tmp/ax-ia-space checkout -q %q\n' "$SPACE_SOURCE_URL" "$SPACE_COMMIT"
            printf 'cp /tmp/ax-ia-space/app.py /tmp/ax-ia-space/README.md /tmp/ax-ia-space/requirements.txt /tmp/ax-ia-space/.gitattributes %q/\n' "$SPACE_DIR"
        else
            tmp="$(mktemp -d /tmp/ax-ia-space.XXXXXX)"
            git clone --quiet "$SPACE_SOURCE_URL" "$tmp/space"
            git -C "$tmp/space" checkout --quiet "$SPACE_COMMIT"
            cp "$tmp/space/app.py" "$tmp/space/README.md" "$tmp/space/requirements.txt" \
               "$tmp/space/.gitattributes" "$SPACE_DIR/"
            rm -rf "$tmp"
            log "Fuentes originales del Space actualizadas (app_lowvram.py se conserva)."
        fi
    fi

    ensure_venv "$PY_SPACE"
    install_torch "$PY_SPACE"
    maybe_run "$PY_SPACE" -m pip install --upgrade \
        "gradio==6.32.0" "spaces==0.53.0" "transformers==5.24.1" \
        "accelerate==1.16.0" "peft==0.22.0" "safetensors==0.8.0" \
        "pillow==12.2.0" "requests==2.34.2" "numpy==2.4.4" "huggingface_hub==2.5.0"
    maybe_run "$PY_SPACE" -m pip install --upgrade \
        "diffusers @ git+https://github.com/huggingface/diffusers.git@${DIFFUSERS_COMMIT}"
    log "Space Gradio listo en $SPACE_DIR"
}

# --- Paso 6: servicio systemd (opcional) -------------------------------------
read -r -d '' UNIT_CONTENT <<'EOF_UNIT' || true
[Unit]
Description=Servidor llama.cpp Parametrizado
After=network.target

[Service]
Type=simple
User=__AXIA_USER__
WorkingDirectory=__AXIA_MODELS__
EnvironmentFile=/etc/default/llama-server
ExecStart=__AXIA_LLAMA_BIN__ \
-m ${LLAMA_MODEL} \
-ngl ${LLAMA_NGL} \
-cmoe \
-sm layer \
-mg 0 \
-t 6 \
-tb 6 \
--temp 0.5 \
--top-p 0.9 \
--min-p 0.05 \
--jinja \
--presence-penalty 0.0 \
--repeat-penalty 1.0 \
--reasoning off \
-b 512 \
-ub 512 \
-c ${LLAMA_CTX} \
--cache-type-k q4_0 \
--cache-type-v q4_0 \
--spec-draft-n-max 3 \
-np 2 \
--flash-attn on \
--host 0.0.0.0 \
--port 11434 \
--alias ${LLAMA_ALIAS} \
--no-mmap

Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF_UNIT

read -r -d '' DEFAULT_CONTENT <<'EOF_DEFAULT' || true
# CONFIGURACION DE MODELOS PARA LLAMA.CPP
# Descomenta SOLO UNA opcion a la vez

# --- OPCION 1: Qwen 2.5 Coder 32B (ACTIVO - Maxima precision Laravel) ---
#LLAMA_MODEL="__AXIA_MODELS__/Qwen2.5-Coder-32B-Instruct-IQ4_NL.gguf"
#LLAMA_NGL="14"
#LLAMA_CTX="12288"
#LLAMA_ALIAS="qwen-coder-32b"

# --- OPCION 2: DeepSeek Coder V2 Lite 16B (Rapido y excelente en PHP) ---
# LLAMA_MODEL="__AXIA_MODELS__/DeepSeek-Coder-V2-Lite-Instruct.IQ4_NL.gguf"
# LLAMA_NGL="14"
# LLAMA_CTX="16384"
# LLAMA_ALIAS="deepseek-16b"

# --- OPCION 3: Google Gemma 3 27B IT (Razonamiento abstracto) ---
# LLAMA_MODEL="__AXIA_MODELS__/google_gemma-3-27b-it-IQ4_NL.gguf"
# LLAMA_NGL="18"
# LLAMA_CTX="14336"
# LLAMA_ALIAS="gemma-27b"

# --- OPCION 4: Qwen 3.5 35B A3B MTP ---
# LLAMA_MODEL="__AXIA_MODELS__/Qwen3.5-35B-A3B-UD-IQ4_XS-MTP.gguf"
# LLAMA_NGL="12"
# LLAMA_CTX="16384"
# LLAMA_ALIAS="qwen3.5-35b-mtp"

# --- OPCION 5: Qwen 3.5 35B A3B ---
# LLAMA_MODEL="__AXIA_MODELS__/Qwen3.5-35B-A3B-UD-IQ4_XS.gguf"
# LLAMA_NGL="12"
# LLAMA_CTX="16384"
# LLAMA_ALIAS="qwen3.5-35b"

# --- OPCION 6: Qwen 3.6 35B A3B ---
 LLAMA_MODEL="__AXIA_MODELS__/Qwen3.6-35B-A3B-UD-IQ4_NL.gguf"
 LLAMA_NGL="10"
 LLAMA_CTX="131072"
 LLAMA_ALIAS="qwen3.6-35b"
EOF_DEFAULT

expand_template() {
    local text="$1"
    text="${text//__AXIA_USER__/$TARGET_USER}"
    text="${text//__AXIA_MODELS__/$MODELS_DIR}"
    text="${text//__AXIA_LLAMA_BIN__/$LLAMA_DIR/build/bin/llama-server}"
    printf '%s\n' "$text"
}

step_service() {
    local unit=/etc/systemd/system/llama-server.service
    local defaults=/etc/default/llama-server
    local unit_text defaults_text
    unit_text="$(expand_template "$UNIT_CONTENT")"
    defaults_text="$(expand_template "$DEFAULT_CONTENT")"
    if (( PRINT )); then
        printf "sudo tee %q >/dev/null <<'EOF_UNIT'\n%s\nEOF_UNIT\n" "$unit" "$unit_text"
        printf "sudo tee %q >/dev/null <<'EOF_DEFAULT'\n%s\nEOF_DEFAULT\n" "$defaults" "$defaults_text"
        printf 'sudo systemctl daemon-reload\nsudo systemctl enable llama-server.service\nsudo systemctl stop llama-server.service\n'
        return 0
    fi
    local tmp
    tmp="$(mktemp)"
    printf '%s\n' "$unit_text" > "$tmp"
    sudo_run install -m 0644 "$tmp" "$unit"
    printf '%s\n' "$defaults_text" > "$tmp"
    sudo_run install -m 0644 "$tmp" "$defaults"
    rm -f "$tmp"
    sudo_run systemctl daemon-reload
    sudo_run systemctl enable llama-server.service
    sudo_run systemctl stop llama-server.service || true
    log "Servicio llama-server instalado y habilitado (detenido ahora)."
}

# --- Paso 7: servicio de usuario (arranque automático) -----------------------
step_user_service() {
    if (( PRINT )); then
        printf 'loginctl enable-linger %q\n' "$TARGET_USER"
        printf '%q %q/modelos-tui.py --ensure-service --base %q\n' "$PY_BASE" "$ROOT" "$ROOT"
        return 0
    fi
    if ! command -v systemctl >/dev/null 2>&1 || ! systemctl --user list-units >/dev/null 2>&1; then
        warn "systemctl --user no disponible; la TUI preparará el servicio al abrirse."
        return 0
    fi
    "$PY_BASE" "$ROOT/modelos-tui.py" --ensure-service --base "$ROOT" \
        || warn "No se pudo activar el servicio de usuario; se reintentará al abrir la TUI."
}

# --- Ejecución ---------------------------------------------------------------
main() {
    if (( PRINT )); then
        log "Comandos que reproducen esta instalación (no se ejecuta nada):"
    else
        ask_confirm "Se instalarán dependencias del sistema y, si procede, ~125 GB de modelos. ¿Continuar?"
        mkdir -p "$MODELS_DIR" "$SPACE_DIR"
    fi

    (( DO_APT ))    && step_apt
    (( DO_LLAMA ))  && step_llama
    (( DO_MODELS )) && step_models
    (( DO_COMFY ))  && step_comfy
    (( DO_SPACE ))  && step_space
    (( DO_SERVICE )) && step_service
    step_user_service

    if (( EUID == 0 )) && ! (( PRINT )); then
        chown -R "$TARGET_USER:$TARGET_GROUP" "$ROOT" "$COMFY_DIR" 2>/dev/null || true
    fi

    log "Instalación completada. Abre la TUI con: cd '$ROOT' && ./modelos-tui.py"
}

main "$@"
