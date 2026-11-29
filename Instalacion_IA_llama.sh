#!/bin/bash

# ==========================================
# Script de Instalación de Servidor IA Local (Debian 13)
# Basado en historial de pablo/Ax.ia@pia1
# ==========================================

set -e # Salir si hay error

echo "=========================================="
echo " Iniciando Instalación de Entorno IA Local"
echo "=========================================="

# 1. Actualizar sistema y dependencias básicas
echo "[1/5] Actualizando paquetes y dependencias..."
sudo apt update
sudo apt upgrade -y --allow-downgrades

sudo apt install -y \
    --allow-downgrades \
    build-essential \
    git \
    cmake \
    pkg-config \
    linux-headers-$(uname -r) \
    libcurl4-openssl-dev \
    wget \
    unzip

# 2. Configurar Repositorio CUDA de NVIDIA
echo "[2/5] Configurando repositorio CUDA de NVIDIA..."
CUDA_KEYRING_URL="https://developer.download.nvidia.com/compute/cuda/repos/debian13/x86_64/cuda-keyring_1.1-1_all.deb"
CUDA_KEYRING_FILE="cuda-keyring_1.1-1_all.deb"

if [ ! -f "$CUDA_KEYRING_FILE" ]; then
    echo " Descargando clave de repositorio CUDA..."
    wget "$CUDA_KEYRING_URL"
fi

echo " Instalando clave de repositorio CUDA..."
sudo dpkg -i "$CUDA_KEYRING_FILE"
sudo apt update

# Instalar driver pinning y herramientas CUDA
echo " Instalando driver NVIDIA y herramientas CUDA..."
sudo apt install -y --allow-downgrades nvidia-driver-pinning-590 nvidia-cuda-toolkit

# 3. Configurar Variables de Entorno
echo "[3/5] Configurando variables de entorno para CUDA..."
CUDA_EXPORTS='export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH'

# Añadir a .bashrc si no existe ya
if ! grep -q "export PATH=/usr/local/cuda/bin" ~/.bashrc; then
    echo "$CUDA_EXPORTS" >> ~/.bashrc
    echo " Variables de entorno añadidas a ~/.bashrc"
else
    echo " Variables de entorno ya configuradas."
fi

# Cargar variables en la sesión actual
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

# 4. Clonar y Compilar llama.cpp
echo "[4/5] Clonando y compilando llama.cpp con soporte CUDA..."
cd /home/pablo/Ax.ia

if [ -d "llama.cpp" ]; then
    echo " Directorio llama.cpp ya existe. Actualizando..."
    cd llama.cpp
    git pull
else
    echo " Clonando repositorio llama.cpp..."
    git clone https://github.com/ggerganov/llama.cpp.git
    cd llama.cpp
fi

# Configuración de CMake
# Arquitectura 89 es para GPUs RTX 40xx (Ada Lovelace). 
# Si tienes una RTX 30xx usa 86, si es 20xx usa 75, etc.
echo " Compilando llama.cpp (esto puede tardar unos minutos)..."
cmake -B build \
    -DGGML_CUDA=ON \
    -DGGML_AVX2=ON \
    -DGGML_AVX=ON \
    -DGGML_AVX_VNNI=ON \
    -DCMAKE_CUDA_ARCHITECTURES=89 \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CURL=ON

cmake --build build --config Release -j $(nproc)

# 5. Configurar Directorio de Modelos y Permisos
echo "[5/5] Configurando directorio de modelos y permisos..."
cd /home/pablo/Ax.ia

if [ ! -d "models" ]; then
    mkdir models
    echo " Directorio 'models' creado."
fi

# Asegurar que el usuario pablo/Ax.ia es el dueño de todo en su home (según el historial)
# Nota: Ejecutar como root o sudo puede cambiar dueños. Asumimos que se ejecuta como pablo/Ax.ia o con sudo controlado.
sudo chown -R pablo:pablo /home/pablo/Ax.ia/models
sudo chmod -R 755 /home/pablo/Ax.ia/models

# Crear scripts de utilidad (llama-cli.sh y llama-srv.sh) si no existen
echo " Creando scripts de utilidad..."

cat > /home/pablo/Ax.ia/llama-cli.sh << 'EOF'
#!/bin/bash
# Script para ejecutar llama-cli
# Ajusta la ruta del modelo según sea necesario
MODEL_PATH="/home/pablo/Ax.ia/models/Qwen3.5-4B-Q4_K_M.gguf" 
# Cambia la línea de abajo por tu modelo deseado
/home/pablo/Ax.ia/llama.cpp/build/bin/llama-cli -m $MODEL_PATH -ngl 999 -rea off
EOF

cat > /home/pablo/Ax.ia/llama-srv.sh << 'EOF'
#!/bin/bash
# Script para ejecutar llama-server
# Ajusta la ruta del modelo según sea necesario
MODEL_PATH="/home/pablo/Ax.ia/models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf"

/home/pablo/Ax.ia/llama.cpp/build/bin/llama-server \
    -m $MODEL_PATH \
    -ngl 999 \
    -sm layer \
    -ts 1,1 \
    -t 6 \
    -tb 8 \
    --temp 0.6 \
    --top-p 0.95 \
    --top-k 20 \
    --min-p 0.0 \
    --jinja \
    --reasoning on \
    --presence-penalty 0.0 \
    --repeat-penalty 1.0 \
    --image-min-tokens 1024 \
    -b 512 \
    -ub 4096 \
    --no-mmap \
    -c 196608 \
    --cache-type-k q8_0 \
    --cache-type-v q8_0 \
    --flash-attn on \
    --mlock \
    --host 0.0.0.0 \
    --port 11434 \
    -np 2 \
    --rope-scaling yarn \
    --alias qwen3.6-35b
EOF

chmod +x /home/pablo/Ax.ia/llama-cli.sh
chmod +x /home/pablo/Ax.ia/llama-srv.sh

echo "=========================================="
echo " ¡Instalación Completada! "
echo "=========================================="
echo " 1. Descarga tus modelos .gguf en: /home/pablo/Ax.ia/models/"
echo " 2. Edita llama-cli.sh o llama-srv.sh para cambiar la ruta del modelo."
echo " 3. Ejecuta: ./llama-srv.sh para iniciar el servidor."
echo " 4. Verifica la GPU con: nvtop"
echo "=========================================="

