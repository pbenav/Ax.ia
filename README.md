# AX.IA · TUI de modelos GGUF y Spaces

Interfaz de terminal (Python 3 + curses, sin dependencias para la TUI) para lanzar
modelos GGUF con `llama.cpp` y Spaces de Hugging Face con Gradio/ComfyUI.

## Contenido versionado

- `modelos-tui.py`: TUI y CLI.
- `modelos.json`: base de datos editable de modelos, perfiles y parámetros.
- `llama-cli*.sh`, `llama-srv*.sh`, `Instalacion_IA_llama.sh`: scripts auxiliares.
- `spaces/qwen-image-21-uncensored/`: código del Space low-VRAM (sin `venv/`).
- `models/.gitkeep`: mantiene la carpeta de modelos en el repositorio.

## Requisitos externos (no versionados)

Por tamaño o por ser dependencias locales, esto queda fuera de Git:

- `models/*.gguf`: modelos y proyectores. Se descargan aparte; `modelos-tui.py`
  los descubre automáticamente.
- `llama.cpp/`: fuente y compilación local. La TUI espera los binarios en
  `llama.cpp/build/bin/llama-cli` y `llama.cpp/build/bin/llama-server`.
- `spaces/*/venv/`: entorno virtual del Space.
- Paquetes `.deb`, cachés, logs y salidas generadas.

Para reconstruir `llama.cpp` en esta misma ubicación, consulta
`Instalacion_IA_llama.sh`. Para el Space:

```bash
python3 -m venv spaces/qwen-image-21-uncensored/venv
spaces/qwen-image-21-uncensored/venv/bin/pip install \
  -r spaces/qwen-image-21-uncensored/requirements.txt gradio spaces requests
```

## Uso

```bash
./modelos-tui.py                       # abre la TUI
./modelos-tui.py --list                # lista modelos y Spaces detectados
./modelos-tui.py --model <nombre> --print   # imprime el comando sin ejecutarlo
./modelos-tui.py --model <nombre>           # lanza directamente sin TUI
```

Opciones habituales: `--mode`, `--preset`, `--enable`, `--disable`, `--base`,
`--db`, `--service`, `--no-stop-service`.

Teclas principales de la TUI: `Tab` cambia de panel, `↑↓/j k` mueve, `Enter`
edita o lanza, `Espacio` cambia valores, `e` activa/desactiva un parámetro,
`n/d/r` gestionan perfiles, `p` muestra el comando, `v` abre el visor de log,
`i` instala dependencias del Space, `?` ayuda y `q` sale.

Al lanzar un modelo se abre un visor de log a pantalla completa: `↑↓` y
`PgUp/PgDn` desplazan, `f` sigue/deja de seguir, `Ctrl+C` termina el proceso y
`q` vuelve al menú dejándolo activo.

Antes de lanzar cualquier modelo o Space se para `llama-server.service` si está
activo. Los servidores escuchan en `0.0.0.0` por defecto para acceso desde la LAN.
