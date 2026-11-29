# AX.IA · TUI de modelos GGUF y Spaces

Interfaz de terminal (Python 3 + curses, sin dependencias para la TUI) para lanzar
modelos GGUF con `llama.cpp` y Spaces de Hugging Face con Gradio/ComfyUI.

## Contenido versionado

- `modelos-tui.py`: TUI y CLI.
- `modelos.json`: base de datos editable de modelos, perfiles y parámetros.
- `install.sh`: instalador único y reproducible (ver abajo).
- `spaces/qwen-image-21-uncensored/`: código del Space low-VRAM (sin `venv/`).
- `models/.gitkeep`: mantiene la carpeta de modelos en el repositorio.

## Instalación en otra máquina

Clona el repo y ejecuta el instalador. Los archivos grandes no están en Git: se
descargan desde Hugging Face con reanudación (`.incomplete`) y verificación
SHA256. Las revisiones de `llama.cpp`, ComfyUI, nodos y Space están fijadas.

```bash
git clone git@github.com:pbenav/Ax.ia.git
cd Ax.ia
./install.sh --yes                 # instalación completa (~120 GB de modelos)
./install.sh --no-models --yes     # solo software, sin modelos
./install.sh --model Nemotron --yes
./install.sh --print               # imprime los comandos, sin ejecutar nada
```

Opciones principales: `--no-apt`, `--no-llama`, `--no-models`, `--no-comfy`,
`--no-space`, `--install-service`, `--refresh-space`, `--model NOMBRE`,
`--cuda-arch 89`, `--jobs N`, `-y/--yes`, `-h/--help`. Variables útiles:
`AXIA_USER`, `AXIA_LLAMA_DIR`, `AXIA_COMFY_DIR`, `CUDA_ARCH`, `JOBS`, `HF_TOKEN`.

Por defecto detecta la arquitectura CUDA con `nvidia-smi` (Ada = `89`) y deja el
servicio systemd instalado pero detenido; usa `--install-service` para crearlo
también en la máquina nueva.

## Requisitos externos (no versionados)

- `models/*.gguf`: modelos y proyectores; la TUI los descubre automáticamente.
- `llama.cpp/`: fuente y compilación local. Binarios esperados en
  `llama.cpp/build/bin/llama-cli` y `llama.cpp/build/bin/llama-server`.
- `ComfyUI/` (en `$HOME`): venv propio, nodos y modelos Qwen-Image.
- `spaces/*/venv/`: entorno virtual del Space.
- Paquetes `.deb`, cachés, logs y salidas generadas.

## Uso

```bash
./modelos-tui.py                            # abre la TUI
./modelos-tui.py --list                     # lista modelos y Spaces detectados
./modelos-tui.py --model <nombre> --print   # imprime el comando sin ejecutarlo
./modelos-tui.py --model <nombre>           # configura y arranca el servicio
./modelos-tui.py --model <nombre> --no-service  # lanza en primer plano
./modelos-tui.py --ensure-service           # prepara el modelo activo y lo habilita
```

Opciones habituales: `--mode`, `--preset`, `--enable`, `--disable`, `--base`,
`--db`, `--service`, `--no-stop-service`, `--no-service`, `--ensure-service`.

Teclas principales: `Tab` cambia de panel, `↑↓/j k` mueve, `Enter` edita o lanza
como servicio, `s` lanza directo sin servicio, `Espacio` cambia valores,
`e` activa/desactiva un parámetro, `n/d/r` gestionan perfiles, `p` muestra el
comando, `v` abre el visor de log, `i` instala dependencias del Space, `?` ayuda
y `q` sale.

### Columnas del panel de modelos

- Primera columna: `M` = modelo con decodificación draft-MTP (por ejemplo
  `Qwen3.5-...-MTP.gguf`); `S` = Space Gradio; en blanco = modelo GGUF normal.
- Última columna: tamaño del archivo (`SPACE` para los Spaces). Los nombres
  largos se recortan con `…` para que no pisen esta columna.

### Visor de log

Al lanzar un modelo se abre a pantalla completa: `↑↓` y `PgUp/PgDn` desplazan,
`Inicio/Fin` van a los extremos, `f` sigue/deja de seguir, `Ctrl+C` termina el
proceso y `q` vuelve al menú dejándolo activo. El buffer conserva 5000 líneas.
Desde el menú, `v` (o `V`) reabre el log activo; si el proceso ya terminó, abre
el último log. La ayuda siempre muestra esa tecla, aunque haya un mensaje de
error en pantalla.

Si un servidor o Space quedó arrancado por una TUI anterior, la TUI lo detecta
como **proceso externo**: muestra su PID real y permite terminarlo con `Ctrl+C`.
No se puede recuperar el log de esa sesión anterior porque el lector murió con
la TUI que lo creó.

Antes de lanzar cualquier modelo o Space se para `llama-server.service` si está
activo. Los servidores escuchan en `0.0.0.0` por defecto para acceso desde la LAN.

### Arranque automático con systemctl

Al lanzar un modelo con `Enter` (o con `--model`), la TUI guarda el comando, el
directorio y el entorno en `active-model.json` y configura
`~/.config/systemd/user/ax-ia-model.service`. El servicio se habilita con
`systemctl --user enable` y, como `loginctl enable-linger` está activo para el
usuario, vuelve a arrancar solo después de un corte de luz o reinicio. Si el
proceso muere, `Restart=on-failure` lo relanza en 5 segundos. No hace falta sudo.

La TUI reconoce el servicio activo al abrirse: muestra su PID real, lee el log
con `journalctl --user -u ax-ia-model.service -f` y `Ctrl+C` lo detiene con
`systemctl --user stop`. Si lanzas otro modelo, se reescribe `active-model.json`
y se hace `restart`, así que el cambio queda también para el próximo arranque.
`--ensure-service` (ejecutado por `install.sh`) deja todo preparado sin matar un
modelo que esté ocupando el puerto: lo habilita y lo arranca cuando está libre.

Para lanzar solo en la sesión actual, usa `s` en la TUI o `--no-service` por CLI.

### Modelo Llama

Se eliminó `Llama3.8B-prova.Q5_K_M.gguf`: era un fine-tune experimental que
entraba en bucles de repetición. Para Llama usa
`Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf` (oficial, ~4,9 GB, todo en GPU con
`ngl 999`, contexto 8192 y caché `q4_0`). `install.sh` lo descarga y verifica
con `./install.sh --model Meta-Llama-3.1-8B-Instruct-Q4_K_M --yes`.

El Space solo necesita cuatro archivos en `ComfyUI/models`: el UNet GGUF, el
text encoder, el VAE BF16 y el LoRA. Los modelos de Flux, DreamShaper,
AnimateDiff y el proyector BF16 antiguo se eliminaron por innecesarios; los
nodos `AnimateDiff-Evolved` y `VideoHelperSuite` tampoco se instalan ya.
