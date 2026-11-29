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
./install.sh --yes                 # instalación completa (~125 GB de modelos)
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
`e` activa/desactiva un parámetro, `n/d/r` gestionan perfiles, `x` (o `Supr`)
elimina el modelo seleccionado, `p` muestra el comando, `v` abre el visor de
log, `i` instala dependencias del Space, `?` ayuda
y `q` (o `Esc`) pide confirmación antes de salir: si confirmas, la pantalla se
limpia y queda el mensaje `Fin de impresión` (guiño a Tron). `Ctrl+C` en el menú
sale sin confirmar; en el visor de log termina el proceso. Las flechas se
reconstruyen aunque tu terminal envíe `ESC [ A` en vez de `ESC O A`, así que
avanzan de uno en uno sin abrir el diálogo de salida ni quedar teclas encoladas.
La comprobación de servicios y procesos (`systemctl` + `/proc`) se hace solo al
arrancar y al iniciar o detener un modelo, no en cada pulsación: por eso el
teclado responde sin la pausa que producía antes.

### Columnas del panel de modelos

- Primera columna: `M` = modelo con decodificación draft-MTP (por ejemplo
  `Qwen3.5-...-MTP.gguf`); `S` = Space Gradio; en blanco = modelo GGUF normal.
- Última columna: tamaño del archivo (`SPACE` para los Spaces). Los nombres
  largos se recortan con `…` para que no pisen esta columna.

### Eliminar un modelo

`x` (o `Supr`, siempre visible en la barra inferior) muestra primero un aviso
centrado con todo lo que se va a borrar: **pulsa `x` para continuar** o cualquier
otra tecla para cancelar. Después aparece un diálogo rojo de *confirmación
final*: **`s` = BORRAR AHORA**, cualquier otra tecla cancela. Se elimina:

- el `models/<modelo>.gguf` y su descarga parada `<modelo>.gguf.incomplete`;
- su entrada completa en `modelos.json` (todos sus perfiles);
- los `mmproj` que use **y que no use ningún otro modelo** (los compartidos se
  respetan);
- si el seleccionado es un Space, toda su carpeta `spaces/<nombre>/`, incluido
  el `venv`;
- si era el modelo activo, se para el servicio primero y `active-model.json`
  pasa a apuntar al primer modelo que quede (o se borra si no queda ninguno).

No se puede deshacer. Si el modelo está en marcha, se detiene antes de borrar.

### Visor de log

Al lanzar un modelo se abre a pantalla completa: `↑↓` y `PgUp/PgDn` desplazan,
`Inicio/Fin` van a los extremos, `f` sigue/deja de seguir, `c` limpia el buffer,
`Ctrl+C` muestra al instante `[Ctrl+C recibido: cerrando el servicio/modelo...]`
antes de esperar a `systemctl`, para que no parezca colgado; descarta las teclas
acumuladas durante la espera y cierra el lector del log al terminar (no quedan
procesos `journalctl` sueltos). `q` vuelve al menú dejando el proceso activo. El
buffer conserva 5000 líneas.
Desde el menú de modelos, `Enter` reabre el log **solo si ese modelo sigue
activo**; si ya terminó, `Enter` lo relanza (vía servicio). `v`/`V` abre el log,
esté activo o cerrado. Para lanzar un modelo distinto, mueve la selección a ese
modelo y pulsa `Enter` (vía servicio) o `s` (directo). La ayuda siempre muestra
esas teclas, aunque haya un mensaje de error en pantalla.

Al sustituir un modelo se cierran también los **procesos asociados** que él
lanzó: antes de señalizar al padre se capturan sus descendientes (aunque usen
`setsid`, como el ComfyUI que arranca el Space Qwen-Image) y se les envía
`SIGTERM`, escalando a `SIGKILL` si no mueren. Un ComfyUI que ya estuviera
abierto y esté siendo **reutilizado** por el Space no es descendiente y no se
toca. El visor del modelo nuevo usa `journalctl -n 0`, así que no hereda las
últimas 200 líneas del modelo anterior, y marca `=== Lanzando ... ===`.

Si un servidor o Space quedó arrancado por una TUI anterior, la TUI lo detecta
como **proceso externo**: muestra su PID real y permite terminarlo con `Ctrl+C`.
No se puede recuperar el log de esa sesión anterior porque el lector murió con
la TUI que lo creó. Los PIDs ya terminados por la TUI no se readoptan, y los que
pertenecen al servicio se paran siempre con `systemctl`, nunca con `SIGINT`
(que, con `Restart=on-failure`, lo relanzaría).

Antes de lanzar cualquier modelo o Space se paran **ambos** servicios: el
heredado `llama-server.service` y `ax-ia-model.service`. Así `s` (lanzamiento
directo) tampoco deja dos modelos compitiendo por el puerto. Los servidores
escuchan en `0.0.0.0` por defecto para acceso desde la LAN.

### Arranque automático con systemctl

Al lanzar un modelo con `Enter` (o con `--model`), la TUI guarda el comando, el
directorio y el entorno en `active-model.json` y configura
`~/.config/systemd/user/ax-ia-model.service`. El servicio se habilita con
`systemctl --user enable` y, como `loginctl enable-linger` está activo para el
usuario, vuelve a arrancar solo después de un corte de luz o reinicio. Si el
proceso muere, `Restart=on-failure` lo relanza en 5 segundos, con un máximo de
3 intentos por cada 120 s para no inundar el journal si el modelo no arranca.
No hace falta sudo.

La TUI reconoce el servicio activo al abrirse: muestra su PID real, lee el log
con `journalctl --user -u ax-ia-model.service -f` y `Ctrl+C` lo detiene con
`systemctl --user stop`. Si lanzas otro modelo, el anterior se termina
automáticamente (sin diálogo de confirmación), se reescribe `active-model.json`
y se hace `restart`, así que el cambio queda también para el próximo arranque.
Antes de cada arranque se limpia `start-limit-hit` (`systemctl --user
reset-failed`) para que un fallo previo no bloquee el siguiente intento.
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

### Perfiles medidos en esta GPU

Medido con `llama-bench` (pp512 / tg128, flash-attn on, 7 hilos) sobre la RTX
1000 Ada de 6 GB. Los valores orientativos son tokens/s; el perfil `default`
de cada modelo ya guarda la configuración estable:

| Modelo | ngl | ctx | Caché KV | pp512 | tg128 |
| --- | ---: | ---: | --- | ---: | ---: |
| Meta-Llama-3.1-8B-Instruct-Q4_K_M | 999 | 8192 | q4_0 | ~1400 | ~26 |
| Nemotron-3.5-Bolt-E4B Q5_K_XL | 999 | 32768 | q4_0 | ~1890 | ~31 |
| DeepSeek-Coder-V2-Lite IQ4_NL | 14 | 16384 | q4_0 | ~525 | ~26 |
| Qwen2.5-Coder-32B IQ4_NL | 18 | 4096 | q8_0 | ~230 | ~1,9 |
| Gemma-3-27B IT IQ4_NL | 18 | 8192 | q8_0 | ~270 | ~2,2 |
| Gemma-4-E4B IT IQ4_XS | 999 | 8192 | f16 | ~2320 | ~49 |
| Qwen3.5-35B-A3B MTP | 12 | 32768 | q4_0 | ~380 | ~9-12 |
| Qwen3.5-35B-A3B | 12 | 32768 | q4_0 | ~380 | ~13 |
| Qwen3.6-35B-A3B | 12 | 32768 | q4_0 | ~380 | ~13 |

Los modelos grandes IQ4_NL no caben completos en 6 GB: 12-18 capas en GPU es
el máximo estable y el resto se ejecuta en CPU. Por eso su generación es mucho
más lenta que la de los modelos de 8B. `ngl` más alto o dos slots (`-np 2`)
provocan `cudaMalloc failed`; los perfiles ya evitan ambos casos.

**DeepSeek-Coder-V2-Lite (16B MoE)**: las cifras de la tabla son con prompt
corto. Como 13 capas quedan en CPU, la atención sobre un historial largo
degrada mucho el render: medidas reales con `t/tb 16` son ~26 tok/s con 650
tokens de prompt, ~15 con 4000 y ~6 con 10000. Subir `ngl` a 16 con `ctx
16384` hace OOM, y `-ncmoe` (expertos en CPU, toda la atención en GPU) es aún
más lento con historial largo (~9-10). Para conversaciones largas en esta GPU
son mejores Gemma-4-E4B (~49 tok/s) o Meta-Llama-3.1-8B (~26).

Los nueve GGUF y el Space se validaron lanzando su comando real y haciendo una
petición HTTP: todos responden texto, y Nemotron, Qwen3.5-MTP y Qwen3.6 también
responden correctamente a imágenes con su `mmproj`. Gemma 4 usa la arquitectura
`gemma4`, soportada por el `llama.cpp` fijado en este repo (b10068), y entra
completa en los 6 GB con caché `f16`.
