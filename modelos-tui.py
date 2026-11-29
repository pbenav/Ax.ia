#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TUI para lanzar modelos GGUF con la instalación local de llama.cpp.

Uso:
    ./modelos-tui.py                    # abre la interfaz
    ./modelos-tui.py --list             # lista modelos detectados
    ./modelos-tui.py --model Qwen3.6-35B-A3B-UD-IQ4_NL.gguf --print
    ./modelos-tui.py --model Qwen3.6-35B-A3B-UD-IQ4_NL.gguf --mode server
    ./modelos-tui.py --model ... --preset server-rapido --print
    ./modelos-tui.py --model ... --disable presence --enable jinja --print

No necesita paquetes externos: usa curses (incluido en Python).
La "base de datos" de parámetros es un JSON legible en <base>/modelos.json,
con un perfil "default" por modelo y perfiles adicionales opcionales.
Migra automáticamente el antiguo ~/.config/ax-llama-tui/state.json si existe.
"""

from __future__ import annotations

import argparse
import curses
import json
import locale
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import textwrap
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

locale.setlocale(locale.LC_ALL, "")

BASE = Path(__file__).resolve().parent
DB_PATH = BASE / "modelos.json"
LEGACY_STATE_PATH = Path.home() / ".config" / "ax-llama-tui" / "state.json"
DB_VERSION = 3
DEFAULT_PRESET = "default"
DEFAULT_SERVICE = "llama-server.service"
LOG_MAX_LINES = 5000
LOG_TICK_MS = 200

CACHE_TYPES = ["q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1", "f16", "bf16", "f32"]
INT_KEYS = {
    "ctx", "threads", "threads_batch", "batch", "ubatch", "parallel",
    "top_k", "draft_n", "port", "main_gpu", "image_min",
}
FLOAT_KEYS = {"temp", "top_p", "min_p", "presence", "repeat"}


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------

@dataclass
class ModelInfo:
    path: Path
    size: int
    mtp: bool
    kind: str = "model"  # "model" | "space"

    @property
    def name(self) -> str:
        return self.path.parent.name if self.kind == "space" else self.path.name

    @property
    def size_str(self) -> str:
        return "SPACE" if self.kind == "space" else fmt_size(self.size)


@dataclass
class Field:
    key: str
    label: str
    kind: str  # choice | toggle | number | text
    values: list[str] | None = None
    group: str = "Ejecución"


@dataclass
class LogSession:
    label: str
    args: list[str]
    proc: subprocess.Popen[str] | None = None
    external_pid: int | None = None
    lines: deque[str] = field(default_factory=lambda: deque(maxlen=LOG_MAX_LINES))
    lock: threading.Lock = field(default_factory=threading.Lock)
    reader: threading.Thread | None = None
    rc: int | None = None
    follow: bool = True
    scroll: int = 0
    kill_at: float | None = None


def fmt_size(num: int) -> str:
    value = float(num)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.0f} {unit}" if unit in ("B", "KiB", "MiB") else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TiB"


def discover_models(base: Path) -> tuple[list[ModelInfo], list[str]]:
    models_dir = base / "models"
    if not models_dir.is_dir():
        return [], []
    models: list[ModelInfo] = []
    mmproj: list[str] = []
    for p in sorted(models_dir.glob("*.gguf"), key=lambda x: x.name.lower()):
        if p.name.lower().startswith("mmproj"):
            mmproj.append(p.name)
            continue
        try:
            size = p.stat().st_size
        except OSError:
            size = 0
        models.append(ModelInfo(path=p, size=size, mtp="mtp" in p.name.lower()))
    return models, mmproj


def discover_spaces(base: Path) -> list[ModelInfo]:
    root = base / "spaces"
    if not root.is_dir():
        return []
    return [
        ModelInfo(path=app, size=0, mtp=False, kind="space")
        for app in sorted(root.glob("*/app.py"), key=lambda p: p.parent.name.lower())
    ]


def find_default_python(base: Path) -> str:
    """Prefiere el venv de ComfyUI (tiene torch) sobre el python del sistema."""
    for candidate in (
        base.parent / "ComfyUI" / "venv" / "bin" / "python",
        base / "venv" / "bin" / "python",
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return "python3"


def alias_for(name: str) -> str:
    stem = re.sub(r"\.gguf$", "", name, flags=re.I)
    stem = stem.replace("-UD-", "-")
    return re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")[:60]


def base_config(model: ModelInfo, mmproj_names: list[str]) -> dict[str, Any]:
    """Parámetros tomados de los scripts llama-cli.sh / llama-srv.sh existentes."""
    cfg: dict[str, Any] = {
        "mode": "cli",
        "conversation": True,
        "jinja": True,
        "color": "auto",
        "ctx": "131072",
        "ngl": "999",
        "threads": "7",
        "threads_batch": "6",
        "batch": "512",
        "ubatch": "512",
        "parallel": "2",
        "split": "layer",
        "main_gpu": "0",
        "temp": "0.6",
        "top_p": "0.95",
        "top_k": "20",
        "min_p": "0.0",
        "presence": "0.0",
        "repeat": "1.0",
        "reasoning": "off",
        "flash": "on",
        "cache_k": "q8_0",
        "cache_v": "q8_0",
        "rope": "none",
        "cpu_moe": True,
        "no_mmap": True,
        "mlock": False,
        "mmproj": "off",
        "image_min": "1024",
        "spec": "none",
        "draft_n": "3",
        "host": "0.0.0.0",
        "port": "11434",
        "alias": alias_for(model.name),
        "multiline": True,
        "extra": "",
        "python": "python3",
        "space_app": "app.py",
        "space_env": "",
    }
    if model.mtp:
        cfg.update({
            "ngl": "75",
            "cache_k": "q4_0",
            "cache_v": "q4_0",
            "spec": "draft-mtp",
            "mmproj": "mmproj-BF16-mtp.gguf" if "mmproj-BF16-mtp.gguf" in mmproj_names else "auto",
        })
    elif "meta-llama-3.1-8b-instruct" in model.name.lower():
        # Llama 3.1 8B Instruct Q4_K_M (~4,9 GB): cabe entero en 6 GB con
        # caché q4_0 y un contexto moderado. El checkpoint 'prova' era
        # degenerado; este es el sustituto oficial.
        cfg.update({
            "mode": "server",
            "ctx": "8192",
            "ngl": "999",
            "parallel": "1",
            "cache_k": "q4_0",
            "cache_v": "q4_0",
            "cpu_moe": False,
            "top_p": "0.9",
            "top_k": "40",
            "min_p": "0.05",
        })
    elif "llama3.8b-prova" in model.name.lower():
        # 8B en Q5_K_M: 32 capas en GPU dejan hueco para la caché q4_0
        # y los buffers CUDA; 999 provoca cudaMalloc failed en 6 GB.
        cfg.update({
            "mode": "server",
            "ctx": "16384",
            "ngl": "32",
            "parallel": "1",
            "cache_k": "q4_0",
            "cache_v": "q4_0",
            "cpu_moe": False,
        })
    elif "nemotron" in model.name.lower() and "mmproj-Q8_0.gguf" in mmproj_names:
        # El projector Q8 de Nemotron (imagen/audio) se deja en CPU: en 6 GB
        # no caben junto al modelo. 256 tokens es el mínimo que acepta su
        # projector; 1024 supera el image_max_pixels del GGUF.
        cfg.update({
            "mode": "server",
            "ctx": "32768",
            "ngl": "999",
            "parallel": "1",
            "cache_k": "q4_0",
            "cache_v": "q4_0",
            "cpu_moe": False,
            "temp": "1.0",
            "top_k": "64",
            "mmproj": "mmproj-Q8_0.gguf",
            "image_min": "256",
            "extra": "--no-mmproj-offload",
        })
    elif "qwen3.6" in model.name.lower() and "mmproj-BF16.gguf" in mmproj_names:
        cfg["mmproj"] = "mmproj-BF16.gguf"
    if cfg["mmproj"] not in ("off", "auto") and cfg["mmproj"] not in mmproj_names:
        cfg["mmproj"] = "off"
    return cfg


def build_fields(mmproj_names: list[str]) -> list[Field]:
    return [
        Field("__preset__", "Perfil", "choice", [], "Perfil"),
        Field("mode", "Modo", "choice", ["cli", "server"], "Ejecución"),
        Field("conversation", "Modo chat (-cnv)", "toggle", group="Ejecución"),
        Field("ctx", "Contexto (-c)", "number", group="Ejecución"),
        Field("ngl", "Capas GPU (-ngl)", "text", group="Ejecución"),
        Field("threads", "Hilos (-t)", "number", group="Ejecución"),
        Field("threads_batch", "Hilos batch (-tb)", "number", group="Ejecución"),
        Field("batch", "Batch (-b)", "number", group="Ejecución"),
        Field("ubatch", "Ubatch (-ub)", "number", group="Ejecución"),
        Field("parallel", "Paralelo (-np)", "number", group="Ejecución"),
        Field("split", "Split (-sm)", "choice", ["layer", "none", "row", "tensor"], "Ejecución"),
        Field("main_gpu", "GPU principal (-mg)", "number", group="Ejecución"),
        Field("temp", "Temperatura", "number", group="Muestreo"),
        Field("top_p", "Top-p", "number", group="Muestreo"),
        Field("top_k", "Top-k", "number", group="Muestreo"),
        Field("min_p", "Min-p", "number", group="Muestreo"),
        Field("presence", "Presencia", "number", group="Muestreo"),
        Field("repeat", "Repetición", "number", group="Muestreo"),
        Field("reasoning", "Reasoning", "choice", ["off", "on", "auto"], "Muestreo"),
        Field("jinja", "Plantilla Jinja", "toggle", group="Muestreo"),
        Field("flash", "Flash attention", "choice", ["on", "off", "auto"], "Muestreo"),
        Field("cache_k", "Caché K", "choice", CACHE_TYPES, "Memoria"),
        Field("cache_v", "Caché V", "choice", CACHE_TYPES, "Memoria"),
        Field("rope", "RoPE scaling", "choice", ["none", "linear", "yarn"], "Memoria"),
        Field("cpu_moe", "CPU MoE (-cmoe)", "toggle", group="Memoria"),
        Field("no_mmap", "Sin mmap", "toggle", group="Memoria"),
        Field("mlock", "mlock", "toggle", group="Memoria"),
        Field("mmproj", "mmproj", "choice", ["off", "auto", *mmproj_names], "Multimodal / MTP"),
        Field("image_min", "Img. min tokens", "number", group="Multimodal / MTP"),
        Field("spec", "Decodificación", "choice", ["none", "draft-mtp"], "Multimodal / MTP"),
        Field("draft_n", "Draft N", "number", group="Multimodal / MTP"),
        Field("host", "Host", "text", group="Servidor"),
        Field("port", "Puerto", "number", group="Servidor"),
        Field("alias", "Alias", "text", group="Servidor"),
        Field("multiline", "Multilínea (-mli)", "toggle", group="Avanzado"),
        Field("color", "Color", "choice", ["auto", "on", "off"], "Avanzado"),
        Field("extra", "Args extra", "text", group="Avanzado"),
    ]


def build_space_fields() -> list[Field]:
    return [
        Field("__preset__", "Perfil", "choice", [], "Perfil"),
        Field("python", "Python / venv", "text", group="Space"),
        Field("space_app", "Fichero app", "text", group="Space"),
        Field("host", "Host Gradio", "text", group="Space"),
        Field("port", "Puerto", "number", group="Space"),
        Field("space_env", "Variables entorno", "text", group="Space"),
        Field("extra", "Args extra", "text", group="Space"),
    ]


# ---------------------------------------------------------------------------
# Lógica de estado y comandos
# ---------------------------------------------------------------------------

class App:
    def __init__(
        self,
        base: Path,
        db_path: Path | None = None,
        service_name: str = DEFAULT_SERVICE,
        stop_service: bool = True,
    ):
        self.base = base.resolve()
        self.db_path = (db_path or self.base / "modelos.json").resolve()
        self.service_name = service_name
        self.stop_service = stop_service
        self.service_active = self._service_is_active()
        self.bin_dir = self.base / "llama.cpp" / "build" / "bin"
        self.cli_bin = self.bin_dir / "llama-cli"
        self.server_bin = self.bin_dir / "llama-server"
        self.models, self.mmproj_names = discover_models(self.base)
        self.spaces = discover_spaces(self.base)
        self.models.extend(self.spaces)
        self.base_fields = build_fields(self.mmproj_names)
        self.space_fields = build_space_fields()
        self.all_fields = self.base_fields + self.space_fields
        self.default_python = find_default_python(self.base)
        self.toggleable_keys = list(dict.fromkeys(
            f.key for f in self.all_fields if f.key not in ("__preset__", "mode")
        ))
        self.msg = ""
        self._db_needs_save = False
        self.db = self._load_db()
        self._ensure_entries()

        self.index = 0
        last = self.db.get("last_model")
        if last:
            for i, m in enumerate(self.models):
                if m.name == last:
                    self.index = i
                    break
        self.field_index = 0
        self.pane = "models"
        self.model_offset = 0
        self.option_offset = 0
        self.stdscr: Any = None
        self.active_log: LogSession | None = None
        self.last_log: LogSession | None = None

    # -- base de datos JSON -------------------------------------------------

    @staticmethod
    def _empty_db() -> dict[str, Any]:
        return {"version": DB_VERSION, "last_model": None, "models": {}}

    def _valid_config_keys(self) -> set[str]:
        keys = {f.key for f in self.all_fields if not f.key.startswith("__")}
        keys.add("__enabled__")
        return keys

    def visible_fields(self) -> list[Field]:
        return self.space_fields if self.model.kind == "space" else self.base_fields

    def fresh_config(self, model: ModelInfo) -> dict[str, Any]:
        cfg = base_config(model, self.mmproj_names)
        cfg["__enabled__"] = list(self.toggleable_keys)
        cfg["python"] = self.default_python
        if model.kind == "space":
            cfg.update({"host": "0.0.0.0", "port": "7860", "space_app": "app.py"})
        return cfg

    def param_enabled(self, cfg: dict[str, Any], key: str) -> bool:
        return key in cfg.get("__enabled__", self.toggleable_keys)

    def _service_is_active(self) -> bool:
        if not self.stop_service:
            return False
        try:
            return subprocess.run(
                ["systemctl", "is-active", "--quiet", self.service_name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            ).returncode == 0
        except OSError:
            return False

    def ensure_service_stopped(self, restore_tui: bool = True) -> bool:
        """Parada del servicio systemd para no tener dos modelos a la vez."""
        if not self.stop_service or not self._service_is_active():
            return True
        if restore_tui:
            self.deinit()
        print(f"Parando {self.service_name} antes de lanzar el modelo...", flush=True)
        cmd = ["systemctl", "stop", self.service_name]
        if shutil.which("sudo"):
            cmd.insert(0, "sudo")
        rc = subprocess.call(cmd)
        still_active = self._service_is_active()
        self.service_active = still_active
        ok = rc == 0 and not still_active
        print(f"systemctl stop -> {'OK' if ok else 'FALLÓ'}")
        if restore_tui:
            try:
                input("Pulsa Enter para continuar...")
            except (EOFError, KeyboardInterrupt):
                pass
            self.init_curses()
        return ok

    def _migrate_legacy(self) -> dict[str, Any]:
        """Importa el antiguo state.json (solo overrides) al formato con perfiles."""
        try:
            old = json.loads(LEGACY_STATE_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return self._empty_db()
        if not isinstance(old, dict):
            return self._empty_db()
        db = self._empty_db()
        db["last_model"] = old.get("last_model")
        for name, overrides in (old.get("per_model") or {}).items():
            model = next((m for m in self.models if m.name == name), None)
            if model is None or not isinstance(overrides, dict):
                continue
            cfg = self.fresh_config(model)
            cfg.update({k: v for k, v in overrides.items() if k in self._valid_config_keys()})
            db["models"][name] = {
                "active": DEFAULT_PRESET,
                "presets": {DEFAULT_PRESET: cfg},
            }
        return db

    def _load_db(self) -> dict[str, Any]:
        data: Any = None
        if self.db_path.is_file():
            try:
                data = json.loads(self.db_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                self.msg = f"No se pudo leer {self.db_path.name}: {exc}"
        if data is None and LEGACY_STATE_PATH.is_file():
            data = self._migrate_legacy()
            self.msg = f"Migrado el estado anterior a {self.db_path.name}"
        if not isinstance(data, dict):
            data = self._empty_db()
        if data.get("version") != DB_VERSION:
            self._db_needs_save = True
        data["version"] = DB_VERSION
        data.setdefault("last_model", None)
        if not isinstance(data.get("models"), dict):
            data["models"] = {}
        return data

    def _save_db(self) -> None:
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.db_path.with_name(self.db_path.name + ".tmp")
            tmp.write_text(
                json.dumps(self.db, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            tmp.replace(self.db_path)
        except OSError as exc:
            self.msg = f"No se pudo guardar {self.db_path.name}: {exc}"

    def _ensure_entries(self) -> None:
        """Garantiza un perfil 'default' completo para cada modelo detectado."""
        changed = False
        names = {m.name for m in self.models}
        for name in list(self.db["models"]):
            if name not in names:
                del self.db["models"][name]
                changed = True
        for model in self.models:
            fresh = self.fresh_config(model)
            valid = self._valid_config_keys()
            entry = self.db["models"].get(model.name)
            if not isinstance(entry, dict):
                entry = {}
            presets = entry.get("presets")
            if not isinstance(presets, dict) or not presets:
                presets = {DEFAULT_PRESET: fresh}
                changed = True
            for pname, preset in list(presets.items()):
                if not isinstance(preset, dict):
                    preset = {}
                merged = dict(fresh)
                merged.update({k: v for k, v in preset.items() if k in valid})
                enabled = merged.get("__enabled__")
                if isinstance(enabled, list):
                    merged["__enabled__"] = list(
                        dict.fromkeys(k for k in enabled if k in valid)
                    )
                if merged != preset:
                    presets[pname] = merged
                    changed = True
            active = entry.get("active", DEFAULT_PRESET)
            if active not in presets:
                active = DEFAULT_PRESET if DEFAULT_PRESET in presets else next(iter(presets))
                changed = True
            self.db["models"][model.name] = {"active": active, "presets": presets}
        if changed or self._db_needs_save or not self.db_path.is_file():
            self._save_db()

    @property
    def model(self) -> ModelInfo:
        return self.models[self.index]

    def preset_names(self, model: ModelInfo) -> list[str]:
        entry = self.db["models"].get(model.name, {})
        presets = entry.get("presets", {})
        return list(presets.keys()) or [DEFAULT_PRESET]

    def active_preset(self, model: ModelInfo) -> str:
        entry = self.db["models"].get(model.name, {})
        name = entry.get("active", DEFAULT_PRESET)
        names = self.preset_names(model)
        return name if name in names else names[0]

    def config_for(self, model: ModelInfo) -> dict[str, Any]:
        entry = self.db["models"].get(model.name, {})
        presets = entry.get("presets", {})
        preset = presets.get(self.active_preset(model), {})
        cfg = self.fresh_config(model)
        cfg.update({k: v for k, v in preset.items() if k in self._valid_config_keys()})
        return cfg

    def save_value(self, model: ModelInfo, key: str, value: Any) -> None:
        entry = self.db["models"].setdefault(model.name, {})
        presets = entry.setdefault("presets", {})
        name = self.active_preset(model)
        preset = presets.setdefault(name, self.fresh_config(model))
        preset[key] = value
        self.db["last_model"] = model.name
        self._save_db()

    def set_active_preset(self, name: str, model: ModelInfo | None = None) -> None:
        model = model or self.model
        entry = self.db["models"].get(model.name, {})
        if name not in entry.get("presets", {}):
            self.msg = f"No existe el perfil '{name}'"
            return
        entry["active"] = name
        self.db["last_model"] = model.name
        self._save_db()
        self.msg = ""

    def new_preset(self) -> None:
        name = self.prompt("Nombre del nuevo perfil", "").strip()
        if not name:
            return
        if name == DEFAULT_PRESET or name in self.preset_names(self.model):
            self.msg = f"El perfil '{name}' ya existe"
            return
        entry = self.db["models"].setdefault(self.model.name, {})
        presets = entry.setdefault("presets", {})
        presets[name] = self.config_for(self.model)
        self.set_active_preset(name)
        self.msg = f"Perfil '{name}' creado como copia del activo"

    def delete_preset(self) -> None:
        names = self.preset_names(self.model)
        if len(names) <= 1:
            self.reset_preset()
            self.msg = "Es el único perfil: se restablecieron sus valores"
            return
        active = self.active_preset(self.model)
        entry = self.db["models"][self.model.name]
        del entry["presets"][active]
        entry["active"] = next(iter(entry["presets"]))
        self.db["last_model"] = self.model.name
        self._save_db()
        self.msg = f"Perfil '{active}' borrado"

    def reset_preset(self) -> None:
        entry = self.db["models"].setdefault(self.model.name, {})
        presets = entry.setdefault("presets", {})
        presets[self.active_preset(self.model)] = self.fresh_config(self.model)
        self.db["last_model"] = self.model.name
        self._save_db()
        self.msg = f"Perfil '{self.active_preset(self.model)}' restablecido"

    # -- comandos -----------------------------------------------------------

    def resolve_mmproj(self, cfg: dict[str, Any]) -> Path | None:
        choice = str(cfg.get("mmproj", "off"))
        if choice in ("off", ""):
            return None
        if choice == "auto":
            guess = "mmproj-BF16-mtp.gguf" if self.model.mtp else "mmproj-BF16.gguf"
            if guess not in self.mmproj_names:
                return None
            choice = guess
        path = self.base / "models" / choice
        return path if path.is_file() else None

    def build_command(self, model: ModelInfo, cfg: dict[str, Any]) -> list[str]:
        if model.kind == "space":
            return self.build_space_command(model, cfg)
        if not self.cli_bin.is_file() and not self.server_bin.is_file():
            raise ValueError(f"No se encontraron binarios en {self.bin_dir}")

        mode = str(cfg.get("mode", "cli"))
        if mode not in ("cli", "server"):
            raise ValueError(f"Modo desconocido: {mode}")
        binary = self.cli_bin if mode == "cli" else self.server_bin
        if not binary.is_file():
            raise ValueError(f"No existe el binario {binary}")

        def value(key: str) -> str:
            return str(cfg.get(key, "")).strip()

        def on(key: str) -> bool:
            return self.param_enabled(cfg, key)

        args = [str(binary), "-m", str(model.path)]
        if on("jinja"):
            args += ["--jinja"]
        if mode == "cli":
            if on("conversation"):
                args += ["-cnv"]
            if on("color") and value("color") != "off":
                args += ["--color", value("color") or "auto"]

        mmproj = self.resolve_mmproj(cfg) if on("mmproj") else None
        if mmproj is not None:
            args += ["-mm", str(mmproj)]
            if on("image_min") and value("image_min") and value("image_min") != "0":
                args += ["--image-min-tokens", value("image_min")]

        if on("ngl") and value("ngl"):
            args += ["-ngl", value("ngl")]
        if on("cpu_moe") and cfg.get("cpu_moe"):
            args += ["-cmoe"]
        if on("split"):
            args += ["-sm", value("split") or "layer"]
        if on("main_gpu"):
            args += ["-mg", value("main_gpu") or "0"]
        if on("threads"):
            args += ["-t", value("threads") or "7"]
        if on("threads_batch"):
            args += ["-tb", value("threads_batch") or "7"]
        if on("batch"):
            args += ["-b", value("batch") or "512"]
        if on("ubatch"):
            args += ["-ub", value("ubatch") or "512"]
        if on("parallel"):
            args += ["-np", value("parallel") or "1"]

        sampling = [
            ("temp", "--temp", "0.6"),
            ("top_p", "--top-p", "0.95"),
            ("top_k", "--top-k", "20"),
            ("min_p", "--min-p", "0.0"),
            ("presence", "--presence-penalty", "0.0"),
            ("repeat", "--repeat-penalty", "1.0"),
            ("reasoning", "--reasoning", "off"),
        ]
        for key, flag, default in sampling:
            if on(key):
                args += [flag, value(key) or default]

        if on("flash"):
            flash = value("flash") or "on"
            if flash != "auto":
                args += ["--flash-attn", flash]
        if on("ctx"):
            args += ["-c", value("ctx") or "131072"]
        if on("cache_k"):
            args += ["-ctk", value("cache_k") or "q8_0"]
        if on("cache_v"):
            args += ["-ctv", value("cache_v") or "q8_0"]
        if on("no_mmap") and cfg.get("no_mmap"):
            args += ["--no-mmap"]
        if on("mlock") and cfg.get("mlock"):
            args += ["--mlock"]
        if on("rope"):
            rope = value("rope") or "none"
            if rope != "none":
                args += ["--rope-scaling", rope]
        if on("spec"):
            spec = value("spec") or "none"
            if spec != "none":
                args += ["--spec-type", spec]
                if on("draft_n"):
                    args += ["--spec-draft-n-max", value("draft_n") or "3"]

        if mode == "cli":
            if on("multiline") and cfg.get("multiline"):
                args += ["-mli"]
        else:
            if on("host"):
                args += ["--host", value("host") or "0.0.0.0"]
            if on("port"):
                args += ["--port", value("port") or "11434"]
            if on("alias"):
                args += ["--alias", value("alias") or alias_for(model.name)]

        if on("extra"):
            extra = value("extra")
            if extra:
                try:
                    args += shlex.split(extra)
                except ValueError as exc:
                    raise ValueError(f"Args extra inválidos: {exc}") from exc
        return args

    def build_space_command(self, model: ModelInfo, cfg: dict[str, Any]) -> list[str]:
        python = str(cfg.get("python") or self.default_python).strip()
        if python != "python3" and not Path(python).is_file():
            raise ValueError(f"No existe el intérprete: {python}")
        app_file = (model.path.parent / str(cfg.get("space_app") or "app.py")).resolve()
        if not app_file.is_file():
            raise ValueError(f"No existe el fichero: {app_file}")
        check = subprocess.run(
            [python, "-c", "import spaces, gradio, diffusers"],
            capture_output=True,
            text=True,
            check=False,
        )
        if check.returncode != 0:
            detail = (check.stderr or check.stdout).strip().splitlines()
            last = detail[-1] if detail else "dependencias no disponibles"
            raise ValueError(f"Faltan dependencias del Space: {last} (pulsa i para instalarlas)")
        args = [python, str(app_file)]
        extra = str(cfg.get("extra") or "").strip()
        if self.param_enabled(cfg, "extra") and extra:
            try:
                args += shlex.split(extra)
            except ValueError as exc:
                raise ValueError(f"Args extra inválidos: {exc}") from exc
        return args

    def build_env(self, cfg: dict[str, Any], model: ModelInfo | None = None) -> dict[str, str] | None:
        model = model or self.model
        if model.kind != "space":
            return None
        env = os.environ.copy()
        if self.param_enabled(cfg, "host"):
            env["GRADIO_SERVER_NAME"] = str(cfg.get("host") or "0.0.0.0")
        if self.param_enabled(cfg, "port"):
            env["GRADIO_SERVER_PORT"] = str(cfg.get("port") or "7860")
        raw_env = str(cfg.get("space_env") or "").strip()
        if self.param_enabled(cfg, "space_env") and raw_env:
            try:
                pairs = shlex.split(raw_env)
            except ValueError as exc:
                raise ValueError(f"Variables de entorno inválidas: {exc}") from exc
            for pair in pairs:
                if "=" not in pair:
                    raise ValueError(f"Variable de entorno inválida (usa KEY=VAL): {pair}")
                key, val = pair.split("=", 1)
                env[key] = val
        return env

    @staticmethod
    def command_str(args: list[str], env: dict[str, str] | None = None) -> str:
        parts: list[str] = []
        if env:
            for key in ("GRADIO_SERVER_NAME", "GRADIO_SERVER_PORT"):
                if key in env:
                    parts.append(f"{key}={shlex.quote(env[key])}")
        parts.append(shlex.join(args))
        return " ".join(parts)

    def install_space_deps(self) -> None:
        if self.model.kind != "space":
            self.msg = "Selecciona un Space para instalar sus dependencias"
            return
        python = str(self.config_for(self.model).get("python") or self.default_python)
        req = self.model.path.parent / "requirements.txt"
        if not req.is_file():
            self.msg = f"No hay requirements.txt en {self.model.path.parent.name}"
            return
        cmd = [python, "-m", "pip", "install", "-r", str(req), "gradio", "spaces", "requests"]
        self.deinit()
        print("Instalando dependencias del Space:\n" + shlex.join(cmd) + "\n", flush=True)
        rc = subprocess.call(cmd)
        print(f"\npip terminó con código {rc}")
        try:
            input("Pulsa Enter para volver al menú...")
        except (EOFError, KeyboardInterrupt):
            pass
        self.init_curses()

    # -- visor de log -------------------------------------------------------

    @staticmethod
    def _pid_alive(pid: int | None) -> bool:
        if not pid:
            return False
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
            if state in ("Z", "X"):
                return False
            os.kill(pid, 0)
            return True
        except (OSError, IndexError):
            return False

    @staticmethod
    def _signal_pid_group(pid: int, sig: int) -> None:
        try:
            os.killpg(os.getpgid(pid), sig)
        except (ProcessLookupError, PermissionError, OSError):
            pass

    @staticmethod
    def _session_pid(session: LogSession) -> int | None:
        if session.proc is not None:
            return session.proc.pid
        return session.external_pid

    def _session_alive(self, session: LogSession) -> bool:
        if session.proc is not None:
            return session.proc.poll() is None
        return self._pid_alive(session.external_pid)

    def _terminate_log_process(self, session: LogSession) -> None:
        if not self._session_alive(session):
            return
        pid = self._session_pid(session)
        if pid:
            self._signal_pid_group(pid, signal.SIGINT)
        session.kill_at = time.monotonic() + 2.0

    def _kill_log_process(self, session: LogSession) -> None:
        if self._session_alive(session):
            pid = self._session_pid(session)
            if pid:
                self._signal_pid_group(pid, signal.SIGKILL)
        session.kill_at = None

    def _refresh_active_log(self) -> None:
        """Deja de considerar activo un proceso que ya ha muerto."""
        session = self.active_log
        if session is None:
            return
        if not self._session_alive(session):
            if session.rc is None:
                session.rc = session.proc.returncode if session.proc is not None else 0
            session.kill_at = None
            self.last_log = session
            self.active_log = None

    def _active_child_alive(self) -> bool:
        self._refresh_active_log()
        session = self.active_log
        return bool(session and self._session_alive(session))

    def _detect_external_session(self) -> LogSession | None:
        """Adopta un llama-server/Space huérfano de una TUI anterior."""
        server = str(self.base / "llama.cpp" / "build" / "bin" / "llama-server")
        cli = str(self.base / "llama.cpp" / "build" / "bin" / "llama-cli")
        space_root = str(self.base / "spaces")
        candidates: list[tuple[float, int, str, list[str]]] = []

        for entry in os.scandir("/proc"):
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            try:
                raw = Path(f"/proc/{pid}/cmdline").read_bytes()
            except OSError:
                continue
            argv = [a.decode("utf-8", "replace") for a in raw.split(b"\0") if a]
            if not argv or not self._pid_alive(pid):
                continue
            joined = " ".join(argv)
            label = ""
            llama_bin = next((a for a in argv if a in (server, cli)), None)
            if llama_bin:
                for i, arg in enumerate(argv[:-1]):
                    if arg == "-m":
                        label = Path(argv[i + 1]).name
                        break
                label = f"{label or 'llama.cpp'} (externo)"
            elif "app_lowvram.py" in joined and space_root in joined:
                label = "qwen-image-21-uncensored (externo)"
            if not label:
                continue
            try:
                started = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])
            except (OSError, ValueError, IndexError):
                started = 0
            candidates.append((started, pid, label, argv))

        if not candidates:
            return None
        _, pid, label, argv = max(candidates)
        session = LogSession(label=label, args=argv, external_pid=pid)
        session.lines.extend([
            f"Proceso externo detectado: PID {pid}.",
            "Esta TUI no puede recuperar el log de la sesión anterior.",
            "Muestra el estado real y permite terminarlo con Ctrl+C.",
            "Comando: " + " ".join(argv),
        ])
        return session

    def _adopt_external_process(self) -> None:
        if self.active_log is not None:
            return
        session = self._detect_external_session()
        if session is not None:
            self.active_log = session
            self.last_log = session

    def _confirm_stop_active(self) -> bool:
        """Evita lanzar dos modelos a la vez desde la TUI."""
        self._adopt_external_process()
        self._refresh_active_log()
        session = self.active_log
        if session is None or not self._session_alive(session):
            return True
        if not self.confirm(f"Proceso activo: {session.label} ¿terminarlo?"):
            return False
        self._terminate_log_process(session)
        if session.proc is not None:
            try:
                session.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass
        else:
            deadline = time.monotonic() + 3
            while self._session_alive(session) and time.monotonic() < deadline:
                time.sleep(0.1)
        if self._session_alive(session):
            self._kill_log_process(session)
            if session.proc is not None:
                try:
                    session.proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
            else:
                deadline = time.monotonic() + 2
                while self._session_alive(session) and time.monotonic() < deadline:
                    time.sleep(0.1)
        self._refresh_active_log()
        return True

    def _start_log_process(self, model: ModelInfo, args: list[str], env: dict[str, str] | None) -> LogSession:
        cwd = str(model.path.parent) if model.kind == "space" else str(self.base)
        proc = subprocess.Popen(
            args,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True,
            errors="replace",
            bufsize=1,
            start_new_session=True,
        )
        session = LogSession(label=model.name, args=list(args), proc=proc)

        def read_output() -> None:
            stdout = proc.stdout
            if stdout is None:
                return
            try:
                for chunk in stdout:
                    for raw in chunk.replace("\r", "\n").split("\n"):
                        line = raw.rstrip()
                        if not line:
                            continue
                        with session.lock:
                            session.lines.append(line)
            finally:
                try:
                    stdout.close()
                except OSError:
                    pass

        session.reader = threading.Thread(
            target=read_output, daemon=True, name=f"log-{model.name}"
        )
        session.reader.start()
        return session

    def _render_log_view(self, std: Any, session: LogSession, state: str) -> None:
        h, w = std.getmaxyx()
        std.erase()
        if h < 10 or w < 40:
            self.put(
                std, 1, 1,
                "Terminal demasiado pequeña para el visor (mínimo 40x10).",
                self.color(5),
            )
            std.refresh()
            return

        pid = self._session_pid(session) or "-"
        if session.external_pid:
            pid = f"{pid} (externo)"
        follow = "SIGUIENDO" if session.follow else "PAUSADO"
        self.put(
            std, 0, 1,
            f" AX.IA · LOG · {session.label} · PID {pid} · {state} · {follow} ",
            self.color(2, curses.A_BOLD),
        )
        try:
            std.hline(1, 0, curses.ACS_HLINE, w)
        except curses.error:
            pass

        body_h = h - 4
        with session.lock:
            lines = list(session.lines)
        max_scroll = max(0, len(lines) - body_h)
        session.scroll = min(max(0, session.scroll), max_scroll)
        start = session.scroll
        if not lines:
            self.put(std, 2, 1, "(sin salida todavía...)", self.color(1))
        for i, line in enumerate(lines[start:start + body_h]):
            self.put(std, 2 + i, 1, line)

        end = min(start + body_h, len(lines))
        status = (
            f"LÍNEAS {len(lines)} · visible {start + 1}-{end} · "
            f"buffer máx. {LOG_MAX_LINES}"
        )
        self.put(std, h - 2, 1, status, self.color(3))
        if state == "ACTIVO":
            ribbon = (
                "↑↓=línea  PgUp/PgDn=página  Inicio/Fin  f=seguir  "
                "Ctrl+C=terminar  q=volver (deja el proceso activo)"
            )
        else:
            ribbon = (
                "↑↓=línea  PgUp/PgDn=página  Inicio/Fin  f=seguir  "
                "Enter/q=volver  Ctrl+C=ya no aplica"
            )
        self.put(std, h - 1, 0, ribbon, self.color(2))
        std.noutrefresh()
        curses.doupdate()

    def _log_viewer(self, session: LogSession) -> int:
        std = self.stdscr
        if std is None:
            return session.rc or 0
        std.clear()
        std.timeout(LOG_TICK_MS)
        std.keypad(True)
        try:
            curses.curs_set(0)
        except curses.error:
            pass
        try:
            while True:
                h, w = std.getmaxyx()
                proc = session.proc
                alive = self._session_alive(session)
                if not alive and session.rc is None:
                    rc = proc.returncode if proc is not None else 0
                    if session.reader is not None:
                        session.reader.join(timeout=0.2)
                    with session.lock:
                        session.rc = rc
                        session.lines.append(f"[proceso terminado con código {rc}]")
                if session.kill_at is not None and time.monotonic() >= session.kill_at and alive:
                    self._kill_log_process(session)

                if alive:
                    state = "ACTIVO"
                else:
                    state = f"TERMINADO ({session.rc})"

                body_h = max(1, h - 4)
                with session.lock:
                    n_lines = len(session.lines)
                if session.follow:
                    session.scroll = max(0, n_lines - body_h)
                else:
                    session.scroll = min(max(0, session.scroll), max(0, n_lines - body_h))

                self._render_log_view(std, session, state)
                key = std.getch()
                if key == curses.KEY_RESIZE:
                    curses.update_lines_cols()
                    continue
                if key == -1:
                    continue
                if key == 3:  # Ctrl+C
                    self._terminate_log_process(session)
                    continue
                if key in (ord("q"), 27):
                    if not alive and session.rc is None:
                        session.rc = proc.returncode if proc is not None else 0
                    return session.rc or 0
                if key in (10, 13, curses.KEY_ENTER) and state.startswith("TERMINADO"):
                    return session.rc or 0
                if key == ord("f"):
                    session.follow = not session.follow
                    if session.follow:
                        session.scroll = max(0, n_lines - body_h)
                    continue

                if key == curses.KEY_UP:
                    session.scroll = max(0, session.scroll - 1)
                    session.follow = False
                elif key == curses.KEY_DOWN:
                    session.scroll = min(max(0, n_lines - 1), session.scroll + 1)
                    session.follow = False
                elif key == curses.KEY_PPAGE:
                    session.scroll = max(0, session.scroll - body_h)
                    session.follow = False
                elif key == curses.KEY_NPAGE:
                    session.scroll = min(max(0, n_lines - body_h), session.scroll + body_h)
                    session.follow = False
                elif key == curses.KEY_HOME:
                    session.scroll = 0
                    session.follow = False
                elif key == curses.KEY_END:
                    session.scroll = max(0, n_lines - body_h)
                    session.follow = True
        finally:
            std.timeout(-1)
            std.clear()
            std.refresh()

    def show_active_log(self) -> None:
        self._refresh_active_log()
        session = self.active_log or self.last_log
        if session is None:
            self.msg = "Todavía no hay ningún log disponible"
            return
        was_active = self._active_child_alive()
        rc = self._log_viewer(session)
        self._refresh_active_log()
        if was_active and self._active_child_alive():
            self.msg = f"{session.label}: proceso activo; pulsa v para volver al log"
        else:
            self.msg = f"{session.label}: log cerrado (código {rc})"

    def run_command(self, model: ModelInfo, args: list[str], restore_tui: bool = True, env: dict[str, str] | None = None) -> int:
        if restore_tui and not self._confirm_stop_active():
            self.msg = "Lanzamiento cancelado: ya hay un proceso activo"
            return 130
        if not self.ensure_service_stopped(restore_tui=restore_tui):
            error = "No se pudo parar el servicio; no se lanza el modelo."
            if restore_tui:
                self.msg = error
            else:
                print(error, file=sys.stderr)
            return 1

        if not restore_tui:
            print("\n" + self.command_str(args, env) + "\n", flush=True)
            rc = 0
            try:
                cwd = str(model.path.parent) if model.kind == "space" else str(self.base)
                rc = subprocess.call(args, cwd=cwd, env=env)
            except KeyboardInterrupt:
                rc = 130
                print("\nInterrumpido.")
            except OSError as exc:
                rc = 1
                print(f"Error al lanzar: {exc}")
            print(f"\n[proceso terminado con código {rc}]")
            return rc

        try:
            session = self._start_log_process(model, args, env)
        except (OSError, ValueError) as exc:
            self.msg = f"Error al lanzar: {exc}"
            return 1
        self.active_log = session
        self.last_log = session
        rc = self._log_viewer(session)
        still_alive = self._active_child_alive()
        self._refresh_active_log()
        if still_alive:
            self.msg = f"{model.name}: proceso activo; pulsa v para volver al log"
        else:
            self.msg = f"{model.name}: proceso terminado (código {rc})"
        return rc

    # -- curses -------------------------------------------------------------

    def init_curses(self) -> None:
        self.stdscr = curses.initscr()
        curses.noecho()
        # raw() entrega Ctrl+C como código 3 al visor; con cbreak() el
        # terminal lo consume como señal y la TUI no puede parar al hijo.
        curses.raw()
        curses.curs_set(0)
        self.stdscr.keypad(True)
        curses.update_lines_cols()
        if curses.has_colors():
            curses.start_color()
            curses.use_default_colors()
            curses.init_pair(1, curses.COLOR_CYAN, -1)
            curses.init_pair(2, curses.COLOR_WHITE, curses.COLOR_BLUE)
            curses.init_pair(3, curses.COLOR_YELLOW, -1)
            curses.init_pair(4, curses.COLOR_GREEN, -1)
            curses.init_pair(5, curses.COLOR_RED, -1)

    def deinit(self) -> None:
        if self.stdscr is not None:
            try:
                curses.noraw()
                self.stdscr.keypad(False)
                curses.echo()
                curses.endwin()
            except curses.error:
                pass
            self.stdscr = None

    @staticmethod
    def put(win: Any, y: int, x: int, text: str, attr: int = 0) -> None:
        try:
            max_y, max_x = win.getmaxyx()
            if y < 0 or y >= max_y or x < 0 or x >= max_x:
                return
            text = str(text).replace("\t", "    ")
            win.addnstr(y, x, text, max(0, max_x - x - 1), attr)
        except curses.error:
            pass

    @staticmethod
    def color(idx: int, extra: int = 0) -> int:
        return curses.color_pair(idx) | extra if curses.has_colors() else extra

    def rows(self) -> list[tuple[str, Any]]:
        rows: list[tuple[str, Any]] = []
        last_group = None
        for field in self.visible_fields():
            if field.group != last_group:
                rows.append(("group", field.group))
                last_group = field.group
            rows.append(("field", field))
        return rows

    def render(self) -> None:
        std = self.stdscr
        if std is None:
            return
        std.erase()
        h, w = std.getmaxyx()
        if h < 16 or w < 70:
            self.put(std, 1, 1, "Terminal demasiado pequeña (mínimo 70x16).", self.color(5))
            std.refresh()
            return

        cfg = self.config_for(self.model)
        self.field_index = min(self.field_index, len(self.visible_fields()) - 1)
        env = self.build_env(cfg)
        cmd = self.command_str(self.build_command(self.model, cfg), env) if self.models else ""

        n_models = sum(1 for m in self.models if m.kind == "model")
        self.put(std, 0, 1, " AX.IA  ·  llama.cpp TUI ", self.color(2, curses.A_BOLD))
        self.put(std, 0, 30, f"modelos: {n_models}  spaces: {len(self.spaces)}", self.color(1))
        service_state = "activo" if self.service_active else ("parado" if self.stop_service else "no gestionado")
        self.put(std, 0, 55, f"servicio: {service_state}", self.color(5 if self.service_active else 4))
        kind_label = "SPACE" if self.model.kind == "space" else cfg["mode"]
        self.put(
            std, 1, 1,
            f"Seleccionado: {self.model.name}  [{kind_label}/{self.active_preset(self.model)}]"
            f"  {self.model.size_str}" + ("  [MTP]" if self.model.mtp else ""),
            self.color(1),
        )

        top = 3
        # Reserva tres líneas abajo: mensaje, ayuda y comando. Así un error
        # nunca tapa la tecla v para volver al log.
        body_h = h - top - 3
        left_w = min(48, max(30, w // 3))
        right_x = left_w + 1
        right_w = w - right_x

        # --- panel de modelos ---
        ml = curses.newwin(body_h, left_w, top, 0)
        try:
            ml.box()
        except curses.error:
            pass
        self.put(
            ml, 0, 2, " Modelos / Spaces [M=MTP S=Space] ",
            self.color(2, curses.A_BOLD) if self.pane == "models" else self.color(1),
        )
        visible = max(1, body_h - 2)
        if self.index < self.model_offset:
            self.model_offset = self.index
        elif self.index >= self.model_offset + visible:
            self.model_offset = self.index - visible + 1
        for row in range(visible):
            i = self.model_offset + row
            if i >= len(self.models):
                break
            m = self.models[i]
            sel = ">" if i == self.index and self.pane == "models" else " "
            mark = "S" if m.kind == "space" else ("M" if m.mtp else " ")
            label = f"{sel}{mark} {m.name}"
            attr = self.color(2) if i == self.index else curses.A_NORMAL
            size = m.size_str
            size_x = max(1, left_w - len(size) - 2)
            label_limit = max(1, size_x - 3)
            if len(label) > label_limit:
                label = label[: label_limit - 1] + "…"
            self.put(ml, row + 1, 1, label, attr)
            self.put(ml, row + 1, size_x, size, self.color(1))

        # --- panel de opciones ---
        op = curses.newwin(body_h, right_w, top, right_x)
        try:
            op.box()
        except curses.error:
            pass
        self.put(
            op, 0, 2, " Opciones ",
            self.color(2, curses.A_BOLD) if self.pane == "options" else self.color(1),
        )
        rows = self.rows()
        field_rows = [i for i, r in enumerate(rows) if r[0] == "field"]
        current_row = field_rows[self.field_index] if field_rows else 0
        if self.pane == "options":
            if current_row < self.option_offset:
                self.option_offset = current_row
            elif current_row >= self.option_offset + visible:
                self.option_offset = current_row - visible + 1
        for row in range(visible):
            idx = self.option_offset + row
            if idx >= len(rows):
                break
            kind, item = rows[idx]
            if kind == "group":
                self.put(op, row + 1, 1, f"── {item} ", self.color(4, curses.A_BOLD))
                continue
            field: Field = item
            val = cfg.get(field.key)
            if field.key == "__preset__":
                shown = self.active_preset(self.model)
                mark = "   "
                on = True
            else:
                on = self.param_enabled(cfg, field.key)
                mark = "[x]" if on else "[ ]"
                if field.kind == "toggle":
                    shown = "sí" if val else "no"
                else:
                    shown = str(val)
            label = f"{mark} {field.label:<20} {shown}"
            if idx == current_row and self.pane == "options":
                attr = self.color(2, curses.A_BOLD)
            elif not on:
                attr = getattr(curses, "A_DIM", 0)
            else:
                attr = curses.A_NORMAL
            self.put(op, row + 1, 1, label, attr)
            if idx == current_row and self.pane == "options":
                self.put(op, row + 1, 5, field.label, self.color(2, curses.A_BOLD))

        if self.active_log is not None or self.last_log is not None:
            log_key = "v=VOLVER AL LOG" if self._active_child_alive() else "v=VER ÚLTIMO LOG"
            help_line = (
                f"{log_key}  ↑↓=mover  Tab=panel  Enter=lanza  "
                "e=on/off  p=ver  ?=ayuda  q=salir"
            )
        else:
            help_line = (
                "v=log  ↑↓=mover  Tab=panel  Enter=lanza  "
                "Espacio=cambia  e=on/off  p=ver  ?=ayuda  q=salir"
            )
        if self.msg:
            self.put(std, h - 3, 1, self.msg, self.color(5))
        self.put(std, h - 2, 1, help_line, self.color(1))
        self.put(std, h - 1, 1, "CMD: " + (cmd or "(sin modelos)"), self.color(3))
        std.noutrefresh()
        ml.noutrefresh()
        op.noutrefresh()
        curses.doupdate()

    # -- modales ------------------------------------------------------------

    def confirm(self, label: str) -> bool:
        """Pregunta de sí/no de una sola tecla: s=aceptar, cualquier otra=cancelar."""
        std = self.stdscr
        if std is None:
            return False
        h, w = std.getmaxyx()
        width = min(w - 2, max(60, len(label) + 24))
        win = curses.newwin(3, width, max(0, h - 5), 1)
        try:
            win.box()
        except curses.error:
            pass
        self.put(win, 1, 1, f" {label} (s=terminar / otra tecla=cancelar)", self.color(3))
        win.refresh()
        try:
            while True:
                key = win.getch()
                if key == curses.KEY_RESIZE:
                    continue
                break
        finally:
            win.erase()
            win.refresh()
        return key in (ord("s"), ord("S"), ord("y"), ord("Y"))

    def prompt(self, label: str, default: str) -> str:
        std = self.stdscr
        if std is None:
            return default
        h, w = std.getmaxyx()
        width = min(w - 2, 100)
        win = curses.newwin(3, width, max(0, h - 5), 1)
        try:
            win.box()
        except curses.error:
            pass
        prefix = f" {label}: "
        self.put(win, 1, 1, prefix, self.color(3))
        curses.curs_set(1)
        curses.echo()
        try:
            raw = win.getstr(1, 1 + len(prefix), max(1, width - len(prefix) - 3))
        finally:
            curses.noecho()
            curses.curs_set(0)
        text = raw.decode("utf-8", "replace").strip() if raw else ""
        return text or default

    def modal(self, title: str, lines: list[str]) -> None:
        std = self.stdscr
        if std is None:
            return
        h, w = std.getmaxyx()
        width = min(w - 4, 110)
        height = min(h - 4, len(lines) + 4)
        win = curses.newwin(height, width, max(0, (h - height) // 2), max(0, (w - width) // 2))
        try:
            win.box()
        except curses.error:
            pass
        self.put(win, 0, 2, f" {title} ", self.color(2, curses.A_BOLD))
        for i, line in enumerate(lines[: height - 2]):
            self.put(win, i + 1, 2, line)
        self.put(win, height - 1, 2, " Pulsa cualquier tecla para cerrar ", self.color(1))
        win.refresh()
        win.getch()

    def show_help(self) -> None:
        self.modal("Ayuda", [
            "Modelos detectados automáticamente en models/*.gguf (mmproj se excluye).",
            "1ª columna: M=modelo con decodificación draft-MTP; S=Space;",
            "            en blanco = modelo normal. La última columna es su tamaño.",
            "Si un servidor/Space quedó arrancado por otra TUI, se adopta como",
            "proceso externo: se ve su PID y se puede terminar, pero el log",
            "anterior no se puede recuperar porque el lector murió con esa TUI.",
            "",
            "Tab .......... cambia entre panel Modelos y Opciones",
            "↑ ↓ / j k .... mueve la selección del panel activo",
            "Enter ........ en Modelos lanza; en Opciones edita el campo",
            "Espacio / → .. cambia perfiles y valores de listas/sí-no",
            "e ............ activa/desactiva el parámetro (se omite del comando)",
            "n ............ crea un perfil nuevo copiando el activo",
            "d ............ borra el perfil activo",
            "r ............ restablece los valores del perfil activo",
            "p ............ muestra el comando completo",
            "v ............ abre el visor de log del proceso activo/último",
            "i ............ instala dependencias del Space (pip)",
            "q / Esc ...... sale de la TUI",
            "",
            "VISOR DE LOG (al lanzar un modelo):",
            "↑ ↓ .......... una línea; PgUp/PgDn .... una página",
            "Inicio/Fin ... primer/último fragmento del buffer",
            "f ............ activa/desactiva 'seguir' el log en tiempo real",
            "Ctrl+C ....... SIGINT al proceso (y SIGKILL si no termina)",
            "q / Esc ...... vuelve al menú; el proceso queda activo",
            "Enter ........ vuelve al menú cuando el proceso ha terminado",
            "El buffer conserva las últimas 5000 líneas; si crece,",
            "el visor sigue mostrando el final y puedes desplazarte hacia arriba.",
            "",
            f"Base de datos: {self.db_path}",
            "Cada modelo tiene un perfil 'default' y los que añadas.",
            f"Al arrancar se para {self.service_name} (si está activo).",
            "Usa --no-stop-service si quieres gestionar el servicio a mano.",
            "Modo server escucha en host:puerto; usa --alias como nombre de API.",
        ])

    def show_preview(self) -> None:
        cfg = self.config_for(self.model)
        try:
            cmd = self.command_str(self.build_command(self.model, cfg), self.build_env(cfg))
        except ValueError as exc:
            self.msg = str(exc)
            return
        width = max(40, min(curses.COLS - 8, 100))
        self.modal("Comando", textwrap.wrap(cmd, width=width, break_long_words=False))

    # -- interacción --------------------------------------------------------

    def move(self, delta: int) -> None:
        if not self.models:
            return
        if self.pane == "models":
            self.index = (self.index + delta) % len(self.models)
            self.field_index = min(self.field_index, len(self.visible_fields()) - 1)
            self.db["last_model"] = self.model.name
            self._save_db()
        else:
            self.field_index = (self.field_index + delta) % len(self.visible_fields())
        self.msg = ""

    def toggle_enabled(self) -> None:
        if self.pane != "options":
            self.msg = "Tab al panel Opciones para activar/desactivar parámetros"
            return
        field = self.visible_fields()[self.field_index]
        if field.key in ("__preset__", "mode"):
            self.msg = "Este campo siempre está activo"
            return
        cfg = self.config_for(self.model)
        current = list(cfg.get("__enabled__", self.toggleable_keys))
        was_on = field.key in current
        if was_on:
            current.remove(field.key)
        else:
            current.append(field.key)
        self.save_value(self.model, "__enabled__", current)
        self.msg = f"{field.label}: {'DESACTIVADO' if was_on else 'ACTIVADO'}"

    def cycle(self, backwards: bool = False) -> None:
        if self.pane != "options":
            return
        field = self.visible_fields()[self.field_index]
        if field.key == "__preset__":
            names = self.preset_names(self.model)
            current = self.active_preset(self.model)
            pos = names.index(current) if current in names else 0
            self.set_active_preset(names[(pos + (-1 if backwards else 1)) % len(names)])
            return
        cfg = self.config_for(self.model)
        if field.kind == "toggle":
            value = not bool(cfg.get(field.key))
        elif field.kind == "choice":
            values = field.values or []
            if not values:
                return
            current = str(cfg.get(field.key))
            try:
                pos = values.index(current)
            except ValueError:
                pos = 0
            value = values[(pos + (-1 if backwards else 1)) % len(values)]
        else:
            self.msg = "Pulsa Enter para escribir un valor."
            return
        cfg[field.key] = value
        self.save_value(self.model, field.key, value)
        self.msg = ""

    def edit_current(self) -> None:
        if self.pane == "models":
            if self.models:
                cfg = self.config_for(self.model)
                try:
                    args = self.build_command(self.model, cfg)
                except ValueError as exc:
                    self.msg = str(exc)
                    return
                env = self.build_env(cfg, self.model)
                self.run_command(self.model, args, env=env)
            return

        field = self.visible_fields()[self.field_index]
        if field.key == "__preset__":
            self.new_preset()
            return
        if field.kind in ("toggle", "choice"):
            self.cycle()
            return
        cfg = self.config_for(self.model)
        current = str(cfg.get(field.key, ""))
        new = self.prompt(field.label, current)
        if field.kind == "number":
            try:
                if field.key in INT_KEYS:
                    int(new)
                elif field.key in FLOAT_KEYS:
                    float(new)
                else:
                    float(new) if "." in new else int(new)
            except ValueError:
                self.msg = f"Valor numérico inválido: {new}"
                return
        if field.key == "extra":
            try:
                shlex.split(new)
            except ValueError as exc:
                self.msg = f"Args extra inválidos: {exc}"
                return
        cfg[field.key] = new
        self.save_value(self.model, field.key, new)
        self.msg = ""

    def run(self) -> int:
        if not self.models:
            print(f"No se encontraron modelos .gguf en {self.base / 'models'}", file=sys.stderr)
            return 1
        if not self.ensure_service_stopped(restore_tui=False):
            print("No se pudo parar el servicio; no se abre la TUI.", file=sys.stderr)
            return 1
        self.init_curses()
        self._adopt_external_process()
        try:
            while True:
                self._refresh_active_log()
                self._adopt_external_process()
                self.render()
                key = self.stdscr.getch() if self.stdscr else -1
                if key in (ord("q"), 27, 3):
                    break
                if key == curses.KEY_RESIZE:
                    curses.update_lines_cols()
                elif key == ord("\t"):
                    self.pane = "options" if self.pane == "models" else "models"
                    self.msg = ""
                elif key in (curses.KEY_UP, ord("k")):
                    self.move(-1)
                elif key in (curses.KEY_DOWN, ord("j")):
                    self.move(1)
                elif key in (curses.KEY_PPAGE,):
                    self.move(-8)
                elif key in (curses.KEY_NPAGE,):
                    self.move(8)
                elif key in (curses.KEY_RIGHT, ord("l")):
                    self.cycle()
                elif key in (curses.KEY_LEFT, ord("h")):
                    self.cycle(backwards=True)
                elif key in (ord(" "),):
                    self.cycle()
                elif key in (ord("\n"), curses.KEY_ENTER, 10, 13):
                    self.edit_current()
                elif key == ord("p"):
                    self.show_preview()
                elif key in (ord("v"), ord("V")):
                    self.show_active_log()
                elif key == ord("e"):
                    self.toggle_enabled()
                elif key == ord("n"):
                    self.new_preset()
                elif key == ord("d"):
                    self.delete_preset()
                elif key == ord("r"):
                    self.reset_preset()
                elif key == ord("i"):
                    self.install_space_deps()
                elif key == ord("?"):
                    self.show_help()
                else:
                    self.msg = ""
        except KeyboardInterrupt:
            pass
        finally:
            self.deinit()
        return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TUI para lanzar modelos GGUF y Spaces con llama.cpp/Gradio")
    p.add_argument("--list", action="store_true", help="lista modelos y spaces detectados y sale")
    p.add_argument("--model", help="lanza directamente un modelo o space (sin TUI)")
    p.add_argument("--mode", choices=["cli", "server"], help="fuerza el modo al lanzar con --model")
    p.add_argument("--preset", help="perfil a usar al lanzar con --model")
    p.add_argument("--disable", action="append", default=[], metavar="CLAVE", help="omite un parámetro (repible)")
    p.add_argument("--enable", action="append", default=[], metavar="CLAVE", help="activa un parámetro (repible)")
    p.add_argument("--print", dest="print_cmd", action="store_true", help="solo imprime el comando")
    p.add_argument("--base", default=str(BASE), help="directorio base de la instalación")
    p.add_argument("--db", help="ruta del JSON de perfiles (por defecto <base>/modelos.json)")
    p.add_argument("--service", default=DEFAULT_SERVICE, help="servicio systemd a parar antes de lanzar")
    p.add_argument(
        "--no-stop-service",
        action="store_true",
        help="no parar el servicio systemd (lo gestionas tú)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    app = App(
        Path(args.base),
        db_path=Path(args.db) if args.db else None,
        service_name=args.service,
        stop_service=not args.no_stop_service,
    )

    if args.list:
        if not app.models:
            print(f"No se encontraron modelos en {app.base / 'models'}", file=sys.stderr)
            return 1
        for m in app.models:
            presets = ", ".join(app.preset_names(m))
            print(
                f"{m.name:52} {m.size_str:>8} {'MTP' if m.mtp else '   '}"
                f"  [{app.active_preset(m)}: {presets}]"
            )
        return 0

    if args.model:
        matches = [m for m in app.models if m.name == args.model]
        if not matches:
            matches = [m for m in app.models if m.name.lower().startswith(args.model.lower())]
        if len(matches) != 1:
            print(f"Modelo no encontrado o ambiguo: {args.model}", file=sys.stderr)
            print("Usa --list para ver los nombres.", file=sys.stderr)
            return 2
        model = matches[0]
        if args.preset:
            if args.preset not in app.preset_names(model):
                print(
                    f"Perfil no encontrado: {args.preset} (disponibles: {', '.join(app.preset_names(model))})",
                    file=sys.stderr,
                )
                return 2
            app.set_active_preset(args.preset, model)
        cfg = app.config_for(model)
        known = set(app.toggleable_keys)
        invalid = [k for k in (*args.disable, *args.enable) if k not in known]
        if invalid:
            print(f"Parámetros desconocidos: {', '.join(invalid)}", file=sys.stderr)
            return 2
        if args.disable or args.enable:
            enabled = list(cfg.get("__enabled__", app.toggleable_keys))
            for key in args.disable:
                if key in enabled:
                    enabled.remove(key)
            for key in args.enable:
                if key not in enabled:
                    enabled.append(key)
            cfg["__enabled__"] = enabled
        if args.mode:
            cfg["mode"] = args.mode
        try:
            cmd = app.build_command(model, cfg)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        env = app.build_env(cfg, model)
        if args.print_cmd:
            print(app.command_str(cmd, env))
            return 0
        return app.run_command(model, cmd, restore_tui=False, env=env)

    return app.run()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
