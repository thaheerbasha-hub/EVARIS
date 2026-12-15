"""
Offline fallback — the same EVARIS, with a local brain.

WHAT THIS IS
    The conversation normally runs on Gemini Live over the internet. When the
    internet drops, EVARIS must not stop being EVARIS: it keeps the same
    system prompt, the same memory, the same tools and the same face, and only
    the engine underneath the prompt changes — to a local model, running on
    this machine, that serves the OpenAI-compatible API that the `pipeline`
    provider already speaks.

WHAT THIS DOES, IN ORDER
    1. `check_online()` — one HEAD to Google's API host, 4 s timeout, answered
       from a 15 s cache, on a background thread. No socket work ever runs on
       the event loop.
    2. When offline and the fallback is enabled, `ensure_local_engine()`
       finds a model to run:
           * Ollama on 127.0.0.1:11434, if it is already answering — it
             manages its own model, nothing to launch;
           * otherwise a `llama-server` from a Portable-Local-Studio install
             (its `win/cuda` build, falling back to CPU), pointed at a GGUF
             from that install's `llm-models` folder. Launched headless,
             health-polled until `/v1/models` answers.
    3. It then writes the pipeline slots into `config/api_keys.json`
       (`save_providers`), remembering the ORIGINAL slots in memory so
       `stop_local_server()` can put them back — the user's own setup is
       never touched, only shadowed while offline.
    4. `main._engine_mode()` consults this module before every connect, so
       the run loop picks the engine the moment state flips. A session task
       flips it mid-conversation: `request_reconnect(keep_context=True)`
       rebuilds the session without dropping the conversation.

WHAT THIS IS NOT
    It does not change the prompt, the face, the voice set, the memory or the
    tools. The model behind it is told nothing about being a fallback; the
    system prompt already tells every engine who EVARIS is.

WHY A SEPARATE MODULE
    `main.py`'s engine section imports `providers` lazily — a default install
    without the folder never touches it. This module keeps that contract: it
    is imported only when the fallback feature is on, and everything heavy
    (a 5 GB model loading onto the GPU) happens on the background thread
    that `tick()` runs on, never on the one the microphone is waiting in.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from importlib.util import find_spec
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
#  Online check
# ─────────────────────────────────────────────────────────────────────────────
# One request to the same host Gemini Live itself talks to: it answers HEADs
# without a key, so this costs nothing and fails in exactly the same way the
# conversation would. Anything over 500 (or no answer at all) counts as
# offline — 5xx means the path between this machine and Google is broken.
PROBE_URL = "https://generativelanguage.googleapis.com"
_PROBE_TIMEOUT = 4.0
_ONLINE_TTL = 15.0

_state = {"online": True, "checked_at": 0.0}
_state_lock = threading.Lock()

# The locally-launched server and what it replaced.
_local = {
    "ready": False,
    "detail": "",
    "proc": None,            # the llama-server we launched, or None
    "original_pipeline": None,
    "original_creds": None,
}
_local_lock = threading.Lock()


def _probe_once() -> bool:
    try:
        req = urllib.request.Request(PROBE_URL, method="HEAD")
        with urllib.request.urlopen(req, timeout=_PROBE_TIMEOUT) as r:
            return int(getattr(r, "status", 200)) < 500
    except Exception:
        return False


def check_online(force: bool = False) -> bool:
    """Is the internet usable, from a cache of `_ONLINE_TTL` seconds.

    `force=True` probes now — used by the connect path, where waiting fifteen
    seconds on a stale "offline" after the router came back would be the
    complaint. Every other caller reads the cache."""
    with _state_lock:
        if not force and time.monotonic() - _state["checked_at"] < _ONLINE_TTL:
            return _state["online"]
    online = _probe_once()
    with _state_lock:
        _state["online"] = online
        _state["checked_at"] = time.monotonic()
    return online


def _log(msg: str) -> None:
    print(f"[OfflineBridge] {msg}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
#  The local engine
# ─────────────────────────────────────────────────────────────────────────────
# Where a Portable-Local-Studio install lives, in priority order. The first
# one whose model or backend folder exists wins; the config key `offline.root`
# (set from the panel or by hand) is tried before all of these.
def _studio_roots() -> list[Path]:
    from memory.config_manager import get_offline_settings
    out: list[Path] = []
    cfg_root = str(get_offline_settings().get("root") or "").strip()
    if cfg_root:
        out.append(Path(cfg_root))
    env = os.environ.get("EVARIS_LLM_ROOT", "").strip()
    if env:
        out.append(Path(env))
    out.append(Path(r"E:\Portable-Local-Studio-main\Portable-Local-Studio-main\app"))
    out.append(Path.home() / "Portable-Local-Studio-main" / "Portable-Local-Studio-main" / "app")
    out.append(Path(r"C:\Portable-Local-Studio-main\Portable-Local-Studio-main\app"))
    return out


def _first_existing(cands: list[Path]) -> Path | None:
    seen: set[Path] = set()
    for c in cands:
        try:
            if c in seen or not c.exists():
                continue
            seen.add(c)
            return c
        except (OSError, ValueError):
            continue
    return None


def _llama_plan(root: Path) -> dict | None:
    """A launch plan for this studio's llama.cpp, or None.

    Picks the biggest non-projection `.gguf` — the projection is the vision
    head, and a 9 GB model with no projection is exactly what the text
    conversation wants — and the CUDA backend when the build is there, so an
    RTX GPU does the work instead of the CPU."""
    models = root / "llm-models"
    ggu = [p for p in models.glob("*.gguf")
           if p.is_file() and "mmproj" not in p.name.lower()] if models.is_dir() else []
    if not ggu:
        return None
    ggu.sort(key=lambda p: p.stat().st_size, reverse=True)
    model = ggu[0]

    backend = root / "llm-backend" / "win"
    exe = backend / "cuda" / "llama-server.exe"
    gpu = exe.exists()
    if not gpu:
        exe = backend / "cpu" / "llama-server.exe"
    if not exe.exists():
        return None

    from memory.config_manager import get_offline_settings
    port = int(get_offline_settings().get("port") or 8080)
    args = [str(exe),
            "-m", str(model),
            "--alias", "evaris-local",
            "--ctx-size", "8192",
            "--host", "127.0.0.1",
            "--port", str(port)]
    if gpu:
        # Every layer to the GPU; the build is a real one, so it answers with
        # 0 layers and the CPU picks up the rest. 8 GB of VRAM holds the Q4 9B
        # model and its context with room to spare.
        args.append("--n-gpu-layers")
        args.append("999")
    return {"exe": exe, "cwd": exe.parent, "model": model, "args": args,
            "port": port, "gpu": gpu}


def _ollama_available() -> str:
    """The first model Ollama offers, or "". Ollama is a self-managing
    server: when it answers, there is nothing to launch or remember."""
    try:
        req = urllib.request.Request("http://127.0.0.1:11434/v1/models")
        with urllib.request.urlopen(req, timeout=2.0) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        rows = data.get("data") if isinstance(data, dict) else data
        ids = [str(m.get("id")) for m in (rows or []) if m.get("id")]
        return ids[0] if ids else ""
    except Exception:
        return ""


def _http_ok(port: int, timeout: float = 2.0) -> bool:
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/models")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return int(getattr(r, "status", 200)) < 500
    except Exception:
        return False


def _server_model_name(port: int) -> str:
    """What the OpenAI endpoint calls the loaded model — the `model` field
    of its `/v1/models` row, or the alias we asked for."""
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/models")
        with urllib.request.urlopen(req, timeout=5.0) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        rows = data.get("data") if isinstance(data, dict) else data
        ids = [str(m.get("id")) for m in (rows or []) if m.get("id")]
        if ids:
            return ids[0]
    except Exception:
        pass
    return "evaris-local"


def _stt_pipeline_slots() -> tuple[str, dict]:
    """The local speech-recognition slot, if it can run locally.

    faster-whisper keeps the microphone usable with no internet at all; when
    the package is not installed the slot is left exactly as it is, because
    a cloud transcription API that is already configured is better than
    silence."""
    if find_spec("faster_whisper") is not None:
        try:
            from memory.config_manager import get_base_dir
            root = get_base_dir() / "models" / "whisper_cache"
        except Exception:
            root = None
        return "whisper@local", {
            "backend": "local", "model": "base", "device": "cpu",
            "download_root": str(root) if root else "",
        }
    return "", {}


def ensure_local_engine() -> tuple[bool, str]:
    """Make a local engine answer, and shadow the pipeline config onto it.

    Runs on the background thread that `tick()` owns — a model load takes
    minutes and must not block anything else. Idempotent: when it already
    answers, it returns without a second launch or a second config write."""
    from memory.config_manager import (get_pipeline, get_provider_config,
                                       save_providers)

    with _local_lock:
        if _local["ready"]:
            return True, _local["detail"]

    # 1) Ollama, if somebody is already running one with a model in it.
    ollama_model = _ollama_available()
    plan: dict | None = None
    llm_id, llm_cfg = "openai_compat@ollama", {}
    launched: dict | None = None
    proc = None
    if ollama_model:
        llm_cfg = {"base_url": "http://127.0.0.1:11434/v1",
                   "model": ollama_model}
        _log(f"offline engine: Ollama answering with '{ollama_model}'")
    else:
        root = _first_existing(_studio_roots())
        plan = _llama_plan(root) if root else None
        if plan is None:
            return False, ("no local model found — put a Portable-Local-Studio "
                           "install on disk or run Ollama, then retry")
        llm_id = "openai_compat@llamacpp"
        llm_cfg = {"base_url": f"http://127.0.0.1:{plan['port']}/v1"}
        if not _http_ok(plan["port"]):
            # Launching it costs the model-load time, so say so before the wait.
            _log(f"offline engine: launching {plan['exe'].name} "
                 f"({plan['model'].name}, {'GPU' if plan['gpu'] else 'CPU'}) ...")
            kwargs: dict = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} \
                if os.name == "nt" else {}
            proc = subprocess.Popen(plan["args"], cwd=str(plan["cwd"]),
                                     stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL,
                                     stdin=subprocess.DEVNULL, **kwargs)
            ok = False
            for _ in range(120):            # up to 3 minutes; the first load is
                time.sleep(1.5)             # the whole one, and it is slow
                if proc.poll() is not None:
                    break
                if _http_ok(plan["port"], timeout=1.0):
                    ok = True
                    break
            if not ok:
                try:
                    proc.kill()
                except Exception:
                    pass
                return False, ("local model did not answer in time — "
                                f"exit code {proc.returncode}")
            launched = plan
            llm_cfg["model"] = _server_model_name(plan["port"])
        else:
            llm_cfg["model"] = _server_model_name(plan["port"])
            _log(f"offline engine: llama-server already answering on :{plan['port']}")

    # The model behind this fallback is a text model: telling the config that
    # up front keeps the connect path from spending 25 s probing it with an
    # image it cannot take. A user who points the bridge at a vision GGUF
    # later simply clears this pair of fields in the panel.
    if not str(llm_cfg.get("vision") or "").strip():
        llm_cfg["vision"] = ""
        llm_cfg["vision_model"] = str(llm_cfg.get("model") or "")

    stt_id, stt_cfg = _stt_pipeline_slots()

    # What to put back when the internet is back. A copy — the dicts from the
    # config manager are live, and a live one would be edited under us.
    with _local_lock:
        _local["original_pipeline"] = {k: str(v) for k, v in get_pipeline().items()}
        _local["original_creds"] = {
            pid: dict(get_provider_config(pid))
            for pid in {llm_id, stt_id} if pid
        }
        _local["proc"] = proc
        _local["launched"] = bool(launched)
        _local["plan_port"] = launched["port"] if launched else 0

    creds: dict[str, dict] = {llm_id: dict(llm_cfg)}
    if stt_id:
        creds[stt_id] = stt_cfg
    pipe = dict(get_pipeline())
    pipe["llm"] = llm_id
    if stt_id:
        pipe["stt"] = stt_id
    # Cloud speech is what this whole module exists to stop; a local system
    # voice keeps talking when the API cannot.
    if str(pipe.get("tts") or "") in ("", "elevenlabs", "elevenlabs@system"):
        pipe["tts"] = "system_tts@system"
    save_providers(pipeline=pipe, creds=creds)

    detail = f"{llm_id} '{llm_cfg.get('model')}'" + (" + local whisper" if stt_id else "")
    with _local_lock:
        _local["ready"] = True
        _local["detail"] = detail
    _log(f"offline engine wired: {detail}")
    return True, detail


def stop_local_server(kill: bool = True) -> None:
    """Put the user's own pipeline back, and kill the server we launched.

    Safe to call when nothing was shadowed — it does nothing then, which is
    how the settings panel and the exit path can call it without knowing.
    `kill=False` (the exit path) restores the config but leaves the server
    running: it is harmless once it has served its purpose, and it is fast
    to reuse on the next launch."""
    from memory.config_manager import save_providers

    with _local_lock:
        proc = _local.get("proc")
        launched = bool(_local.get("launched"))
        orig_pipe = _local.get("original_pipeline")
        orig_creds = _local.get("original_creds")
        _local["ready"] = False
        _local["proc"] = None
        _local["launched"] = False
        _local["plan_port"] = 0
        _local["original_pipeline"] = None
        _local["original_creds"] = None

    if kill and proc is not None:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    if orig_pipe is not None:
        try:
            save_providers(pipeline=orig_pipe, creds=orig_creds or {})
            _log("pipeline restored to the user's own setup")
        except Exception as e:
            _log(f"restore failed: {e}")


# ─────────────────────────────────────────────────────────────────────────────
#  The one step the run loop calls
# ─────────────────────────────────────────────────────────────────────────────
def tick() -> dict:
    """Probe once, and keep the engine matching the world.

    Called on a plain thread every ten seconds while a session is open —
    NEVER from the event loop, because wiring up takes the model-load time.
    Reports what it decided so the caller can say it once, not on every flip."""
    from memory.config_manager import get_offline_fallback
    online = check_online()
    out: dict = {"online": online, "wired": False, "detail": ""}
    if online:
        stop_local_server()
        return out
    if not get_offline_fallback():
        return out
    ok, detail = ensure_local_engine()
    out["wired"] = ok
    out["detail"] = detail
    return out


def is_wired() -> bool:
    """Whether the local engine is answering right now."""
    with _local_lock:
        return _local["ready"]


def effective_mode() -> str:
    """Which engine holds the conversation RIGHT NOW.

    `pipeline` the moment the internet is gone and the local engine answers;
    the user's own setting at every other time. This is the whole interface
    to the feature — main.py asks it, and nothing else changes."""
    from memory.config_manager import get_offline_fallback, get_provider_mode
    mode = get_provider_mode()
    if not get_offline_fallback():
        return mode
    if check_online() and mode == "gemini":
        return "gemini"
    with _local_lock:
        ready = _local["ready"]
    if ready and mode == "gemini":
        return "pipeline"
    return mode
