"""
EVARIS action — generate images via Gemini Nano Banana or free local GPU (`diffusers`).

Tries Gemini's Nano Banana models via the ``google-genai`` SDK when a billed
key/quota is available; automatically falls back to zero-cost local GPU
inference (``stabilityai/sd-turbo`` via ``diffusers`` + PyTorch CUDA) when the
Gemini API key has no image quota or no key is configured.

Generated images are saved as PNG files inside ``outputs/`` and opened
automatically on screen (in EVARIS's HUD viewport via ``player.show_image``
when available, or in the operating system's image viewer otherwise).
"""
from __future__ import annotations

import base64
import io
import os
import platform
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from core import gemini as _gemini
from core import outcome
from memory.config_manager import get_base_dir, get_gemini_key

_REQUEST_TIMEOUT_MS = 90_000
_PNG_SIG = b"\x89PNG\r\n\x1a\n"

# Nano Banana image models available in the Gemini API via `generateContent`.
NANO_BANANA_MODELS: tuple[str, ...] = (
    "gemini-2.5-flash-image",       # Nano Banana
    "gemini-3.1-flash-image",       # Nano Banana 2
    "gemini-nano-banana-2.1",       # Nano Banana 2.1
    "gemini-nano-banana-3",         # Nano Banana 3
    "gemini-3.1-flash-lite-image",  # Nano Banana 2 Lite
    "gemini-3-pro-image",           # Nano Banana Pro
)

DEFAULT_LOCAL_MODEL = "stabilityai/sd-turbo"

_MODEL_ALIASES: dict[str, str] = {
    "nano banana": "gemini-2.5-flash-image",
    "nano-banana": "gemini-2.5-flash-image",
    "nano banana 2": "gemini-3.1-flash-image",
    "nano-banana-2": "gemini-3.1-flash-image",
    "nano banana 2.1": "gemini-nano-banana-2.1",
    "nano-banana-2.1": "gemini-nano-banana-2.1",
    "nano banana 3": "gemini-nano-banana-3",
    "nano-banana-3": "gemini-nano-banana-3",
    "nano banana pro": "gemini-3-pro-image",
    "nano-banana-pro": "gemini-3-pro-image",
    "sd-turbo": DEFAULT_LOCAL_MODEL,
    "local": DEFAULT_LOCAL_MODEL,
}

# Dimensions rounded to multiples of 8/16 for crisp 4-step local SD-Turbo synthesis
_LOCAL_DIMS: dict[str, tuple[int, int]] = {
    "": (512, 512),
    "1:1": (512, 512),
    "16:9": (768, 432),
    "9:16": (432, 768),
    "4:3": (640, 480),
    "3:4": (480, 640),
    "3:2": (672, 448),
    "2:3": (448, 672),
    "21:9": (768, 320),
    "4:5": (512, 640),
    "5:4": (640, 512),
}

_VALID_ASPECT_RATIOS = frozenset(_LOCAL_DIMS.keys()) - {""}

_LOCAL_LOCK = threading.Lock()
_LOCAL_PIPE: Any = None
_LOCAL_PIPE_KEY: tuple[str, str] | None = None


def _resolve_api_key() -> str:
    """Return the active Gemini API key from project config, or ''."""
    try:
        key = (get_gemini_key() or "").strip()
        if key:
            return key
    except Exception:
        pass
    try:
        return (_gemini.api_key(refresh=True) or "").strip()
    except Exception:
        return ""


def _resolve_models(preferred: str = "") -> list[str]:
    """Return ordered Nano Banana model names that are not cooling down."""
    pref = str(preferred or "").strip()
    if pref:
        mapped = _MODEL_ALIASES.get(pref.lower(), pref)
        if mapped == DEFAULT_LOCAL_MODEL or not mapped.startswith("gemini"):
            return []
        ladder = (mapped,) + tuple(m for m in NANO_BANANA_MODELS if m != mapped)
    else:
        ladder = NANO_BANANA_MODELS
    return [m for m in ladder if not _gemini._cooling(m)]


def _is_free_tier_zero_quota(err: str) -> bool:
    """True when Gemini reports `limit: 0` on Free Tier for image models."""
    low = err.lower()
    return ("limit: 0" in low or "limit:0" in low) and (
        "free tier" in low or "freetier" in low or "free_tier" in low
    )


def _outputs_dir(custom_dir: str | Path | None = None) -> Path:
    """Return and create the PNG output directory (`outputs/` by default)."""
    folder = Path(custom_dir) if custom_dir else (get_base_dir() / "outputs")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _local_cache_dir() -> Path:
    """Store downloaded Hugging Face weights inside `<repo>/models/hf_cache`."""
    cache = get_base_dir() / "models" / "hf_cache"
    cache.mkdir(parents=True, exist_ok=True)
    return cache


def _build_output_path(prompt: str, outputs_dir: Path) -> Path:
    """Return a unique, filesystem-safe `.png` path inside `outputs_dir`."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", prompt.strip().lower()).strip("_")[:40]
    slug = slug or "generated_image"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = outputs_dir / f"{slug}_{stamp}.png"
    counter = 1
    while candidate.exists():
        candidate = outputs_dir / f"{slug}_{stamp}_{counter}.png"
        counter += 1
    return candidate


def _decode_inline_bytes(raw: Any) -> bytes:
    """Convert raw `inline_data.data` (`bytes` or base64 `str`) into `bytes`."""
    if isinstance(raw, (bytes, bytearray)):
        return bytes(raw)
    if isinstance(raw, str):
        return base64.b64decode(raw)
    return b""


def _extract_image_and_text(response: Any) -> tuple[bytes, str, str]:
    """Extract `(image_bytes, mime_type, text_note)` from a `generate_content` reply."""
    parts = []
    for cand in (getattr(response, "candidates", None) or ()):
        content = getattr(cand, "content", None)
        parts.extend(getattr(content, "parts", None) or ())
    if not parts:
        parts.extend(getattr(response, "parts", None) or ())

    notes: list[str] = []
    for part in parts:
        inline = getattr(part, "inline_data", None)
        if inline is not None:
            raw = _decode_inline_bytes(getattr(inline, "data", None))
            if raw:
                mime = str(getattr(inline, "mime_type", None) or "image/png")
                return raw, mime, " ".join(notes).strip()
        txt = getattr(part, "text", None)
        if isinstance(txt, str) and txt.strip():
            notes.append(txt.strip())

    fallback_text = (getattr(response, "text", None) or "").strip()
    if fallback_text and fallback_text not in notes:
        notes.append(fallback_text)
    return b"", "", " ".join(notes).strip()


def _ensure_png_bytes(image_bytes: bytes) -> bytes:
    """Encode decoded image bytes as PNG if they are not already a PNG stream."""
    if image_bytes.startswith(_PNG_SIG):
        return image_bytes
    from PIL import Image

    buf = io.BytesIO()
    with Image.open(io.BytesIO(image_bytes)) as img:
        img.save(buf, format="PNG")
    return buf.getvalue()


def _generate_gemini(
    prompt: str, ratio: str, preferred_model: str, api_key: str,
) -> tuple[bytes, str, str, str]:
    """Try Nano Banana models via `google-genai`.

    Returns `(raw_bytes, used_model, text_note, error_reason)`.
    """
    candidates = _resolve_models(preferred_model)
    if not api_key:
        return b"", "", "", "no Gemini API key configured"
    if not candidates:
        return b"", "", "", "Gemini Nano Banana models resting on cooldown"

    from google.genai import types as gtypes

    cfg_kwargs: dict[str, Any] = {"response_modalities": ["IMAGE", "TEXT"]}
    if ratio and hasattr(gtypes, "ImageConfig"):
        cfg_kwargs["image_config"] = gtypes.ImageConfig(aspect_ratio=ratio)
    gen_config = gtypes.GenerateContentConfig(**cfg_kwargs)

    try:
        client = _gemini.client(timeout_ms=_REQUEST_TIMEOUT_MS, key=api_key)
    except Exception as exc:
        return b"", "", "", f"failed to initialize Gemini client: {exc}"

    last_err = ""
    for candidate_model in candidates:
        try:
            resp = client.models.generate_content(
                model=candidate_model,
                contents=prompt,
                config=gen_config,
            )
            img_bytes, _mime, note = _extract_image_and_text(resp)
            if img_bytes:
                return img_bytes, candidate_model, note, ""
            last_err = note or f"{candidate_model} returned no image data"
        except Exception as exc:
            msg = str(exc)
            last_err = f"{candidate_model}: {type(exc).__name__}: {msg[:180]}"
            if _gemini.is_key_error(msg):
                return b"", "", "", "the configured Gemini API key was rejected"
            if _is_free_tier_zero_quota(msg):
                for m in NANO_BANANA_MODELS:
                    _gemini._cool(m, _gemini._GONE_SECONDS)
                return (
                    b"", "", "",
                    "Gemini Free Tier image generation quota is 0 (billing not enabled)",
                )
            if _gemini.is_quota_error(msg):
                _gemini._cool(candidate_model)
            elif _gemini.is_gone_error(msg):
                _gemini._cool(candidate_model, _gemini._GONE_SECONDS)
            elif _gemini.is_unavailable_error(msg):
                _gemini._cool(candidate_model, _gemini._UNAVAILABLE_SECONDS)

    return b"", "", "", (last_err or "no Nano Banana image model returned image data")


def _load_local_pipeline(model_id: str, device: str) -> Any:
    """Load and cache the `diffusers` pipeline on CPU RAM until needed on GPU."""
    global _LOCAL_PIPE, _LOCAL_PIPE_KEY

    import torch
    from diffusers import AutoPipelineForText2Image

    if sys.stderr is None or sys.stdout is None:
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("TQDM_DISABLE", "1")

    key = (model_id, device)
    if _LOCAL_PIPE is not None and _LOCAL_PIPE_KEY == key:
        return _LOCAL_PIPE

    dtype = torch.float16 if device == "cuda" else torch.float32
    cache_dir = str(_local_cache_dir())
    kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "cache_dir": cache_dir,
        "safety_checker": None,
        "requires_safety_checker": False,
    }
    if device == "cuda":
        kwargs["variant"] = "fp16"

    try:
        pipe = AutoPipelineForText2Image.from_pretrained(model_id, **kwargs)
    except Exception:
        # Fallback if model repo lacks an explicit fp16 variant tag
        kwargs.pop("variant", None)
        pipe = AutoPipelineForText2Image.from_pretrained(model_id, **kwargs)

    if hasattr(pipe, "set_progress_bar_config"):
        pipe.set_progress_bar_config(disable=True)

    _LOCAL_PIPE = pipe
    _LOCAL_PIPE_KEY = key
    return pipe


def _generate_local(prompt: str, ratio: str, preferred_model: str = "") -> tuple[bytes, str, str]:
    """Generate a PNG image completely free locally via PyTorch + `diffusers`.

    Moves the pipeline onto CUDA during generation and returns weights to CPU RAM
    afterward so idle VRAM drops back to zero when EVARIS is waiting.
    """
    try:
        import torch
    except ImportError:
        return b"", "", "PyTorch is not installed for local image generation"

    try:
        import diffusers  # noqa: F401
    except ImportError:
        return b"", "", "diffusers is not installed (run: pip install diffusers accelerate)"

    model_id = _MODEL_ALIASES.get(preferred_model.lower(), preferred_model) if preferred_model else ""
    if not model_id or model_id.startswith("gemini"):
        model_id = DEFAULT_LOCAL_MODEL

    width, height = _LOCAL_DIMS.get(ratio, (512, 512))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    steps = 4 if "turbo" in model_id.lower() else 20
    guidance = 0.0 if "turbo" in model_id.lower() else 7.0

    with _LOCAL_LOCK:
        pipe = _load_local_pipeline(model_id, device)
        try:
            if device == "cuda":
                pipe = pipe.to("cuda")
            with torch.inference_mode():
                result = pipe(
                    prompt=prompt,
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    width=width,
                    height=height,
                )
            image = result.images[0]
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            return buf.getvalue(), model_id, ""
        finally:
            if device == "cuda":
                try:
                    # Parking fp16 weights in CPU RAM between calls frees VRAM; inference still runs on CUDA.
                    dlog = diffusers.utils.logging
                    prev_lvl = dlog.get_verbosity()
                    dlog.set_verbosity_error()
                    try:
                        pipe.to("cpu")
                    finally:
                        dlog.set_verbosity(prev_lvl)
                except Exception:
                    pass
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass


def _open_with_os(path: Path) -> bool:
    """Open `path` in the OS default image viewer without invoking a shell."""
    system = platform.system()
    try:
        if system == "Windows":
            os.startfile(str(path))  # type: ignore[attr-defined]
            return True
        if system == "Darwin":
            subprocess.Popen(["open", str(path)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        subprocess.Popen(["xdg-open", str(path)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except Exception as exc:
        print(f"[ImageGenerator] OS viewer open failed: {exc}")
        return False


def _display_image(path: Path, title: str, player: Any,
                   open_external: bool = False) -> tuple[bool, bool]:
    """Show the generated PNG in EVARIS's HUD and/or external OS viewer."""
    shown_in_hud = False
    opened_externally = False

    shower = getattr(player, "show_image", None)
    if callable(shower):
        try:
            shower(str(path), title or path.name)
            shown_in_hud = True
        except Exception as exc:
            print(f"[ImageGenerator] HUD show_image failed: {exc}")

    if open_external or not shown_in_hud:
        opened_externally = _open_with_os(path)

    return shown_in_hud, opened_externally


def _log(player: Any, message: str) -> None:
    """Emit progress cleanly to terminal and EVARIS communications log if wired."""
    print(f"[ImageGenerator] {message}")
    writer = getattr(player, "write_log", None)
    if callable(writer):
        try:
            writer(f"SYS: {message}")
        except Exception:
            pass


def generate_image(
    prompt: str | dict = "",
    *,
    aspect_ratio: str = "",
    model: str = "",
    output_dir: str | Path | None = None,
    open_image: bool = True,
    open_external: bool = False,
    parameters: dict | None = None,
    player: Any = None,
    response: Any = None,
    speak: Any = None,
    session_memory: Any = None,
) -> str:
    """Generate an image from `prompt`, save it as a PNG in `outputs/`, and show it.

    Uses Gemini Nano Banana via `google-genai` when billing/quota allows, and
    falls back cleanly to free local GPU inference (`stabilityai/sd-turbo`) when
    Gemini Free Tier quota is 0 or unavailable.
    """
    del response, speak, session_memory  # accepted for action_loader compatibility

    params = dict(parameters or {})
    if isinstance(prompt, dict):
        params = {**prompt, **params}
        prompt_text = str(params.get("prompt") or "").strip()
    else:
        prompt_text = str(prompt or params.get("prompt") or "").strip()

    if not prompt_text:
        return outcome.failed("generate_image", "image prompt cannot be empty")

    ratio = str(aspect_ratio or params.get("aspect_ratio") or "").strip()
    if ratio and ratio not in _VALID_ASPECT_RATIOS:
        ratio = ""

    pref_model = str(model or params.get("model") or "").strip()
    want_open = open_image if "open_image" not in params else bool(params["open_image"])
    want_ext = open_external or bool(params.get("open_external", False))

    _log(player, f"Generating image for: {prompt_text[:80]}")
    t0 = time.monotonic()

    raw_bytes = b""
    used_model = ""
    text_note = ""
    gemini_err = ""
    local_err = ""

    api_key = _resolve_api_key()
    explicit_local = _MODEL_ALIASES.get(pref_model.lower(), pref_model) == DEFAULT_LOCAL_MODEL
    if not explicit_local and api_key:
        raw_bytes, used_model, text_note, gemini_err = _generate_gemini(
            prompt_text, ratio, pref_model, api_key,
        )

    if not raw_bytes:
        try:
            raw_bytes, used_model, local_err = _generate_local(prompt_text, ratio, pref_model)
        except Exception as exc:
            local_err = f"local generation failed: {type(exc).__name__}: {str(exc)[:180]}"

    if not raw_bytes:
        parts = [msg for msg in (gemini_err, local_err) if msg]
        reason = " | ".join(parts) if parts else "image generation failed"
        _log(player, f"Image generation failed — {reason[:160]}")
        return outcome.failed("generate_image", reason, prompt=prompt_text[:80])

    try:
        png_bytes = _ensure_png_bytes(raw_bytes)
        out_dir = _outputs_dir(output_dir)
        out_path = _build_output_path(prompt_text, out_dir)
        out_path.write_bytes(png_bytes)
    except Exception as exc:
        return outcome.failed("generate_image", f"failed to save PNG file: {exc}")

    shown_hud = False
    opened_ext = False
    if want_open:
        title = prompt_text[:44]
        shown_hud, opened_ext = _display_image(
            out_path, title=title, player=player, open_external=want_ext,
        )

    elapsed_ms = int((time.monotonic() - t0) * 1000)
    _log(player, f"Image ready in {elapsed_ms} ms ({used_model}) -> {out_path}")

    facts: dict[str, Any] = {
        "path": str(out_path),
        "file": out_path.name,
        "model": used_model,
        "displayed_in_hud": shown_hud,
        "opened_externally": opened_ext,
    }
    if text_note:
        facts["note"] = text_note[:160]
    return outcome.done("generate_image", **facts)


# ── Tool declaration (auto-discovered by core/action_loader.py) ──────────────
TOOL = {
    "name": "generate_image",
    "tier": "core",
    "description": (
        "Generates a new image/picture/artwork from a text prompt (via Gemini's "
        "Nano Banana model or local GPU fallback), saves it as a PNG in outputs/, "
        "and opens it automatically on screen. Use whenever the user asks to "
        "create, draw, paint, illustrate, design, or generate an image, picture, "
        "photo, logo, or wallpaper. Returns the exact saved PNG `path` so "
        "follow-up actions (such as setting it as wallpaper via desktop_control "
        "or closing it via video_player action='stop') can reference it directly."
    ),
    "brief": (
        "Generate an image from a text prompt, save it as a PNG in outputs/, "
        "and show it on screen."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "prompt": {
                "type": "STRING",
                "description": (
                    "Detailed description of the image to generate, including "
                    "subject, style, lighting, colors, and composition."
                ),
            },
            "aspect_ratio": {
                "type": "STRING",
                "description": (
                    "Optional aspect ratio: '1:1' (default square), '16:9' "
                    "(widescreen/wallpaper), '9:16' (portrait), '4:3', or '3:4'."
                ),
                "enum": ["1:1", "16:9", "9:16", "4:3", "3:4"],
            },
        },
        "required": ["prompt"],
    },
    "handler": generate_image,
}
