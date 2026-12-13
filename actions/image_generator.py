"""
EVARIS action — generate images via Gemini's Nano Banana models (`google-genai`).

Saves generated images as PNG files under ``outputs/`` and displays them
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
}

_VALID_ASPECT_RATIOS = frozenset({
    "1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9",
})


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
    """Return ordered Nano Banana model names, respecting active cooldowns."""
    pref = str(preferred or "").strip()
    if pref:
        mapped = _MODEL_ALIASES.get(pref.lower(), pref)
        ladder = (mapped,) + tuple(m for m in NANO_BANANA_MODELS if m != mapped)
    else:
        ladder = NANO_BANANA_MODELS
    return list(_gemini.usable_rungs(ladder))


def _outputs_dir(custom_dir: str | Path | None = None) -> Path:
    """Return and create the PNG output directory (`outputs/` by default)."""
    folder = Path(custom_dir) if custom_dir else (get_base_dir() / "outputs")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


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


def _open_with_os(path: Path) -> bool:
    """Open `path` in the OS default image viewer without stealing via a shell."""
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
    """Generate an image from `prompt` via Gemini Nano Banana and save it as a PNG.

    Supports both direct Python calls (`generate_image("...")`) and tool
    dispatch from `core.action_loader` (`generate_image(parameters=..., player=...)`).
    Saves the PNG inside `outputs/` and displays it on screen automatically.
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

    api_key = _resolve_api_key()
    if not api_key:
        return outcome.failed(
            "generate_image",
            "no Gemini API key is configured in config/api_keys.json",
        )

    from google.genai import types as gtypes

    cfg_kwargs: dict[str, Any] = {"response_modalities": ["IMAGE", "TEXT"]}
    if ratio and hasattr(gtypes, "ImageConfig"):
        cfg_kwargs["image_config"] = gtypes.ImageConfig(aspect_ratio=ratio)
    gen_config = gtypes.GenerateContentConfig(**cfg_kwargs)

    try:
        client = _gemini.client(timeout_ms=_REQUEST_TIMEOUT_MS, key=api_key)
    except Exception as exc:
        return outcome.failed("generate_image", f"failed to initialize Gemini client: {exc}")

    _log(player, f"Generating image for: {prompt_text[:80]}")
    t0 = time.monotonic()

    last_err = ""
    raw_bytes = b""
    used_model = ""
    text_note = ""

    for candidate_model in _resolve_models(pref_model):
        try:
            resp = client.models.generate_content(
                model=candidate_model,
                contents=prompt_text,
                config=gen_config,
            )
            img_bytes, _mime, note = _extract_image_and_text(resp)
            if img_bytes:
                raw_bytes = img_bytes
                used_model = candidate_model
                text_note = note
                break
            last_err = note or f"{candidate_model} returned no image data"
        except Exception as exc:
            msg = str(exc)
            last_err = f"{candidate_model}: {type(exc).__name__}: {msg[:180]}"
            if _gemini.is_key_error(msg):
                return outcome.failed(
                    "generate_image",
                    "the configured Gemini API key was rejected",
                )
            if _gemini.is_quota_error(msg):
                _gemini._cool(candidate_model)
            elif _gemini.is_gone_error(msg):
                _gemini._cool(candidate_model, _gemini._GONE_SECONDS)
            elif _gemini.is_unavailable_error(msg):
                _gemini._cool(candidate_model, _gemini._UNAVAILABLE_SECONDS)

    if not raw_bytes:
        reason = last_err or "no Nano Banana image model returned image data"
        if _gemini.is_quota_error(reason):
            reason = (
                "Gemini Nano Banana image generation quota was exceeded (429 RESOURCE_EXHAUSTED) "
                "for the configured API key"
            )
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
    _log(player, f"Image ready in {elapsed_ms} ms -> {out_path}")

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
        "Generates a new image/picture/artwork from a text prompt using Gemini's "
        "Nano Banana image model, saves it as a PNG in outputs/, and opens it "
        "automatically on screen. Use whenever the user asks to create, draw, "
        "paint, illustrate, design, or generate an image, picture, photo, logo, "
        "or wallpaper. Returns the exact saved PNG `path` so follow-up actions "
        "(such as setting it as wallpaper via desktop_control or closing it via "
        "video_player action='stop') can reference it directly."
    ),
    "brief": (
        "Generate an image from a text prompt via Gemini Nano Banana, save it "
        "as a PNG in outputs/, and show it on screen."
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
