"""
EVARIS action — high-precision image generation via Gemini or local SDXL GPU.

Pipeline order:
1. Optional fast prompt & negative-prompt refinement via Gemini's text API
   (turning terse requests into detailed visual compositions while failing
   open to the raw prompt if Gemini text is offline or out of quota).
2. Gemini Nano Banana image models via ``google-genai`` when a billed key has
   image quota.
3. Automatic ₹0 local GPU fallback via ``diffusers`` using
   ``Lykon/dreamshaper-xl-v2-turbo`` (1024px SDXL, dual CLIP text encoders,
   ``DPMSolverMultistepScheduler``, CFG + negative prompts, CPU offload for
   safe 8 GB VRAM execution).

Saves each result as a PNG inside ``outputs/`` and displays it automatically on
screen (via EVARIS's HUD ``player.show_image`` or the OS viewer fallback).
"""
from __future__ import annotations

import base64
import gc
import importlib.util
import io
import os
import platform
import re
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from core import gemini as _gemini
from core import outcome
from core.input_arbiter import arbiter
from memory.config_manager import get_base_dir, get_gemini_key

_REQUEST_TIMEOUT_MS = 90_000
_REFINE_TIMEOUT_MS = 6_000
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

DEFAULT_LOCAL_MODEL = "Lykon/dreamshaper-xl-v2-turbo"
FAST_LOCAL_MODEL = "stabilityai/sd-turbo"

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
    "dreamshaper": DEFAULT_LOCAL_MODEL,
    "dreamshaper-xl": DEFAULT_LOCAL_MODEL,
    "sdxl": DEFAULT_LOCAL_MODEL,
    "local": DEFAULT_LOCAL_MODEL,
    "sd-turbo": FAST_LOCAL_MODEL,
}

# Native ~1 MP SDXL resolutions (all multiples of 64 for sharp attention)
_SDXL_DIMS: dict[str, tuple[int, int]] = {
    "": (1024, 1024),
    "1:1": (1024, 1024),
    "16:9": (1344, 768),
    "9:16": (768, 1344),
    "4:3": (1152, 896),
    "3:4": (896, 1152),
    "3:2": (1216, 832),
    "2:3": (832, 1216),
    "21:9": (1472, 640),
    "4:5": (896, 1088),
    "5:4": (1088, 896),
}

# Compact 512px resolutions for legacy fast `sd-turbo` fallback if explicitly requested
_SD_TURBO_DIMS: dict[str, tuple[int, int]] = {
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

_VALID_ASPECT_RATIOS = frozenset(_SDXL_DIMS.keys()) - {""}

_DEFAULT_NEGATIVE_PROMPT = (
    "blurry, out of focus, low resolution, deformed anatomy, extra limbs, "
    "extra heads, duplicate subject, mutated hands, distorted face, watermark, "
    "text artifact, cluttered chaotic background, jpeg artifacts"
)

_REFINE_INSTRUCTION = (
    "You convert a user's image request into a precise text-to-image prompt for "
    "DreamShaper XL (SDXL). Return ONLY strict JSON with two string keys: "
    '"prompt" and "negative_prompt".\n'
    "Rules:\n"
    "1. Preserve EVERY concrete detail requested by the user (subject, count, "
    "species, colors, pose, clothing, text in quotes, style, setting). Never "
    "swap the subject or invent contradictory elements.\n"
    "2. If the user's input is short or vague, expand it cleanly into 35-65 "
    "vivid English words describing subject focus, clear single-subject framing, "
    "textures, lighting, color palette, and depth of field. Avoid meaningless "
    "spam buzzwords like '8k uhd masterpiece'.\n"
    "3. If the user's input is non-English, translate it into natural English "
    "(keeping any quoted literal text intact).\n"
    "4. Tailor negative_prompt concisely to prevent artifacts likely for that scene."
)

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
        if not mapped.startswith("gemini"):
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


def _refine_prompt_with_gemini(
    prompt: str, negative_prompt: str = "", api_key: str = "",
) -> tuple[str, str]:
    """Enrich short or plain user prompts via Gemini's text API (`FAST` ladder).

    Fails open in zero milliseconds to the caller's original prompt plus the
    default negative prompt if Gemini text is unconfigured or unavailable.
    """
    neg = (negative_prompt or _DEFAULT_NEGATIVE_PROMPT).strip()
    if not api_key:
        return prompt, neg

    # Already rich, detailed prompts (> 35 words) don't need rewriting unless non-ASCII.
    is_ascii = all(ord(ch) < 128 for ch in prompt)
    if is_ascii and len(prompt.split()) >= 35:
        return prompt, neg

    try:
        from google.genai import types as gtypes

        cfg = gtypes.GenerateContentConfig(
            system_instruction=_REFINE_INSTRUCTION,
            temperature=0.35,
        )
        data = _gemini.as_json(
            f"User image request: {prompt}",
            tier="gemini-3.5-flash-lite",
            config=cfg,
            timeout_ms=_REFINE_TIMEOUT_MS,
            key=api_key,
            default=None,
        )
        if isinstance(data, dict):
            refined = str(data.get("prompt") or "").strip()
            ref_neg = str(data.get("negative_prompt") or "").strip()
            if refined:
                merged_neg = ", ".join(p for p in (negative_prompt.strip(), ref_neg) if p) or neg
                return refined, merged_neg
    except Exception as exc:
        print(f"[ImageGenerator] Prompt refinement skipped: {exc}")

    return prompt, neg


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


def unload_local_pipeline() -> None:
    """Drop any cached in-process diffusers pipeline and free CUDA cache."""
    global _LOCAL_PIPE, _LOCAL_PIPE_KEY
    with _LOCAL_LOCK:
        pipe = _LOCAL_PIPE
        _LOCAL_PIPE = None
        _LOCAL_PIPE_KEY = None
    if pipe is not None:
        del pipe
        gc.collect()
        try:
            if "torch" in sys.modules:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        except Exception:
            pass


def _resolve_local_model_id(preferred_model: str = "") -> str:
    model_id = _MODEL_ALIASES.get(preferred_model.lower(), preferred_model) if preferred_model else ""
    if not model_id or model_id.startswith("gemini"):
        return DEFAULT_LOCAL_MODEL
    return model_id


def _load_local_pipeline(model_id: str, device: str) -> Any:
    """Load and configure the `diffusers` pipeline for low peak VRAM."""
    global _LOCAL_PIPE, _LOCAL_PIPE_KEY

    import diffusers
    import torch
    from diffusers import AutoPipelineForText2Image, DPMSolverMultistepScheduler

    if sys.stderr is None or sys.stdout is None:
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("TQDM_DISABLE", "1")

    key = (model_id, device)
    if _LOCAL_PIPE is not None and _LOCAL_PIPE_KEY == key:
        return _LOCAL_PIPE

    # Drop previous cached pipeline if user switched local models
    if _LOCAL_PIPE is not None:
        _LOCAL_PIPE = None
        _LOCAL_PIPE_KEY = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    dtype = torch.float16 if device == "cuda" else torch.float32
    cache_dir = str(_local_cache_dir())
    kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "cache_dir": cache_dir,
        "low_cpu_mem_usage": True,
    }
    if "sd-turbo" in model_id.lower() and "xl" not in model_id.lower():
        kwargs["safety_checker"] = None
        kwargs["requires_safety_checker"] = False
    if device == "cuda":
        kwargs["variant"] = "fp16"

    try:
        pipe = AutoPipelineForText2Image.from_pretrained(model_id, **kwargs)
    except Exception:
        # Fallback if model repo lacks an explicit fp16 variant tag or low_cpu_mem_usage
        kwargs.pop("variant", None)
        try:
            pipe = AutoPipelineForText2Image.from_pretrained(model_id, **kwargs)
        except Exception:
            kwargs.pop("low_cpu_mem_usage", None)
            pipe = AutoPipelineForText2Image.from_pretrained(model_id, **kwargs)

    # DreamShaper XL v2 Turbo recommends DPMSolverMultistepScheduler
    if "dreamshaper" in model_id.lower() and hasattr(pipe, "scheduler"):
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    if hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()
    if hasattr(pipe, "set_progress_bar_config"):
        pipe.set_progress_bar_config(disable=True)

    # Sequential stage offloading keeps peak 1024px SDXL VRAM safely inside 8 GB.
    if device == "cuda":
        pipe.enable_model_cpu_offload()

    _LOCAL_PIPE = pipe
    _LOCAL_PIPE_KEY = key
    return pipe


def _generate_local_inproc(
    prompt: str,
    ratio: str,
    preferred_model: str = "",
    negative_prompt: str = "",
) -> tuple[bytes, str, str]:
    """Generate a high-precision PNG in-process via PyTorch + `diffusers`."""
    try:
        import torch
    except ImportError:
        return b"", "", "PyTorch is not installed for local image generation"

    try:
        import diffusers  # noqa: F401
    except ImportError:
        return b"", "", "diffusers is not installed (run: pip install diffusers accelerate)"

    model_id = _resolve_local_model_id(preferred_model)
    is_sd_turbo_small = model_id == FAST_LOCAL_MODEL
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if is_sd_turbo_small:
        width, height = _SD_TURBO_DIMS.get(ratio, (512, 512))
        steps, guidance = 4, 0.0
        neg = None
    elif "dreamshaper" in model_id.lower():
        width, height = _SDXL_DIMS.get(ratio, (1024, 1024))
        steps, guidance = 8, 2.0
        neg = negative_prompt or _DEFAULT_NEGATIVE_PROMPT
    elif "turbo" in model_id.lower():
        width, height = _SDXL_DIMS.get(ratio, (1024, 1024))
        steps, guidance = 6, 1.5
        neg = negative_prompt or _DEFAULT_NEGATIVE_PROMPT
    else:
        width, height = _SDXL_DIMS.get(ratio, (1024, 1024))
        steps, guidance = 20, 6.5
        neg = negative_prompt or _DEFAULT_NEGATIVE_PROMPT

    with _LOCAL_LOCK:
        pipe = _load_local_pipeline(model_id, device)
        result = None
        image = None
        try:
            call_kwargs: dict[str, Any] = {
                "prompt": prompt,
                "num_inference_steps": steps,
                "guidance_scale": guidance,
                "width": width,
                "height": height,
            }
            if neg:
                call_kwargs["negative_prompt"] = neg
            with torch.inference_mode():
                result = pipe(**call_kwargs)
            image = result.images[0]
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            return buf.getvalue(), model_id, ""
        finally:
            del result, image, pipe
            if device == "cuda":
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass


def _generate_local(
    prompt: str,
    ratio: str,
    preferred_model: str = "",
    negative_prompt: str = "",
) -> tuple[bytes, str, str]:
    """Generate a high-precision PNG locally via an isolated worker process.

    Running PyTorch + DreamShaper XL in a short-lived worker subprocess ensures
    the OS reclaims 100% of the ~7 GB weights, CUDA DLLs, and WDDM commit when
    generation finishes, keeping EVARIS's resident RAM minimal.
    """
    from actions._local_worker import is_in_worker, run_worker_task

    if is_in_worker():
        return _generate_local_inproc(
            prompt=prompt,
            ratio=ratio,
            preferred_model=preferred_model,
            negative_prompt=negative_prompt,
        )

    if importlib.util.find_spec("torch") is None:
        return b"", "", "PyTorch is not installed for local image generation"
    if importlib.util.find_spec("diffusers") is None:
        return b"", "", "diffusers is not installed (run: pip install diffusers accelerate)"

    model_id = _resolve_local_model_id(preferred_model)
    fd, tmp_png = tempfile.mkstemp(prefix="evaris_sdxl_", suffix=".png")
    os.close(fd)
    out_path = Path(tmp_png)
    start_epoch = arbiter.epoch
    try:
        res = run_worker_task(
            {
                "kind": "sdxl",
                "prompt": prompt,
                "ratio": ratio,
                "preferred_model": preferred_model,
                "negative_prompt": negative_prompt,
                "out_png_path": str(out_path),
            },
            timeout_s=360.0,
            cancel_check=lambda: arbiter.epoch != start_epoch,
        )
        if res.get("ok") and out_path.is_file():
            raw = out_path.read_bytes()
            if raw:
                return raw, str(res.get("model") or model_id), ""
        return b"", str(res.get("model") or ""), str(res.get("error") or "local generation failed")
    finally:
        try:
            out_path.unlink(missing_ok=True)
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
    negative_prompt: str = "",
    refine_prompt: bool = True,
    output_dir: str | Path | None = None,
    open_image: bool = True,
    open_external: bool = False,
    parameters: dict | None = None,
    player: Any = None,
    response: Any = None,
    speak: Any = None,
    session_memory: Any = None,
) -> str:
    """Generate a high-precision image from `prompt`, save as PNG in `outputs/`, and show it.

    Automatically refines short prompts with Gemini's free text API when
    available, tries Gemini Nano Banana when billing/quota allows, and falls
    back cleanly to local RTX GPU SDXL generation (`Lykon/dreamshaper-xl-v2-turbo`).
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
    neg_prompt = str(negative_prompt or params.get("negative_prompt") or "").strip()
    want_refine = refine_prompt if "refine_prompt" not in params else bool(params["refine_prompt"])
    want_open = open_image if "open_image" not in params else bool(params["open_image"])
    want_ext = open_external or bool(params.get("open_external", False))

    api_key = _resolve_api_key()
    gen_prompt = prompt_text
    gen_neg = neg_prompt or _DEFAULT_NEGATIVE_PROMPT
    if want_refine and api_key:
        gen_prompt, gen_neg = _refine_prompt_with_gemini(prompt_text, neg_prompt, api_key)

    _log(player, f"Generating image for: {prompt_text[:80]}")
    if gen_prompt != prompt_text:
        print(f"[ImageGenerator] Refined prompt: {gen_prompt}")

    t0 = time.monotonic()
    raw_bytes = b""
    used_model = ""
    text_note = ""
    gemini_err = ""
    local_err = ""

    resolved_pref = _MODEL_ALIASES.get(pref_model.lower(), pref_model) if pref_model else ""
    explicit_local = bool(resolved_pref) and not resolved_pref.startswith("gemini")
    if not explicit_local and api_key:
        raw_bytes, used_model, text_note, gemini_err = _generate_gemini(
            gen_prompt, ratio, pref_model, api_key,
        )

    if not raw_bytes:
        try:
            raw_bytes, used_model, local_err = _generate_local(
                gen_prompt, ratio, pref_model, negative_prompt=gen_neg,
            )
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
        "Generates a crisp, high-resolution image from a text prompt using "
        "Gemini Nano Banana or local DreamShaper XL GPU generation, saves it as "
        "a PNG in outputs/, and opens it automatically on screen. Use whenever "
        "the user asks to create, draw, paint, illustrate, design, or generate "
        "an image, picture, photo, logo, or wallpaper. Put rich concrete visual "
        "details in 'prompt' (subject, action, lighting, composition, style). "
        "Returns the exact saved PNG `path` for follow-up tools such as "
        "desktop_control wallpaper or video_player action='stop'."
    ),
    "brief": "Generate a PNG image from a prompt and show it on screen.",
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "prompt": {
                "type": "STRING",
                "description": (
                    "Detailed English description of subject, pose, setting, "
                    "colors, lighting, framing, and style."
                ),
            },
            "aspect_ratio": {
                "type": "STRING",
                "description": "1:1, 16:9, 9:16, 4:3, or 3:4.",
                "enum": ["1:1", "16:9", "9:16", "4:3", "3:4"],
            },
        },
        "required": ["prompt"],
    },
    "handler": generate_image,
}
