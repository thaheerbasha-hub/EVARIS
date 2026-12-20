"""
EVARIS action — generate interactive `.glb` / `.obj` 3D models via TripoSR.

Supports both:
- Text-to-3D: draws an isolated centered studio reference image via
  ``actions.image_generator`` (DreamShaper XL / Nano Banana) and converts it
  into a textured/vertex-colored 3D mesh with ``stabilityai/TripoSR``.
- Image-to-3D: converts an existing PNG/JPG path directly into a 3D mesh.

Saves the resulting ``.glb`` (or ``.obj``) inside ``outputs/`` and opens an
interactive rotatable 3D preview inside EVARIS's HUD viewport via
``player.show_3d_model`` (falling back to the OS viewer when run standalone).
"""
from __future__ import annotations

import gc
import importlib.util
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from core import outcome
from core.input_arbiter import arbiter
from memory.config_manager import get_base_dir

TRIPOSR_MODEL_ID = "stabilityai/TripoSR"
_VALID_FORMATS = frozenset({"glb", "obj"})

_TSR_LOCK = threading.Lock()
_TSR_MODEL: Any = None
_REMBG_SESSION: Any = None


def _hf_cache_dir() -> Path:
    d = get_base_dir() / "models" / "hf_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _u2net_dir() -> Path:
    d = get_base_dir() / "models" / "u2net"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _outputs_dir(custom_dir: str | Path | None = None) -> Path:
    d = Path(custom_dir) if custom_dir else (get_base_dir() / "outputs")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _build_output_path(label: str, fmt: str, outputs_dir: Path) -> Path:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", label.strip().lower()).strip("_")[:38]
    slug = slug or "model_3d"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cand = outputs_dir / f"{slug}_3d_{stamp}.{fmt}"
    n = 1
    while cand.exists():
        cand = outputs_dir / f"{slug}_3d_{stamp}_{n}.{fmt}"
        n += 1
    return cand


def _reference_prompt_for_3d(user_prompt: str) -> str:
    """Frame a user prompt cleanly for single-object TripoSR reconstruction."""
    clean = user_prompt.strip().rstrip(".")
    return (
        f"studio product photo of a single isolated {clean}, centered full object "
        f"visible from head to base, plain uniform light gray background, even soft "
        f"studio lighting, clean silhouette, front three-quarter view, sharp focus, "
        f"no floor clutter, no text, no watermark"
    )


def _prepare_triposr_image(img_path: Path):
    """Remove background and pad foreground onto 50% gray for TripoSR input."""
    global _REMBG_SESSION

    os.environ["U2NET_HOME"] = str(_u2net_dir())

    import numpy as np
    from PIL import Image
    import rembg
    from tsr.utils import remove_background, resize_foreground

    if _REMBG_SESSION is None:
        _REMBG_SESSION = rembg.new_session("u2net")

    with Image.open(img_path) as im:
        src = im.convert("RGBA")

    fg = remove_background(src, rembg_session=_REMBG_SESSION)
    fg = resize_foreground(fg, 0.85)
    arr = np.array(fg).astype(np.float32) / 255.0
    rgb = arr[:, :, :3] * arr[:, :, 3:4] + (1.0 - arr[:, :, 3:4]) * 0.5
    return Image.fromarray((rgb * 255.0).clip(0, 255).astype(np.uint8))


def _load_triposr():
    """Load and cache `stabilityai/TripoSR` on CPU RAM cleanly on E:\\."""
    global _TSR_MODEL
    from tsr.system import TSR

    if _TSR_MODEL is not None:
        return _TSR_MODEL

    cache_dir = str(_hf_cache_dir())
    os.environ.setdefault("HF_HUB_CACHE", cache_dir)
    model = TSR.from_pretrained(
        TRIPOSR_MODEL_ID,
        config_name="config.yaml",
        weight_name="model.ckpt",
        cache_dir=cache_dir,
    )
    model.renderer.set_chunk_size(8192)
    _TSR_MODEL = model
    return _TSR_MODEL


def unload_triposr_models() -> None:
    """Drop cached in-process TripoSR & rembg models and clear CUDA cache."""
    global _TSR_MODEL, _REMBG_SESSION
    with _TSR_LOCK:
        m = _TSR_MODEL
        _TSR_MODEL = None
        _REMBG_SESSION = None
    if m is not None:
        del m
    gc.collect()
    try:
        if "torch" in sys.modules:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    except Exception:
        pass


def _run_triposr_inproc(img_path: Path, resolution: int = 256):
    """Convert `img_path` into an upright vertex-colored `trimesh.Trimesh` in-process."""
    import torch
    from tsr.utils import to_gradio_3d_orientation

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cond_img = _prepare_triposr_image(img_path)

    with _TSR_LOCK:
        model = _load_triposr()
        try:
            model.to(device)
            with torch.no_grad():
                scene_codes = model([cond_img], device=device)
                meshes = model.extract_mesh(
                    scene_codes, has_vertex_color=True, resolution=int(resolution),
                )
            mesh = to_gradio_3d_orientation(meshes[0])
            return mesh
        finally:
            try:
                model.to("cpu")
            except Exception:
                pass
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass


def _run_triposr(img_path: Path, resolution: int = 256):
    """Convert `img_path` into an upright vertex-colored `trimesh.Trimesh`."""
    from actions._local_worker import is_in_worker, run_worker_task

    if is_in_worker():
        return _run_triposr_inproc(img_path, resolution=resolution)

    import trimesh

    fd, tmp_ply = tempfile.mkstemp(prefix="evaris_tsr_", suffix=".ply")
    os.close(fd)
    out_mesh = Path(tmp_ply)
    start_epoch = arbiter.epoch
    try:
        res = run_worker_task(
            {
                "kind": "triposr",
                "image_path": str(img_path),
                "resolution": int(resolution),
                "out_mesh_path": str(out_mesh),
            },
            timeout_s=360.0,
            cancel_check=lambda: arbiter.epoch != start_epoch,
        )
        if not res.get("ok") or not out_mesh.is_file():
            raise RuntimeError(str(res.get("error") or "TripoSR worker failed"))
        mesh = trimesh.load(str(out_mesh), process=False)
        if isinstance(mesh, trimesh.Scene):
            mesh = mesh.dump(concatenate=True)
        return mesh
    finally:
        try:
            out_mesh.unlink(missing_ok=True)
        except Exception:
            pass


def _parse_kv_path(tool_result: str) -> Optional[Path]:
    """Extract `path=...` returned by `actions.image_generator.generate_image`."""
    import shlex

    try:
        for tok in shlex.split(tool_result):
            if tok.startswith("path="):
                p = Path(tok[5:])
                if p.exists():
                    return p
    except Exception:
        pass
    m = re.search(r'path=("[^"]+"|\S+)', tool_result)
    if m:
        p = Path(m.group(1).strip('"'))
        if p.exists():
            return p
    return None


def _display_3d(path: Path, title: str, player: Any,
                open_external: bool = False) -> tuple[bool, bool]:
    from actions.image_generator import _open_with_os

    shown_hud = False
    opened_ext = False
    shower = getattr(player, "show_3d_model", None)
    if callable(shower):
        try:
            shower(str(path), title or path.name)
            shown_hud = True
        except Exception as exc:
            print(f"[Model3D] HUD show_3d_model failed: {exc}")

    if open_external or not shown_hud:
        opened_ext = _open_with_os(path)

    return shown_hud, opened_ext


def _log(player: Any, message: str) -> None:
    print(f"[Model3D] {message}")
    writer = getattr(player, "write_log", None)
    if callable(writer):
        try:
            writer(f"SYS: {message}")
        except Exception:
            pass


def generate_3d_model(
    prompt: str | dict = "",
    *,
    image_path: str = "",
    format: str = "",
    resolution: int = 256,
    output_dir: str | Path | None = None,
    open_preview: bool = True,
    open_external: bool = False,
    parameters: dict | None = None,
    player: Any = None,
    response: Any = None,
    speak: Any = None,
    session_memory: Any = None,
) -> str:
    """Generate a `.glb` / `.obj` 3D model from text `prompt` or `image_path`."""
    del response, speak, session_memory

    params = dict(parameters or {})
    if isinstance(prompt, dict):
        params = {**prompt, **params}
        prompt_text = str(params.get("prompt") or "").strip()
    else:
        prompt_text = str(prompt or params.get("prompt") or "").strip()

    img_arg = str(image_path or params.get("image_path") or "").strip()
    fmt = str(format or params.get("format") or "glb").strip().lower().lstrip(".")
    if fmt not in _VALID_FORMATS:
        fmt = "glb"

    res_grid = max(96, min(320, int(params.get("resolution", resolution) or 256)))
    want_open = open_preview if "open_preview" not in params else bool(params["open_preview"])
    want_ext = open_external or bool(params.get("open_external", False))

    if not prompt_text and not img_arg:
        return outcome.failed(
            "generate_3d_model",
            "provide either a text 'prompt' or an existing 'image_path'",
        )

    for pkg in ("trimesh", "skimage", "rembg", "einops", "omegaconf", "torch"):
        if importlib.util.find_spec(pkg) is None:
            return outcome.failed(
                "generate_3d_model",
                f"missing required 3D package '{pkg}' — install trimesh scikit-image rembg einops omegaconf",
            )

    t0 = time.monotonic()
    tmp_ref_dir: Optional[Path] = None
    src_image: Optional[Path] = None

    try:
        if img_arg:
            cand = Path(img_arg).expanduser()
            if not cand.is_file():
                return outcome.failed("generate_3d_model", f"image file not found: {img_arg}")
            src_image = cand
            label = prompt_text or cand.stem
            _log(player, f"Converting image '{cand.name}' to 3D mesh...")
        else:
            from actions import image_generator as ig

            label = prompt_text
            _log(player, f"Generating studio reference & 3D mesh for: {prompt_text[:80]}")
            tmp_ref_dir = Path(tempfile.mkdtemp(prefix="evaris_3d_ref_"))
            ref_res = ig.generate_image(
                _reference_prompt_for_3d(prompt_text),
                aspect_ratio="1:1",
                refine_prompt=False,
                output_dir=tmp_ref_dir,
                open_image=False,
                player=None,
            )
            src_image = _parse_kv_path(ref_res)
            if src_image is None:
                return outcome.failed(
                    "generate_3d_model",
                    f"could not generate 2D reference image ({ref_res})",
                )

        mesh = _run_triposr(src_image, resolution=res_grid)
        out_dir = _outputs_dir(output_dir)
        out_path = _build_output_path(label, fmt, out_dir)
        mesh.export(str(out_path))
    except Exception as exc:
        err = f"{type(exc).__name__}: {str(exc)[:180]}"
        _log(player, f"3D generation failed — {err}")
        return outcome.failed("generate_3d_model", err)
    finally:
        if tmp_ref_dir is not None:
            shutil.rmtree(tmp_ref_dir, ignore_errors=True)

    shown_hud = False
    opened_ext = False
    if want_open:
        shown_hud, opened_ext = _display_3d(
            out_path, title=label[:40], player=player, open_external=want_ext,
        )

    elapsed_ms = int((time.monotonic() - t0) * 1000)
    _log(player, f"3D model ready in {elapsed_ms} ms -> {out_path}")

    return outcome.done(
        "generate_3d_model",
        path=str(out_path),
        file=out_path.name,
        format=fmt,
        vertices=int(len(mesh.vertices)),
        faces=int(len(mesh.faces)),
        model=TRIPOSR_MODEL_ID,
        displayed_in_hud=shown_hud,
        opened_externally=opened_ext,
    )


# ── Tool declaration (auto-discovered by core/action_loader.py) ──────────────
TOOL = {
    "name": "generate_3d_model",
    "tier": "core",
    "description": (
        "Generates an interactive 3D model (.glb or .obj mesh) from a text "
        "description or existing image using TripoSR, saves it in outputs/, and "
        "opens a rotatable 3D preview right on screen. Use whenever the user asks "
        "to make, create, build, sculpt, or generate a 3D model, mesh, object, "
        "GLB, OBJ, or convert an image into 3D. Close the 3D preview with "
        "video_player action='stop'."
    ),
    "brief": (
        "Create a rotatable 3D model (.glb/.obj) from text or an image and show it on screen."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "prompt": {
                "type": "STRING",
                "description": (
                    "Description of the single 3D object to build (subject, shape, colors, materials)."
                ),
            },
            "image_path": {
                "type": "STRING",
                "description": "Optional path to an existing image file to convert directly to 3D.",
            },
            "format": {
                "type": "STRING",
                "description": "Output 3D format: 'glb' (default) or 'obj'.",
                "enum": ["glb", "obj"],
            },
        },
        "required": ["prompt"],
    },
    "handler": generate_3d_model,
}
