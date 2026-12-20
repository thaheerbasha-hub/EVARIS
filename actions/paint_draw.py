"""actions/paint_draw.py — draw anything accurately in MS Paint using live cursor control.

Pipeline:
1. Acquire clean, single-subject, black-on-white line art:
   - Existing `image_path` if supplied, OR
   - `actions.image_generator.generate_image()` with a clean coloring-book /
     continuous-ink prompt (Gemini Nano Banana if billed, else cached local
     RTX GPU DreamShaper XL v2 Turbo), OR
   - Fallback LLM polyline strokes via `core.gemini` if raster generation is
     unavailable or `mode='svg'`.
2. Convert the artwork to smooth, ordered, single-pass centerline strokes via
   `core.stroke_engine` (morphological skeletonization + junction-aware
   tracing + Chaikin/RDP smoothing + greedy nearest-neighbor TSP ordering).
3. Launch or focus MS Paint (`mspaint.exe`), maximize it cleanly, detect the
   EXACT pure-white drawing canvas rectangle in logical screen coordinates
   (works in Windows 11 Paint Light AND Dark mode), optionally select the
   Pencil tool and Black color, and clear old artwork if requested.
4. Replay every stroke live on Paint's canvas with tagged Win32 `SendInput`
   (`core.screenact.draw_strokes`), strictly clamped inside the canvas and
   continuously yielding to Stop, Escape, Alt+Tab, or physical mouse/keyboard input.
5. Verify actual ink landed on the canvas via `core.live_screen`.
"""
from __future__ import annotations

import ctypes
import os
import platform
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from core import outcome, screenact, screenview
from core.input_arbiter import ActionCancelled, arbiter
from core.live_screen import live_screen

if TYPE_CHECKING:
    import numpy as np
    from core.stroke_engine import StrokePlan

_IS_WIN = platform.system() == "Windows"

_LINE_ART_TEMPLATE = (
    "minimalist clean black ink line art drawing of {subject}, centered single subject, "
    "clearly recognizable silhouette and accurate proportions, bold crisp continuous "
    "black outlines, plain pure solid flat white background #FFFFFF, coloring book "
    "illustration style, clean vector line drawing, minimal interior detail lines, "
    "full subject completely visible with white margin around it, no shading, no "
    "gradients, no shadows, no hatching, no texture, no background scenery"
)

_LINE_ART_NEGATIVE = (
    "shading, crosshatching, stippling, gradients, shadows, gray background, colored "
    "fill, photograph, realistic fur, messy sketch, scribbles, noise, border, frame, "
    "text, letters, signature, watermark, cropped, cut off, extra limbs, distorted "
    "anatomy, duplicate subject, busy background, scenery"
)

_SVG_PROMPT = (
    "Draw a clean, recognizable minimalist line-art illustration of: {subject!r}.\n"
    "Output ONLY strict JSON containing 8 to 40 smooth ordered polyline strokes "
    "with coordinates normalized in [0, 1000] (origin top-left, keep subject centered "
    "with margin [100..900]):\n"
    '{{"strokes": [[[x1,y1],[x2,y2],...], ...]}}\n'
    "Use accurate proportions, curved outlines approximated with enough points so arcs "
    "look smooth (ears, head, trunk, legs, wheels, petals, etc.), and include clear "
    "identifying features (eye, tusk, tail, etc.). No prose, no markdown fences."
)


def _log(player: Any, msg: str) -> None:
    print(f"[PaintDraw] {msg}")
    writer = getattr(player, "write_log", None)
    if callable(writer):
        try:
            writer(f"SYS: {msg}")
        except Exception:
            pass


# ---------------------------------------------------------------------------
# MS Paint window management (Windows)
# ---------------------------------------------------------------------------
if _IS_WIN:
    from ctypes import wintypes

    _u32 = ctypes.WinDLL("user32", use_last_error=True)
    _SW_RESTORE = 9
    _SW_MAXIMIZE = 3

    class _RECT(ctypes.Structure):
        _fields_ = [
            ("left", wintypes.LONG), ("top", wintypes.LONG),
            ("right", wintypes.LONG), ("bottom", wintypes.LONG),
        ]

    _u32.IsWindowVisible.argtypes = [wintypes.HWND]
    _u32.IsWindowVisible.restype = wintypes.BOOL
    _u32.IsIconic.argtypes = [wintypes.HWND]
    _u32.IsIconic.restype = wintypes.BOOL
    _u32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    _u32.GetWindowTextLengthW.restype = ctypes.c_int
    _u32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    _u32.GetWindowTextW.restype = ctypes.c_int
    _u32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    _u32.GetWindowThreadProcessId.restype = wintypes.DWORD
    _u32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(_RECT)]
    _u32.GetWindowRect.restype = wintypes.BOOL
    _u32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    _u32.ShowWindow.restype = wintypes.BOOL
    _u32.SetForegroundWindow.argtypes = [wintypes.HWND]
    _u32.SetForegroundWindow.restype = wintypes.BOOL
    _u32.BringWindowToTop.argtypes = [wintypes.HWND]
    _u32.BringWindowToTop.restype = wintypes.BOOL


def _find_paint_hwnd() -> tuple[int, tuple[int, int, int, int]]:
    """Return (hwnd, (l, t, w, h)) for the largest visible MS Paint window, or (0, ...)."""
    if not _IS_WIN:
        return 0, (0, 0, 0, 0)
    import psutil

    best_hwnd = 0
    best_rect = (0, 0, 0, 0)
    best_area = 0
    pid_cache: dict[int, str] = {}

    cb_type = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)

    def visit(hwnd, _lp):
        nonlocal best_hwnd, best_rect, best_area
        try:
            if not _u32.IsWindowVisible(hwnd):
                return True
            pid_w = wintypes.DWORD(0)
            _u32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_w))
            pid = int(pid_w.value)
            if pid not in pid_cache:
                try:
                    pid_cache[pid] = psutil.Process(pid).name().lower()
                except Exception:
                    pid_cache[pid] = ""
            if pid_cache[pid] != "mspaint.exe":
                return True
            length = _u32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            _u32.GetWindowTextW(hwnd, buf, length + 1)
            title = (buf.value or "").strip()
            if not title:
                return True
            rc = _RECT()
            if _u32.GetWindowRect(hwnd, ctypes.byref(rc)):
                w, h = int(rc.right - rc.left), int(rc.bottom - rc.top)
                area = max(0, w) * max(0, h)
                # Also match iconic Paint window so we can restore it
                if _u32.IsIconic(hwnd) and best_hwnd == 0:
                    best_hwnd = int(hwnd)
                    best_rect = (0, 0, 0, 0)
                elif w >= 200 and h >= 150 and area > best_area:
                    best_area = area
                    best_hwnd = int(hwnd)
                    best_rect = (int(rc.left), int(rc.top), w, h)
        except Exception:
            pass
        return True

    _u32.EnumWindows(cb_type(visit), 0)
    return best_hwnd, best_rect


def _focus_and_maximize_paint(hwnd: int) -> tuple[int, int, int, int]:
    """Raise and maximize MS Paint cleanly, returning its settled window rect."""
    if not _IS_WIN or not hwnd:
        return (0, 0, 0, 0)
    try:
        if _u32.IsIconic(hwnd):
            _u32.ShowWindow(hwnd, _SW_RESTORE)
            time.sleep(0.15)
        _u32.ShowWindow(hwnd, _SW_MAXIMIZE)
        # Brief Alt pulse lets Windows relax foreground lock when Paint was launched from BG
        try:
            screenact._win_vk(0x12, down=True)
            screenact._win_vk(0x12, down=False)
        except Exception:
            pass
        _u32.BringWindowToTop(hwnd)
        _u32.SetForegroundWindow(hwnd)
    except Exception:
        pass
    time.sleep(0.45)
    rc = _RECT()
    if _u32.GetWindowRect(hwnd, ctypes.byref(rc)):
        w, h = int(rc.right - rc.left), int(rc.bottom - rc.top)
        if w > 100 and h > 100:
            # Clamp slightly inside monitor if Windows reports -8px resize borders
            return (max(0, int(rc.left)), max(0, int(rc.top)), w, h)
    return (0, 0, 0, 0)


def _ensure_paint_open(*, timeout_s: float = 10.0) -> tuple[int, tuple[int, int, int, int], bool]:
    """Return (hwnd, win_rect, freshly_launched). Never uses a shell."""
    if not _IS_WIN:
        return 0, (0, 0, 0, 0), False

    hwnd, _ = _find_paint_hwnd()
    fresh = False
    if not hwnd:
        exe = shutil.which("mspaint.exe") or shutil.which("mspaint")
        if exe:
            subprocess.Popen([exe], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            fresh = True
        else:
            # Microsoft Store alias fallback
            alias = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WindowsApps" / "mspaint.exe"
            if alias.exists():
                subprocess.Popen([str(alias)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                fresh = True
            else:
                return 0, (0, 0, 0, 0), False

        deadline = time.monotonic() + max(2.0, timeout_s)
        while time.monotonic() < deadline:
            if arbiter.is_cancelled():
                return 0, (0, 0, 0, 0), fresh
            hwnd, _ = _find_paint_hwnd()
            if hwnd:
                break
            time.sleep(0.25)

    if not hwnd:
        return 0, (0, 0, 0, 0), fresh

    # Give a brand-new Win11 Paint window time to initialize its canvas & ribbon
    if fresh:
        time.sleep(1.0)
    win_rect = _focus_and_maximize_paint(hwnd)
    return hwnd, win_rect, fresh


# ---------------------------------------------------------------------------
# Exact pure-white canvas detection inside MS Paint (Light & Dark mode safe)
# ---------------------------------------------------------------------------
def _grab_window_bgr(win_rect: tuple[int, int, int, int]) -> tuple[Optional[np.ndarray], tuple[int, int, int, int], float]:
    """Get a fresh BGR frame covering the Paint window."""
    import numpy as np

    live_screen.ensure_started(wait_first_frame_s=0.6)
    live_screen.boost(4.0)
    time.sleep(0.18)
    fr, bgr = live_screen.latest_with_bgr()
    if fr is not None and bgr is not None:
        mon = fr.monitor_rect
        return bgr, (mon["left"], mon["top"], mon["width"], mon["height"]), fr.px_per_logical
    # Fallback direct mss grab if live_screen didn't yield a frame
    import mss
    factory = getattr(mss, "MSS", None) or mss.mss
    with factory() as sct:
        mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
        shot = sct.grab(mon)
        bgra = np.frombuffer(shot.bgra, dtype=np.uint8).reshape(shot.height, shot.width, 4)
        bgr = np.ascontiguousarray(bgra[:, :, :3])
        px = (bgr.shape[1] / float(mon["width"])) if mon["width"] else 1.0
        return bgr, (int(mon["left"]), int(mon["top"]), int(mon["width"]), int(mon["height"])), px


def detect_paint_canvas(
    win_rect: tuple[int, int, int, int],
    *,
    bgr: Optional[np.ndarray] = None,
    mon_rect: Optional[tuple[int, int, int, int]] = None,
    px_per_logical: float = 1.0,
) -> tuple[tuple[int, int, int, int], float]:
    """Detect the exact drawable white canvas rect inside MS Paint.

    Returns (canvas_rect_logical, non_white_fraction_inside_canvas).
    """
    wl, wt, ww, wh = win_rect
    if bgr is None or mon_rect is None:
        bgr, mon_rect, px_per_logical = _grab_window_bgr(win_rect)

    import cv2
    import numpy as np

    # Conservative fallback if pixel read fails
    fallback = (
        wl + max(40, int(ww * 0.08)),
        wt + max(130, int(wh * 0.18)),
        max(200, int(ww * 0.84)),
        max(150, int(wh * 0.72)),
    )
    if bgr is None or mon_rect is None:
        return fallback, 0.0

    ml, mt, mw, mh = mon_rect
    # Search strictly below the top ribbon (~13% height) and above the bottom status bar (~4%)
    search_top = wt + max(110, int(wh * 0.13))
    search_bot = wt + wh - max(28, int(wh * 0.04))
    search_left = wl + 6
    search_right = wl + ww - 6

    x0 = max(0, int((search_left - ml) * px_per_logical))
    y0 = max(0, int((search_top - mt) * px_per_logical))
    x1 = min(bgr.shape[1], int((search_right - ml) * px_per_logical))
    y1 = min(bgr.shape[0], int((search_bot - mt) * px_per_logical))
    if x1 - x0 < 150 or y1 - y0 < 120:
        return fallback, 0.0

    roi = bgr[y0:y1, x0:x1]
    min_ch = roi.min(axis=2)
    max_ch = roi.max(axis=2)
    sat = max_ch - min_ch

    # Win11 Paint's actual canvas is pure #FFFFFF (even in Light Mode the backdrop is ~#F3F3F3).
    # Try strict pure white first, then slightly looser threshold if needed.
    best_box = None
    best_area = 0
    for thresh in (251, 244, 232):
        mask = ((min_ch >= thresh) & (sat <= 8)).astype(np.uint8) * 255
        n, _lbl, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
        for idx in range(1, n):
            bx = int(stats[idx, cv2.CC_STAT_LEFT])
            by = int(stats[idx, cv2.CC_STAT_TOP])
            bw = int(stats[idx, cv2.CC_STAT_WIDTH])
            bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
            area = bw * bh
            if bw >= 180 and bh >= 120 and area > best_area:
                best_area = area
                best_box = (bx, by, bw, bh)
        if best_box is not None and best_area >= 0.15 * roi.shape[0] * roi.shape[1]:
            break

    if best_box is None:
        return fallback, 0.0

    bx, by, bw, bh = best_box
    # Shrink slightly inward to avoid hitting Paint's canvas resize handles or border shadow
    pad = 10
    cl = int(round(ml + (x0 + bx) / px_per_logical)) + pad
    ct = int(round(mt + (y0 + by) / px_per_logical)) + pad
    cw = max(80, int(round(bw / px_per_logical)) - 2 * pad)
    ch = max(80, int(round(bh / px_per_logical)) - 2 * pad)

    sub = roi[by:by + bh, bx:bx + bw]
    non_white = float((sub.min(axis=2) < 235).mean()) if sub.size else 0.0
    return (cl, ct, cw, ch), non_white


def _select_paint_tool_and_black(canvas_rect: tuple[int, int, int, int]) -> None:
    """Best-effort UIA selection of Pencil tool + Black color in MS Paint ribbon."""
    try:
        view = screenview.look(budget_s=0.9, allow_ocr=False)
        if not view.usable:
            return
        # Select Pencil or Brush tool (Pencil yields razor-crisp uniform black ink lines!)
        for label in ("Pencil", "Brushes", "Brush"):
            hit = view.first(label, roles=(screenview.ROLE_BUTTON, screenview.ROLE_RADIO,
                                           screenview.ROLE_CHECKBOX, screenview.ROLE_MENUITEM),
                             interactable_only=True)
            if hit is not None and hit.top < canvas_rect[1]:
                screenact.click(hit)
                time.sleep(0.08)
                break
        # Select Black color swatch if visible in the ribbon (avoids drawing in white/yellow)
        black = view.first("Black", roles=(screenview.ROLE_BUTTON, screenview.ROLE_LISTITEM,
                                           screenview.ROLE_RADIO),
                           interactable_only=True)
        if black is not None and black.top < canvas_rect[1]:
            screenact.click(black)
            time.sleep(0.08)
    except Exception:
        pass


def _clear_paint_canvas(canvas_rect: tuple[int, int, int, int], hwnd: int) -> None:
    """Clear Paint canvas cleanly with Ctrl+A -> Delete (undoable, zero Save dialog)."""
    cl, ct, cw, ch = canvas_rect
    cx, cy = cl + cw // 2, ct + ch // 2
    screenact.click(screenact.Point(cx, cy, origin="element", label="Paint canvas"))
    time.sleep(0.08)
    screenact.press("ctrl+a")
    time.sleep(0.06)
    screenact.press("delete")
    time.sleep(0.18)


# ---------------------------------------------------------------------------
# Artwork acquisition (existing file -> line-art gen -> LLM vector fallback)
# ---------------------------------------------------------------------------
def _acquire_stroke_plan(
    subject: str,
    *,
    style: str,
    image_path: str,
    mode: str,
    player: Any,
) -> tuple[Optional[StrokePlan], str, str]:
    """Return (StrokePlan | None, source_label, error_or_empty)."""
    from core.stroke_engine import image_to_strokes

    # 1) Explicit user image file
    if image_path:
        p = Path(image_path).expanduser()
        if not p.is_file():
            return None, "", f"image file not found: {p}"
        try:
            plan = image_to_strokes(p, detail=style)
            if not plan.strokes:
                return None, "", "no drawable lines found in that image"
            return plan, f"image:{p.name}", ""
        except Exception as exc:
            return None, "", f"failed to trace {p.name}: {exc}"

    # 2) Direct LLM SVG/polyline mode if explicitly requested
    if mode == "svg":
        plan, err = _generate_svg_plan(subject)
        if plan is not None:
            return plan, "gemini-svg", ""
        return None, "", err or "SVG stroke generation failed"

    # 3) Primary high-accuracy pipeline: clean black-ink line art -> skeleton centerline
    gen_err = ""
    try:
        from actions.image_generator import generate_image
        prompt = _LINE_ART_TEMPLATE.format(subject=subject)
        _log(player, f"Preparing clean line art for '{subject}'...")
        res = generate_image(
            prompt=prompt,
            aspect_ratio="4:3",
            negative_prompt=_LINE_ART_NEGATIVE,
            refine_prompt=False,
            open_image=False,
            player=None,  # keep HUD quiet; paint_draw logs its own progress
        )
        # outcome.done() formats space-separated key=value (quoted if spaces exist).
        m = re.search(r'path="([^"]+)"', str(res)) or re.search(r'path=([^\s;]+)', str(res))
        saved_path = m.group(1).strip() if m else ""
        if not saved_path or not Path(saved_path).is_file():
            # Fallback: find newest PNG in outputs/ written in the last 30s
            out_dir = Path(__file__).resolve().parent.parent / "outputs"
            if out_dir.is_dir():
                now = time.time()
                recent = sorted(
                    (f for f in out_dir.glob("*.png") if now - f.stat().st_mtime < 30.0),
                    key=lambda f: f.stat().st_mtime,
                    reverse=True,
                )
                if recent:
                    saved_path = str(recent[0])

        if saved_path and Path(saved_path).is_file():
            plan = image_to_strokes(saved_path, detail=style)
            if plan.strokes:
                return plan, f"lineart:{Path(saved_path).name}", ""
            gen_err = "generated artwork contained no traceable lines"
        else:
            gen_err = f"image generator did not return a PNG ({str(res)[:120]})"
    except Exception as exc:
        gen_err = f"line-art generation failed: {exc}"

    # 4) Resilient fallback: ask Gemini for clean geometric polyline strokes
    _log(player, f"Using vector fallback for '{subject}' ({gen_err[:80]})")
    plan, svg_err = _generate_svg_plan(subject)
    if plan is not None:
        return plan, "gemini-svg-fallback", ""
    return None, "", f"{gen_err} | {svg_err}"


def _generate_svg_plan(subject: str) -> tuple[Optional[StrokePlan], str]:
    try:
        from core import gemini
        from core.stroke_engine import parse_polylines_json
        data = gemini.as_json(
            _SVG_PROMPT.format(subject=subject),
            tier=gemini.SMART,
            timeout_ms=25_000,
            default=None,
        )
        plan = parse_polylines_json(data)
        if plan is not None and plan.strokes:
            return plan, ""
        return None, "model did not return valid stroke polylines"
    except Exception as exc:
        return None, f"vector generation error: {exc}"


# ---------------------------------------------------------------------------
# Public action handler
# ---------------------------------------------------------------------------
def draw_in_paint(
    parameters: dict | None = None,
    response=None,
    player=None,
    session_memory=None,
) -> str:
    """Draw any subject accurately on MS Paint using live precision cursor strokes."""
    del response, session_memory
    if not _IS_WIN:
        return outcome.failed("draw_in_paint", "MS Paint automation is currently Windows-only")

    params = parameters or {}
    subject = str(params.get("subject") or params.get("prompt") or params.get("text") or "").strip()
    image_path = str(params.get("image_path") or params.get("path") or "").strip()
    style = str(params.get("style") or "outline").strip().lower()
    if style not in ("simple", "outline", "detailed"):
        style = "outline"
    speed = str(params.get("speed") or "balanced").strip().lower()
    if speed not in ("fast", "balanced", "precise"):
        speed = "balanced"
    clear_canvas = bool(params.get("clear_canvas", True))
    mode = str(params.get("mode") or "auto").strip().lower()

    if not subject and not image_path:
        return outcome.ask("draw_in_paint", "What would you like me to draw in Paint?")

    label = subject or Path(image_path).name

    # Step 1: Generate / vectorize BEFORE opening Paint so Paint stays snappy
    arbiter.clear_cancel()
    plan, source, err = _acquire_stroke_plan(
        subject, style=style, image_path=image_path, mode=mode, player=player,
    )
    if plan is None or not plan.strokes:
        return outcome.failed("draw_in_paint", err or "could not prepare drawing strokes", subject=label)

    if arbiter.is_cancelled():
        return outcome.failed("draw_in_paint", f"cancelled before opening Paint ({arbiter.stop_reason})")

    # Step 2: Open / focus / maximize MS Paint
    _log(player, f"Opening MS Paint to draw '{label}' ({len(plan.strokes)} strokes)...")
    hwnd, win_rect, fresh = _ensure_paint_open()
    if not hwnd or win_rect[2] < 100:
        return outcome.failed("draw_in_paint", "could not launch or focus MS Paint", subject=label)

    # Step 3: Detect exact white canvas bounds in logical screen space
    canvas_rect, non_white = detect_paint_canvas(win_rect)
    _select_paint_tool_and_black(canvas_rect)

    # Clear previous drawing only if not a brand-new blank Paint window
    if clear_canvas and not fresh and non_white >= 0.005:
        _clear_paint_canvas(canvas_rect, hwnd)
        canvas_rect, _ = detect_paint_canvas(win_rect)

    # Remember baseline frame before drawing to verify real ink landed
    live_screen.boost(25.0)
    before_fr = live_screen.latest()

    # Step 4: Map strokes cleanly into the detected canvas with generous margins
    from core.stroke_engine import map_strokes_to_canvas

    mapped = map_strokes_to_canvas(plan, canvas_rect, margin_frac=0.09, safety_px=12)
    if not mapped:
        return outcome.failed("draw_in_paint", "no strokes fit inside the Paint canvas", subject=label)

    _log(player, f"Drawing '{label}' live ({len(mapped)} strokes, speed={speed}) — move mouse or press Stop to interrupt.")

    # Step 5: Live-replay strokes with tagged Win32 SendInput + instant human yield
    act = screenact.draw_strokes(
        mapped,
        bounds=canvas_rect,
        speed=speed,
        expect_hwnd=hwnd,
    )

    if not act.ok:
        _log(player, f"Drawing stopped: {act.error}")
        return outcome.failed(
            "draw_in_paint",
            act.error or "drawing was interrupted",
            subject=label,
            detail=act.detail,
        )

    # Step 6: Verify ink visually on the live stream
    ink_note = ""
    if before_fr is not None:
        try:
            rep = live_screen.wait_for_change(
                before_fr.frame_id,
                region=canvas_rect,
                timeout_s=0.6,
            )
            if rep.changed:
                ink_note = f"verified ({rep.changed_frac * 100:.1f}% canvas updated)"
            else:
                ink_note = "unverified (no visible canvas change)"
        except Exception:
            pass

    _log(player, f"Finished drawing '{label}' ({act.detail}).")
    return outcome.done(
        "draw_in_paint",
        subject=label,
        source=source,
        strokes=len(mapped),
        detail=act.detail,
        canvas=f"{canvas_rect[2]}x{canvas_rect[3]}",
        verification=ink_note or "completed",
        verified=ink_note.startswith("verified") if ink_note else False,
    )


# ── Tool declaration (auto-discovered by core/action_loader.py) ──────────────
TOOL = {
    "name": "draw_in_paint",
    "tier": "core",
    "description": (
        "Draws ANY subject accurately live on MS Paint using EVARIS's precision "
        "cursor! Use whenever the user asks to draw, sketch, or paint something "
        "IN PAINT / MS PAINT (e.g. 'draw an elephant in Paint', 'sketch a cat on "
        "MS Paint', 'draw a sports car in Paint'). Generates crisp single-subject "
        "line art, traces smooth single-pass centerline strokes, opens/focuses MS "
        "Paint, detects the exact white canvas, selects black ink, and draws it "
        "stroke-by-stroke with the live cursor. Immediately yields if the user "
        "moves the mouse, presses a key, or clicks Stop. Do NOT use "
        "generate_image or repeated computer_control drags for MS Paint drawing "
        "requests — use draw_in_paint instead."
    ),
    "brief": "Draw any subject accurately live on MS Paint with the cursor.",
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "subject": {
                "type": "STRING",
                "description": (
                    "What to draw (e.g. 'elephant', 'cute cat', 'sports car', "
                    "'house with a tree', 'Iron Man helmet'). Be specific about pose if mentioned."
                ),
            },
            "style": {
                "type": "STRING",
                "description": "outline (default, clean bold ink) | simple (fast, fewer strokes) | detailed (extra interior lines)",
                "enum": ["simple", "outline", "detailed"],
            },
            "speed": {
                "type": "STRING",
                "description": "fast | balanced (default) | precise (finest curve density)",
                "enum": ["fast", "balanced", "precise"],
            },
            "clear_canvas": {
                "type": "BOOLEAN",
                "description": "Clear any existing artwork on the Paint canvas before drawing (default true).",
            },
            "image_path": {
                "type": "STRING",
                "description": "Optional path to an existing local image file to trace and draw in MS Paint.",
            },
            "mode": {
                "type": "STRING",
                "description": "auto (default: clean line art -> skeleton centerline strokes) | svg (direct vector strokes)",
                "enum": ["auto", "svg"],
            },
        },
        "required": [],
    },
    "handler": draw_in_paint,
}
