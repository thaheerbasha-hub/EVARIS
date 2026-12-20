"""core/live_screen.py — continuous, adaptive live desktop perception and visual grounding.

Replaces the old screenshot-action-screenshot polling loop with:

1. One persistent, low-overhead background capture stream (optional DXGI
   Desktop Duplication when `dxcam` is installed and healthy; otherwise a single
   reusable `mss.MSS()` handle with zero PNG encode/decode round-trips).
2. Adaptive frame rate and resolution driven by a tiny 96x54 diff thumbnail:
   - IDLE   : cheap ~2 Hz diff check, 0 JPEG encodes, 0 cloud frames/sec.
   - ACTIVE : ~5 Hz local tracking, 960x540 JPEG, up to 0.5 FPS cloud stream.
   - BURST  : ~11 Hz local tracking, 1280x720 JPEG, up to 1.0 FPS cloud stream
              during user-instructed screen actions and live verification.
3. Bounded ring buffer in RAM (~6–12 MB) storing frame metadata, cursor
   position, foreground window identity, dirty bounding box, and encoded JPEG.
4. Multi-stage visual grounding (`locate_element`):
   - Cached/live UIA accessibility tree with role + spatial relationship scoring.
   - Hybrid Set-of-Mark (SoM) cloud element-ID selection when multiple UIA
     candidates exist or labels don't match literally.
   - Normalized [0..1000] cloud bounding-box grounding on the latest live frame
     (multi-monitor & DPI-exact), plus optional ROI-only OCR center refinement.
5. Pre-click staleness guard (`verify_fresh`) and closed-loop post-action
   verification (`wait_for_change`) directly from the live frame stream.
6. Cloud Live API streaming helper (`stream_to_live_session`) pushing changed
   frames via `session.send_realtime_input(video=types.Blob(...))` at <= 1 FPS.

Never wakes the discrete GPU encoder continuously on hybrid laptops; optional
on-demand H.264 clip export uses PyAV (`h264_nvenc` / `libx264`) only if asked.
"""
from __future__ import annotations

import asyncio
import collections
import ctypes
import io
import json
import platform
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from core.appidentity import fold
from core.input_arbiter import arbiter
from core.lazyimport import installed

_IS_WIN = platform.system() == "Windows"
_HAS_MSS = installed("mss")
_HAS_CV2 = installed("cv2")
_HAS_PIL = installed("PIL")
_HAS_DXCAM = _IS_WIN and installed("dxcam")

if _HAS_CV2:
    import cv2
else:
    cv2 = None  # type: ignore[assignment]

# Adaptive capture / stream profiles
_THUMB_W, _THUMB_H = 96, 54
_DIFF_CELL_THRESHOLD = 10        # per-pixel delta to count a thumbnail cell as changed
_IDLE_DIFF_FLOOR = 1.2           # mean delta below this -> screen considered static
_IDLE_FRAC_FLOOR = 0.004         # changed fraction below this -> static

_IDLE_POLL_S = 0.45              # ~2.2 Hz cheap diff probe when static
_ACTIVE_POLL_S = 0.20            # 5 Hz local tracking while screen changes
_BURST_POLL_S = 0.085            # ~11.5 Hz during active interaction / verification

_ACTIVE_MAX_W, _ACTIVE_MAX_H, _ACTIVE_JPEG_Q = 960, 540, 68
_BURST_MAX_W, _BURST_MAX_H, _BURST_JPEG_Q = 1280, 720, 78
_JPEG_SOFT_CAP_BYTES = 110_000   # cap noisy/game frames to save bandwidth & tokens

_CLOUD_ACTIVE_INTERVAL_S = 2.0   # <= 0.5 FPS steady stream when screen changes
_CLOUD_BURST_INTERVAL_S = 1.0    # <= 1.0 FPS (Gemini Live API max video rate)

_UIA_CACHE_TTL_S = 2.0
_DEFAULT_BURST_S = 6.0
_RING_MAXLEN = 8


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------
@dataclass
class LiveFrame:
    """One captured frame in the bounded live ring buffer."""
    frame_id: int
    ts: float
    wall_time: float
    monitor_rect: dict[str, int]        # logical l, t, w, h of captured monitor
    raw_size: tuple[int, int]           # physical (w, h)
    px_per_logical: float
    cursor: tuple[int, int]             # logical mouse coords at capture time
    fg_hwnd: int
    fg_pid: int
    fg_app: str
    fg_title: str
    fg_rect: tuple[int, int, int, int]  # logical (l, t, w, h)
    diff_score: float                   # mean abs delta vs previous frame (0..255)
    changed_frac: float                 # fraction of screen changed (0..1)
    dirty_rect: Optional[tuple[int, int, int, int]]  # logical (l, t, w, h) or None
    thumb: np.ndarray                   # (54, 96) uint8 single-channel
    jpeg: bytes                         # encoded JPEG bytes at (jpeg_w, jpeg_h)
    jpeg_size: tuple[int, int]          # encoded (w, h)
    high_res: bool                      # True if encoded at BURST resolution
    grab_ms: float


@dataclass
class ChangeReport:
    """Measured visual / window change between two points on the live stream."""
    changed: bool
    reason: str
    window_changed: bool = False
    title_changed: bool = False
    diff_score: float = 0.0
    changed_frac: float = 0.0
    region_diff: float = 0.0
    dirty_rect: Optional[tuple[int, int, int, int]] = None
    elapsed_ms: float = 0.0
    frame_id: int = 0


@dataclass
class GroundedTarget:
    """A resolved on-screen target bound to the exact frame and window it came from."""
    description: str
    origin: str                          # "element" | "som" | "vision" | "ocr"
    point: tuple[int, int]               # logical (x, y)
    bbox: tuple[int, int, int, int]      # logical (left, top, width, height)
    frame_id: int
    captured_ts: float
    fg_hwnd: int
    fg_app: str
    fg_title: str
    fg_rect: tuple[int, int, int, int]
    element: Any = None                  # screenview.Element when origin in ("element","som")
    label: str = ""
    confidence: float = 1.0
    relation: str = ""


# ---------------------------------------------------------------------------
# Fast Win32 cursor & foreground metadata (microseconds, zero UIA overhead)
# ---------------------------------------------------------------------------
if _IS_WIN:
    from ctypes import wintypes

    class _WPOINT(ctypes.Structure):
        _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]

    class _WRECT(ctypes.Structure):
        _fields_ = [
            ("left", wintypes.LONG), ("top", wintypes.LONG),
            ("right", wintypes.LONG), ("bottom", wintypes.LONG),
        ]

    _u32 = ctypes.WinDLL("user32", use_last_error=True)
    _u32.GetCursorPos.argtypes = [ctypes.POINTER(_WPOINT)]
    _u32.GetCursorPos.restype = wintypes.BOOL
    _u32.GetForegroundWindow.argtypes = []
    _u32.GetForegroundWindow.restype = wintypes.HWND
    _u32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    _u32.GetWindowTextLengthW.restype = ctypes.c_int
    _u32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    _u32.GetWindowTextW.restype = ctypes.c_int
    _u32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    _u32.GetWindowThreadProcessId.restype = wintypes.DWORD
    _u32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(_WRECT)]
    _u32.GetWindowRect.restype = wintypes.BOOL


_proc_name_cache: dict[int, tuple[float, str]] = {}


def _fast_cursor() -> tuple[int, int]:
    if _IS_WIN:
        try:
            pt = _WPOINT()
            if _u32.GetCursorPos(ctypes.byref(pt)):
                return int(pt.x), int(pt.y)
        except Exception:
            pass
    try:
        import pyautogui
        x, y = pyautogui.position()
        return int(x), int(y)
    except Exception:
        return 0, 0


def _fast_foreground() -> tuple[int, int, str, str, tuple[int, int, int, int]]:
    """Return (hwnd, pid, app_name, title, rect) in microseconds on Windows."""
    if _IS_WIN:
        try:
            hwnd = _u32.GetForegroundWindow()
            if not hwnd:
                return 0, 0, "", "", (0, 0, 0, 0)
            hwnd_i = int(hwnd)
            length = _u32.GetWindowTextLengthW(hwnd)
            title = ""
            if length > 0:
                buf = ctypes.create_unicode_buffer(length + 1)
                _u32.GetWindowTextW(hwnd, buf, length + 1)
                title = buf.value or ""
            pid_w = wintypes.DWORD(0)
            _u32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_w))
            pid = int(pid_w.value)
            rect_t = (0, 0, 0, 0)
            rc = _WRECT()
            if _u32.GetWindowRect(hwnd, ctypes.byref(rc)):
                w, h = int(rc.right - rc.left), int(rc.bottom - rc.top)
                if w > 0 and h > 0:
                    rect_t = (int(rc.left), int(rc.top), w, h)
            now = time.monotonic()
            cached = _proc_name_cache.get(pid)
            if cached and now - cached[0] < 10.0:
                app = cached[1]
            else:
                app = ""
                try:
                    import psutil
                    app = str(psutil.Process(pid).name() or "")
                except Exception:
                    app = ""
                _proc_name_cache[pid] = (now, app)
                if len(_proc_name_cache) > 128:
                    cutoff = now - 30.0
                    for k in [k for k, v in _proc_name_cache.items() if v[0] < cutoff]:
                        _proc_name_cache.pop(k, None)
            return hwnd_i, pid, app, title, rect_t
        except Exception:
            return 0, 0, "", "", (0, 0, 0, 0)
    try:
        from core import screenview
        app, title, pid, handle = screenview._foreground()
        return int(handle or 0), int(pid or 0), app, title, (0, 0, 0, 0)
    except Exception:
        return 0, 0, "", "", (0, 0, 0, 0)


# ---------------------------------------------------------------------------
# Capture backends
# ---------------------------------------------------------------------------
class _MssBackend:
    """Persistent reusable mss.MSS() handle pinned to the capture thread."""

    name = "mss"

    def __init__(self) -> None:
        self._sct = None

    def _ensure(self):
        if self._sct is None:
            import mss
            factory = getattr(mss, "MSS", None) or mss.mss
            self._sct = factory()
        return self._sct

    def monitors(self) -> list[dict[str, int]]:
        sct = self._ensure()
        return [
            {
                "left": int(m["left"]),
                "top": int(m["top"]),
                "width": int(m["width"]),
                "height": int(m["height"]),
            }
            for m in sct.monitors
        ]

    def grab(self, mon: dict[str, int]) -> tuple[np.ndarray, float]:
        """Returns (BGR uint8 array, grab_ms)."""
        t0 = time.perf_counter()
        sct = self._ensure()
        shot = sct.grab({
            "left": int(mon["left"]),
            "top": int(mon["top"]),
            "width": int(mon["width"]),
            "height": int(mon["height"]),
        })
        bgra = np.frombuffer(shot.bgra, dtype=np.uint8).reshape(shot.height, shot.width, 4)
        # Drop alpha without full copy when resizing; callers only read [:3]
        bgr = bgra[:, :, :3]
        return bgr, (time.perf_counter() - t0) * 1000.0

    def close(self) -> None:
        sct, self._sct = self._sct, None
        if sct is not None:
            try:
                sct.close()
            except Exception:
                pass


class _DxgiBackend:
    """Optional DXGI Desktop Duplication backend via dxcam (Windows only)."""

    name = "dxgi"

    def __init__(self) -> None:
        self._cam = None
        self._mon: Optional[dict[str, int]] = None
        self._last_bgr: Optional[np.ndarray] = None

    @staticmethod
    def try_create() -> Optional["_DxgiBackend"]:
        if not _HAS_DXCAM:
            return None
        try:
            import dxcam
            cam = dxcam.create(output_color="BGR")
            frame = cam.grab()
            if frame is None:
                # Some static frames return None once; retry briefly
                time.sleep(0.05)
                frame = cam.grab()
            if frame is None or frame.size == 0:
                cam.release()
                return None
            # Reject all-black frames caused by Optimus adapter mismatch
            if float(frame[::16, ::16].mean()) < 0.5:
                cam.release()
                return None
            b = _DxgiBackend()
            b._cam = cam
            b._last_bgr = frame
            b._mon = {"left": 0, "top": 0, "width": int(frame.shape[1]), "height": int(frame.shape[0])}
            return b
        except Exception:
            return None

    def monitors(self) -> list[dict[str, int]]:
        if self._mon is not None:
            return [dict(self._mon), dict(self._mon)]
        return [{"left": 0, "top": 0, "width": 0, "height": 0}]

    def grab(self, mon: dict[str, int]) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        frame = self._cam.grab() if self._cam is not None else None
        if frame is not None:
            self._last_bgr = frame
        if self._last_bgr is None:
            raise RuntimeError("dxgi returned no frame")
        return self._last_bgr, (time.perf_counter() - t0) * 1000.0

    def close(self) -> None:
        cam, self._cam = self._cam, None
        if cam is not None:
            try:
                cam.release()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Image diff / encode helpers
# ---------------------------------------------------------------------------
def _make_thumb(bgr: np.ndarray) -> np.ndarray:
    """Fast 96x54 luminance proxy from green channel (~0.1 ms)."""
    g = bgr[::4, ::4, 1]
    if _HAS_CV2:
        return cv2.resize(g, (_THUMB_W, _THUMB_H), interpolation=cv2.INTER_NEAREST)
    # NumPy fallback
    ys = np.linspace(0, g.shape[0] - 1, _THUMB_H).astype(int)
    xs = np.linspace(0, g.shape[1] - 1, _THUMB_W).astype(int)
    return g[np.ix_(ys, xs)].copy()


def _diff_thumbs(
    a: np.ndarray,
    b: np.ndarray,
    mon: dict[str, int],
) -> tuple[float, float, Optional[tuple[int, int, int, int]]]:
    """Compare two 96x54 uint8 thumbnails -> (mean_diff, changed_frac, dirty_rect_logical)."""
    if a.shape != b.shape:
        return 255.0, 1.0, (mon["left"], mon["top"], mon["width"], mon["height"])
    delta = np.abs(a.astype(np.int16) - b.astype(np.int16))
    mean_diff = float(delta.mean())
    mask = delta >= _DIFF_CELL_THRESHOLD
    changed_frac = float(mask.mean())
    if changed_frac <= 0.0:
        return mean_diff, 0.0, None
    ys, xs = np.nonzero(mask)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    mw, mh = float(mon["width"]), float(mon["height"])
    left = int(mon["left"] + (x0 / _THUMB_W) * mw)
    top = int(mon["top"] + (y0 / _THUMB_H) * mh)
    right = int(mon["left"] + (x1 / _THUMB_W) * mw)
    bottom = int(mon["top"] + (y1 / _THUMB_H) * mh)
    return mean_diff, changed_frac, (left, top, max(1, right - left), max(1, bottom - top))


def _region_diff(
    a: np.ndarray,
    b: np.ndarray,
    mon: dict[str, int],
    region: tuple[int, int, int, int],
    pad_px: int = 16,
) -> float:
    """Mean abs diff inside a logical screen rectangle projected onto the 96x54 thumbnail."""
    if a.shape != b.shape or mon["width"] <= 0 or mon["height"] <= 0:
        return 255.0
    rl, rt, rw, rh = region
    x0 = max(0, int(((rl - pad_px) - mon["left"]) / mon["width"] * _THUMB_W))
    y0 = max(0, int(((rt - pad_px) - mon["top"]) / mon["height"] * _THUMB_H))
    x1 = min(_THUMB_W, max(x0 + 1, int(((rl + rw + pad_px) - mon["left"]) / mon["width"] * _THUMB_W) + 1))
    y1 = min(_THUMB_H, max(y0 + 1, int(((rt + rh + pad_px) - mon["top"]) / mon["height"] * _THUMB_H) + 1))
    sub_a = a[y0:y1, x0:x1].astype(np.int16)
    sub_b = b[y0:y1, x0:x1].astype(np.int16)
    if sub_a.size == 0:
        return 0.0
    return float(np.abs(sub_a - sub_b).mean())


def _encode_jpeg(
    bgr: np.ndarray,
    max_w: int,
    max_h: int,
    quality: int,
) -> tuple[bytes, tuple[int, int]]:
    """Direct BGR -> resized JPEG bytes (zero PNG round-trip)."""
    h, w = bgr.shape[:2]
    scale = min(1.0, max_w / float(max(1, w)), max_h / float(max(1, h)))
    tw = max(1, int(round(w * scale)))
    th = max(1, int(round(h * scale)))
    if _HAS_CV2:
        src = bgr if (tw == w and th == h) else cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
        q = int(quality)
        ok, buf = cv2.imencode(".jpg", src, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            raw = buf.tobytes()
            if len(raw) > _JPEG_SOFT_CAP_BYTES and q > 54:
                ok2, buf2 = cv2.imencode(".jpg", src, [cv2.IMWRITE_JPEG_QUALITY, 52])
                if ok2:
                    raw = buf2.tobytes()
            if len(raw) > _JPEG_SOFT_CAP_BYTES * 1.45 and q > 44:
                ok3, buf3 = cv2.imencode(".jpg", src, [cv2.IMWRITE_JPEG_QUALITY, 42])
                if ok3:
                    raw = buf3.tobytes()
            return raw, (tw, th)
    if _HAS_PIL:
        import PIL.Image
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        img = PIL.Image.fromarray(rgb)
        if tw != w or th != h:
            img = img.resize((tw, th), PIL.Image.BILINEAR)
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=int(quality), optimize=False)
        return out.getvalue(), (tw, th)
    raise RuntimeError("Neither OpenCV nor Pillow is available for JPEG encoding")


# ---------------------------------------------------------------------------
# Spatial & role parsing for accurate element grounding
# ---------------------------------------------------------------------------
_ROLE_HINTS = {
    "button": ("button",),
    "btn": ("button",),
    "link": ("link",),
    "tab": ("tab",),
    "checkbox": ("checkbox",),
    "check box": ("checkbox",),
    "radio": ("radio",),
    "dropdown": ("combobox",),
    "combo": ("combobox",),
    "select": ("combobox",),
    "input": ("edit", "combobox"),
    "field": ("edit", "combobox"),
    "textbox": ("edit",),
    "text box": ("edit",),
    "search bar": ("edit", "combobox"),
    "search box": ("edit", "combobox"),
    "address bar": ("edit", "combobox"),
    "menu": ("menu", "menuitem"),
    "menu item": ("menuitem",),
    "slider": ("slider",),
    "list item": ("listitem",),
    "tree item": ("treeitem",),
}

_SPATIAL_WORDS = (
    "top right", "top left", "top-right", "top-left",
    "bottom right", "bottom left", "bottom-right", "bottom-left",
    "left side", "right side", "sidebar", "toolbar", "taskbar",
    "above", "below", "under", "next to", "beside", "between",
    "first", "second", "third", "last", "middle", "center", "centre",
    "upper", "lower", "top", "bottom",
)


def _has_spatial_qualifier(desc: str) -> bool:
    low = fold(desc)
    return any(w in low for w in _SPATIAL_WORDS)


def _extract_role_hints(desc: str) -> tuple[str, ...]:
    low = fold(desc)
    for phrase, roles in _ROLE_HINTS.items():
        if re.search(rf"\b{re.escape(phrase)}\b", low):
            return roles
    return ()


def _clean_desc_for_match(desc: str) -> str:
    low = desc.strip()
    low = re.sub(
        r"\b(the|button|btn|icon|link|tab|field|input|box|checkbox|menu item|option|control)\b",
        " ",
        low,
        flags=re.IGNORECASE,
    )
    return " ".join(low.split()).strip() or desc.strip()


def _annotate_som(
    bgr: np.ndarray,
    candidates: list[Any],
    mon: dict[str, int],
    px_per_logical: float,
    max_w: int = 1280,
    max_h: int = 720,
) -> tuple[bytes, dict[int, Any]]:
    """Draw clean numbered Set-of-Mark boxes on a copy of the live frame."""
    h, w = bgr.shape[:2]
    scale = min(1.0, max_w / float(max(1, w)), max_h / float(max(1, h)))
    tw, th = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    canvas = (
        cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
        if (_HAS_CV2 and (tw != w or th != h))
        else np.ascontiguousarray(bgr.copy())
    )
    id_map: dict[int, Any] = {}
    if not _HAS_CV2:
        jpg, _ = _encode_jpeg(canvas, max_w, max_h, 78)
        return jpg, {i + 1: el for i, el in enumerate(candidates)}

    sx = (tw / float(max(1, w))) * px_per_logical
    sy = (th / float(max(1, h))) * px_per_logical

    for idx, el in enumerate(candidates, start=1):
        id_map[idx] = el
        x0 = max(0, int(round((el.left - mon["left"]) * sx)))
        y0 = max(0, int(round((el.top - mon["top"]) * sy)))
        x1 = min(tw - 1, int(round((el.left + el.width - mon["left"]) * sx)))
        y1 = min(th - 1, int(round((el.top + el.height - mon["top"]) * sy)))
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            continue
        color = (66, 100, 255)  # coral-orange in BGR
        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 1, cv2.LINE_AA)
        tag = str(idx)
        (lw, lh), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        ty = max(lh + 3, y0)
        cv2.rectangle(canvas, (x0, ty - lh - 4), (x0 + lw + 6, ty + 1), color, -1)
        cv2.putText(canvas, tag, (x0 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (255, 255, 255), 1, cv2.LINE_AA)

    ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise RuntimeError("SoM JPEG encoding failed")
    return buf.tobytes(), id_map


# ---------------------------------------------------------------------------
# Main LiveScreenEngine singleton
# ---------------------------------------------------------------------------
class LiveScreenEngine:
    """Persistent, adaptive live desktop stream + visual grounding engine."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._started = False
        self._paused = False

        self._ring: collections.deque[LiveFrame] = collections.deque(maxlen=_RING_MAXLEN)
        self._latest_bgr: Optional[np.ndarray] = None
        self._latest_bgr_fid = 0
        self._next_id = 0

        self._burst_until = 0.0
        self._mode = "idle"
        self._backend_name = "none"
        self._monitors: list[dict[str, int]] = []
        self._monitors_ts = 0.0

        # Metrics
        self._grab_ms_ema = 0.0
        self._local_fps_ts: collections.deque[float] = collections.deque(maxlen=20)
        self._cloud_fps_ts: collections.deque[float] = collections.deque(maxlen=12)
        self._last_cloud_fid = 0
        self._last_cloud_ts = 0.0
        self._last_cloud_hwnd = 0
        self._last_error = ""

        # Event-driven UIA View cache
        self._cached_view: Any = None
        self._cached_view_ts = 0.0
        self._cached_view_hwnd = 0
        self._cached_view_title = ""
        self._cached_view_rect: tuple[int, int, int, int] = (0, 0, 0, 0)
        self._cached_view_fid = 0

        # Active user-command / streaming hooks
        self._stream_listeners: list[Callable[[dict[str, Any]], None]] = []

    # ── Lifecycle ────────────────────────────────────────────────────────────

    def start(self, *, prefer_dxgi: bool = False) -> bool:
        """Start the single background capture daemon if not already running."""
        with self._lock:
            if self._started and self._thread is not None and self._thread.is_alive():
                return True
            if not _HAS_MSS and not _HAS_DXCAM:
                self._last_error = "neither mss nor dxcam is installed"
                return False
            self._stop.clear()
            self._wake.clear()
            self._started = True
            th = threading.Thread(
                target=self._loop,
                args=(prefer_dxgi,),
                name="evaris-live-screen",
                daemon=True,
            )
            self._thread = th
            th.start()
        return True

    def ensure_started(self, wait_first_frame_s: float = 0.8) -> bool:
        """Start lazily and wait briefly for the very first frame."""
        ok = self.start()
        if not ok:
            return False
        if self.latest() is not None:
            return True
        deadline = time.monotonic() + max(0.05, wait_first_frame_s)
        while time.monotonic() < deadline:
            if self.latest() is not None:
                return True
            time.sleep(0.02)
        return self.latest() is not None

    def stop(self) -> None:
        with self._lock:
            self._stop.set()
            self._wake.set()
            th = self._thread
            self._thread = None
            self._started = False
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=1.5)

    def pause(self, paused: bool = True) -> None:
        with self._lock:
            self._paused = bool(paused)
            if self._paused:
                self._ring.clear()
                self._latest_bgr = None
                self._cached_view = None
            else:
                self._wake.set()

    @property
    def paused(self) -> bool:
        with self._lock:
            return self._paused

    @property
    def running(self) -> bool:
        with self._lock:
            return bool(self._started and self._thread is not None and self._thread.is_alive())

    def boost(self, seconds: float = _DEFAULT_BURST_S) -> None:
        """Temporarily raise capture/stream responsiveness for live interaction."""
        until = time.monotonic() + max(0.5, float(seconds))
        with self._lock:
            if until > self._burst_until:
                self._burst_until = until
            self._wake.set()

    def invalidate_view(self) -> None:
        with self._lock:
            self._cached_view = None
            self._cached_view_ts = 0.0

    def add_listener(self, cb: Callable[[dict[str, Any]], None]) -> None:
        with self._lock:
            if cb not in self._stream_listeners:
                self._stream_listeners.append(cb)

    def _emit_status(self) -> None:
        with self._lock:
            listeners = list(self._stream_listeners)
        if not listeners:
            return
        st = self.stats()
        for cb in listeners:
            try:
                cb(st)
            except Exception:
                pass

    # ── Capture loop ─────────────────────────────────────────────────────────

    def _pick_monitor(self, backend, fg_rect: tuple[int, int, int, int], cursor: tuple[int, int]) -> dict[str, int]:
        now = time.monotonic()
        if not self._monitors or now - self._monitors_ts > 2.5:
            try:
                self._monitors = backend.monitors()
                self._monitors_ts = now
            except Exception:
                pass
        screens = self._monitors[1:] or self._monitors
        if not screens:
            return {"left": 0, "top": 0, "width": 1920, "height": 1080}
        # Prefer monitor containing foreground window centre, else cursor, else primary
        pts = []
        if fg_rect[2] > 0 and fg_rect[3] > 0:
            pts.append((fg_rect[0] + fg_rect[2] / 2.0, fg_rect[1] + fg_rect[3] / 2.0))
        pts.append((float(cursor[0]), float(cursor[1])))
        for px, py in pts:
            for m in screens:
                if m["left"] <= px < m["left"] + m["width"] and m["top"] <= py < m["top"] + m["height"]:
                    return m
        return screens[0]

    def _loop(self, prefer_dxgi: bool) -> None:
        backend = None
        if prefer_dxgi and _HAS_DXCAM:
            backend = _DxgiBackend.try_create()
        if backend is None:
            backend = _MssBackend()
        self._backend_name = backend.name
        print(f"[LiveScreen] 📺 Started continuous desktop stream (backend={backend.name})")

        prev_thumb: Optional[np.ndarray] = None
        prev_mon: Optional[dict[str, int]] = None
        prev_hwnd = 0
        prev_title = ""
        prev_rect = (0, 0, 0, 0)
        prev_jpeg = b""
        prev_jpeg_size = (0, 0)
        prev_high_res = False
        last_motion_ts = 0.0
        last_status_ts = 0.0

        try:
            while not self._stop.is_set():
                if self._paused:
                    self._mode = "paused"
                    self._wake.wait(timeout=0.5)
                    self._wake.clear()
                    continue

                now_m = time.monotonic()
                in_burst = (now_m < self._burst_until) or arbiter.active

                cursor = _fast_cursor()
                fg_hwnd, fg_pid, fg_app, fg_title, fg_rect = _fast_foreground()
                mon = self._pick_monitor(backend, fg_rect, cursor)
                if mon["width"] <= 0 or mon["height"] <= 0:
                    self._wake.wait(timeout=0.5)
                    self._wake.clear()
                    continue

                try:
                    bgr, grab_ms = backend.grab(mon)
                except Exception as e:
                    self._last_error = str(e)
                    # Recover gracefully if DXGI loses access or mss hits display switch
                    if backend.name == "dxgi":
                        backend.close()
                        backend = _MssBackend()
                        self._backend_name = backend.name
                    self._monitors_ts = 0.0
                    self._wake.wait(timeout=0.25)
                    self._wake.clear()
                    continue

                thumb = _make_thumb(bgr)
                mon_changed = (prev_mon != mon)
                win_changed = (fg_hwnd != prev_hwnd) or (fg_title != prev_title) or (fg_rect != prev_rect)

                if prev_thumb is None or mon_changed:
                    diff_score, changed_frac = 255.0, 1.0
                    dirty_rect = (mon["left"], mon["top"], mon["width"], mon["height"])
                else:
                    diff_score, changed_frac, dirty_rect = _diff_thumbs(prev_thumb, thumb, mon)

                is_moving = (
                    win_changed
                    or mon_changed
                    or diff_score >= _IDLE_DIFF_FLOOR
                    or changed_frac >= _IDLE_FRAC_FLOOR
                )
                if is_moving:
                    last_motion_ts = now_m

                if in_burst:
                    mode = "burst"
                    poll_s = _BURST_POLL_S
                elif is_moving or (now_m - last_motion_ts) < 2.0:
                    mode = "active"
                    poll_s = _ACTIVE_POLL_S
                else:
                    mode = "idle"
                    poll_s = _IDLE_POLL_S

                self._mode = mode
                if self._grab_ms_ema <= 0.0:
                    self._grab_ms_ema = grab_ms
                else:
                    self._grab_ms_ema = self._grab_ms_ema * 0.8 + grab_ms * 0.2

                # Only re-encode JPEG when pixels changed OR we need higher resolution
                need_hi = (mode == "burst")
                need_encode = (
                    not prev_jpeg
                    or is_moving
                    or (need_hi and not prev_high_res)
                )
                if need_encode:
                    if need_hi:
                        jpeg, jpeg_size = _encode_jpeg(bgr, _BURST_MAX_W, _BURST_MAX_H, _BURST_JPEG_Q)
                    else:
                        jpeg, jpeg_size = _encode_jpeg(bgr, _ACTIVE_MAX_W, _ACTIVE_MAX_H, _ACTIVE_JPEG_Q)
                    prev_jpeg = jpeg
                    prev_jpeg_size = jpeg_size
                    prev_high_res = need_hi
                else:
                    jpeg = prev_jpeg
                    jpeg_size = prev_jpeg_size

                px_per_logical = (bgr.shape[1] / float(mon["width"])) if mon["width"] else 1.0

                # Commit frame only when changed, first frame, or mode upgraded —
                # avoids overwriting useful diff history during long idle stretches.
                latest_bgr = np.ascontiguousarray(bgr) if (need_encode or self._latest_bgr is None) else None
                with self._lock:
                    if need_encode or not self._ring:
                        self._next_id += 1
                        fid = self._next_id
                        frame = LiveFrame(
                            frame_id=fid,
                            ts=now_m,
                            wall_time=time.time(),
                            monitor_rect=dict(mon),
                            raw_size=(int(bgr.shape[1]), int(bgr.shape[0])),
                            px_per_logical=px_per_logical if px_per_logical > 0 else 1.0,
                            cursor=cursor,
                            fg_hwnd=fg_hwnd,
                            fg_pid=fg_pid,
                            fg_app=fg_app,
                            fg_title=fg_title,
                            fg_rect=fg_rect,
                            diff_score=diff_score,
                            changed_frac=changed_frac,
                            dirty_rect=dirty_rect,
                            thumb=thumb,
                            jpeg=jpeg,
                            jpeg_size=jpeg_size,
                            high_res=need_hi,
                            grab_ms=grab_ms,
                        )
                        self._ring.append(frame)
                        if latest_bgr is not None:
                            self._latest_bgr = latest_bgr
                        self._latest_bgr_fid = fid
                        self._local_fps_ts.append(now_m)

                    # Event-driven invalidation of the cached UIA tree
                    if win_changed or changed_frac >= 0.08:
                        self._cached_view = None
                        self._cached_view_ts = 0.0

                prev_thumb = thumb
                prev_mon = dict(mon)
                prev_hwnd = fg_hwnd
                prev_title = fg_title
                prev_rect = fg_rect

                if now_m - last_status_ts >= 1.5:
                    last_status_ts = now_m
                    self._emit_status()

                self._wake.wait(timeout=poll_s)
                self._wake.clear()
        finally:
            backend.close()
            self._mode = "stopped"
            print("[LiveScreen] 📺 Live desktop stream stopped.")

    # ── Reading the live buffer ──────────────────────────────────────────────

    def latest(self) -> Optional[LiveFrame]:
        with self._lock:
            return self._ring[-1] if self._ring else None

    def latest_with_bgr(self) -> tuple[Optional[LiveFrame], Optional[np.ndarray]]:
        with self._lock:
            if not self._ring:
                return None, None
            return self._ring[-1], self._latest_bgr

    def frame_by_id(self, frame_id: int) -> Optional[LiveFrame]:
        with self._lock:
            for f in reversed(self._ring):
                if f.frame_id == frame_id:
                    return f
        return None

    def get_latest_jpeg(self, *, high_res: bool = False, max_wait_s: float = 0.45) -> tuple[bytes, str, Optional[LiveFrame]]:
        """Instant read of the latest live JPEG (upgrades to 1280x720 if asked)."""
        if not self.running:
            self.ensure_started(wait_first_frame_s=max_wait_s)
        if high_res:
            self.boost(_DEFAULT_BURST_S)
            deadline = time.monotonic() + max_wait_s
            while time.monotonic() < deadline:
                fr = self.latest()
                if fr is not None and fr.high_res and (time.monotonic() - fr.ts) < 0.35:
                    return fr.jpeg, "image/jpeg", fr
                time.sleep(0.025)
        fr = self.latest()
        if fr is not None and fr.jpeg:
            return fr.jpeg, "image/jpeg", fr
        return b"", "image/jpeg", None

    def context_summary(self) -> str:
        """Compact live screen context line attached alongside vision queries."""
        fr = self.latest()
        if fr is None:
            return "[LIVE SCREEN: no frame yet]"
        age_ms = max(0.0, (time.monotonic() - fr.ts) * 1000.0)
        return (
            f"[LIVE SCREEN: app={fr.fg_app or '?'} title={fr.fg_title[:60]!r} "
            f"monitor={fr.monitor_rect['width']}x{fr.monitor_rect['height']} "
            f"at ({fr.monitor_rect['left']},{fr.monitor_rect['top']}) "
            f"cursor=({fr.cursor[0]},{fr.cursor[1]}) "
            f"mode={self._mode} age={age_ms:.0f}ms frame=#{fr.frame_id}]"
        )

    def stats(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            local_ts = [t for t in self._local_fps_ts if now - t <= 3.0]
            cloud_ts = [t for t in self._cloud_fps_ts if now - t <= 6.0]
            fr = self._ring[-1] if self._ring else None
            buf_len = len(self._ring)
        return {
            "running": self.running,
            "paused": self._paused,
            "mode": self._mode,
            "backend": self._backend_name,
            "grab_ms": round(self._grab_ms_ema, 1),
            "local_fps": round(len(local_ts) / 3.0, 2),
            "cloud_fps": round(len(cloud_ts) / 6.0, 2),
            "buffer_frames": buf_len,
            "last_frame_id": fr.frame_id if fr else 0,
            "last_jpeg_kb": round(len(fr.jpeg) / 1024.0, 1) if fr else 0.0,
            "last_diff": round(fr.diff_score, 2) if fr else 0.0,
            "fg_app": fr.fg_app if fr else "",
            "fg_title": fr.fg_title if fr else "",
            "cursor": fr.cursor if fr else (0, 0),
            "error": self._last_error,
        }

    # ── Cached event-driven UIA View ─────────────────────────────────────────

    def get_view(self, *, force_fresh: bool = False, budget_s: float = 0.8, allow_ocr: bool = False):
        """Return cached UIA View if still valid for the live window, else refresh."""
        from core import screenview
        fr = self.latest()
        now = time.monotonic()
        hwnd = fr.fg_hwnd if fr else 0
        title = fr.fg_title if fr else ""
        rect = fr.fg_rect if fr else (0, 0, 0, 0)
        fid = fr.frame_id if fr else 0

        if not force_fresh:
            with self._lock:
                v = self._cached_view
                age = now - self._cached_view_ts
                if (
                    v is not None
                    and age <= _UIA_CACHE_TTL_S
                    and self._cached_view_hwnd == hwnd
                    and self._cached_view_title == title
                    and self._cached_view_rect == rect
                ):
                    return v

        view = screenview.look(budget_s=budget_s, allow_ocr=allow_ocr)
        with self._lock:
            self._cached_view = view
            self._cached_view_ts = time.monotonic()
            self._cached_view_hwnd = hwnd
            self._cached_view_title = title
            self._cached_view_rect = rect
            self._cached_view_fid = fid
        return view

    # ── Visual change tracking & verification ────────────────────────────────

    def diff_since(
        self,
        since_frame_id: int,
        *,
        since_hwnd: int = 0,
        since_title: str = "",
        region: Optional[tuple[int, int, int, int]] = None,
    ) -> ChangeReport:
        base = self.frame_by_id(since_frame_id)
        cur = self.latest()
        if cur is None:
            return ChangeReport(changed=False, reason="no live frame available")
        win_chg = bool(since_hwnd and cur.fg_hwnd != since_hwnd)
        title_chg = bool(since_title and cur.fg_title != since_title)
        if base is None:
            # Frame aged out of ring buffer -> lots of frames moved -> screen changed!
            return ChangeReport(
                changed=True,
                reason="frame buffer rolled past baseline (significant activity)",
                window_changed=win_chg,
                title_changed=title_chg,
                frame_id=cur.frame_id,
            )
        if cur.frame_id == base.frame_id and not (win_chg or title_chg):
            return ChangeReport(changed=False, reason="no new change detected", frame_id=cur.frame_id)
        diff_score, changed_frac, dirty = _diff_thumbs(base.thumb, cur.thumb, cur.monitor_rect)
        reg_diff = _region_diff(base.thumb, cur.thumb, cur.monitor_rect, region) if region else 0.0
        changed = bool(
            win_chg
            or title_chg
            or diff_score >= 1.5
            or changed_frac >= 0.008
            or (region is not None and reg_diff >= 4.0)
        )
        parts = []
        if win_chg:
            parts.append(f"active window changed to {cur.fg_app or cur.fg_title!r}")
        elif title_chg:
            parts.append(f"window title changed to {cur.fg_title[:50]!r}")
        if changed_frac >= 0.008 or diff_score >= 1.5:
            parts.append(f"{changed_frac * 100:.1f}% screen updated")
        elif region is not None and reg_diff >= 4.0:
            parts.append(f"target region updated (delta={reg_diff:.1f})")
        return ChangeReport(
            changed=changed,
            reason="; ".join(parts) if parts else "no visible change",
            window_changed=win_chg,
            title_changed=title_chg,
            diff_score=diff_score,
            changed_frac=changed_frac,
            region_diff=reg_diff,
            dirty_rect=dirty,
            elapsed_ms=(cur.ts - base.ts) * 1000.0,
            frame_id=cur.frame_id,
        )

    def wait_for_change(
        self,
        since_frame_id: int,
        *,
        since_hwnd: int = 0,
        since_title: str = "",
        region: Optional[tuple[int, int, int, int]] = None,
        timeout_s: float = 0.85,
        token=None,
    ) -> ChangeReport:
        """Watch the live stream until the action visibly takes effect (or timeout)."""
        self.boost(3.0)
        started = time.monotonic()
        deadline = started + max(0.15, float(timeout_s))
        last = ChangeReport(changed=False, reason="waiting")
        while time.monotonic() < deadline:
            arbiter.check(token)
            last = self.diff_since(
                since_frame_id,
                since_hwnd=since_hwnd,
                since_title=since_title,
                region=region,
            )
            if last.changed:
                last.elapsed_ms = (time.monotonic() - started) * 1000.0
                return last
            arbiter.sleep(0.055, token)
        last.elapsed_ms = (time.monotonic() - started) * 1000.0
        return last

    # ── Staleness guard right before clicking ────────────────────────────────

    def verify_fresh(self, target: GroundedTarget) -> tuple[bool, str]:
        """Ensure target coordinates are NOT stale before delivering input."""
        human, why = arbiter.user_intervened_since(target.captured_ts)
        if human:
            return False, f"yielded: {why}"
        fr = self.latest()
        if fr is None:
            return True, ""
        if target.fg_hwnd and fr.fg_hwnd and fr.fg_hwnd != target.fg_hwnd:
            return False, f"active window switched to {fr.fg_app or fr.fg_title!r}"
        if target.fg_rect[2] > 0 and fr.fg_rect[2] > 0:
            if any(abs(a - b) > 6 for a, b in zip(target.fg_rect, fr.fg_rect)):
                return False, "target window moved or resized"
        base = self.frame_by_id(target.frame_id)
        if base is not None and fr.frame_id != base.frame_id and target.bbox[2] > 0:
            reg = _region_diff(base.thumb, fr.thumb, fr.monitor_rect, target.bbox, pad_px=12)
            if reg >= 22.0:
                return False, f"target area changed visually (delta={reg:.1f})"
        return True, ""

    # ── Multi-stage real-time visual grounding ───────────────────────────────

    def locate_element(
        self,
        description: str,
        *,
        allow_vision: bool = True,
        allow_ocr_refine: bool = True,
        token=None,
    ) -> Optional[GroundedTarget]:
        """Locate a UI element using live perception:
        1) Cached/fresh UIA tree direct match (instant, exact logical rect)
        2) Hybrid Set-of-Mark (SoM) cloud selection over UIA candidates + live frame
        3) Normalized [0..1000] cloud bounding-box grounding on live frame
           (+ optional ROI-only OCR center refinement for text targets)
        """
        desc = (description or "").strip()
        if not desc:
            return None

        self.ensure_started(wait_first_frame_s=0.6)
        self.boost(_DEFAULT_BURST_S)
        arbiter.check(token)

        fr, bgr = self.latest_with_bgr()
        if fr is None:
            return None

        # Wait briefly for a crisp BURST frame if current JPEG is stale or low-res
        if allow_vision and (not fr.high_res or (time.monotonic() - fr.ts) > 0.35):
            deadline = time.monotonic() + 0.32
            while time.monotonic() < deadline:
                arbiter.check(token)
                fr2, bgr2 = self.latest_with_bgr()
                if fr2 is not None and fr2.high_res and (time.monotonic() - fr2.ts) <= 0.35:
                    fr, bgr = fr2, bgr2
                    break
                time.sleep(0.025)

        role_hints = _extract_role_hints(desc)
        spatial = _has_spatial_qualifier(desc)
        clean_desc = _clean_desc_for_match(desc)

        # Stage 1: live / cached UIA accessibility tree (no slow full-screen OCR!)
        view = None
        try:
            view = self.get_view(force_fresh=False, budget_s=0.7, allow_ocr=False)
        except Exception as e:
            print(f"[LiveScreen] UIA lookup skipped: {e}")

        if view is not None and view.elements and view.source not in ("none", "self"):
            # Try exact description first, then cleaned text (e.g. "Send button" -> "Send")
            candidates = view.find(clean_desc, roles=role_hints, interactable_only=True, limit=8)
            if not candidates and role_hints:
                candidates = view.find(clean_desc, interactable_only=True, limit=8)
            if not candidates:
                candidates = view.find(desc, limit=8)

            # Direct match only when unambiguous and user gave no spatial qualifier
            if candidates and not spatial:
                top = candidates[0]
                if top.interactable:
                    top_name = fold(top.name or top.value)
                    want = fold(clean_desc)
                    exact_or_unique = (top_name == want) or (len(candidates) == 1)
                    if exact_or_unique:
                        return GroundedTarget(
                            description=desc,
                            origin="element",
                            point=top.center,
                            bbox=top.rect,
                            frame_id=fr.frame_id,
                            captured_ts=fr.ts,
                            fg_hwnd=fr.fg_hwnd,
                            fg_app=fr.fg_app,
                            fg_title=fr.fg_title,
                            fg_rect=fr.fg_rect,
                            element=top,
                            label=top.label,
                            confidence=1.0 if top_name == want else 0.9,
                            relation="exact UIA control" if top_name == want else "unique UIA control",
                        )

            # Stage 2: Hybrid Set-of-Mark (SoM) cloud selection on live frame
            if allow_vision and bgr is not None:
                som_pool = [el for el in (candidates or view.elements) if el.interactable]
                # Keep small-to-normal controls (skip giant container panes)
                som_pool = [el for el in som_pool if el.width >= 6 and el.height >= 6][:45]
                if len(som_pool) >= 2:
                    arbiter.check(token)
                    som_target = self._locate_via_som(desc, som_pool, fr, bgr)
                    if som_target is not None:
                        return som_target

        # Stage 3: Normalized [0..1000] cloud bounding-box grounding on live frame
        if allow_vision:
            arbiter.check(token)
            vis_target = self._locate_via_vision_bbox(
                desc, fr, bgr if allow_ocr_refine else None,
            )
            if vis_target is not None:
                return vis_target

        return None

    def _locate_via_som(
        self,
        desc: str,
        pool: list[Any],
        fr: LiveFrame,
        bgr: np.ndarray,
    ) -> Optional[GroundedTarget]:
        try:
            from google.genai import types as gtypes
            from core import gemini

            jpg, id_map = _annotate_som(
                bgr, pool, fr.monitor_rect, fr.px_per_logical,
            )
            summary = "\n".join(
                f"[{i}] {el.role}: {(el.name or el.value)[:48]!r} at ({el.center[0]},{el.center[1]})"
                for i, el in id_map.items()
            )
            prompt = (
                f"Active window: {fr.fg_app} — {fr.fg_title[:70]!r}.\n"
                f"Numbered boxes mark interactive UI controls on screen:\n{summary}\n\n"
                f"Pick the ONE numbered box that best matches the user target: {desc!r}.\n"
                "Consider BOTH visual appearance and spatial relationships (top/bottom/left/right/nearby text).\n"
                'Reply ONLY with JSON: {"id": <int or 0 if none>, "confidence": 0.0-1.0, "relation": "<brief>"}'
            )
            data = gemini.as_json(
                [gtypes.Part.from_bytes(data=jpg, mime_type="image/jpeg"), prompt],
                tier=gemini.FAST,
                timeout_ms=12_000,
            )
            if not isinstance(data, dict):
                return None
            idx = int(data.get("id") or 0)
            conf = float(data.get("confidence") or 0.0)
            el = id_map.get(idx)
            if el is None or conf < 0.35:
                return None
            return GroundedTarget(
                description=desc,
                origin="som",
                point=el.center,
                bbox=el.rect,
                frame_id=fr.frame_id,
                captured_ts=fr.ts,
                fg_hwnd=fr.fg_hwnd,
                fg_app=fr.fg_app,
                fg_title=fr.fg_title,
                fg_rect=fr.fg_rect,
                element=el,
                label=el.label,
                confidence=conf,
                relation=str(data.get("relation") or ""),
            )
        except Exception as e:
            print(f"[LiveScreen] SoM grounding skipped: {e}")
            return None

    def _locate_via_vision_bbox(
        self,
        desc: str,
        fr: LiveFrame,
        bgr_for_ocr: Optional[np.ndarray],
    ) -> Optional[GroundedTarget]:
        try:
            from google.genai import types as gtypes
            from core import gemini

            if not fr.jpeg:
                return None
            mon = fr.monitor_rect
            cur_nx = int(round(((fr.cursor[0] - mon["left"]) / float(max(1, mon["width"]))) * 1000))
            cur_ny = int(round(((fr.cursor[1] - mon["top"]) / float(max(1, mon["height"]))) * 1000))
            prompt = (
                f"Locate the exact UI element on screen matching: {desc!r}.\n"
                f"Context: active app={fr.fg_app or '?'}, title={fr.fg_title[:70]!r}, "
                f"current cursor≈[{cur_ny},{cur_nx}] (normalized 0-1000).\n"
                "Use visual appearance, icons, labels, and spatial relationships to neighbouring elements.\n"
                "Return ONLY JSON using normalized [0, 1000] coordinates [ymin, xmin, ymax, xmax] "
                "tightly bounding the clickable element:\n"
                '{"found": true, "box_2d": [ymin, xmin, ymax, xmax], "label": "<what it is>", '
                '"confidence": 0.0-1.0, "relation": "<spatial context>"}\n'
                'If the target is not visible on screen, return: {"found": false}'
            )
            data = gemini.as_json(
                [gtypes.Part.from_bytes(data=fr.jpeg, mime_type="image/jpeg"), prompt],
                tier=gemini.FAST,
                timeout_ms=14_000,
            )
            if not isinstance(data, dict) or not data.get("found"):
                return None
            box = data.get("box_2d")
            if not (isinstance(box, (list, tuple)) and len(box) == 4):
                return None
            ymin, xmin, ymax, xmax = [max(0.0, min(1000.0, float(v))) for v in box]
            if ymax <= ymin or xmax <= xmin:
                return None
            conf = float(data.get("confidence", 0.75) or 0.75)
            if conf < 0.25:
                return None

            left = int(round(mon["left"] + (xmin / 1000.0) * mon["width"]))
            top = int(round(mon["top"] + (ymin / 1000.0) * mon["height"]))
            right = int(round(mon["left"] + (xmax / 1000.0) * mon["width"]))
            bottom = int(round(mon["top"] + (ymax / 1000.0) * mon["height"]))
            bw, bh = max(2, right - left), max(2, bottom - top)
            cx, cy = left + bw // 2, top + bh // 2
            origin = "vision"

            # Optional tiny ROI-only OCR snap when box is wide/ambiguous for text targets
            if bgr_for_ocr is not None and (bw > 90 or bh > 50):
                refined = self._refine_with_roi_ocr(
                    desc, bgr_for_ocr, mon, fr.px_per_logical, (left, top, bw, bh),
                )
                if refined is not None:
                    left, top, bw, bh = refined
                    cx, cy = left + bw // 2, top + bh // 2
                    origin = "ocr"

            return GroundedTarget(
                description=desc,
                origin=origin,
                point=(cx, cy),
                bbox=(left, top, bw, bh),
                frame_id=fr.frame_id,
                captured_ts=fr.ts,
                fg_hwnd=fr.fg_hwnd,
                fg_app=fr.fg_app,
                fg_title=fr.fg_title,
                fg_rect=fr.fg_rect,
                label=str(data.get("label") or desc),
                confidence=conf,
                relation=str(data.get("relation") or ""),
            )
        except Exception as e:
            print(f"[LiveScreen] vision bbox grounding failed: {e}")
            return None

    def _refine_with_roi_ocr(
        self,
        desc: str,
        bgr: np.ndarray,
        mon: dict[str, int],
        px_per_logical: float,
        bbox: tuple[int, int, int, int],
    ) -> Optional[tuple[int, int, int, int]]:
        """Run OCR ONLY inside the predicted small crop (20–40ms) to snap text clicks."""
        try:
            from core import screenview
            if not screenview._HAS_OCR:
                return None
            engine = screenview._ocr_reader()
            if engine is None:
                return None
            l, t, w, h = bbox
            pad = 12
            x0 = max(0, int((l - pad - mon["left"]) * px_per_logical))
            y0 = max(0, int((t - pad - mon["top"]) * px_per_logical))
            x1 = min(bgr.shape[1], int((l + w + pad - mon["left"]) * px_per_logical))
            y1 = min(bgr.shape[0], int((t + h + pad - mon["top"]) * px_per_logical))
            if x1 - x0 < 12 or y1 - y0 < 10:
                return None
            crop = np.ascontiguousarray(bgr[y0:y1, x0:x1])
            res = engine(crop)
            rows = res[0] if isinstance(res, tuple) else res
            want = fold(_clean_desc_for_match(desc))
            if not rows or not want:
                return None
            best = None
            for row in rows:
                box, txt = row[0], row[1]
                if isinstance(txt, (list, tuple)):
                    txt = txt[0]
                ftxt = fold(str(txt or "").strip())
                if not ftxt:
                    continue
                if ftxt == want:
                    score = 0
                elif want in ftxt or ftxt in want:
                    score = 1
                else:
                    continue
                xs = [float(p[0]) for p in box]
                ys = [float(p[1]) for p in box]
                rl = int(round(mon["left"] + (x0 + min(xs)) / px_per_logical))
                rt = int(round(mon["top"] + (y0 + min(ys)) / px_per_logical))
                rw = max(2, int(round((max(xs) - min(xs)) / px_per_logical)))
                rh = max(2, int(round((max(ys) - min(ys)) / px_per_logical)))
                if best is None or (score, rw * rh) < (best[0], best[1]):
                    best = (score, rw * rh, (rl, rt, rw, rh))
            return best[2] if best else None
        except Exception:
            return None

    # ── On-demand hardware-accelerated video clip export (never idle GPU) ────

    def encode_recent_clip(self, output_path: str | Path, *, fps: int = 5) -> Optional[Path]:
        """Encode the buffered live JPEG frames to MP4 using NVENC (fallback libx264).
        Strictly on-demand so the discrete GPU stays asleep when idle.
        """
        try:
            import av
            if not _HAS_CV2:
                return None
            with self._lock:
                frames = [f.jpeg for f in self._ring if f.jpeg]
            if not frames:
                return None
            decoded = []
            for jpg in frames:
                arr = np.frombuffer(jpg, dtype=np.uint8)
                im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if im is not None:
                    decoded.append(im)
            if not decoded:
                return None
            h, w = decoded[0].shape[:2]
            w -= w % 2
            h -= h % 2
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            codec = "h264_nvenc" if "h264_nvenc" in av.codecs_available else "libx264"
            with av.open(str(out), mode="w") as container:
                stream = container.add_stream(codec, rate=max(1, int(fps)))
                stream.width = w
                stream.height = h
                stream.pix_fmt = "yuv420p"
                for im in decoded:
                    if im.shape[1] != w or im.shape[0] != h:
                        im = cv2.resize(im, (w, h))
                    vf = av.VideoFrame.from_ndarray(im, format="bgr24")
                    for pkt in stream.encode(vf):
                        container.mux(pkt)
                for pkt in stream.encode():
                    container.mux(pkt)
            return out
        except Exception as e:
            print(f"[LiveScreen] Clip export failed: {e}")
            return None

    # ── Cloud Live API adaptive video streaming coroutine ────────────────────

    async def stream_to_live_session(
        self,
        session: Any,
        *,
        is_enabled: Callable[[], bool],
        is_awake: Callable[[], bool],
        on_unsupported: Optional[Callable[[str], None]] = None,
    ) -> None:
        """Stream changed desktop frames to Gemini Live via `send_realtime_input(video=...)`.

        Respects:
        - Gemini Live's max 1 FPS video frame limit.
        - Adaptive rate: 0 FPS when screen is static, <=0.5 FPS when changing,
          1.0 FPS during BURST (active commands / mouse & keyboard actions).
        - Privacy: streams nothing while wake-word asleep or paused/disabled.
        - Safety: video frames alone do NOT trigger autonomous turns or clicks.
        """
        from google.genai import types as gtypes

        self.start()
        last_sent_fid = 0
        last_sent_ts = 0.0
        last_sent_hwnd = 0
        consecutive_errors = 0

        try:
            while True:
                if not is_enabled() or not is_awake() or self._paused:
                    await asyncio.sleep(0.4)
                    continue

                fr = self.latest()
                now = time.monotonic()
                if fr is None or not fr.jpeg:
                    await asyncio.sleep(0.25)
                    continue

                interval = _CLOUD_BURST_INTERVAL_S if self._mode == "burst" else _CLOUD_ACTIVE_INTERVAL_S
                changed_since_sent = (
                    fr.frame_id != last_sent_fid
                    and (
                        last_sent_fid == 0
                        or fr.fg_hwnd != last_sent_hwnd
                        or fr.diff_score >= _IDLE_DIFF_FLOOR
                        or fr.changed_frac >= _IDLE_FRAC_FLOOR
                    )
                )
                if not changed_since_sent or (now - last_sent_ts) < interval:
                    await asyncio.sleep(0.18)
                    continue

                try:
                    await session.send_realtime_input(
                        video=gtypes.Blob(data=fr.jpeg, mime_type="image/jpeg")
                    )
                    last_sent_fid = fr.frame_id
                    last_sent_ts = now
                    last_sent_hwnd = fr.fg_hwnd
                    consecutive_errors = 0
                    with self._lock:
                        self._last_cloud_fid = fr.frame_id
                        self._last_cloud_ts = now
                        self._last_cloud_hwnd = fr.fg_hwnd
                        self._cloud_fps_ts.append(now)
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    msg = str(e)
                    consecutive_errors += 1
                    low = msg.lower()
                    if (
                        "1007" in msg
                        or "1008" in msg
                        or "unsupported" in low
                        or "unexpected keyword" in low
                        or "unknown name" in low
                        or consecutive_errors >= 4
                    ):
                        print(f"[LiveScreen] Cloud video stream disabled for this session: {msg[:120]}")
                        if on_unsupported:
                            try:
                                on_unsupported(msg[:120])
                            except Exception:
                                pass
                        return
                    await asyncio.sleep(0.8)
        except asyncio.CancelledError:
            return


live_screen = LiveScreenEngine()
