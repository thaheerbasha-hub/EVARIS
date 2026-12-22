"""core/branding.py — Single source of truth for EVARIS's official logo & icons."""
from __future__ import annotations

import platform
import shutil
import sys
from pathlib import Path
from typing import Optional

APP_USER_MODEL_ID = "EVARIS.Assistant.App.1"

_CACHED_QICON = None


def _resource_roots() -> list[Path]:
    roots: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(Path(meipass))
    if getattr(sys, "frozen", False):
        roots.append(Path(sys.executable).resolve().parent)
    roots.append(Path(__file__).resolve().parent.parent)
    return roots


def find_asset(*rel_parts: str) -> Optional[Path]:
    """Locate a bundled branding file across dev and packaged (PyInstaller) runs."""
    for root in _resource_roots():
        cand = root.joinpath(*rel_parts)
        if cand.is_file():
            return cand
    return None


def logo_path(kind: str = "ui") -> Optional[Path]:
    """Return path to the requested official EVARIS logo asset.

    kind:
      - 'full'        : 1024x1024 dark-backdrop splash master PNG
      - 'transparent' : 1024x1024 lossless transparent emblem PNG
      - 'ui'          : 512x512 transparent UI emblem PNG (default)
      - 'icon'        : 512x512 squircle dark-cosmic app icon PNG
      - 'ico'         : multi-res Windows ICO (config/evaris.ico or assets/evaris.ico)
    """
    k = str(kind or "ui").strip().lower()
    if k in ("vision_floating_avatar", "vision_chibi"):
        return find_asset("assets", "vision_floating_avatar.png")
    if k in ("floating_avatar", "floating", "chibi"):
        return find_asset("assets", "evaris_floating_avatar.png")
    if k == "full":
        return find_asset("assets", "evaris_logo_full.png") or find_asset("assets", "evaris_logo.png")
    if k == "transparent":
        return find_asset("assets", "evaris_logo_transparent.png") or find_asset("assets", "evaris_logo.png")
    if k == "icon":
        return find_asset("assets", "evaris_icon.png") or find_asset("assets", "evaris_logo.png")
    if k == "ico":
        return find_asset("config", "evaris.ico") or find_asset("assets", "evaris.ico")
    return find_asset("assets", "evaris_logo.png") or find_asset("assets", "evaris_logo_transparent.png")


def set_windows_app_id(app_id: str = APP_USER_MODEL_ID) -> None:
    """Bind this process's taskbar button & notifications to EVARIS's own AppUserModelID."""
    if platform.system() != "Windows":
        return
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(str(app_id))
    except Exception:
        pass


def ensure_evaris_ico(out_path: Path) -> bool:
    """Write EVARIS's official multi-resolution `.ico` to `out_path`."""
    try:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        bundled_ico = find_asset("assets", "evaris.ico") or find_asset("config", "evaris.ico")
        if bundled_ico is not None and bundled_ico.resolve() != out_path.resolve():
            shutil.copy2(bundled_ico, out_path)
            return True
        if out_path.is_file() and out_path.stat().st_size > 0:
            return True

        src_png = logo_path("icon") or logo_path("ui")
        if src_png is None:
            return False
        import PIL.Image
        with PIL.Image.open(src_png) as im:
            rgba = im.convert("RGBA")
        sizes = [256, 128, 64, 48, 32, 16]
        frames = [rgba.resize((s, s), PIL.Image.LANCZOS) for s in sizes]
        frames[0].save(
            out_path,
            format="ICO",
            append_images=frames[1:],
            sizes=[(s, s) for s in sizes],
        )
        return True
    except Exception as exc:
        print(f"[Branding] Failed to prepare ICO at {out_path}: {exc}")
        return False


def evaris_qicon():
    """Return a cached multi-size PyQt6 QIcon for windows, taskbar, and system tray."""
    global _CACHED_QICON
    from PyQt6.QtGui import QIcon, QPixmap

    if _CACHED_QICON is not None and not _CACHED_QICON.isNull():
        return _CACHED_QICON

    ico = logo_path("ico")
    if ico is not None:
        icon = QIcon(str(ico))
    else:
        icon = QIcon()

    if icon.isNull():
        icon_png = logo_path("icon")
        if icon_png is not None:
            pm = QPixmap(str(icon_png))
            if not pm.isNull():
                from PyQt6.QtCore import Qt
                for sz in (16, 20, 24, 32, 40, 48, 64, 128, 256):
                    icon.addPixmap(
                        pm.scaled(sz, sz, Qt.AspectRatioMode.KeepAspectRatio,
                                  Qt.TransformationMode.SmoothTransformation)
                    )

    _CACHED_QICON = icon
    return icon


def evaris_logo_pixmap(logical_size: int, *, dpr: float = 1.0, badge: bool = False):
    """Return a crisp HiDPI QPixmap of the official transparent EVARIS logo."""
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QPixmap

    kind = "transparent" if logical_size >= 128 else "ui"
    p = logo_path(kind) or logo_path("icon")
    if p is None:
        return QPixmap()
    pm = QPixmap(str(p))
    if pm.isNull():
        return pm
    px = max(8, int(round(logical_size * max(1.0, float(dpr)))))
    scaled = pm.scaled(
        px, px,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    scaled.setDevicePixelRatio(max(1.0, float(dpr)))
    return scaled
