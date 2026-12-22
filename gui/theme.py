"""gui/theme.py — Palette, typography and the configuration values every part of the HUD reads."""
from __future__ import annotations

import json
import math
import os
import platform
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil

if platform.system() == "Windows":
    _WIN_HIDE: dict = {"creationflags": subprocess.CREATE_NO_WINDOW}
else:
    _WIN_HIDE: dict = {}

# Qt's video backend prints the ffmpeg stream banner — codec, bitrate, the
# whole signed googlevideo URL — to the console for every stream it opens. That
# is two screenfuls per video, it looks like an error to anyone reading the log,
# and it puts a URL carrying the viewer's IP address into a terminal people
# paste into bug reports. Silenced here, before Qt initialises its logging.
# An explicit setting from the user is left alone.
os.environ.setdefault("QT_LOGGING_RULES", "qt.multimedia.*=false")

from PyQt6.QtCore import (
    QEasingCurve, QLineF, QMimeData, QObject, QParallelAnimationGroup, QPointF,
    QPoint, QPropertyAnimation, QRect, QRectF, QSize, QSizeF, Qt, QTimer,
    QUrl, pyqtSignal,
)
from PyQt6.QtGui import (
    QBrush, QColor, QConicalGradient, QDragEnterEvent, QDropEvent, QFont,
    QFontDatabase, QKeySequence, QLinearGradient, QPainter, QPainterPath,
    QPen, QPixmap, QRadialGradient, QShortcut,
)
# Video playback for the HUD. Part of PyQt6, so it costs no new dependency —
# but the multimedia plugins are a separate piece of the Qt install and can be
# absent on a stripped-down system, so a failure here disables one feature
# rather than stopping EVARIS from starting.
try:
    from PyQt6.QtMultimedia import QAudioOutput, QMediaPlayer
    from PyQt6.QtMultimediaWidgets import QGraphicsVideoItem
    HAVE_VIDEO = True
except Exception as _e:            # noqa: BLE001 - reported, never fatal
    QAudioOutput = QMediaPlayer = QGraphicsVideoItem = None
    HAVE_VIDEO = False
    print(f"[Video] playback unavailable ({_e}) — the HUD will not show video.")

from PyQt6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QMainWindow, QPushButton, QScrollArea, QSizePolicy, QSplitter,
    QGraphicsScene, QGraphicsView, QGraphicsPixmapItem,
    QStackedWidget, QTextEdit, QVBoxLayout, QWidget, QProgressBar, QSlider,
)

try:
    from core.avatar import HoloAvatar
except Exception:      # pragma: no cover — HUD must never die over cosmetics
    HoloAvatar = None


def _base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path(__file__).resolve().parent.parent

BASE_DIR   = _base_dir()
CONFIG_DIR = BASE_DIR / "config"
API_FILE   = CONFIG_DIR / "api_keys.json"


def _read_full_config() -> dict:
    """Read api_keys.json config dict (stat-cached via memory.config_manager)."""
    try:
        from memory.config_manager import load_api_keys
        return load_api_keys()
    except Exception:
        try:
            return json.loads(API_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}


# Single source of truth for the release name — the window title, the header
# badge and the readme must never disagree again.
APP_VERSION  = "EVARIS"
APP_PROTOCOL = APP_VERSION.split()[-1]

_DEFAULT_W, _DEFAULT_H = 980, 700
_MIN_W,     _MIN_H     = 820, 580
_LEFT_W  = 148
_RIGHT_W = 340

_OS = platform.system()  # "Windows" | "Darwin" | "Linux"


UI_THEMES = ("bright", "dark")
DEFAULT_UI_THEME = "bright"

_THEME_BRIGHT: dict[str, str] = {
    "BG":            "#f3f4f6",
    "PANEL":         "#fefefe",
    "PANEL2":        "#f8f9fb",
    "BORDER":        "#e5e7eb",
    "BORDER_B":      "#d1d5db",
    "BORDER_A":      "#e4e6ea",
    "PRI":           "#ff6442",
    "PRI_DIM":       "#e85435",
    "PRI_GHO":       "#fff1ee",
    "PRI_BD":        "#ffd5cb",
    "PRI_HOV":       "#ffe4de",
    "ACC":           "#ff6442",
    "ACC2":          "#f59e0b",
    "GREEN":         "#16a34a",
    "GREEN_D":       "#22c55e",
    "RED":           "#ef4444",
    "MUTED_C":       "#ee4343",
    "TEXT":          "#1f2328",
    "TEXT_DIM":      "#6b7280",
    "TEXT_MED":      "#4b5563",
    "WHITE":         "#1e2227",
    "DARK":          "#f2f3f5",
    "BAR_BG":        "#e6e8ec",
    "SURFACE_SOFT":  "#f4f5f7",
    "SURFACE_HOVER": "#e9ecf0",
    "SURFACE_CARD":  "#f7f8fa",
    "DIVIDER":       "#f0f2f5",
    "FOOTER_BG":     "#f9fafb",
    "HEADER_TOP":    "#f8f9fb",
    "HUD_TOP":       "#fcfcfd",
    "HUD_MID":       "#f7f8fa",
    "HUD_BOT":       "#f1f3f6",
    "HUD_MIST":      "#ffffff",
    "MIC_BTN_BG":    "#1f2328",
    "MIC_MUTED_BG":  "#374151",
    "YOU_BUBBLE_BG": "#1f2328",
    "YOU_BUBBLE_FG": "#ffffff",
    "SEND_IDLE_BG":  "#a1a7b3",
    "DASH_BD":       "#cbd5e1",
    "WAVE_GRAY":     "#8f96a3",
    "WAVE_MUTED":    "#d1d5db",
    "SCROLL_HANDLE": "#d0d4da",
    "SCROLL_HOVER":  "#9ca3af",
    "OK_BG":         "#dcfce7",
    "OK_FG":         "#15803d",
    "OK_BD":         "#86efac",
    "OK_HOV":        "#bbf7d0",
    "WARN_BG":       "#fef3c7",
    "WARN_FG":       "#b45309",
    "WARN_BD":       "#fde68a",
    "ERR_BG":        "#fee2e2",
    "ERR_FG":        "#dc2626",
    "ERR_BD":        "#fecaca",
    "ERR_TXT":       "#991b1b",
    "WAIT_BG":       "#ffedd5",
    "WAIT_FG":       "#c2410c",
    "ICON_FG":       "#374151",
    "TIME_FG":       "#9ca3af",
    "OVERLAY_BG":    "#fdfdfe",
    "SYS_BUBBLE_BG": "#f3f4f6",
    "SYS_BUBBLE_BD": "#e8eaee",
    "AI_BUBBLE_BG":  "#ffffff",
    "AI_BUBBLE_BD":  "#e5e7eb",
    "CARD_BD":       "#e8eaee",
    "ROW_BD":        "#eceef2",
    "ROW_HOVER":     "#f1f3f6",
    "DROP_HOV_BG":   "#fff7f5",
}

_THEME_DARK: dict[str, str] = {
    "BG":            "#0f1115",
    "PANEL":         "#171a21",
    "PANEL2":        "#1f242e",
    "BORDER":        "#262b36",
    "BORDER_B":      "#363d4d",
    "BORDER_A":      "#2c3340",
    "PRI":           "#ff6442",
    "PRI_DIM":       "#e85435",
    "PRI_GHO":       "#331d19",
    "PRI_BD":        "#5c2c24",
    "PRI_HOV":       "#40221d",
    "ACC":           "#ff6442",
    "ACC2":          "#f59e0b",
    "GREEN":         "#22c55e",
    "GREEN_D":       "#4ade80",
    "RED":           "#ef4444",
    "MUTED_C":       "#ee4343",
    "TEXT":          "#f3f4f6",
    "TEXT_DIM":      "#9ca3af",
    "TEXT_MED":      "#cbd5e1",
    "WHITE":         "#f9fafb",
    "DARK":          "#12151b",
    "BAR_BG":        "#272c37",
    "SURFACE_SOFT":  "#1e232d",
    "SURFACE_HOVER": "#282f3c",
    "SURFACE_CARD":  "#1c2028",
    "DIVIDER":       "#222731",
    "FOOTER_BG":     "#12151b",
    "HEADER_TOP":    "#13161c",
    "HUD_TOP":       "#1b1f28",
    "HUD_MID":       "#161921",
    "HUD_BOT":       "#12151c",
    "HUD_MIST":      "#161921",
    "MIC_BTN_BG":    "#262c38",
    "MIC_MUTED_BG":  "#353c4b",
    "YOU_BUBBLE_BG": "#2c3340",
    "YOU_BUBBLE_FG": "#f9fafb",
    "SEND_IDLE_BG":  "#3a4252",
    "DASH_BD":       "#384052",
    "WAVE_GRAY":     "#586173",
    "WAVE_MUTED":    "#2d3442",
    "SCROLL_HANDLE": "#3a4150",
    "SCROLL_HOVER":  "#525b6e",
    "OK_BG":         "#142e20",
    "OK_FG":         "#49dd7f",
    "OK_BD":         "#1f5136",
    "OK_HOV":        "#193b29",
    "WARN_BG":       "#332711",
    "WARN_FG":       "#fbbf24",
    "WARN_BD":       "#574016",
    "ERR_BG":        "#34161a",
    "ERR_FG":        "#f87171",
    "ERR_BD":        "#5c2329",
    "ERR_TXT":       "#fca5a5",
    "WAIT_BG":       "#352014",
    "WAIT_FG":       "#fb923c",
    "ICON_FG":       "#d1d5db",
    "TIME_FG":       "#6b7280",
    "OVERLAY_BG":    "#181b22",
    "SYS_BUBBLE_BG": "#1f242e",
    "SYS_BUBBLE_BD": "#2a303d",
    "AI_BUBBLE_BG":  "#212631",
    "AI_BUBBLE_BD":  "#2f3644",
    "CARD_BD":       "#262b36",
    "ROW_BD":        "#262b36",
    "ROW_HOVER":     "#232833",
    "DROP_HOV_BG":   "#2a1c19",
}

_THEME_KEYS = tuple(_THEME_BRIGHT.keys())
_CURRENT_THEME = DEFAULT_UI_THEME


class C:
    # Populated from _THEME_BRIGHT by default; switched live via apply_ui_theme().
    pass


for _tk, _tv in _THEME_BRIGHT.items():
    setattr(C, _tk, _tv)


# Accent-family tokens shift when the user picks a custom hue — neutral
# surfaces, borders and text follow the active theme (Bright or Dark).
_HUE_LINKED = ("PRI", "PRI_DIM", "PRI_GHO", "PRI_BD", "PRI_HOV", "DROP_HOV_BG")
_PALETTE_DEFAULTS: dict[str, str] = {k: _THEME_BRIGHT[k] for k in _HUE_LINKED}

DEFAULT_UI_COLOR = _THEME_BRIGHT["PRI"]


def get_ui_theme() -> str:
    return _CURRENT_THEME


def is_dark_theme() -> bool:
    return _CURRENT_THEME == "dark"


def apply_app_palette(app=None) -> None:
    """Keep Qt's Fusion fallback palette aligned with the active theme."""
    try:
        from PyQt6.QtGui import QPalette
        app = app or QApplication.instance()
        if app is None:
            return
        pal = QPalette()
        pal.setColor(QPalette.ColorRole.Window, QColor(C.BG))
        pal.setColor(QPalette.ColorRole.WindowText, QColor(C.TEXT))
        pal.setColor(QPalette.ColorRole.Base, QColor(C.PANEL))
        pal.setColor(QPalette.ColorRole.AlternateBase, QColor(C.PANEL2))
        pal.setColor(QPalette.ColorRole.ToolTipBase, QColor(C.PANEL))
        pal.setColor(QPalette.ColorRole.ToolTipText, QColor(C.TEXT))
        pal.setColor(QPalette.ColorRole.Text, QColor(C.TEXT))
        pal.setColor(QPalette.ColorRole.Button, QColor(C.PANEL))
        pal.setColor(QPalette.ColorRole.ButtonText, QColor(C.TEXT))
        pal.setColor(QPalette.ColorRole.Highlight, QColor(C.PRI))
        pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
        app.setPalette(pal)
    except Exception:
        pass


def apply_ui_theme(theme_name: str, accent_hex: str | None = None) -> bool:
    """Switch the entire palette between 'bright' and 'dark' while preserving
    the active coral/custom accent colour."""
    global _CURRENT_THEME
    want = str(theme_name or "").strip().lower()
    if want not in UI_THEMES:
        want = DEFAULT_UI_THEME
    keep_accent = (accent_hex or getattr(C, "PRI", DEFAULT_UI_COLOR)).strip().lower()
    src = _THEME_DARK if want == "dark" else _THEME_BRIGHT
    for key, val in src.items():
        setattr(C, key, val)
    _CURRENT_THEME = want
    if keep_accent and keep_accent != src["PRI"].lower():
        apply_ui_accent(keep_accent)
    apply_app_palette()
    return True


def apply_ui_accent(accent_hex: str) -> bool:
    """
    Re-derives the accent-family palette from the chosen accent colour while
    preserving the active theme's (Bright or Dark) surfaces, borders and text.
    """
    import colorsys

    accent_hex = (accent_hex or "").strip().lower()
    if not (accent_hex.startswith("#") and len(accent_hex) == 7):
        return False
    try:
        int(accent_hex[1:], 16)
    except ValueError:
        return False

    def _hsv(h: str) -> tuple[float, float, float]:
        r = int(h[1:3], 16) / 255
        g = int(h[3:5], 16) / 255
        b = int(h[5:7], 16) / 255
        return colorsys.rgb_to_hsv(r, g, b)

    base_map = _THEME_DARK if _CURRENT_THEME == "dark" else _THEME_BRIGHT
    base_h            = _hsv(base_map["PRI"])[0]
    acc_h, acc_s, _av = _hsv(accent_hex)
    dh   = acc_h - base_h
    grey = acc_s < 0.08   # near-grey accent → keep subtle neutral tint

    for key in _HUE_LINKED:
        h, s, v = _hsv(base_map[key])
        if grey:
            s *= 0.15
        r, g, b = colorsys.hsv_to_rgb((h + dh) % 1.0, s, v)
        setattr(C, key, "#{:02x}{:02x}{:02x}".format(
            int(r * 255 + 0.5), int(g * 255 + 0.5), int(b * 255 + 0.5)))
    return True


def current_palette() -> dict[str, str]:
    """A snapshot of all theme tokens currently on class C."""
    return {k: getattr(C, k) for k in _THEME_KEYS}


# Only stylesheet tokens are rewritten by retheme_all_widgets(); painted-only
# tokens read C.* at paint time, so excluding them avoids hex collisions
# (e.g. YOU_BUBBLE_BG / MIC_BTN_BG sharing TEXT's hex or AI_BUBBLE_BG sharing #ffffff).
_CSS_KEYS = (
    "BG", "OVERLAY_BG", "PANEL", "PANEL2", "SURFACE_SOFT", "SURFACE_HOVER",
    "SURFACE_CARD", "DARK", "BORDER", "BORDER_B", "BORDER_A", "BAR_BG",
    "PRI", "PRI_DIM", "PRI_GHO", "PRI_BD", "PRI_HOV", "DROP_HOV_BG",
    "ACC2", "GREEN", "GREEN_D", "RED", "MUTED_C",
    "TEXT", "TEXT_DIM", "TEXT_MED", "WHITE",
    "SCROLL_HANDLE", "SCROLL_HOVER",
    "OK_BG", "OK_FG", "OK_BD", "OK_HOV",
    "WARN_BG", "WARN_FG", "WARN_BD",
    "ERR_BG", "ERR_FG", "ERR_BD", "ERR_TXT",
)


def retheme_all_widgets(old: dict[str, str], new: dict[str, str]) -> None:
    """
    LIVE full theme change. Replaces the old stylesheet palette colours with
    the new ones in EVERY widget's stylesheet across the app (never touching
    literal #ffffff/#000000 or painted-only tokens) and repaints every widget.
    """
    import re
    mapping: dict[str, str] = {}
    for k in _CSS_KEYS:
        if k not in old:
            continue
        ov = old[k].lower()
        nv = new.get(k, ov).lower()
        if ov != nv and ov not in ("#ffffff", "#000000"):
            mapping.setdefault(ov, nv)
    if not mapping:
        return
    keys = sorted(mapping.keys(), key=len, reverse=True)
    app = QApplication.instance()
    if app is None:
        return
    for w in app.allWidgets():
        try:
            ss = w.styleSheet()
            if ss:
                s2 = ss
                # First pass via placeholders prevents swap collisions (e.g. A->B, B->A)
                ph: dict[str, str] = {}
                for i, o in enumerate(keys):
                    token = f"__TH_{i}__"
                    if o in s2.lower():
                        pat = re.compile(re.escape(o), re.IGNORECASE)
                        s2 = pat.sub(token, s2)
                        ph[token] = mapping[o]
                for token, n in ph.items():
                    s2 = s2.replace(token, n)
                if s2 != ss:
                    w.setStyleSheet(s2)
            w.update()
        except Exception:
            pass


def qcol(h: str, a: int = 255) -> QColor:
    c = QColor(h); c.setAlpha(a); return c

