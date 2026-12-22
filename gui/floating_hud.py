"""gui/floating_hud.py — Independent Floating Avatar + Floating HUD Pill.

Both widgets appear whenever EVARIS's main window is minimized (if enabled):
  - FloatingAvatar: transparent animated companion avatar (EVARIS or Vision)
    with dynamic emotions, facial expressions, cursor attention tracking,
    idle blinking/yawning, fast-drag dizzy reactions, and a lightweight speech
    bubble synced to core/avatar_behavior.py.
  - FloatingHUDPill: sleek glass Floating HUD pill with EVARIS logo,
    live state read-out, mic toggle, compact command input, and Stop/Cancel control.

Each widget is an independent top-level always-on-top window: dragging one
moves ONLY that widget, each remembers its own screen position across restarts,
and each has its own enable/disable toggle in Settings -> Customise.
"""
from __future__ import annotations

import math
import random
import threading
import time

from PyQt6.QtCore import QPoint, QPointF, QRect, QRectF, Qt, QTimer
from PyQt6.QtGui import (
    QBrush, QColor, QCursor, QFont, QFontMetrics, QGuiApplication, QPainter,
    QPainterPath, QPen, QPixmap, QRadialGradient,
)
from PyQt6.QtWidgets import (
    QApplication, QHBoxLayout, QLineEdit, QMenu, QWidget,
)

from core.avatar_behavior import behavior_hub
from gui.style import px_font, with_alpha
from gui.theme import C, _read_full_config, qcol
from gui.widgets import ArcLogo

_BUSY = ("THINKING", "PROCESSING", "SPEAKING")
_ACTIVE = ("LISTENING", "THINKING", "PROCESSING", "SPEAKING")
_STATE_COL = {
    "LISTENING":    "PRI",
    "SPEAKING":     "PRI_DIM",
    "THINKING":     "ACC2",
    "PROCESSING":   "ACC2",
    "MUTED":        "MUTED_C",
    "IDLE":         "TEXT_DIM",
    "SLEEPING":     "TEXT_DIM",
    "INITIALISING": "TEXT_DIM",
}

_AVATAR_BOX_W, _AVATAR_BOX_H = 112, 146
_AVATAR_SPRITE_W, _AVATAR_SPRITE_H = 82, 118
_PILL_W, _PILL_H = 520, 62


def _load_avatar_pixmap(model: str = "evaris") -> QPixmap:
    """Load the transparent chibi avatar PNG for the active AI ('evaris' or 'vision')."""
    try:
        from core.branding import logo_path
        kind = "vision_floating_avatar" if str(model or "").strip().lower() == "vision" else "floating_avatar"
        p = logo_path(kind)
        if p is not None and p.is_file():
            pm = QPixmap(str(p))
            if not pm.isNull():
                return pm
    except Exception:
        pass
    return QPixmap()


class _SpeechBubble(QWidget):
    """Lightweight frameless glass speech bubble floating beside/above FloatingAvatar."""

    def __init__(self, avatar_host):
        super().__init__()
        self._avatar = avatar_host
        self._text = ""
        self._model = "evaris"
        self._tail_down = True

        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)

    def set_content(self, text: str, model: str) -> None:
        txt = str(text or "").strip()
        if not txt:
            if self.isVisible():
                self.hide()
            self._text = ""
            return
        self._text = txt
        self._model = model
        font = px_font(11.0, weight=QFont.Weight.Medium)
        fm = QFontMetrics(font)
        max_w = 228
        rect = fm.boundingRect(QRect(0, 0, max_w, 400),
                               int(Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignLeft),
                               txt)
        w = max(84, min(max_w + 26, rect.width() + 28))
        h = max(34, rect.height() + 24)
        self.setFixedSize(w, h + 8)
        self.reposition()
        if self._avatar.isVisible():
            if not self.isVisible():
                self.show()
            self.raise_()
            self.update()

    def reposition(self) -> None:
        if not self._text:
            return
        av = self._avatar
        scr = QGuiApplication.screenAt(av.frameGeometry().center()) or QApplication.primaryScreen()
        geo = scr.availableGeometry() if scr is not None else QRect(0, 0, 1920, 1080)

        x = av.x() + (av.width() - self.width()) // 2
        x = min(max(x, geo.left() + 6), max(geo.left() + 6, geo.right() - self.width() - 6))

        above_y = av.y() - self.height() + 6
        if above_y >= geo.top() + 4:
            self._tail_down = True
            y = above_y
        else:
            self._tail_down = False
            y = min(geo.bottom() - self.height() - 4, av.y() + av.height() - 4)
        self.move(x, y)

    def paintEvent(self, _):
        if not self._text:
            return
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        W, H = float(self.width()), float(self.height())
        tail_h = 7.0
        body_y = 2.0 if self._tail_down else tail_h + 1.0
        body_h = H - tail_h - 3.0
        rect = QRectF(2.0, body_y, W - 4.0, body_h)
        r = 12.0

        accent = QColor("#e11d74") if self._model == "vision" else qcol(C.PRI)
        border = QColor(accent.red(), accent.green(), accent.blue(), 190)

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(8, 10, 16, 60))
        p.drawRoundedRect(rect.adjusted(-1.0, 2.0, 1.0, 2.5), r + 1.0, r + 1.0)

        p.setPen(QPen(border, 1.2))
        p.setBrush(QBrush(qcol(C.SURFACE_SOFT, 238)))
        p.drawRoundedRect(rect, r, r)

        # Small pointer triangle toward avatar
        tx = max(18.0, min(W - 18.0, self._avatar.x() + self._avatar.width() * 0.5 - self.x()))
        tri = QPainterPath()
        if self._tail_down:
            base_y = body_y + body_h
            tri.moveTo(tx - 6.0, base_y - 0.5)
            tri.lineTo(tx, base_y + tail_h - 0.5)
            tri.lineTo(tx + 6.0, base_y - 0.5)
        else:
            tri.moveTo(tx - 6.0, body_y + 0.5)
            tri.lineTo(tx, body_y - tail_h + 0.5)
            tri.lineTo(tx + 6.0, body_y + 0.5)
        tri.closeSubpath()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(qcol(C.SURFACE_SOFT, 238)))
        p.drawPath(tri)

        p.setFont(px_font(11.0, weight=QFont.Weight.Medium))
        p.setPen(QPen(qcol(C.TEXT)))
        p.drawText(rect.adjusted(11.0, 6.0, -11.0, -6.0),
                   int(Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignCenter),
                   self._text)
        p.end()


class _StatePill(QWidget):
    """Small glass read-out: breathing state dot + label (passes mouse to drag)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(132, 34)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._state = "IDLE"
        self._phase = 0.0
        self._tmr = QTimer(self)
        self._tmr.setTimerType(Qt.TimerType.CoarseTimer)
        self._tmr.setInterval(90)
        self._tmr.timeout.connect(self._tick)

    def _active(self) -> bool:
        return self._state in _BUSY or self._state == "LISTENING"

    def _tick(self):
        self._phase += 0.13
        self.update()

    def sync_timer(self, host_visible: bool):
        if host_visible and self._active():
            if not self._tmr.isActive():
                self._tmr.start()
        elif self._tmr.isActive():
            self._tmr.stop()

    def set_state(self, state: str, host_visible: bool = False):
        state = str(state or "IDLE").upper()
        self._state = state
        self.sync_timer(host_visible)
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()
        pill = QRectF(1.0, 1.0, W - 2.0, H - 2.0)
        r = pill.height() / 2.0

        p.setPen(QPen(qcol(C.BORDER, 200), 1.0))
        p.setBrush(QBrush(qcol(C.SURFACE_SOFT, 195)))
        p.drawRoundedRect(pill, r, r)

        col = qcol(getattr(C, _STATE_COL.get(self._state, "TEXT_DIM")))
        cx, cy = 22.0, H / 2.0
        active = self._active()
        glow = int(46 + 52 * abs(math.sin(self._phase))) if active else 26

        halo = QRadialGradient(cx, cy, 15.0)
        halo.setColorAt(0.0, QColor(col.red(), col.green(), col.blue(), glow))
        halo.setColorAt(1.0, QColor(col.red(), col.green(), col.blue(), 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(halo))
        p.drawEllipse(QPointF(cx, cy), 15.0, 15.0)

        p.setBrush(QBrush(col))
        p.drawEllipse(QPointF(cx, cy), 4.2, 4.2)

        p.setFont(px_font(10.5, weight=QFont.Weight.Bold if active else QFont.Weight.Medium))
        p.setPen(QPen(col if active else qcol(C.TEXT_MED)))
        p.drawText(QRectF(36.0, 0.0, W - 46.0, H),
                   int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), self._state)
        p.end()


class _MicDot(QWidget):
    """Microphone indicator — click toggles mute through MainWindow."""

    def __init__(self, on_toggle, parent=None):
        super().__init__(parent)
        self.setFixedSize(34, 34)
        self._active = True
        self._hover = False
        self._on_toggle = on_toggle

    def set_mic(self, active: bool):
        self._active = bool(active)
        self.update()

    def enterEvent(self, _):
        self._hover = True
        self.update()

    def leaveEvent(self, _):
        self._hover = False
        self.update()

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            self._on_toggle()
            ev.accept()
        else:
            ev.ignore()

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        c = self.width() / 2.0
        body = QColor(C.GREEN_D if self._active else C.SURFACE_HOVER)
        glyph = QColor("#ffffff") if self._active else QColor(C.TEXT_DIM)

        if self._hover:
            ring = QRadialGradient(c, c, 17.5)
            ring.setColorAt(0.0, with_alpha(body, 0.30))
            ring.setColorAt(1.0, with_alpha(body, 0.0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(ring))
            p.drawEllipse(QPointF(c, c), 17.5, 17.5)

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(body))
        p.drawEllipse(QPointF(c, c), 14.5, 14.5)

        p.setPen(QPen(glyph, 1.8))
        p.setBrush(Qt.BrushStyle.NoBrush)
        cap = QRectF(c - 3.0, c - 7.5, 6.0, 10.5)
        p.drawRoundedRect(cap, 3.0, 3.0)
        p.drawArc(QRectF(c - 6.0, c - 6.5, 12.0, 12.0), int(-90 * 16), int(180 * 16))
        p.drawLine(QPointF(c, c + 5.2), QPointF(c, c + 8.0))

        if not self._active:
            p.setPen(QPen(QColor(C.RED), 2.0))
            p.drawLine(QPointF(c - 8.5, c - 8.5), QPointF(c + 8.5, c + 8.5))
        p.end()


class _StopBtn(QWidget):
    """Stop/Cancel — visible when EVARIS is thinking, processing, or speaking."""

    def __init__(self, on_click, parent=None):
        super().__init__(parent)
        self.setFixedSize(34, 34)
        self._busy = False
        self._hover = False
        self._on_click = on_click

    def set_busy(self, busy: bool):
        self._busy = bool(busy)
        self.setVisible(self._busy)
        self.update()

    def enterEvent(self, _):
        self._hover = True
        self.update()

    def leaveEvent(self, _):
        self._hover = False
        self.update()

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            self._on_click()
            ev.accept()
        else:
            ev.ignore()

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        c = self.width() / 2.0
        col = QColor(C.PRI_DIM) if self._hover else QColor(C.PRI)

        halo = QRadialGradient(c, c, 17.5)
        halo.setColorAt(0.0, with_alpha(col, 0.28))
        halo.setColorAt(1.0, with_alpha(col, 0.0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(halo))
        p.drawEllipse(QPointF(c, c), 17.5, 17.5)

        p.setBrush(QBrush(col))
        p.drawEllipse(QPointF(c, c), 14.5, 14.5)

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(QColor("#ffffff")))
        p.drawRoundedRect(QRectF(c - 4.2, c - 4.2, 8.4, 8.4), 2.0, 2.0)
        p.end()


class _FloatingWindowBase(QWidget):
    """Shared top-level floating window behavior: drag, screen clamp, position
    persistence, restore/mute/exit actions, and context menu."""

    _pos_config_key: str = "floating_hud_pos"
    _close_action_label: str = "Close"

    def _close_self(self):
        self.hide()

    def _show_context_menu(self, global_pos: QPoint):
        if self._menu_open:
            return
        self._menu_open = True
        try:
            panel_bg = getattr(C, "PANEL", getattr(C, "SURFACE_SOFT", "#171a21"))
            menu = QMenu(self)
            menu.setStyleSheet(f"""
                QMenu {{
                    background: {panel_bg};
                    color: {C.TEXT};
                    border: 1px solid {C.BORDER_B};
                    border-radius: 8px;
                    padding: 4px;
                }}
                QMenu::item {{
                    padding: 6px 14px;
                    border-radius: 5px;
                }}
                QMenu::item:selected {{
                    background: {C.PRI_GHO};
                    color: {C.PRI};
                }}
            """)
            is_vision = (behavior_hub.active_model() == "vision")
            ai_name = "Vision" if is_vision else str(getattr(self._win, "_assistant_name", "EVARIS") or "EVARIS")
            act_open = menu.addAction(f"Open {ai_name}")
            muted = bool(getattr(self._win, "_muted", False))
            act_voice = menu.addAction(
                "Voice Assistant: Unmute" if muted else "Voice Assistant: Mute"
            )
            menu.addSeparator()
            act_close = menu.addAction(self._close_action_label)

            chosen = menu.exec(global_pos)
            if chosen is None:
                return
            if chosen == act_open:
                self._restore_main_window()
            elif chosen == act_voice:
                self._toggle_voice_assistant()
            elif chosen == act_close:
                self._close_self()
        except Exception as exc:
            print(f"[FloatingHUD] context menu error: {exc}")
        finally:
            self._menu_open = False

    def contextMenuEvent(self, ev):
        ev.accept()
        self._show_context_menu(ev.globalPos())

    def __init__(self, win):
        super().__init__()
        self._win = win
        self._press_global: QPoint | None = None
        self._last_global: QPoint | None = None
        self._dragging: bool = False
        self._click_cb = None
        self._menu_open: bool = False

        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)

        try:
            from core.branding import evaris_qicon
            ico = evaris_qicon()
            if not ico.isNull():
                self.setWindowIcon(ico)
        except Exception:
            pass

    def _target_screen_geo(self):
        center = self.frameGeometry().center()
        scr = QGuiApplication.screenAt(center) or QApplication.primaryScreen()
        return scr.availableGeometry() if scr is not None else QApplication.primaryScreen().availableGeometry()

    def _default_pos(self, geo) -> tuple[int, int]:
        return geo.x() + (geo.width() - self.width()) // 2, geo.top() + 8

    def _place_initial(self):
        scr = QApplication.primaryScreen()
        geo = scr.availableGeometry() if scr is not None else self._target_screen_geo()
        saved = _read_full_config().get(self._pos_config_key)
        if isinstance(saved, dict) and "x" in saved and "y" in saved:
            try:
                sx, sy = int(saved["x"]), int(saved["y"])
                if sx >= 0 and sy >= 0:
                    pt = QPoint(sx + self.width() // 2, sy + self.height() // 2)
                    s_saved = QGuiApplication.screenAt(pt)
                    if s_saved is not None:
                        geo = s_saved.availableGeometry()
                    self.move(sx, sy)
                    self._clamp_to_screen(geo)
                    return
            except Exception:
                pass
        dx, dy = self._default_pos(geo)
        self.move(dx, dy)
        self._clamp_to_screen(geo)

    def _clamp_to_screen(self, geo=None):
        if geo is None:
            geo = self._target_screen_geo()
        max_x = max(geo.left(), geo.right() - self.width() + 1)
        max_y = max(geo.top(), geo.bottom() - self.height() + 1)
        x = min(max(self.x(), geo.left()), max_x)
        y = min(max(self.y(), geo.top()), max_y)
        if x != self.x() or y != self.y():
            self.move(x, y)

    def _save_position(self):
        try:
            from memory.config_manager import update_config
            update_config(**{self._pos_config_key: {"x": int(self.x()), "y": int(self.y())}})
        except Exception:
            pass

    def _begin_drag(self, gp: QPoint, click_action=None):
        self._press_global = gp
        self._last_global = gp
        self._dragging = False
        self._click_cb = click_action

    def _step_drag(self, gp: QPoint):
        if self._press_global is None:
            return
        if not self._dragging and (gp - self._press_global).manhattanLength() > 5:
            self._dragging = True
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        if self._dragging and self._last_global is not None:
            delta = gp - self._last_global
            self._last_global = gp
            self.move(self.pos() + delta)
            self._clamp_to_screen()

    def _end_drag(self):
        if self._press_global is None:
            return
        was_drag = self._dragging
        cb = self._click_cb
        self._press_global = None
        self._last_global = None
        self._dragging = False
        self._click_cb = None
        self.unsetCursor()
        if was_drag:
            self._save_position()
        elif cb is not None and not self._menu_open:
            cb()

    def _restore_main_window(self):
        win = self._win
        win.showNormal()
        win.activateWindow()
        win.raise_()

    def _toggle_voice_assistant(self):
        self._win._toggle_mute()

    def _on_stop(self):
        self._win._do_interrupt()

    def refresh_theme(self):
        self.update()


class FloatingAvatar(_FloatingWindowBase):
    """Independent always-on-top animated transparent chibi companion window
    with dynamic emotions, cursor awareness, facial expressions & speech bubble."""

    _pos_config_key = "floating_avatar_pos"
    _close_action_label = "Close Avatar"

    def _close_self(self):
        """Hide only the floating avatar without affecting the main EVARIS window."""
        if self._bubble.isVisible():
            self._bubble.hide()
        self.hide()

    def __init__(self, win, show_now: bool = False):
        super().__init__(win)
        self.setFixedSize(_AVATAR_BOX_W, _AVATAR_BOX_H)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        self._state = "IDLE"
        self._mic_active = True
        self._live_amp = 0.0
        self._amp_disp = 0.0

        # Real-time viseme lip-sync & speaking kinematics
        self._speaking = False
        self._speech_tone = "neutral"
        self._visemes = None          # standalone offline (frames, hop, t0)
        self._ext_vis_open: float | None = None
        self._ext_vis_wide: float = 0.0
        self._ext_vis_level: float | None = None
        self._ext_vis_at: float = 0.0
        self._v_open = 1.0
        self._v_wide = 0.0
        self._v_peak = 0.18
        self._mouth = 0.0
        self._wide = 0.0
        self._emph = 0.0
        self._pitch_disp = 0.0
        self._brow = 0.0
        self._amp_slow = 0.0
        self._speech_phase = 0.0

        self._phase = 0.0
        self._last_t = time.monotonic()
        self._hover = False
        self._bob_y = 0.0
        self._sway_x = 0.0
        self._tilt_deg = 0.0
        self._sx = 1.0
        self._sy = 1.0

        # Attention awareness, blinking, and emotion state
        self._gaze_x = 0.0
        self._gaze_y = 0.0
        self._idle_gaze_x = 0.0
        self._idle_gaze_until = 0.0
        self._blink = 0.0
        self._next_blink_at = self._last_t + random.uniform(2.5, 5.2)
        self._last_cursor_pt: QPoint | None = None
        self._emotion = "normal"
        self._emotion_elapsed = 0.0
        self._yawning = False
        self._last_speech_seq = -1

        try:
            from memory.config_manager import get_assistant_model
            self._model = get_assistant_model()
        except Exception:
            self._model = "evaris"
        self._base_pm = _load_avatar_pixmap(self._model)
        self._scaled_pm = QPixmap()
        self._scaled_dpr = 0.0

        self._bubble = _SpeechBubble(self)

        self._tmr = QTimer(self)
        self._tmr.setTimerType(Qt.TimerType.CoarseTimer)
        self._tmr.timeout.connect(self._tick)
        self._sync_timer_rate()

        init_state = str(getattr(win.hud, "state", "IDLE") or "IDLE").upper()
        init_mic = not bool(getattr(win, "_muted", False))
        self.set_state(init_state)
        self.set_mic(init_mic)

        behavior_hub.set_level_callback(self.set_level)
        behavior_hub.set_viseme_callback(self.push_visemes)

        self._place_initial()
        if show_now:
            self.show()

    def _default_pos(self, geo) -> tuple[int, int]:
        pill_left = geo.x() + (geo.width() - _PILL_W) // 2
        x = max(geo.left() + 8, pill_left - _AVATAR_BOX_W - 10)
        y = geo.top() + 8
        return x, y

    def _sync_timer_rate(self):
        active = (
            self._state in _ACTIVE
            or self._speaking
            or self._visemes is not None
            or self._live_amp > 0.03
            or self._mouth > 0.02
            or self._emotion not in ("normal", "sleepy")
        )
        interval = 25 if (self._speaking or self._visemes is not None) else (33 if active else 55)
        if self._tmr.interval() != interval:
            self._tmr.setInterval(interval)

    def _sync_timer(self, visible: bool):
        if visible:
            self._last_t = time.monotonic()
            self._sync_timer_rate()
            if not self._tmr.isActive():
                self._tmr.start()
        else:
            if self._tmr.isActive():
                self._tmr.stop()
            if self._bubble.isVisible():
                self._bubble.hide()

    def showEvent(self, event):
        super().showEvent(event)
        self._clamp_to_screen()
        self._sync_timer(True)
        self.raise_()
        snap = behavior_hub.snapshot(self._model)
        if snap["speech_text"]:
            self._bubble.set_content(snap["speech_text"], self._model)

    def hideEvent(self, event):
        self._sync_timer(False)
        super().hideEvent(event)

    def moveEvent(self, event):
        super().moveEvent(event)
        if self._bubble.isVisible():
            self._bubble.reposition()

    def set_assistant_model(self, model: str):
        """Switch displayed floating avatar immediately between 'evaris' and 'vision'."""
        m = "vision" if str(model or "").strip().lower() == "vision" else "evaris"
        if m == self._model and not self._base_pm.isNull():
            return
        self._model = m
        self._base_pm = _load_avatar_pixmap(m)
        self._scaled_pm = QPixmap()
        self._scaled_dpr = 0.0
        self._last_speech_seq = -1
        if self._bubble.isVisible():
            self._bubble.hide()
        self.update()

    def set_state(self, state: str):
        st = str(state or "IDLE").strip().upper()
        if st != self._state:
            self._state = st
            self._sync_timer_rate()
            if self.isVisible():
                self.update()

    def set_mic(self, active: bool):
        self._mic_active = bool(active)
        if self.isVisible():
            self.update()

    def set_level(self, level: float):
        try:
            self._live_amp = min(1.0, max(0.0, float(level)))
        except (TypeError, ValueError):
            pass

    def push_visemes(self, frames, hop: float, at: float) -> None:
        """Schedule standalone 50Hz viseme frames [(level, openness, width)] for offline speech."""
        try:
            if not frames:
                return
            self._visemes = (list(frames), float(at), max(1e-3, float(hop)))
            self._speaking = True
            self._sync_timer_rate()
        except Exception:
            pass

    def set_speech_frame(
        self,
        *,
        speaking: bool,
        level: float,
        v_level: float | None = None,
        v_open: float | None = None,
        v_wide: float | None = None,
        pitch: float = 0.0,
        tone: str = "neutral",
    ) -> None:
        """Receive frame-synced visemes, pitch, and spoken tone directly from HudCanvas._step()."""
        self._speaking = bool(speaking)
        self.set_level(level)
        if v_level is not None or v_open is not None:
            self._ext_vis_level = v_level
            self._ext_vis_open = v_open
            self._ext_vis_wide = float(v_wide or 0.0)
            self._ext_vis_at = time.monotonic()
        elif not speaking:
            self._ext_vis_level = None
            self._ext_vis_open = None
            self._ext_vis_wide = 0.0
        try:
            p = min(1.0, max(0.0, float(pitch)))
            self._pitch_disp += (p - self._pitch_disp) * 0.45
        except (TypeError, ValueError):
            pass
        self._speech_tone = str(tone or "neutral").strip().lower()
        self._sync_timer_rate()

    def _begin_drag(self, gp: QPoint, click_action=None):
        super()._begin_drag(gp, click_action=click_action)
        behavior_hub.on_avatar_drag_begin()

    def _step_drag(self, gp: QPoint):
        prev = self._last_global
        super()._step_drag(gp)
        if self._dragging and prev is not None:
            delta = gp - prev
            behavior_hub.on_avatar_drag_step(delta.x(), delta.y())

    def _on_avatar_clicked(self):
        behavior_hub.on_avatar_click()
        self._restore_main_window()

    def _tick(self):
        if not self.isVisible():
            self._tmr.stop()
            if self._bubble.isVisible():
                self._bubble.hide()
            return

        now = time.monotonic()
        dt = min(0.08, max(0.008, now - self._last_t))
        self._last_t = now

        # Cursor attention & behavior step (only runs while visible)
        cp = QCursor.pos()
        center = self.frameGeometry().center()
        dx_c = cp.x() - center.x()
        dy_c = cp.y() - center.y()
        dist = math.hypot(dx_c, dy_c)
        cursor_near = dist < 290.0
        if self._last_cursor_pt is not None:
            cdx = cp.x() - self._last_cursor_pt.x()
            cdy = cp.y() - self._last_cursor_pt.y()
            cursor_speed = math.hypot(cdx, cdy) / dt
        else:
            cursor_speed = 0.0
        self._last_cursor_pt = cp

        behavior_hub.on_cursor_tick(dt, cursor_near, cursor_speed, self._hover, self._state)
        snap = behavior_hub.snapshot(self._model)
        self._emotion = snap["emotion"]
        self._emotion_elapsed = snap["elapsed"]
        self._yawning = bool(snap["yawning"])
        if snap.get("speech_tone", "neutral") != "neutral":
            self._speech_tone = snap["speech_tone"]
        elif not self._speaking and self._visemes is None:
            self._speech_tone = "neutral"

        # Resolve active viseme frame (standalone schedule OR live HudCanvas schedule)
        v_level = v_open = None
        v_wide = 0.0
        local_speaking = False
        if self._visemes is not None:
            vframes, vt0, vhop = self._visemes
            vi = int((time.time() - vt0) / vhop)
            if 0 <= vi < len(vframes):
                v_level, v_open, v_wide = vframes[vi]
                local_speaking = True
            elif vi >= len(vframes):
                self._visemes = None
                self._speaking = False
        elif (now - self._ext_vis_at) <= 0.12 and (self._ext_vis_level is not None or self._ext_vis_open is not None):
            v_level = self._ext_vis_level
            v_open = self._ext_vis_open
            v_wide = self._ext_vis_wide

        # Sync speech bubble cleanly
        if snap["speech_seq"] != self._last_speech_seq or (not snap["speech_text"] and self._bubble.isVisible()):
            self._last_speech_seq = snap["speech_seq"]
            self._bubble.set_content(snap["speech_text"], self._model)

        # Gaze tracking toward nearby cursor, or natural idle look-around
        if cursor_near and self._emotion != "sleepy":
            gx_tgt = max(-1.0, min(1.0, dx_c / 180.0))
            gy_tgt = max(-1.0, min(1.0, dy_c / 180.0))
        elif self._emotion in ("normal", "excited"):
            if now >= self._idle_gaze_until:
                self._idle_gaze_x = random.choice((-0.65, 0.0, 0.0, 0.65))
                self._idle_gaze_until = now + random.uniform(2.2, 4.8)
            gx_tgt, gy_tgt = self._idle_gaze_x, 0.0
        else:
            gx_tgt, gy_tgt = 0.0, 0.25 if self._emotion == "sad" else 0.0

        gk = min(1.0, dt * 8.5)
        self._gaze_x += (gx_tgt - self._gaze_x) * gk
        self._gaze_y += (gy_tgt - self._gaze_y) * gk

        # Natural blink cycle
        if self._blink > 0.0:
            self._blink = max(0.0, self._blink - dt * (5.0 if self._emotion == "sleepy" else 8.5))
        elif now >= self._next_blink_at:
            self._blink = 1.0
            gap = random.uniform(1.8, 3.2) if self._emotion == "sleepy" else random.uniform(3.2, 5.8)
            self._next_blink_at = now + gap

        self._live_amp *= 0.88
        self._amp_disp += (self._live_amp - self._amp_disp) * 0.42
        amp = self._amp_disp

        st = self._state
        live_speech = (self._speaking or local_speaking or st == "SPEAKING") and self._mic_active

        # Real-time articulated mouth kinematics
        if v_open is None:
            shape = 1.0
        else:
            self._v_open += (float(v_open) - self._v_open) * (1.0 - math.exp(-dt / 0.032))
            shape = self._v_open

        if v_level is None:
            gated = max(0.0, (amp - 0.05) / 0.95)
            drive = (gated ** 0.62) * (shape ** 0.75)
        else:
            self._v_peak = max(float(v_level), self._v_peak - dt * 0.55)
            ref = max(0.18, self._v_peak)
            q = (float(v_level) - 0.10 * ref) / (ref * 0.90)
            drive = (max(0.0, min(1.0, q)) ** 0.82) * (shape ** 0.75)

        mouth_tgt = min(1.0, drive) if (live_speech or amp > 0.04) else 0.0
        tau_m = 0.024 if mouth_tgt > self._mouth else (0.034 if live_speech else 0.125)
        self._mouth += (mouth_tgt - self._mouth) * (1.0 - math.exp(-dt / tau_m))
        if self._mouth < 0.004:
            self._mouth = 0.0

        wide_tgt = float(v_wide) if (live_speech and v_open is not None) else 0.0
        self._wide += (max(-1.0, min(1.0, wide_tgt)) - self._wide) * (1.0 - math.exp(-dt / 0.032))

        # Syllable emphasis & eyebrow envelope
        tau_e = 0.055 if self._mouth > self._emph else 0.28
        self._emph += (self._mouth - self._emph) * (1.0 - math.exp(-dt / tau_e))

        env = amp if live_speech else 0.0
        tau_s = 0.14 if env > self._amp_slow else 0.34
        self._amp_slow += (env - self._amp_slow) * (1.0 - math.exp(-dt / tau_s))

        tone = self._speech_tone
        brow_tone = {
            "happy": 0.32,
            "surprised": 0.72,
            "confused": 0.42,
            "sad": -0.28,
            "annoyed": -0.52,
        }.get(tone, 0.0)
        brow_tgt = 0.55 * self._amp_slow + 0.38 * self._pitch_disp + brow_tone
        self._brow += (max(-0.6, min(1.0, brow_tgt)) - self._brow) * min(1.0, dt * 10.0)
        if live_speech:
            self._speech_phase += dt * (2.2 + 1.4 * self._emph)

        emo = self._emotion
        el = self._emotion_elapsed

        rate = 1.0
        if emo == "dizzy":
            rate = 2.4
        elif emo == "excited":
            rate = 1.8
        elif emo == "sleepy":
            rate = 0.55
        elif emo == "sad":
            rate = 0.65
        elif live_speech:
            rate = 1.35 + 0.8 * amp
        elif st in ("THINKING", "PROCESSING"):
            rate = 1.35
        elif st == "LISTENING":
            rate = 1.15
        elif st == "MUTED":
            rate = 0.55
        self._phase += dt * rate
        t = self._phase

        tgt_x = tgt_y = tgt_tilt = 0.0
        tgt_sx = tgt_sy = 1.0

        # Base assistant-state & conversational speaking gestures
        if live_speech:
            poise = 0.72 if self._model == "vision" else 1.05
            sp_wave = math.sin(self._speech_phase)
            sp_nod = self._emph * 2.6 * poise
            tgt_y = -1.8 - 2.6 * self._emph - 1.2 * abs(math.sin(self._speech_phase * 0.7))
            tgt_x = 1.8 * poise * math.sin(self._speech_phase * 0.65)
            tgt_tilt = (2.8 * poise * sp_wave * (0.35 + 0.65 * self._amp_slow)) + (0.9 * sp_nod * math.cos(self._speech_phase))
            tgt_sy = 1.0 + 0.028 * self._emph + 0.015 * self._pitch_disp
            tgt_sx = 1.0 - 0.012 * self._emph
            if tone == "confused":
                tgt_tilt += 5.5
            elif tone == "sad":
                tgt_tilt -= 3.0
                tgt_y += 1.5
        elif st == "LISTENING":
            tgt_y = -2.0 * math.sin(t * 2.2) - 2.2 * amp
            tgt_tilt = 2.0 * math.sin(t * 1.45) + (1.4 * amp * math.cos(t * 3.1))
            tgt_sy = 1.0 + 0.015 * math.sin(t * 2.2) + 0.018 * amp
            tgt_sx = 1.0 - 0.008 * math.sin(t * 2.2)
        elif st == "THINKING":
            wave = math.sin(t * 1.55)
            tgt_tilt = 5.0 * wave
            tgt_x = 1.6 * wave
            tgt_y = -2.2 - 1.4 * abs(wave)
            tgt_sy = 1.01
        elif st == "PROCESSING":
            tgt_y = -2.4 + 1.6 * math.sin(t * 2.6)
            tgt_tilt = 1.4 * math.sin(t * 1.3)
        elif st == "MUTED":
            tgt_y = -0.9 * math.sin(t * 1.3)
        else:
            tgt_y = -2.2 * math.sin(t * 1.7)
            tgt_sy = 1.0 + 0.010 * math.sin(t * 1.7)
            cycle = t % 9.0
            if 5.5 < cycle < 7.6:
                window = math.sin(((cycle - 5.5) / 2.1) * math.pi)
                tgt_tilt = 2.8 * window * math.sin(t * 2.5)

        # Emotion overrides & layering
        if emo == "dizzy":
            fade = max(0.25, 1.0 - el / 4.0)
            tgt_tilt += 11.5 * math.sin(el * 12.5) * fade
            tgt_x += 4.2 * math.cos(el * 9.5) * fade
            tgt_y += -2.5 + 2.2 * math.sin(el * 9.5) * fade
        elif emo == "sleepy":
            tgt_y = 1.8 + 1.2 * math.sin(t * 1.4)
            tgt_tilt = 3.2 * math.sin(t * 0.9) - 2.0
            if self._yawning:
                tgt_sy = 1.05
                tgt_sx = 0.96
                tgt_y -= 2.5
            else:
                tgt_sy = 0.97 + 0.01 * math.sin(t * 1.4)
        elif emo == "annoyed":
            shake = math.exp(-el * 1.1) * math.sin(el * 28.0)
            tgt_x += 3.2 * shake
            tgt_tilt = -3.8 + 2.5 * shake
            tgt_sx = 1.025
            tgt_sy = 0.975
        elif emo == "excited":
            hop = abs(math.sin(el * 8.2)) * math.exp(-el * 0.45)
            tgt_y -= 7.5 * hop
            tgt_tilt += 4.5 * math.sin(el * 9.0) * math.exp(-el * 0.5)
            tgt_sy += 0.045 * hop
            tgt_sx -= 0.025 * hop
        elif emo == "surprised":
            pop = math.exp(-el * 2.6)
            tgt_y -= 9.0 * pop
            tgt_sx *= 1.0 + 0.08 * pop
            tgt_sy *= 1.0 + 0.08 * pop
        elif emo == "sad":
            tgt_y = 2.6 + 0.6 * math.sin(t * 1.2)
            tgt_tilt = -4.2
            tgt_sy = 0.965
            tgt_sx = 1.015
        elif emo == "wakeup":
            perk = math.exp(-el * 2.2)
            tgt_y -= 6.5 * perk
            tgt_sy *= 1.0 + 0.06 * perk

        # Cursor attention lean
        if cursor_near and emo not in ("dizzy", "sleepy", "sad"):
            tgt_tilt += 3.4 * self._gaze_x
            tgt_x += 2.0 * self._gaze_x

        if self._hover and not self._dragging:
            tgt_sy *= 1.03
            tgt_sx *= 1.03
            tgt_y -= 1.6

        k = min(1.0, dt * 11.0)
        self._sway_x += (tgt_x - self._sway_x) * k
        self._bob_y += (tgt_y - self._bob_y) * k
        self._tilt_deg += (tgt_tilt - self._tilt_deg) * k
        self._sx += (tgt_sx - self._sx) * k
        self._sy += (tgt_sy - self._sy) * k

        self._sync_timer_rate()
        self.update()

    def _sprite_pixmap(self, dpr: float) -> QPixmap:
        if self._base_pm.isNull():
            return self._base_pm
        dpr_q = round(max(1.0, dpr), 2)
        if self._scaled_pm.isNull() or abs(self._scaled_dpr - dpr_q) > 0.05:
            tw = max(1, int(round(_AVATAR_SPRITE_W * dpr_q)))
            th = max(1, int(round(_AVATAR_SPRITE_H * dpr_q)))
            pm = self._base_pm.scaled(
                tw, th,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            pm.setDevicePixelRatio(dpr_q)
            self._scaled_pm = pm
            self._scaled_dpr = dpr_q
        return self._scaled_pm

    def _paint_mouth(self, p: QPainter, lw: float, lh: float) -> None:
        """Render real-time articulated mouth shapes (visemes + tone curve)."""
        m_open = self._mouth
        m_wide = self._wide
        tone = self._speech_tone
        emo = self._emotion
        speaking = (m_open >= 0.022) or self._speaking or (self._visemes is not None)
        eff_tone = tone if tone != "neutral" else (
            "happy" if emo in ("excited", "wakeup") else
            "sad" if emo == "sad" else
            "annoyed" if emo == "annoyed" else
            "surprised" if emo == "surprised" else "neutral"
        )
        if self._yawning and emo == "sleepy":
            m_open = max(m_open, 0.58)
            m_wide = -0.35
            speaking = True

        if self._model == "vision":
            # Exact mouth center on vision_floating_avatar.png: (0.458, 0.571), width ~0.11
            if not speaking and eff_tone == "neutral":
                return  # Keep Vision's exact static neutral mouth line untouched
            face_pink = QColor(198, 35, 127)
            ink = QColor(28, 11, 20)
            cavity = QColor(54, 10, 30)
            tongue = QColor(224, 84, 148)

            mx = -lw * 0.5 + 0.458 * lw
            my = -lh + 0.571 * lh
            base_w = 0.112 * lw

            # Mask only the static 1D mouth line with exact face pink
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(face_pink))
            p.drawRect(QRectF(mx - base_w * 0.68, my - 2.4, base_w * 1.36, 4.8))

            w_val = base_w * (0.95 + 0.34 * m_wide)
            w_val = max(base_w * 0.52, min(base_w * 1.38, w_val))

            if m_open < 0.045:
                # Closed mouth curved cleanly by emotion tone
                curve = 0.0
                if eff_tone == "happy":
                    curve = 2.1
                elif eff_tone in ("sad", "annoyed"):
                    curve = -1.7
                elif eff_tone == "confused":
                    curve = -0.6
                path = QPainterPath()
                path.moveTo(mx - w_val * 0.5, my)
                path.quadTo(mx, my + curve, mx + w_val * 0.5, my + (0.6 if eff_tone == "confused" else 0.0))
                p.setPen(QPen(ink, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPath(path)
                return

            h_val = max(1.6, min(9.2, 1.5 + m_open * 7.8))
            if eff_tone == "surprised":
                w_val = min(w_val, 5.2)
                h_val = max(h_val, 5.2)
            mouth_rect = QRectF(mx - w_val * 0.5, my - h_val * 0.35, w_val, h_val)
            p.setPen(QPen(ink, 1.35))
            p.setBrush(QBrush(cavity))
            p.drawRoundedRect(mouth_rect, min(w_val, h_val) * 0.45, min(w_val, h_val) * 0.45)

            if h_val > 3.8:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QBrush(tongue))
                p.drawEllipse(QRectF(mx - w_val * 0.28, mouth_rect.bottom() - h_val * 0.34, w_val * 0.56, h_val * 0.28))
            return

        # ── EVARIS articulated holographic mouth inside shadowed hood cavity ──
        if not speaking and eff_tone == "neutral":
            return  # Keep EVARIS's iconic mysterious dark hood clean when silent
        mx = -lw * 0.5 + 0.481 * lw + self._gaze_x * 1.4
        my = -lh + 0.415 * lh + self._gaze_y * 1.0
        col = qcol(C.PRI)
        if emo == "annoyed" or eff_tone == "annoyed":
            col = QColor(248, 113, 113)
        elif emo == "dizzy":
            col = QColor(250, 204, 21)
        elif emo == "sad" or eff_tone == "sad":
            col = QColor(147, 197, 253)

        base_w = 11.5
        w_val = max(5.2, min(16.0, base_w * (0.95 + 0.36 * m_wide)))
        if m_open < 0.045:
            curve = 2.0 if eff_tone == "happy" else (-1.8 if eff_tone in ("sad", "annoyed") else 0.0)
            path = QPainterPath()
            path.moveTo(mx - w_val * 0.5, my)
            path.quadTo(mx, my + curve, mx + w_val * 0.5, my + (0.7 if eff_tone == "confused" else 0.0))
            p.setPen(QPen(with_alpha(col, 0.88), 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
        else:
            h_val = max(1.6, min(8.2, 1.4 + m_open * 6.8))
            if eff_tone == "surprised":
                w_val = min(w_val, 6.0)
                h_val = max(h_val, 5.2)
            p.setPen(QPen(with_alpha(col, 0.92), 1.35))
            p.setBrush(QBrush(with_alpha(col, 0.24)))
            p.drawRoundedRect(
                QRectF(mx - w_val * 0.5, my - h_val * 0.42, w_val, h_val),
                min(w_val, h_val) * 0.46,
                min(w_val, h_val) * 0.46,
            )

    def _paint_face_expressions(self, p: QPainter, lw: float, lh: float) -> None:
        """Render non-destructive character-preserving expressions inside sprite coords."""
        emo = self._emotion
        tone = self._speech_tone
        t = self._phase
        blink = self._blink
        gx = self._gaze_x
        gy = self._gaze_y
        brow = self._brow

        if self._model == "vision":
            # Exact measured Vision eye centers on vision_floating_avatar.png (497x512)
            # Left eye (0.277, 0.442), Right eye (0.603, 0.440); face pink RGB(198, 35, 127)
            face_pink = QColor(198, 35, 127)
            ink = QColor(28, 11, 20)
            lx = -lw * 0.5 + 0.277 * lw
            ly = -lh + 0.441 * lh
            rx = -lw * 0.5 + 0.603 * lw
            ry = -lh + 0.440 * lh
            ew = 0.088 * lw
            eh = 0.072 * lh

            # Eyelid closure for natural blink, sleepy droop, or sad squint
            lid = blink
            if emo == "sleepy":
                lid = max(lid, 0.62)
            elif emo == "sad" or tone == "sad":
                lid = max(lid, 0.32)

            if lid > 0.06:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QBrush(face_pink))
                for ex, ey in ((lx, ly), (rx, ry)):
                    cover_h = eh * min(1.05, lid)
                    p.drawRect(QRectF(ex - ew * 0.60, ey - eh * 0.58, ew * 1.20, cover_h))
                    p.setPen(QPen(ink, 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                    ly_line = ey - eh * 0.52 + cover_h
                    p.drawLine(QPointF(ex - ew * 0.48, ly_line), QPointF(ex + ew * 0.48, ly_line))
                    p.setPen(Qt.PenStyle.NoPen)

            # Dynamic brow expression from annoyed/confused/pitch lift
            if emo == "annoyed" or tone == "annoyed" or tone == "confused":
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QBrush(face_pink))
                for sign, ex, ey in ((-1, lx, ly), (1, rx, ry)):
                    # Asymmetric brow for confused, furrowed V-brow for annoyed
                    if tone == "confused" and sign < 0 and emo != "annoyed":
                        continue
                    brow_poly = QPainterPath()
                    brow_poly.moveTo(ex - ew * 0.62, ey - eh * 0.65)
                    brow_poly.lineTo(ex + ew * 0.62, ey - eh * 0.65)
                    brow_poly.lineTo(ex + ew * 0.62, ey - eh * (0.05 if sign < 0 else 0.38))
                    brow_poly.lineTo(ex - ew * 0.62, ey - eh * (0.38 if sign < 0 else 0.05))
                    brow_poly.closeSubpath()
                    p.drawPath(brow_poly)
                    p.setPen(QPen(ink, 1.45, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                    p.drawLine(
                        QPointF(ex - ew * 0.5, ey - eh * (0.35 if sign < 0 else 0.05)),
                        QPointF(ex + ew * 0.5, ey - eh * (0.05 if sign < 0 else 0.35)),
                    )
                    p.setPen(Qt.PenStyle.NoPen)
            elif brow > 0.18:
                # Subtle upper-brow lift line above eyes on pitch emphasis / surprise / happy
                lift = min(3.2, brow * 2.8)
                p.setPen(QPen(ink, 1.15, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                for ex, ey in ((lx, ly), (rx, ry)):
                    p.drawArc(QRectF(ex - ew * 0.45, ey - eh * 0.72 - lift, ew * 0.90, 3.2), 20 * 16, 140 * 16)

            if emo == "dizzy":
                # Cute small swirling golden stars near eyes
                star_col = QColor(251, 191, 36, 230)
                p.setPen(QPen(star_col, 1.4))
                p.setBrush(Qt.BrushStyle.NoBrush)
                for ex, ey in ((lx, ly), (rx, ry)):
                    ang = t * 5.0
                    p.drawArc(QRectF(ex - 4.0, ey - 4.0, 8.0, 8.0), int(math.degrees(ang) * 16), 230 * 16)

            self._paint_mouth(p, lw, lh)
            return

        # ── EVARIS hooded shadow cavity (center 0.481, 0.340) ────────────────
        cx_h = -lw * 0.5 + 0.481 * lw + gx * 2.4
        cy_h = -lh + 0.345 * lh + gy * 1.8
        eye_col = qcol(C.PRI)
        if emo == "annoyed" or tone == "annoyed":
            eye_col = QColor(248, 113, 113)
        elif emo == "dizzy":
            eye_col = QColor(250, 204, 21)
        elif emo == "sad" or tone == "sad":
            eye_col = QColor(147, 197, 253)

        sep = 6.4
        for sign in (-1, 1):
            ex = cx_h + sign * sep
            ey = cy_h
            # Subtle reactive eyebrow arc when speaking or emoting
            if abs(brow) > 0.12 or emo in ("annoyed", "excited", "surprised", "sad"):
                lift = max(-1.5, min(2.6, brow * 2.4))
                if tone == "confused" and sign > 0:
                    lift += 1.6
                p.setPen(QPen(with_alpha(eye_col, 0.65), 1.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(QPointF(ex - 2.6, ey - 4.4 - lift), QPointF(ex + 2.6, ey - 4.4 - lift))

            if emo == "dizzy":
                p.setPen(QPen(eye_col, 1.5))
                p.setBrush(Qt.BrushStyle.NoBrush)
                ang = (t * 6.5) + (0.0 if sign < 0 else 1.5)
                p.drawArc(QRectF(ex - 3.2, ey - 3.2, 6.4, 6.4), int(math.degrees(ang) * 16), 250 * 16)
            elif emo == "excited" or tone == "happy":
                p.setPen(QPen(eye_col, 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawArc(QRectF(ex - 3.2, ey - 2.2, 6.4, 4.8), 20 * 16, 140 * 16)
            elif emo == "annoyed" or tone == "annoyed":
                p.setPen(QPen(eye_col, 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(QPointF(ex - 3.0, ey - (1.8 if sign < 0 else -1.2)),
                           QPointF(ex + 3.0, ey + (1.2 if sign < 0 else -1.8)))
            elif emo == "sad" or tone == "sad":
                p.setPen(QPen(eye_col, 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(QPointF(ex - 2.8, ey + (1.2 if sign < 0 else -1.2)),
                           QPointF(ex + 2.8, ey + (-1.2 if sign < 0 else 1.2)))
            elif emo in ("surprised", "wakeup") or tone == "surprised":
                p.setPen(QPen(eye_col, 1.7))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(QPointF(ex, ey), 2.8, 3.2)
            elif emo == "sleepy":
                p.setPen(QPen(with_alpha(eye_col, 0.72), 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(QPointF(ex - 2.8, ey + 0.5), QPointF(ex + 2.8, ey + 0.5))
            else:
                # Normal subtle glowing cyber eyes that blink & look toward cursor
                h_eye = max(0.5, 2.5 * (1.0 - blink))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QBrush(with_alpha(eye_col, 0.88)))
                p.drawEllipse(QPointF(ex, ey), 2.1, h_eye)

        self._paint_mouth(p, lw, lh)

    def _paint_emotion_cues(self, p: QPainter, cx: float, base_y: float) -> None:
        """Render clean floating 2D emotion icons above/beside the avatar."""
        emo = self._emotion
        t = self._phase
        el = self._emotion_elapsed
        top_y = base_y - _AVATAR_SPRITE_H + self._bob_y

        if emo == "dizzy":
            # 3 orbiting golden stars above the head
            for i in range(3):
                ang = el * 4.5 + i * (2.0 * math.pi / 3.0)
                sx = cx + self._sway_x + math.cos(ang) * 24.0
                sy = top_y + 2.0 + math.sin(ang) * 6.5
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QBrush(QColor(250, 204, 21, 235)))
                p.drawEllipse(QPointF(sx, sy), 2.8, 2.8)
        elif emo == "sleepy":
            # Rising soft Zzz bubbles
            p.setFont(px_font(10.0, weight=QFont.Weight.Bold))
            zc = QColor(147, 197, 253)
            for i, ch in enumerate(("z", "Z")):
                cyc = (t * 0.45 + i * 0.48) % 1.0
                alpha = int(220 * math.sin(cyc * math.pi))
                p.setPen(QPen(QColor(zc.red(), zc.green(), zc.blue(), alpha)))
                p.drawText(QPointF(cx + 20.0 + i * 9.0, top_y + 18.0 - cyc * 20.0), ch)
        elif emo == "annoyed":
            # Small crisp comic frustration cross-spark
            ac = QColor(248, 113, 113, 235)
            ox, oy = cx + 26.0 + self._sway_x, top_y + 14.0
            p.setPen(QPen(ac, 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawArc(QRectF(ox - 6.0, oy - 6.0, 5.0, 5.0), 280 * 16, 150 * 16)
            p.drawArc(QRectF(ox + 1.0, oy - 6.0, 5.0, 5.0), 110 * 16, 150 * 16)
            p.drawArc(QRectF(ox - 6.0, oy + 1.0, 5.0, 5.0), 10 * 16, 150 * 16)
            p.drawArc(QRectF(ox + 1.0, oy + 1.0, 5.0, 5.0), 190 * 16, 150 * 16)
        elif emo == "surprised" or emo == "wakeup":
            sc = QColor(250, 204, 21, 240) if emo == "surprised" else qcol(C.PRI)
            p.setFont(px_font(13.0, weight=QFont.Weight.Bold))
            p.setPen(QPen(sc))
            p.drawText(QPointF(cx + 24.0 + self._sway_x, top_y + 16.0), "!")
        elif emo == "excited":
            ec = qcol(C.PRI) if self._model == "evaris" else QColor(250, 204, 21)
            for i in range(2):
                pulse = 0.5 + 0.5 * math.sin(el * 9.0 + i * 2.1)
                sx = cx + (-28.0 if i == 0 else 28.0) + self._sway_x
                sy = top_y + 14.0 + i * 6.0
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QBrush(QColor(ec.red(), ec.green(), ec.blue(), int(120 + 120 * pulse))))
                p.drawEllipse(QPointF(sx, sy), 2.2 + 1.0 * pulse, 2.2 + 1.0 * pulse)
        elif emo == "sad":
            dc = QColor(96, 165, 250, 215)
            ox = cx + 22.0 + self._sway_x
            oy = top_y + 22.0 + ((t * 4.0) % 6.0)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(dc))
            p.drawEllipse(QPointF(ox, oy), 2.4, 3.3)

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        W, H = float(self.width()), float(self.height())
        cx = W * 0.5
        base_y = H - 16.0
        st = self._state
        amp = self._amp_disp
        t = self._phase

        if st == "LISTENING" and self._mic_active:
            col = qcol(C.PRI)
            pulse = 0.5 + 0.5 * math.sin(t * 3.4)
            ring_rx = 26.0 + 6.0 * pulse + 7.5 * amp
            ring_ry = 6.5 + 1.8 * pulse
            aura = QRadialGradient(QPointF(cx, base_y - 1.0), ring_rx)
            aura.setColorAt(0.0, with_alpha(col, 0.28 + 0.28 * amp))
            aura.setColorAt(0.8, with_alpha(col, 0.14))
            aura.setColorAt(1.0, with_alpha(col, 0.0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(aura))
            p.drawEllipse(QPointF(cx, base_y - 1.0), ring_rx, ring_ry + 2.0)

            pen_col = QColor(col.red(), col.green(), col.blue(), int(165 + 85 * pulse))
            p.setPen(QPen(pen_col, 2.0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPointF(cx, base_y - 1.0), ring_rx * 0.88, ring_ry)

        elif st == "SPEAKING" or amp > 0.04:
            col = qcol(C.PRI)
            ring_rx = 24.0 + 12.0 * amp
            ring_ry = 6.0 + 2.8 * amp
            aura = QRadialGradient(QPointF(cx, base_y - 1.0), ring_rx + 3.0)
            aura.setColorAt(0.0, with_alpha(col, 0.25 + 0.36 * amp))
            aura.setColorAt(1.0, with_alpha(col, 0.0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(aura))
            p.drawEllipse(QPointF(cx, base_y - 1.0), ring_rx + 3.0, ring_ry + 2.0)

        elif st == "PROCESSING":
            col = qcol(C.ACC2)
            p.setPen(QPen(with_alpha(col, 0.32), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.setBrush(Qt.BrushStyle.NoBrush)
            arc_rect = QRectF(cx - 24.0, base_y - 6.0, 48.0, 12.0)
            p.drawEllipse(arc_rect)
            start_deg = int((-t * 215.0) % 360)
            p.setPen(QPen(col, 2.3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawArc(arc_rect, start_deg * 16, 120 * 16)

        elif st == "MUTED" or not self._mic_active:
            mc = qcol(C.MUTED_C)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(QColor(mc.red(), mc.green(), mc.blue(), 195)))
            p.drawEllipse(QPointF(cx, base_y + 1.5), 3.2, 3.2)

        pm = self._sprite_pixmap(self.devicePixelRatioF())
        if not pm.isNull():
            lw = pm.width() / pm.devicePixelRatioF()
            lh = pm.height() / pm.devicePixelRatioF()
            p.save()
            p.translate(cx + self._sway_x, base_y + self._bob_y)
            p.rotate(self._tilt_deg)
            p.scale(self._sx, self._sy)
            p.drawPixmap(QPointF(-lw * 0.5, -lh), pm)
            self._paint_face_expressions(p, lw, lh)
            p.restore()

        self._paint_emotion_cues(p, cx, base_y)

        if st == "THINKING":
            tc = qcol(C.ACC2)
            p.setPen(Qt.PenStyle.NoPen)
            for i in range(3):
                phase_d = t * 2.4 - i * 0.55
                hop = 0.5 + 0.5 * math.sin(phase_d)
                dx = cx + 28.0 + i * 6.5
                dy = 26.0 - i * 4.0 - 3.0 * hop + self._bob_y * 0.5
                p.setBrush(QBrush(QColor(tc.red(), tc.green(), tc.blue(), int(110 + 135 * hop))))
                p.drawEllipse(QPointF(dx, dy), 1.9 + 0.4 * i, 1.9 + 0.4 * i)

        p.end()

    def enterEvent(self, _):
        self._hover = True

    def leaveEvent(self, _):
        self._hover = False

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            self._begin_drag(ev.globalPosition().toPoint(), click_action=self._on_avatar_clicked)
            ev.accept()
        else:
            ev.ignore()

    def mouseDoubleClickEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            behavior_hub.on_avatar_double_click()
            ev.accept()
        else:
            ev.ignore()

    def mouseMoveEvent(self, ev):
        if ev.buttons() & Qt.MouseButton.LeftButton:
            self._step_drag(ev.globalPosition().toPoint())
            ev.accept()
        else:
            ev.ignore()

    def mouseReleaseEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            self._end_drag()
            ev.accept()
        else:
            ev.ignore()


class FloatingHUDPill(_FloatingWindowBase):
    """Independent always-on-top glass HUD pill window."""

    _pos_config_key = "floating_hud_pos"
    _close_action_label = "Close HUD"

    def _close_self(self):
        """Hide only the floating HUD pill without affecting the main EVARIS window."""
        self.hide()

    def __init__(self, win, show_now: bool = False):
        super().__init__(win)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFixedSize(_PILL_W, _PILL_H)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(9)

        self._logo = ArcLogo(self)
        self._logo.setFixedSize(36, 36)
        self._logo.setCursor(Qt.CursorShape.PointingHandCursor)
        self._logo.mousePressEvent = self._on_logo_press  # type: ignore[method-assign]
        lay.addWidget(self._logo, 0, Qt.AlignmentFlag.AlignCenter)

        self._pill = _StatePill(self)
        lay.addWidget(self._pill, 0, Qt.AlignmentFlag.AlignCenter)

        self._mic = _MicDot(self._toggle_voice_assistant, self)
        lay.addWidget(self._mic, 0, Qt.AlignmentFlag.AlignCenter)

        self._input = QLineEdit(self)
        self._model = behavior_hub.active_model()
        ai_label = "Vision" if self._model == "vision" else str(getattr(win, "_assistant_name", "EVARIS") or "EVARIS")
        self._input.setPlaceholderText(f"Ask {ai_label}\u2026")
        self._input.setFont(px_font(12))
        self._input.setFixedHeight(34)
        self._input.returnPressed.connect(self._send_text)
        self._input.keyPressEvent = self._input_key  # type: ignore[method-assign]
        self._input.contextMenuEvent = self._on_input_context_menu  # type: ignore[method-assign]
        lay.addWidget(self._input, 1)

        self._stop = _StopBtn(self._on_stop, self)
        lay.addWidget(self._stop, 0, Qt.AlignmentFlag.AlignCenter)

        self.restyle_input()

        init_state = str(getattr(win.hud, "state", "IDLE") or "IDLE").upper()
        init_mic = not bool(getattr(win, "_muted", False))
        self.set_state(init_state)
        self.set_mic(init_mic)

        self._place_initial()
        if show_now:
            self.show()

    def _on_logo_press(self, ev=None):
        if ev is not None and ev.button() != Qt.MouseButton.LeftButton:
            ev.ignore()
            return
        if ev is not None:
            ev.accept()
        self._restore_main_window()

    def _on_input_context_menu(self, ev):
        ev.accept()
        self._show_context_menu(ev.globalPos())

    def _send_text(self):
        txt = self._input.text().strip()
        if not txt:
            return
        self._input.clear()
        win = self._win
        win._log.append_log(f"You: {txt}")
        if win.on_text_command:
            threading.Thread(target=win.on_text_command, args=(txt,), daemon=True).start()

    def _input_key(self, ev):
        if ev.key() == Qt.Key.Key_Escape:
            self._input.clear()
            return
        QLineEdit.keyPressEvent(self._input, ev)  # type: ignore[arg-type]

    def restyle_input(self):
        self._input.setStyleSheet(f"""
            QLineEdit {{
                background: {qcol(C.PANEL, 210).name()};
                color: {C.TEXT};
                border: 1px solid {C.BORDER};
                border-radius: 17px;
                padding: 4px 12px;
                selection-background-color: {C.PRI_GHO};
                selection-color: {C.TEXT};
            }}
        """)

    def refresh_theme(self):
        self.restyle_input()
        self.update()

    def showEvent(self, event):
        super().showEvent(event)
        self._clamp_to_screen()
        self._pill.sync_timer(True)
        self.raise_()

    def hideEvent(self, event):
        self._pill.sync_timer(False)
        super().hideEvent(event)

    def set_assistant_model(self, model: str):
        m = "vision" if str(model or "").strip().lower() == "vision" else "evaris"
        self._model = m
        ai_label = "Vision" if m == "vision" else str(getattr(self._win, "_assistant_name", "EVARIS") or "EVARIS")
        self._input.setPlaceholderText(f"Ask {ai_label}\u2026")
        self.update()

    def set_state(self, state: str):
        st = str(state or "IDLE").strip().upper()
        self._pill.set_state(st, host_visible=self.isVisible())
        self._stop.set_busy(st in _BUSY)

    def set_mic(self, active: bool):
        self._mic.set_mic(active)

    def set_level(self, level: float):
        pass

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(4.0, 4.0, self.width() - 8.0, self.height() - 8.0)
        r = rect.height() / 2.0

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(8, 10, 14, 48))
        p.drawRoundedRect(rect.adjusted(-1.5, 2.0, 1.5, 3.0), r + 1.5, r + 1.5)

        p.setPen(QPen(qcol(C.BORDER, 215), 1.0))
        p.setBrush(QBrush(qcol(C.SURFACE_SOFT, 228)))
        p.drawRoundedRect(rect, r, r)
        p.end()

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            self._begin_drag(ev.globalPosition().toPoint())
            ev.accept()
        else:
            ev.ignore()

    def mouseMoveEvent(self, ev):
        if ev.buttons() & Qt.MouseButton.LeftButton:
            self._step_drag(ev.globalPosition().toPoint())
            ev.accept()
        else:
            ev.ignore()

    def mouseReleaseEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            self._end_drag()
            ev.accept()
        else:
            ev.ignore()


# Backwards-compatible alias for any external caller
FloatingHUD = FloatingHUDPill
