"""gui/floating_hud.py — the system-level floating HUD pill.

A frameless, always-on-top, translucent glass pill placed in the centre of
the screen: EVARIS's badge, a live state read-out (Listening / Thinking /
Processing / Speaking / Idle), a microphone indicator, a compact command
input and a Stop/Cancel control that appears while a task runs.

It only surfaces while the main window is minimised — that is the pill's
whole point — remembers where the user dragged it, and talks to EVARIS through the exact same callbacks the rest of the
interface already uses (on_text_command, on_interrupt, the mute toggle) — so
the live voice session is never duplicated or disturbed by its existence.
"""
from __future__ import annotations

import math
import threading

from PyQt6.QtCore import QRectF, QTimer, Qt, QPointF
from PyQt6.QtGui import (
    QBrush, QColor, QFont, QPainter, QPen, QRadialGradient,
)
from PyQt6.QtWidgets import (
    QApplication, QGraphicsDropShadowEffect, QHBoxLayout, QLineEdit,
    QWidget,
)

from gui.theme import C, _read_full_config, qcol
from gui.style import px_font, with_alpha
from gui.widgets import ArcLogo

# The states where EVARIS is working and the Stop/Cancel control is offered.
_BUSY = ("THINKING", "PROCESSING", "SPEAKING")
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

_W, _H   = 560, 72          # outer window: the extra ring is shadow room
_INSET   = 8.0             # the glass pill is drawn inside this margin


class _StatePill(QWidget):
    """A small glass read-out: a state dot with a breathing halo + the label.

    Passes its mouse through to the container so the whole pill is a drag
    handle; it carries no action of its own."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(140, 36)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._state = "IDLE"
        self._phase = 0.0
        self._tmr = QTimer(self)
        self._tmr.setInterval(60)
        self._tmr.timeout.connect(self._tick)

    def _active(self) -> bool:
        return self._state in _BUSY or self._state == "LISTENING"

    def _tick(self):
        self._phase += 0.13
        self.update()

    def set_state(self, state: str):
        state = str(state or "IDLE").upper()
        if state != self._state:
            self._state = state
            if self._active():
                self._tmr.start()
            else:
                self._tmr.stop()
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()
        pill = QRectF(1.0, 1.0, W - 2.0, H - 2.0)
        r = pill.height() / 2.0

        # Glass body
        p.setPen(QPen(qcol(C.BORDER, 200), 1.0))
        p.setBrush(QBrush(qcol(C.SURFACE_SOFT, 190)))
        p.drawRoundedRect(pill, r, r)

        col = qcol(getattr(C, _STATE_COL.get(self._state, "TEXT_DIM")))
        cx, cy = 24.0, H / 2.0
        active = self._active()
        glow = int(46 + 52 * abs(math.sin(self._phase))) if active else 26

        # Breathing halo behind the dot
        halo = QRadialGradient(cx, cy, 16.0)
        halo.setColorAt(0.0, QColor(col.red(), col.green(), col.blue(), glow))
        halo.setColorAt(1.0, QColor(col.red(), col.green(), col.blue(), 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(halo))
        p.drawEllipse(QPointF(cx, cy), 16.0, 16.0)

        p.setBrush(QBrush(col))
        p.drawEllipse(QPointF(cx, cy), 4.5, 4.5)

        label = self._state
        p.setFont(px_font(11, weight=QFont.Weight.Bold if active else QFont.Weight.Medium))
        p.setPen(QPen(col if active else qcol(C.TEXT_MED)))
        p.drawText(QRectF(40.0, 0.0, W - 52.0, H),
                   int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), label)
        p.end()


class _MicDot(QWidget):
    """The microphone indicator. Green and lit while the mic is open,
    grayed with a strike line while it is muted. A click toggles it,
    through the main window's own mute path."""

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

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        c = self.width() / 2.0
        body = QColor(C.GREEN_D if self._active else C.SURFACE_HOVER)
        glyph = QColor("#ffffff") if self._active else QColor(C.TEXT_DIM)

        if self._hover:
            ring = QRadialGradient(c, c, 18.0)
            ring.setColorAt(0.0, with_alpha(body, 0.30))
            ring.setColorAt(1.0, with_alpha(body, 0.0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(ring))
            p.drawEllipse(QPointF(c, c), 18.0, 18.0)

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(body))
        p.drawEllipse(QPointF(c, c), 15.0, 15.0)

        # Microphone glyph: capsule + cradle + stem
        p.setPen(QPen(glyph, 1.8))
        p.setBrush(Qt.BrushStyle.NoBrush)
        cap = QRectF(c - 3.2, c - 8.0, 6.4, 11.0)
        p.drawRoundedRect(cap, 3.2, 3.2)
        p.drawArc(QRectF(c - 6.4, c - 7.0, 12.8, 12.8), int(-90 * 16), int(180 * 16))
        p.drawLine(QPointF(c, c + 5.4), QPointF(c, c + 8.2))

        if not self._active:
            p.setPen(QPen(QColor(C.RED), 2.0))
            p.drawLine(QPointF(c - 9.0, c - 9.0), QPointF(c + 9.0, c + 9.0))
        p.end()


class _StopBtn(QWidget):
    """Stop/Cancel — solid coral with a white stop square while EVARIS is
    busy, invisible at idle. Its slot keeps the pill's width steady."""

    def __init__(self, on_click, parent=None):
        super().__init__(parent)
        self.setFixedSize(36, 36)
        self._busy = False
        self._hover = False
        self._on_click = on_click

    def set_busy(self, busy: bool):
        self._busy = bool(busy)
        self.setVisible(self._busy)
        if self._busy:
            self.show()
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

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        c = self.width() / 2.0
        col = QColor(C.PRI_DIM) if self._hover else QColor(C.PRI)

        halo = QRadialGradient(c, c, 20.0)
        halo.setColorAt(0.0, with_alpha(col, 0.28))
        halo.setColorAt(1.0, with_alpha(col, 0.0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(halo))
        p.drawEllipse(QPointF(c, c), 20.0, 20.0)

        p.setBrush(QBrush(col))
        p.drawEllipse(QPointF(c, c), 15.0, 15.0)

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(QColor("#ffffff")))
        p.drawRoundedRect(QRectF(c - 4.5, c - 4.5, 9.0, 9.0), 2.0, 2.0)
        p.end()


class FloatingHUD(QWidget):
    """The floating pill. Created once, by the app entry, and kept alive as
    long as EVARIS runs — it is the always-on-top face of the assistant."""

    def __init__(self, win, show_now: bool = True):
        """`win` is the MainWindow; every action routes through it so the
        HUD adds no second voice path and no second state machine."""
        super().__init__()
        self._win = win
        self._drag_pos = None

        self.setWindowFlags(
            Qt.WindowType.Tool                      # its own window, no taskbar entry
            | Qt.WindowType.FramelessWindowHint     # borderless glass pill
            | Qt.WindowType.WindowStaysOnTopHint    # above every other app window
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self.setFixedWidth(_W)
        self.setFixedHeight(_H)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        try:
            from core.branding import evaris_qicon
            ico = evaris_qicon()
            if not ico.isNull():
                self.setWindowIcon(ico)
        except Exception:
            pass

        # A soft shadow under the glass, drawn through a paint effect.
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(42)
        shadow.setOffset(0, 7)
        shadow.setColor(QColor(10, 12, 16, 110))
        self.setGraphicsEffect(shadow)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(int(_INSET + 14), int(_INSET + 10),
                              int(_INSET + 14), int(_INSET + 10))
        lay.setSpacing(10)

        self._logo = ArcLogo(self)
        self._logo.setFixedSize(38, 38)
        self._logo.mousePressEvent = self._on_logo_press   # type: ignore[method-arg]
        lay.addWidget(self._logo, 0, Qt.AlignmentFlag.AlignCenter)

        self._pill = _StatePill(self)
        lay.addWidget(self._pill, 0, Qt.AlignmentFlag.AlignCenter)

        self._mic = _MicDot(self._toggle_mic, self)
        self._mic.set_mic(not getattr(win, "_muted", False))
        lay.addWidget(self._mic, 0, Qt.AlignmentFlag.AlignCenter)

        self._input = QLineEdit(self)
        self._input.setPlaceholderText("Ask EVARIS\u2026")
        self._input.setFont(px_font(12))
        self._input.setFixedHeight(34)
        self._input.returnPressed.connect(self._send_text)
        self._input.keyPressEvent = self._input_key        # type: ignore[method-arg]
        lay.addWidget(self._input, 1)

        self._stop = _StopBtn(self._on_stop, self)
        lay.addWidget(self._stop, 0, Qt.AlignmentFlag.AlignCenter)

        self._restyle_input()
        self._pill.set_state(getattr(win.hud, "state", "IDLE"))

        # Always settle on a screen position; only the initial show is
        # deferred to the caller, so a later .show() appears top-centre,
        # not wherever Qt would have cascaded a new window.
        self._place_initial()
        if show_now:
            self.show()

    # ── placement ──────────────────────────────────────────────────────────────

    def _place_initial(self):
        """Centre of the screen, unless the user dragged it somewhere and the
        position was saved."""
        geo = QApplication.primaryScreen().availableGeometry()
        saved = _read_full_config().get("floating_hud_pos")
        if isinstance(saved, dict) and "x" in saved and "y" in saved:
            self.move(int(saved["x"]), int(saved["y"]))
        else:
            self.move(geo.x() + (geo.width() - self.width()) // 2,
                      geo.y() + (geo.height() - self.height()) // 2)
        self._clamp_to_screen()

    def _clamp_to_screen(self):
        geo = QApplication.primaryScreen().availableGeometry()
        x = min(max(self.x(), geo.left()), geo.right() - self.width())
        y = min(max(self.y(), geo.top()), geo.bottom() - self.height())
        self.move(x, y)

    def _save_position(self):
        try:
            from memory.config_manager import update_config
            update_config(floating_hud_pos={"x": self.x(), "y": self.y()})
        except Exception:
            pass

    # ── dragging ───────────────────────────────────────────────────────────────

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = ev.globalPosition().toPoint()
            ev.accept()

    def mouseMoveEvent(self, ev):
        if self._drag_pos is not None and ev.buttons() & Qt.MouseButton.LeftButton:
            delta = ev.globalPosition().toPoint() - self._drag_pos
            self._drag_pos = ev.globalPosition().toPoint()
            self.move(self.pos() + delta)
            self._clamp_to_screen()
            ev.accept()

    def mouseReleaseEvent(self, ev):
        if self._drag_pos is not None:
            self._drag_pos = None
            self._save_position()
            ev.accept()

    # ── actions, all through the main window ───────────────────────────────────

    def _on_logo_press(self, ev=None):
        """The badge is the door back to the full interface."""
        w = self._win
        w.showNormal()
        w.raise_()
        w.activateWindow()

    def _toggle_mic(self):
        self._win._toggle_mute()          # the one mute path, log included

    def _on_stop(self):
        cb = self._win.on_interrupt
        if cb:
            cb()

    def _send_text(self):
        txt = self._input.text().strip()
        if not txt:
            return
        self._input.clear()
        win = self._win
        win._log.append_log(f"You: {txt}")
        if win.on_text_command:
            threading.Thread(target=win.on_text_command,
                             args=(txt,), daemon=True).start()

    def _input_key(self, ev):
        if ev.key() == Qt.Key.Key_Escape:
            self._input.clear()
            return
        QLineEdit.keyPressEvent(self._input, ev)   # type: ignore[arg-type]

    # ── state pushed in from the main window ───────────────────────────────────

    def set_state(self, state: str):
        self._pill.set_state(state)
        self._stop.set_busy(str(state or "").upper() in _BUSY)

    def set_mic(self, active: bool):
        self._mic.set_mic(active)

    def refresh_theme(self):
        """Called on every theme swap so the input and stop control follow
        the palette; the painted parts read C.* live."""
        self._restyle_input()
        self._pill.update()
        self._mic.update()
        self._stop.update()

    def _restyle_input(self):
        self._input.setStyleSheet(f"""
            QLineEdit {{
                background: {qcol(C.PANEL, 200).name()};
                color: {C.TEXT};
                border: 1px solid {C.BORDER};
                border-radius: 17px;
                padding: 4px 12px;
                selection-background-color: {C.PRI_GHO};
                selection-color: {C.TEXT};
            }}
            QLineEdit:focus {{ border: 1px solid {C.PRI_BD}; }}
        """)
