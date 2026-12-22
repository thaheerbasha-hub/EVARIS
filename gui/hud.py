"""gui/hud.py — The centre of the HUD: the avatar or the reactor core, the state line and the waveform."""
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
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QMainWindow, QPushButton, QScrollArea, QSizePolicy, QSplitter,
    QGraphicsScene, QGraphicsView, QGraphicsPixmapItem,
    QStackedWidget, QTextEdit, QVBoxLayout, QWidget, QProgressBar, QSlider,
)

from gui.theme import (
    C,
    HoloAvatar,
    qcol,
)

from gui.style import blend, chamfer, px_font, with_alpha
from core.avatar_behavior import behavior_hub

try:
    from gui.reactor import Reactor3D
except Exception:      # pragma: no cover — the classic core still draws
    Reactor3D = None


class HudCanvas(QWidget):
    def __init__(self, face_path: str, assistant_name: str = "EVARIS", parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setMinimumSize(300, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self._last_glance_t = 0.0

        self.muted    = False
        self.speaking = False
        self.state    = "INITIALISING"
        self._assistant_name = assistant_name

        # The holographic head that fills the HUD. If it could not be imported
        # we fall back to the old glowing core so the panel is never empty.
        self._avatar = None
        if HoloAvatar is not None:
            try:
                self._avatar = HoloAvatar()
            except Exception:
                self._avatar = None

        # The reactor core in three dimensions (gui/reactor.py). The flat ring
        # stack it replaced is kept whole as _paint_core_classic, and it is
        # what draws if the model could not be built.
        self._reactor = None
        if Reactor3D is not None:
            try:
                self._reactor = Reactor3D()
            except Exception:
                self._reactor = None

        # Which centrepiece to draw. Read once here and changed live by the
        # settings toggle; the avatar object is kept either way so switching
        # back is instant and costs no reload.
        try:
            from memory.config_manager import get_hud_style, get_assistant_model
            self.hud_style = get_hud_style()
            if self._avatar is not None:
                self._avatar.set_vision_mode(get_assistant_model() == "vision")
        except Exception:
            self.hud_style = "face"
        self._core_phase = 0.0

        self._tick       = 0
        self._scale      = 1.0
        self._tgt_scale  = 1.0
        self._halo       = 55.0
        self._tgt_halo   = 55.0
        self._last_t     = time.time()
        self._step_t     = time.time()
        self._blink      = True
        self._blink_tick = 0

        # Rescaled-face cache: the smooth rescale is expensive, so we keep the
        # last result and only rebuild it when the (quantised) size changes.

        # Static grid-dot layer, pre-rendered once per size/theme into a pixmap
        # so paintEvent blits it in one call instead of thousands of drawPoint()s.
        self._grid_cache: QPixmap | None = None
        self._grid_key = None
        # Repaint throttle counter (idle frames drop to ~20 Hz — see _step()).
        self._paint_tick = 0

        # Live audio reactivity: _live_amp is written from the audio threads
        # (0.0–1.0), _amp_disp is the smoothed value the paint code reads.
        # _live_pitch / _pitch_disp track normalized vocal pitch (0.0–1.0) so
        # the EVARIS star expands and contracts smoothly with voice pitch.
        self._live_amp    = 0.0
        self._amp_disp    = 0.0
        self._live_pitch  = 0.0
        self._pitch_disp  = 0.0
        self._star_scale  = 1.0
        self._pitch_sched = None  # (frames, start_time, hop)
        # (frames, start_time, hop) posted by the playback thread — see
        # push_visemes(). None means "no schedule; use the plain level".
        self._visemes = None
        self._vis_i = None        # first schedule frame not yet handed to the mouth
        self._base_scale = 1.0    # slow "breathing" target; amp is added per-frame
        self._base_halo  = 55.0

        # Pre-cached fonts & static 45-bar waveform envelopes (reused every paintEvent)
        self._font_state = px_font(13, QFont.Weight.Bold, spacing=4.2)
        self._font_bubble = px_font(11.0, QFont.Weight.Medium)
        _N = 45
        _mid = (_N - 1) / 2.0
        self._wave_env = [
            (
                (max(0.0, 1.0 - (abs(i - _mid) / max(1.0, _mid))) ** 0.85) ** 1.3,
                max(0.0, 1.0 - (abs(i - _mid) / max(1.0, _mid))) ** 0.85,
                (max(0.0, min(1.0, 1.0 - (abs(i - _mid) / max(1.0, _mid)) * 1.45)) ** 1.3),
            )
            for i in range(_N)
        ]

        self._tmr = QTimer(self)
        self._tmr.timeout.connect(self._step)
        self._tmr_ms = 45
        self._tmr.start(45)

    def _sync_timer_interval(self) -> None:
        """Adapt timer cadence to screen visibility and speech/activity state."""
        on_scr = self._on_screen()
        busy = bool(
            self.speaking
            or self._visemes is not None
            or self._amp_disp > 0.02
            or self._live_amp > 0.02
            or self.state in ("THINKING", "PROCESSING")
        )
        if not on_scr:
            want_ms = 25 if (self.speaking or self._visemes is not None or self._amp_disp > 0.02) else 250
        elif busy:
            want_ms = 16
        else:
            want_ms = 45
        if want_ms != self._tmr_ms:
            self._tmr_ms = want_ms
            self._tmr.setInterval(want_ms)

    def showEvent(self, ev):
        super().showEvent(ev)
        self._step_t = time.time()
        self._sync_timer_interval()

    def hideEvent(self, ev):
        self._sync_timer_interval()
        super().hideEvent(ev)

    def set_assistant_model(self, model: str) -> None:
        """Switch displayed character model ('evaris' | 'vision') and repaint."""
        is_vision = str(model or "").strip().lower() == "vision"
        self.hud_style = "face"
        if self._avatar is not None:
            self._avatar.set_vision_mode(is_vision)
        self.update()

    def glance(self, dx: float, dy: float, hold: float = 1.1) -> None:
        """Ask the avatar to look somewhere for a moment (see HoloAvatar.glance)."""
        try:
            if self._avatar is not None:
                self._avatar.glance(dx, dy, hold)
        except Exception:
            pass

    def push_visemes(self, frames, hop: float, at: float) -> None:
        """Thread-safe: hand over a schedule of (level, openness, width) frames.

        The playback thread writes up to 200 ms of audio in one go, so a single
        averaged level would only move the mouth five times a second — enough to
        flap, nowhere near enough to articulate. It instead posts the whole
        slice's worth of 20 ms frames here and `_step()` plays them out against
        the wall clock, in step with the audio going to the speakers.

        `at` is the wall-clock time this batch will *begin to sound*, which the
        caller tracks as a playback cursor. It is not the time of the call, and
        the difference is the whole point: `stream.write` returns once the buffer
        accepts the samples, so consecutive batches are handed over far faster
        than they play. Anchoring each one to "now" made every batch start while
        its predecessor was still sounding, so each schedule replaced the last
        after a couple of frames and the mouth only ever played the opening
        instant of every 200 ms — the reason it did not match the words.

        Successive batches are therefore *appended* into one continuous
        timeline, not swapped in. A paragraph is one schedule; the mouth stops
        falling into a gap at every chunk boundary and having to climb back out.
        """
        try:
            if not frames:
                return
            hop = max(1e-3, float(hop))
            at = float(at)
            new = list(frames)
            cur = self._visemes
            if cur is not None:
                old, t0, ohop = cur
                if abs(ohop - hop) < 1e-6:
                    # Where in the existing timeline does this batch land?
                    i = int(round((at - t0) / hop))
                    if 0 <= i <= len(old) + 1:
                        # Continues (or slightly overlaps) what is already
                        # queued: extend rather than restart. Drop whatever has
                        # already been played so the list cannot grow without
                        # bound over a long reply.
                        merged = old[:i] + new
                        played = int((time.time() - t0) / hop) - 2
                        if played > 60:
                            merged = merged[played:]
                            t0 += played * hop
                            if self._vis_i is not None:
                                self._vis_i = max(0, self._vis_i - played)
                        self._visemes = (merged, t0, hop)
                        return
            self._visemes = (new, at, hop)
            self._vis_i = None
            if self._tmr_ms > 25:
                self._tmr_ms = 25
                self._tmr.setInterval(25)
        except Exception:
            pass

    def set_audio_level(self, level: float) -> None:
        """Thread-safe entry point for the audio threads. Stores the louder of
        the incoming level and the current value so brief gaps between chunks
        don't make the waveform stutter; _step() decays it back down."""
        try:
            lv = float(level)
        except (TypeError, ValueError):
            return
        if lv < 0.0:
            lv = 0.0
        elif lv > 1.0:
            lv = 1.0
        if lv > self._live_amp:
            self._live_amp = lv

    def push_pitch(self, frames, hop: float, at: float) -> None:
        """Thread-safe: post normalized vocal pitch frames [0.0..1.0] synced with audio playback."""
        try:
            if not frames:
                return
            hop = max(1e-3, float(hop))
            at = float(at)
            new = [min(1.0, max(0.0, float(v))) for v in frames]
            cur = self._pitch_sched
            if cur is not None:
                old, t0, ohop = cur
                if abs(ohop - hop) < 1e-6:
                    i = int(round((at - t0) / hop))
                    if 0 <= i <= len(old) + 1:
                        merged = old[:i] + new
                        played = int((time.time() - t0) / hop) - 2
                        if played > 60:
                            merged = merged[played:]
                            t0 += played * hop
                        self._pitch_sched = (merged, t0, hop)
                        return
            self._pitch_sched = (new, at, hop)
        except Exception:
            pass

    def set_voice_pitch(self, pitch: float) -> None:
        """Thread-safe scalar pitch setter [0.0..1.0]."""
        try:
            pv = min(1.0, max(0.0, float(pitch)))
        except (TypeError, ValueError):
            return
        self._live_pitch = pv

    def _make_grid(self, W: int, H: int) -> QPixmap:
        """Pre-render the rounded frosted Voice Interface card (Bright or Dark)
        with a soft warm coral-orange radial glow behind the 3D visualizer."""
        W, H = max(1, W), max(1, H)
        pm = QPixmap(W, H)
        pm.fill(qcol(C.BG))
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        dark = QColor(C.BG).lightnessF() < 0.5

        rad = 18.0
        card = QRectF(2.0, 1.5, max(1.0, W - 4.0), max(1.0, H - 5.0))

        # Subtle soft drop shadow matching the other panels
        sh_rgb = (0, 0, 0) if dark else (15, 23, 42)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(*sh_rgb, 36 if dark else 7))
        p.drawRoundedRect(card.adjusted(-1.5, 2.0, 1.5, 3.5), rad + 1.5, rad + 1.5)
        p.setBrush(QColor(*sh_rgb, 52 if dark else 11))
        p.drawRoundedRect(card.adjusted(-0.5, 1.0, 0.5, 2.2), rad + 0.5, rad + 0.5)
        p.setBrush(QColor(*sh_rgb, 60 if dark else 13))
        p.drawRoundedRect(card.adjusted(0.0, 0.8, 0.0, 1.4), rad, rad)

        # Clip interior gradients to the rounded card
        clip = QPainterPath()
        clip.addRoundedRect(card, rad, rad)
        p.save()
        p.setClipPath(clip)

        # Frosted card fill
        bg_grad = QLinearGradient(0, card.top(), 0, card.bottom())
        bg_grad.setColorAt(0.00, qcol(C.HUD_TOP))
        bg_grad.setColorAt(0.65, qcol(C.HUD_MID))
        bg_grad.setColorAt(1.00, qcol(C.HUD_BOT))
        p.fillRect(card, QBrush(bg_grad))

        # Soft warm coral-orange glow behind the 3D head
        cx = W / 2.0
        glow_cy = H * 0.41
        glow_r = max(W, H) * 0.46
        glow = QRadialGradient(cx, glow_cy, glow_r)
        glow.setColorAt(0.00, with_alpha(C.PRI, 0.28 if dark else 0.24))
        glow.setColorAt(0.32, with_alpha(C.PRI, 0.14 if dark else 0.12))
        glow.setColorAt(0.64, with_alpha(C.PRI, 0.04))
        glow.setColorAt(1.00, with_alpha(C.PRI, 0.0))
        p.fillRect(card, QBrush(glow))

        # Soft inner frosted mist at the bottom where state & waveform sit
        bot_mist = QLinearGradient(0, H * 0.62, 0, card.bottom())
        mist_c = qcol(C.HUD_MIST)
        mist_c.setAlpha(0)
        bot_mist.setColorAt(0.0, mist_c)
        mist_m = qcol(C.HUD_MIST); mist_m.setAlpha(165)
        bot_mist.setColorAt(0.55, mist_m)
        mist_b = qcol(C.HUD_MIST); mist_b.setAlpha(225)
        bot_mist.setColorAt(1.0, mist_b)
        p.fillRect(card, QBrush(bot_mist))
        p.restore()

        # Subtle crisp card border
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(qcol(C.CARD_BD), 1.0))
        p.drawRoundedRect(card, rad, rad)

        # Quiet secondary label top-left
        p.setFont(px_font(10.5, QFont.Weight.DemiBold, spacing=1.6))
        p.setPen(QPen(qcol(C.TEXT_DIM)))
        p.drawText(QRectF(20, 14, 260, 18), Qt.AlignmentFlag.AlignVCenter, "VOICE INTERFACE")
        p.end()
        return pm

    def _step(self):
        self._tick += 1
        now = time.time()

        # ── Live audio reactivity ────────────────────────────────────────────
        # A viseme schedule, if one is playing, gives both the level and the
        # mouth shape for this exact instant; otherwise fall back to the peak
        # level the audio threads pushed in.
        v_open = v_wide = v_level = None
        v_seq = None
        sched = self._visemes
        if sched is not None:
            frames, t0, hop = sched
            i = int((now - t0) / hop)
            if 0 <= i < len(frames):
                # Hand over *every* frame since the last tick, not just the one
                # under the cursor. This timer runs at 60 Hz but the paint is
                # throttled and the machine may be busy, so a tick can span two
                # or three 20 ms frames — and a consonant closure is only two
                # frames long. Sampling one and discarding the rest is how the
                # closures between words went missing.
                j = self._vis_i if self._vis_i is not None else i
                v_seq = frames[max(0, j):i + 1]
                self._vis_i = max(j, i + 1)
                v_level, v_open, v_wide = frames[i]
                if v_seq:
                    peak = max(f[0] for f in v_seq)
                    if peak > self._live_amp:
                        self._live_amp = peak
            elif i >= len(frames):
                self._visemes = None        # schedule spent
                self._vis_i = None

        # Advance synced vocal pitch timeline on the same clock as visemes.
        tone = behavior_hub.snapshot().get("speech_tone") or "neutral"

        psched = self._pitch_sched
        if psched is not None:
            pframes, pt0, phop = psched
            pi = int((now - pt0) / phop)
            if 0 <= pi < len(pframes):
                pval = pframes[pi]
                if pval > self._live_pitch:
                    self._live_pitch = pval
                else:
                    self._live_pitch += (pval - self._live_pitch) * 0.55
            elif pi >= len(pframes):
                self._pitch_sched = None

        # Audio threads push peaks into _live_amp; decay it toward silence so
        # gaps between chunks fade out instead of freezing, then smooth it.
        self._live_amp *= 0.86
        self._amp_disp += (self._live_amp - self._amp_disp) * 0.45
        amp = self._amp_disp

        self._live_pitch *= 0.90
        self._pitch_disp += (self._live_pitch - self._pitch_disp) * 0.40
        pitch = self._pitch_disp

        on_scr = self._on_screen()
        self._sync_timer_interval()
        if not on_scr:
            self._step_t = now
            # Minimized & idle: skip main HUD geometry/step work and painting
            if not (self.speaking or self._visemes is not None or amp > 0.02):
                return
            try:
                win = self.window()
                av_fw = getattr(win, "_floating_avatar", None)
                if av_fw is not None and av_fw.isVisible():
                    av_fw.set_speech_frame(
                        speaking=bool(self.speaking),
                        level=amp,
                        v_level=v_level,
                        v_open=v_open,
                        v_wide=v_wide,
                        pitch=pitch,
                        tone=tone,
                    )
                hud_fw = getattr(win, "_floating_hud", None)
                if hud_fw is not None and hud_fw.isVisible():
                    hud_fw.set_level(amp)
            except Exception:
                pass
            return

        # The avatar animates off the very same smoothed level the waveform
        # uses — one audio source, so the mouth can never drift out of sync.
        dt = now - self._step_t
        self._step_t = now
        # Integrated, not derived from absolute time: multiplying wall-clock by
        # a rate that changes with state jumps the rings the instant EVARIS
        # starts talking. Same lesson the head's sway taught.
        self._core_phase += min(0.10, max(0.0, dt))

        if self.hud_style == "star":
            t = self._core_phase
            if self.muted:
                tgt = 0.90
            elif self.speaking or amp > 0.03:
                breath = 0.015 * math.sin(t * 2.2)
                tgt = 0.88 + 0.34 * amp + 0.38 * pitch + breath
            elif self.state in ("THINKING", "PROCESSING"):
                tgt = 1.00 + 0.05 * math.sin(t * 3.8)
            else:
                tgt = 0.99 + 0.025 * math.sin(t * 1.4) + 0.14 * amp
            rate = 0.42 if (self.speaking or amp > 0.03) else 0.16
            self._star_scale += (tgt - self._star_scale) * rate
        elif self._avatar is not None and self.hud_style == "face":
            self._avatar.set_speech_tone(tone if self.speaking else "neutral")
            self._avatar.step(dt, amp, speaking=self.speaking,
                              muted=self.muted, state=self.state,
                              v_open=v_open, v_wide=v_wide or 0.0,
                              v_level=v_level, v_seq=v_seq,
                              v_hop=(sched[2] if sched is not None else 0.02))
        else:
            if self._reactor is not None:
                self._reactor.step(dt, self.speaking,
                                   self.state in ("THINKING", "PROCESSING"), self.muted)
            # Fallback core: slow "breathing" base target, lifted by the level.
            if now - self._last_t > (0.12 if self.speaking else 0.5):
                if self.speaking:
                    self._base_scale = 1.03
                    self._base_halo  = 122.0
                elif self.muted:
                    self._base_scale = random.uniform(0.998, 1.002)
                    self._base_halo  = random.uniform(15, 28)
                else:
                    self._base_scale = random.uniform(1.001, 1.008)
                    self._base_halo  = random.uniform(48, 68)
                self._last_t = now

            if self.muted:
                self._tgt_scale, self._tgt_halo = self._base_scale, self._base_halo
            elif self.speaking:
                self._tgt_scale = self._base_scale + amp * 0.13
                self._tgt_halo  = self._base_halo  + amp * 95.0
            else:
                self._tgt_scale = self._base_scale + amp * 0.06
                self._tgt_halo  = self._base_halo  + amp * 75.0

            sp = 0.38 if self.speaking else (0.30 if amp > 0.02 else 0.15)
            self._scale += (self._tgt_scale - self._scale) * sp
            self._halo  += (self._tgt_halo  - self._halo)  * sp

        self._blink_tick += 1
        if self._blink_tick >= 38:
            self._blink = not self._blink
            self._blink_tick = 0
            _blinked = True
        else:
            _blinked = False

        # Repaint throttling — advancing the animation state above is cheap at
        # 60 Hz, but the paint is heavy. Active (speaking, audio, thinking) runs
        # at ~30 Hz, which is the frame rate animation has used for talking
        # characters forever and is indistinguishable here; idle drops to ~20 Hz
        # so a sleeping HUD stops pinning a CPU core. The visuals stay smooth
        # either way because the animation state keeps stepping at 60 Hz.
        try:
            win = self.window()
            av_fw = getattr(win, "_floating_avatar", None)
            if av_fw is not None and av_fw.isVisible():
                av_fw.set_speech_frame(
                    speaking=bool(self.speaking),
                    level=amp,
                    v_level=v_level,
                    v_open=v_open,
                    v_wide=v_wide,
                    pitch=pitch,
                    tone=tone,
                )
            hud_fw = getattr(win, "_floating_hud", None)
            if hud_fw is not None and hud_fw.isVisible():
                hud_fw.set_level(amp)
        except Exception:
            pass

        self._paint_tick = (self._paint_tick + 1) % 6
        active = (self.speaking or amp > 0.02
                  or self.state in ("THINKING", "PROCESSING"))
        if _blinked or (self._paint_tick % 2 == 0) or (not active and self._tmr_ms >= 40):
            # When idle on-screen, _tmr runs at ~22 Hz and repaints every tick.
            # When active/speaking, _tmr runs at 62.5 Hz and repaints every 2nd tick (~31 Hz).
            if on_scr:
                self.update()

    def _on_screen(self) -> bool:
        """True only when this canvas can actually be seen by the user."""
        try:
            if not self.isVisible():
                return False
            win = self.window()
            return not (win.isMinimized() or win.isHidden())
        except Exception:
            return True      # never let a visibility check stop the HUD drawing

    # ── reactor core ─────────────────────────────────────────────────────────
    # The centrepiece for anyone who did not want a face looking back at them.
    # Built from the same budget as the head — software QPainter, no GPU — and
    # from the same principle: everything on it means something. The rings turn
    # at a rate the state sets, the spectrum ring is the real audio level, and
    # the core brightens with the voice. Nothing here is decoration that moves
    # for its own sake, which is what made the old glowing orb feel dead.

    def _core_colours(self):
        if self.muted:
            return qcol(C.MUTED_C), qcol(C.MUTED_C)
        if self.speaking:
            return qcol(C.PRI), qcol(C.ACC)
        if self.state in ("THINKING", "PROCESSING"):
            return qcol(C.PRI), qcol(C.ACC2)
        if self.state == "LISTENING":
            return qcol(C.PRI), qcol(C.GREEN)
        return qcol(C.PRI), qcol(C.PRI_DIM)

    def _paint_star(self, p: QPainter, cx: float, cy: float, r: float,
                    W: float = 0.0, H: float = 0.0) -> None:
        """Draw the animated EVARIS 4-pointed cosmic star, tilted orbital ring,
        and spaced EVARIS wordmark. Expands and contracts with voice pitch & level."""
        main, acc = self._core_colours()
        amp = self._amp_disp
        pitch = self._pitch_disp
        t = self._core_phase
        live = (self.speaking or amp > 0.03) and not self.muted
        active_col = qcol(C.MUTED_C) if self.muted else main

        star_cy = cy - r * 0.15
        sc = self._star_scale
        star_r = r * 0.28 * sc
        tip_v = star_r * (1.06 + (0.20 * pitch + 0.12 * amp if live else 0.0))
        tip_h = star_r * (0.96 + (0.14 * amp + 0.10 * pitch if live else 0.0))
        waist = star_r * (0.27 - (0.04 * pitch if live else 0.0))

        # 1. Soft radial bloom behind the star (expands & brightens with pitch/amp)
        halo_r = star_r * (2.6 + 0.95 * pitch + 0.85 * amp)
        p.setPen(Qt.PenStyle.NoPen)
        hg = QRadialGradient(cx, star_cy, halo_r)
        hg.setColorAt(0.00, with_alpha("#ffffff", min(0.85, 0.24 + 0.42 * amp + 0.22 * pitch)))
        hg.setColorAt(0.32, with_alpha(active_col, min(0.55, 0.16 + 0.24 * amp + 0.12 * pitch)))
        hg.setColorAt(0.68, with_alpha(active_col, 0.05))
        hg.setColorAt(1.00, with_alpha(active_col, 0.0))
        p.setBrush(QBrush(hg))
        p.drawEllipse(QPointF(cx, star_cy), halo_r, halo_r)

        # 2. Tilted 3-D orbital ring (back half behind the star)
        orb_rx = r * (0.78 + (0.09 * amp + 0.07 * pitch if live else 0.015 * math.sin(t * 1.4)))
        orb_ry = orb_rx * 0.22
        tilt_deg = -19.0 + (2.4 * math.sin(t * 2.1) * pitch if live else 0.0)
        orb_box = QRectF(-orb_rx, -orb_ry, orb_rx * 2.0, orb_ry * 2.0)

        p.save()
        p.translate(cx, star_cy)
        p.rotate(tilt_deg)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(with_alpha(active_col, 0.38 + 0.22 * amp), 1.4))
        p.drawArc(orb_box, 0, 180 * 16)
        p.restore()

        # 3. 4-pointed EVARIS cosmic star
        def _star_path(vh: float, hh: float, ww: float) -> QPainterPath:
            sp = QPainterPath()
            sp.moveTo(cx, star_cy - vh)
            sp.quadTo(cx + ww * 0.44, star_cy - ww * 0.44, cx + hh, star_cy)
            sp.quadTo(cx + ww * 0.44, star_cy + ww * 0.44, cx, star_cy + vh)
            sp.quadTo(cx - ww * 0.44, star_cy + ww * 0.44, cx - hh, star_cy)
            sp.quadTo(cx - ww * 0.44, star_cy - ww * 0.44, cx, star_cy - vh)
            return sp

        outer_star = _star_path(tip_v, tip_h, waist)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(with_alpha(active_col, 0.34 + 0.36 * amp), 7.0))
        p.drawPath(outer_star)

        fill = QRadialGradient(cx, star_cy, max(tip_v, tip_h))
        fill.setColorAt(0.00, QColor("#ffffff"))
        fill.setColorAt(0.35, with_alpha(active_col, 0.92))
        fill.setColorAt(1.00, with_alpha(active_col, 0.98))
        p.setBrush(QBrush(fill))
        p.setPen(QPen(with_alpha("#ffffff", 0.95), 1.8))
        p.drawPath(outer_star)

        # Crisp dark-sapphire inner facet matching the EVARIS emblem
        inner_star = _star_path(tip_v * 0.68, tip_h * 0.68, waist * 0.60)
        inner_fill = QRadialGradient(cx, star_cy, tip_v * 0.70)
        inner_fill.setColorAt(0.00, blend(active_col, 0.34 if live else 0.20))
        inner_fill.setColorAt(0.55, blend(C.BG, 0.90))
        inner_fill.setColorAt(1.00, qcol(C.BG))
        p.setBrush(QBrush(inner_fill))
        p.setPen(QPen(with_alpha(active_col, 0.78), 1.1))
        p.drawPath(inner_star)

        # 4. Front half of the orbital ring + subtle moving tracer glint
        p.save()
        p.translate(cx, star_cy)
        p.rotate(tilt_deg)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(with_alpha(active_col, 0.28 + 0.30 * amp), 4.0))
        p.drawArc(orb_box, 180 * 16, 180 * 16)
        p.setPen(QPen(with_alpha(C.WHITE, 0.72 + 0.24 * amp), 1.3))
        p.drawArc(orb_box, 180 * 16, 180 * 16)

        spin = t * (1.8 if live else 0.75)
        tx = orb_rx * math.cos(spin)
        ty = orb_ry * math.sin(spin)
        mg = QRadialGradient(tx, ty, 4.5)
        mg.setColorAt(0.0, with_alpha(C.WHITE, 0.95))
        mg.setColorAt(1.0, with_alpha(active_col, 0.0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(mg))
        p.drawEllipse(QPointF(tx, ty), 4.5, 4.5)
        p.restore()

        # 5. Wide-spaced EVARIS wordmark underneath
        name = (self._assistant_name or "EVARIS").upper()
        if name:
            space = max(8.0, min(20.0, r * 0.095))
            fsz = max(14, min(26, int(r * 0.14)))
            f = px_font(fsz, QFont.Weight.Light)
            f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, space)
            p.setFont(f)
            wy = star_cy + max(tip_v, orb_rx * 0.38) + r * 0.22
            p.setPen(QPen(with_alpha(active_col, 0.30 + 0.25 * amp)))
            p.drawText(QRectF(cx - W * 0.45, wy - fsz + 1, W * 0.90, fsz * 2.0),
                       Qt.AlignmentFlag.AlignCenter, name)
            p.setPen(QPen(with_alpha(C.WHITE, 0.88 + 0.12 * min(1.0, amp * 2))))
            p.drawText(QRectF(cx - W * 0.45, wy - fsz, W * 0.90, fsz * 2.0),
                       Qt.AlignmentFlag.AlignCenter, name)

    def _paint_core(self, p: QPainter, cx: float, cy: float, r: float,
                    W: float = 0.0, H: float = 0.0):
        """Draw the reactor core centred on (cx, cy) with core radius r.

        The 3-D model when it was built, the flat ring stack otherwise. Going
        back to the flat one for good is this method calling
        _paint_core_classic, which is kept whole for exactly that."""
        if self._reactor is None:
            return self._paint_core_classic(p, cx, cy, r, W, H)
        main, acc = self._core_colours()
        amp = self._amp_disp
        live = (self.speaking or amp > 0.04) and not self.muted
        self._reactor.paint(p, cx, cy, r, main, acc, qcol(C.WHITE), amp, live,
                            self._assistant_name or "")

    def _paint_core_classic(self, p: QPainter, cx: float, cy: float, r: float,
                            W: float = 0.0, H: float = 0.0):
        """Draw the reactor at (cx, cy) with outer radius r, using the whole
        canvas (W x H) for the marks that frame it."""
        main, acc = self._core_colours()
        bg = qcol(C.BG)
        amp = self._amp_disp
        t = self._core_phase
        live = (self.speaking or amp > 0.04) and not self.muted

        def blend(col: QColor, a: float) -> QColor:
            """Pre-mix onto the background instead of asking Qt to composite.
            The raster engine's opaque path is several times faster than its
            translucent one, and everything here is a line or an arc."""
            k = max(0.0, min(1.0, a))
            return QColor(int(bg.red()   + (col.red()   - bg.red())   * k),
                          int(bg.green() + (col.green() - bg.green()) * k),
                          int(bg.blue()  + (col.blue()  - bg.blue())  * k))

        p.setBrush(Qt.BrushStyle.NoBrush)

        # 1. The atmosphere. One radial gradient doing what a stack of discs did
        #    badly: a wide, soft body of light that gives the thing presence
        #    before any detail is read. This single element decides whether the
        #    HUD looks vast or looks small, so it is drawn first and drawn big.
        # Concentrated rather than spread: a gradient reaching the outer rim
        # washes the whole disc a flat dim blue and reads as fog. Ending it at
        # two thirds leaves it a body of light with somewhere to fall off to,
        # which is what makes it look lit rather than tinted.
        lift = 1.0 + 0.55 * amp + (0.18 if self.speaking else 0.0)
        p.setPen(Qt.PenStyle.NoPen)
        for gr, a0, a1 in ((r * 0.70, 0.30, 0.0), (r * 0.34, 0.34, 0.0)):
            g = QRadialGradient(cx, cy, gr)
            g.setColorAt(0.00, blend(main, min(0.95, a0 * lift)))
            g.setColorAt(0.45, blend(main, min(0.95, a0 * lift * 0.52)))
            g.setColorAt(0.78, blend(main, min(0.95, a0 * lift * 0.18)))
            g.setColorAt(1.00, blend(main, a1))
            p.setBrush(QBrush(g))
            p.drawEllipse(QRectF(cx - gr, cy - gr, gr * 2, gr * 2))
        p.setBrush(Qt.BrushStyle.NoBrush)

        # 2. Frame marks at the corners of the whole canvas, not of the circle.
        #    They are what set the scale: the eye reads the reactor as filling
        #    the room rather than sitting in the middle of it.
        if W > 40 and H > 40:
            m, arm = min(W, H) * 0.035, min(W, H) * 0.055
            p.setPen(QPen(blend(main, 0.45), 1.4))
            for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
                x = cx + sx * (W / 2 - m)
                y = cy + sy * (H / 2 - m)
                p.drawLine(QLineF(x, y, x - sx * arm, y))
                p.drawLine(QLineF(x, y, x, y - sy * arm))

        # 3. Crosshair across the full canvas, broken around the core so it
        #    frames the reactor rather than crossing it.
        p.setPen(QPen(blend(main, 0.16), 1))
        gap = r * 0.62
        if W > 40:
            p.drawLine(QLineF(cx - W / 2, cy, cx - gap, cy))
            p.drawLine(QLineF(cx + gap, cy, cx + W / 2, cy))
        if H > 40:
            p.drawLine(QLineF(cx, cy - H / 2, cx, cy - gap))
            p.drawLine(QLineF(cx, cy + gap, cx, cy + H / 2))

        # 4. Two thin outer circles. Sparse on purpose — a dense ring reads as a
        #    grey band at this size, and restraint is what made the original
        #    look expensive.
        for rr, a in ((1.00, 0.34), (0.93, 0.16)):
            rad = r * rr
            p.setPen(QPen(blend(main, a), 1))
            p.drawEllipse(QRectF(cx - rad, cy - rad, rad * 2, rad * 2))

        # 5. Long, sparse graduations: 24 majors reaching well in from the rim,
        #    with shorter minors between them.
        major, minor = [], []
        for i in range(72):
            a = math.radians(i * 5.0)
            ca, sa = math.cos(a), math.sin(a)
            if i % 3 == 0:
                major.append(QLineF(cx + ca * r * 0.885, cy + sa * r * 0.885,
                                    cx + ca * r * 0.985, cy + sa * r * 0.985))
            else:
                minor.append(QLineF(cx + ca * r * 0.945, cy + sa * r * 0.945,
                                    cx + ca * r * 0.985, cy + sa * r * 0.985))
        p.setPen(QPen(blend(main, 0.42), 1.3))
        p.drawLines(major)
        p.setPen(QPen(blend(main, 0.18), 1))
        p.drawLines(minor)

        # 6. Sweeping arcs. Long spans, not dashes — the original's grandeur
        #    came from a few big strokes. Speed is the state: idle drifts,
        #    thinking hurries, speaking runs.
        rate = 1.0 + (1.9 if self.state in ("THINKING", "PROCESSING") else 0.0) \
                   + (1.2 if self.speaking else 0.0)
        for k, (rr, span, count, dirn, col, a, wid) in enumerate((
                (0.955, 118, 2, +1, acc,  0.75, 2.0),
                (0.845, 82,  3, -1, main, 0.38, 1.3),
                (0.760, 150, 1, +1, acc,  0.45, 1.6),
                (0.660, 64,  4, -1, main, 0.26, 1.1),
                (0.545, 128, 2, +1, main, 0.30, 1.2))):
            rad = r * rr
            p.setPen(QPen(blend(col, a), wid))
            box = QRectF(cx - rad, cy - rad, rad * 2, rad * 2)
            base = (t * rate * (9 + k * 6) * dirn) % 360.0
            for sgm in range(count):
                p.drawArc(box, int((base + sgm * (360.0 / count)) * 16),
                          int(span * 16))

        # 7. The voice, as a ring of graduations that grow with it. Kept out at
        #    a wide radius so it never crowds the middle.
        n = 60
        ring = r * 0.415
        spikes = []
        for i in range(n):
            a = math.radians(i * (360.0 / n))
            ca, sa = math.cos(a), math.sin(a)
            wob = 0.5 + 0.5 * math.sin(t * 2.3 + i * 0.42)
            idle = 0.018 + 0.012 * math.sin(t * 1.2 + i * 0.7)
            h = r * (idle + (amp * 0.20 * wob if live else 0.0))
            spikes.append(QLineF(cx + ca * ring, cy + sa * ring,
                                 cx + ca * (ring + h), cy + sa * (ring + h)))
        p.setPen(QPen(blend(acc if live else main, 0.25 + 0.5 * amp), 1.6))
        p.drawLines(spikes)

        # 8. The inner ring the name sits in.
        inner = r * 0.355
        p.setPen(QPen(blend(acc, 0.30 + 0.45 * amp), 1.5))
        p.drawEllipse(QRectF(cx - inner, cy - inner, inner * 2, inner * 2))

        # 9. The name, sized from the string rather than from the radius alone:
        #    "J.A.R.V.I.S" and a name someone renamed to "MAX" are very
        #    different widths, and a fixed fraction of r spills one of them past
        #    the ring it is supposed to sit inside.
        name = self._assistant_name or ""
        if name:
            space = max(1.0, r * 0.018)
            fsz = max(8, int(min(r * 0.105,
                                 (inner * 1.75) / max(1, len(name)) * 1.6 - space)))
            f = px_font(fsz * 1.33, QFont.Weight.Bold)
            f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, space)
            p.setFont(f)
            p.setPen(QPen(blend(qcol(C.WHITE), 0.6 + 0.4 * min(1.0, amp * 2)), 1))
            p.drawText(QRectF(cx - r, cy - fsz, r * 2, fsz * 2),
                       Qt.AlignmentFlag.AlignCenter, name)

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():      # device not ready (e.g. 0-size during layout) — skip cleanly
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()

        # The backdrop is one cached pixmap, rebuilt only when the size or the
        # theme changes — so live re-theming still repaints it.
        key = (W, H, C.PRI, C.BG, C.WHITE)
        if self._grid_cache is None or self._grid_key != key:
            self._grid_cache = self._make_grid(W, H)
            self._grid_key = key
        p.drawPixmap(0, 0, self._grid_cache)

        cx, cy = W / 2, H / 2
        fw = min(W, H)
        # The state line and the waveform take the bottom of the canvas; the
        # centrepiece gets the band above them, at any window size.
        sy = min(cy + fw * 0.38, H - 74.0)
        band_t = 30.0
        band_h = max(60.0, sy - 14.0 - band_t)

        if self.hud_style == "star":
            r_star = min(W * 0.42, band_h * 0.46)
            self._paint_star(p, cx, band_t + band_h * 0.48, r_star, W, band_h)
        elif self._avatar is not None and self.hud_style == "face":
            r_head = min(fw * 0.355, band_h / (self._avatar.SPAN + 0.08))
            head_cy = band_t + (band_h - self._avatar.SPAN * r_head) / 2.0 + r_head
            if self.muted:
                main = acc = qcol(C.MUTED_C)
            else:
                main = qcol(C.PRI)
                if self.speaking:
                    acc = qcol(C.ACC)
                elif self.state in ("THINKING", "PROCESSING"):
                    acc = qcol(C.ACC2)
                elif self.state == "LISTENING":
                    acc = qcol(C.PRI)
                else:
                    acc = qcol(C.PRI)
            self._avatar.paint(p, cx, head_cy, r_head, main, acc, qcol(C.HUD_MID))
        elif self._reactor is not None:
            ext = Reactor3D.TOP + Reactor3D.BOTTOM
            r = min(W * 0.25, band_h / ext)
            core_cy = band_t + (band_h - ext * r) / 2.0 + Reactor3D.TOP * r
            self._paint_core(p, cx, core_cy, r, W, band_h)
        else:
            r = min(W * 0.46, band_h / 2.0)
            self._paint_core_classic(p, cx, band_t + band_h / 2.0, r, W, band_h)

        # state line: crisp dark charcoal tracked capitals between soft fading rules
        if self.muted:
            txt, rule_col = "MUTED", qcol(C.MUTED_C)
            txt_col = qcol(C.MUTED_C)
        elif self.speaking:
            txt, rule_col = "SPEAKING", qcol(C.PRI)
            txt_col = qcol(C.TEXT)
        elif self.state in ("THINKING", "PROCESSING"):
            txt, rule_col = self.state, qcol(C.ACC2)
            txt_col = qcol(C.TEXT)
        elif self.state == "LISTENING":
            txt, rule_col = "LISTENING", qcol(C.PRI)
            txt_col = qcol(C.TEXT)
        else:
            txt, rule_col = str(self.state), qcol(C.PRI)
            txt_col = qcol(C.TEXT)
        p.setFont(self._font_state)
        tw = p.fontMetrics().horizontalAdvance(txt)
        p.setPen(QPen(txt_col))
        p.drawText(QRectF(0, sy, W, 22), Qt.AlignmentFlag.AlignCenter, txt)
        pulse = 0.55 if (self._blink or self.speaking or self.muted) else 0.30
        rule = min(96.0, W * 0.11)
        for sgn in (-1, 1):
            x0 = cx + sgn * (tw / 2 + 16)
            lg = QLinearGradient(x0, 0, x0 + sgn * rule, 0)
            lg.setColorAt(0.0, with_alpha(rule_col, pulse))
            lg.setColorAt(1.0, with_alpha(rule_col, 0.0))
            p.setPen(QPen(QBrush(lg), 1.2))
            p.drawLine(QLineF(x0, sy + 11, x0 + sgn * rule, sy + 11))

        # Minimal centered gray-and-coral rounded pill waveform
        wy = sy + 44
        N = 45
        span = min(W * 0.58, 390.0)
        bw = span / N
        amp = self._amp_disp
        wx0 = cx - span / 2
        gray_bar = qcol(C.WAVE_GRAY)
        gr, gg, gb = gray_bar.red(), gray_bar.green(), gray_bar.blue()
        accent_bar = qcol(C.MUTED_C) if self.muted else rule_col
        dr = accent_bar.red() - gr
        dg = accent_bar.green() - gg
        db = accent_bar.blue() - gb
        amp_col = 0.85 + 0.15 * min(1.0, amp * 2.0)
        w = max(2.2, min(3.4, bw - 3.6))
        wr = w * 0.5
        t_sh = self._tick * 0.16
        t_id = self._tick * 0.07
        p.setPen(Qt.PenStyle.NoPen)
        if self.muted:
            p.setBrush(qcol(C.WAVE_MUTED))
            for i in range(N):
                p.drawRoundedRect(QRectF(wx0 + i * bw + 0.8, wy - 2.0, w, 4.0), wr, wr)
        else:
            for i, (env13, env, k_base) in enumerate(self._wave_env):
                shimmer = 0.45 + 0.55 * abs(math.sin(t_sh + i * 0.82))
                idle = 2.2 + 5.5 * env13 * (0.55 + 0.45 * abs(math.sin(t_id + i * 0.9)))
                half_h = max(2.0, min(18.0, idle + amp * 16.0 * env * shimmer))
                k_col = k_base * amp_col
                p.setBrush(QColor(
                    int(gr + dr * k_col),
                    int(gg + dg * k_col),
                    int(gb + db * k_col),
                    int(165 + 90 * k_col),
                ))
                p.drawRoundedRect(QRectF(wx0 + i * bw + 0.8, wy - half_h, w, half_h * 2.0), wr, wr)

        try:
            snap = behavior_hub.snapshot()
            stxt = snap.get("speech_text") or ""
            if stxt:
                p.setFont(self._font_bubble)
                fm = p.fontMetrics()
                bw = min(W - 48.0, fm.horizontalAdvance(stxt) + 28.0)
                bx = cx - bw / 2.0
                by = max(14.0, sy - 38.0)
                pill = QRectF(bx, by, bw, 28.0)
                p.setPen(QPen(qcol(C.PRI_BD), 1.0))
                p.setBrush(QBrush(qcol(C.SURFACE_SOFT, 222)))
                p.drawRoundedRect(pill, 14.0, 14.0)
                p.setPen(QPen(qcol(C.TEXT)))
                p.drawText(pill.adjusted(10.0, 0.0, -10.0, 0.0),
                           int(Qt.AlignmentFlag.AlignCenter), stxt)
        except Exception:
            pass

        p.end()   # end deterministically so the backing store never flushes an active painter

    def mouseMoveEvent(self, ev):
        now = time.monotonic()
        if (now - self._last_glance_t) >= 0.07:
            self._last_glance_t = now
            W = max(1.0, float(self.width()))
            H = max(1.0, float(self.height()))
            pos = ev.position()
            dx = max(-1.0, min(1.0, (pos.x() - W * 0.5) / (W * 0.42)))
            dy = max(-1.0, min(1.0, (pos.y() - H * 0.45) / (H * 0.42)))
            self.glance(dx * 0.65, -dy * 0.45, hold=0.65)
            try:
                from core.avatar_behavior import behavior_hub
                behavior_hub.behavior().mark_activity()
            except Exception:
                pass
        super().mouseMoveEvent(ev)

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            try:
                from core.avatar_behavior import behavior_hub
                behavior_hub.on_avatar_click()
                self.update()
            except Exception:
                pass
        super().mousePressEvent(ev)
