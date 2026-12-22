"""gui/widgets.py — Small building blocks of the HUD: metric bars, the activity log, file drop, camera preview."""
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
    QBrush, QColor, QConicalGradient, QCursor, QDragEnterEvent, QDropEvent, QFont,
    QFontDatabase, QKeySequence, QLinearGradient, QPainter, QPainterPath,
    QPen, QPixmap, QRadialGradient, QShortcut,
)
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QMainWindow, QMenu, QPushButton, QScrollArea, QSizePolicy, QSplitter,
    QGraphicsScene, QGraphicsView, QGraphicsPixmapItem,
    QStackedWidget, QTextEdit, QVBoxLayout, QWidget, QProgressBar, QSlider,
)

from gui.theme import (
    C,
    _OS,
    qcol,
)

from collections import deque

from PyQt6.QtGui import QPolygonF, QTextBlockFormat, QTextBlockUserData, QTextCharFormat

from gui.style import (blend, chamfer, hud_font, px_font, scroll_css, with_alpha)


class MetricBar(QWidget):

    def __init__(self, label: str, color: str = C.PRI, parent=None):
        super().__init__(parent)
        self._label = label
        self._color = color
        self._value = 0.0       # 0–100
        self._text  = "--"
        self.setFixedHeight(38)
        self.setMinimumWidth(80)

    def set_value(self, pct: float, text: str):
        v = max(0.0, min(100.0, pct))
        if v == self._value and text == self._text:
            return          # unchanged — skip the repaint
        self._value = v
        self._text  = text
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()

        p.setBrush(QBrush(qcol(C.PANEL)))
        p.setPen(QPen(qcol(C.BORDER), 1))
        p.drawRoundedRect(QRectF(1, 1, W - 2, H - 2), 10, 10)

        bar_h   = 5
        bar_y   = H - bar_h - 6
        bar_w   = W - 16
        bar_x   = 8
        fill_w  = int(bar_w * self._value / 100)

        p.setBrush(QBrush(qcol(C.BAR_BG)))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(bar_x, bar_y, bar_w, bar_h), 2.5, 2.5)

        if self._value > 85:
            bar_col = qcol(C.RED)
        elif self._value > 65:
            bar_col = qcol(C.ACC)
        else:
            bar_col = qcol(self._color)

        if fill_w > 0:
            p.setBrush(QBrush(bar_col))
            p.drawRoundedRect(QRectF(bar_x, bar_y, fill_w, bar_h), 2.5, 2.5)

        p.setFont(hud_font(7, QFont.Weight.DemiBold))
        p.setPen(QPen(qcol(C.TEXT_DIM), 1))
        p.drawText(QRectF(8, 5, 50, 14), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self._label)

        p.setFont(hud_font(9, QFont.Weight.Bold))
        p.setPen(QPen(bar_col if self._text != "--" else qcol(C.TEXT_DIM), 1))
        p.drawText(QRectF(0, 4, W - 8, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, self._text)

        p.end()

class _MsgMeta(QTextBlockUserData):
    """Stores bubble tag and block role on each QTextBlock so eviction never drifts."""
    def __init__(self, tag: str, role: str):
        super().__init__()
        self.tag = tag
        self.role = role


class LogWidget(QTextEdit):
    """The activity log, laid out as a rounded-bubble chat transcript.

    Every line still arrives as the plain "Speaker: text" string it always has
    — through append_log, from any thread — so nothing that writes to the log
    or listens to it changes. SYS messages sit in soft light-gray rounded
    bubbles; EVARIS/VISION responses sit in elevated white bubbles with a
    coral-orange sender label."""

    _sig = pyqtSignal(str)
    # The short all-caps prefixes the app itself writes, shown as the label.
    _TAGS = {"sys": "SYS", "err": "ERR", "file": "FILE", "quiz": "QUIZ"}

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        # Cap scrollback so an hours-long session can't grow the document
        # without bound. Each line is two blocks now (label, then words), so
        # the cap is twice the old one-block-per-line figure.
        self.document().setMaximumBlockCount(1200)
        self.document().setDocumentMargin(4)
        self.setFont(px_font(12.5))
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.viewport().setAutoFillBackground(False)
        self.setStyleSheet(f"""
            QTextEdit {{
                background: transparent;
                color: {C.TEXT};
                border: none;
                selection-background-color: {C.PRI_GHO};
                selection-color: {C.TEXT};
            }}
        """ + scroll_css())
        self._queue: list[str] = []
        self._typing  = False
        self._text    = ""
        self._pos     = 0
        self._tag     = "sys"
        self._fmt     = QTextCharFormat()
        self._ai_name_lc = "evaris"   # updated when assistant name changes
        self.system_log_cb = None     # optional callable(tag, label, words)
        self._tmr = QTimer(self)
        self._tmr.timeout.connect(self._step)
        self._sig.connect(self._enqueue)

    def append_log(self, text: str):
        self._sig.emit(text)

    def _enqueue(self, text: str):
        tag, label, words = self._split(text)
        if self.system_log_cb is not None and tag not in ("you", "ai"):
            try:
                self.system_log_cb(tag, label, words)
            except Exception:
                pass
            return
        self._queue.append(text)
        if not self._typing:
            self._next()

    def _split(self, text: str) -> tuple[str, str, str]:
        """(tag, label, words) for one log line."""
        head, sep, rest = text.partition(":")
        tl = text.lower()
        if tl.startswith("you:"):
            return "you", "YOU", rest.strip()
        if sep and head.strip().lower() in (self._ai_name_lc, "evaris", "vision"):
            return "ai", head.strip().upper(), rest.strip()
        key = head.strip().lower()
        if sep and key in self._TAGS:
            tag = key if key in ("err", "file") else "sys"
            return tag, self._TAGS[key], rest.strip()
        # Anything else keeps the old rule: an error if it says so.
        return ("err" if "err" in tl else "sys"), "SYS", text.strip()

    @staticmethod
    def _colours(tag: str) -> tuple[QColor, QColor]:
        """(label colour, words colour) for a tag."""
        return {
            "you":  (QColor("#ff9a83"), qcol(C.YOU_BUBBLE_FG)),
            "ai":   (qcol(C.PRI), qcol(C.TEXT)),
            "err":  (qcol(C.ERR_FG), qcol(C.ERR_TXT)),
            "file": (qcol(C.OK_FG), qcol(C.TEXT)),
            "sys":  (qcol(C.TEXT_DIM), qcol(C.TEXT)),
        }.get(tag, (qcol(C.TEXT_DIM), qcol(C.TEXT)))

    def retheme(self) -> None:
        """Re-apply bubble and message text colours immediately after a theme switch."""
        self.setStyleSheet(f"""
            QTextEdit {{
                background: transparent;
                color: {C.TEXT};
                border: none;
                selection-background-color: {C.PRI_GHO};
                selection-color: {C.TEXT};
            }}
        """ + scroll_css())
        doc = self.document()
        if not doc.isEmpty():
            from PyQt6.QtGui import QTextCursor
            block = doc.begin()
            time_col = qcol(C.TIME_FG)
            while block.isValid():
                meta = block.userData()
                if isinstance(meta, _MsgMeta):
                    label_col, text_col = self._colours(meta.tag)
                    txt = block.text()
                    cur = QTextCursor(block)
                    if meta.role == "head":
                        sep = txt.find("   ")
                        if sep > 0:
                            cur.setPosition(block.position())
                            cur.setPosition(block.position() + sep, QTextCursor.MoveMode.KeepAnchor)
                            cf = QTextCharFormat(); cf.setForeground(QBrush(label_col))
                            cur.mergeCharFormat(cf)
                            cur.setPosition(block.position() + sep)
                            cur.setPosition(block.position() + len(txt), QTextCursor.MoveMode.KeepAnchor)
                            tf = QTextCharFormat(); tf.setForeground(QBrush(time_col))
                            cur.mergeCharFormat(tf)
                    else:
                        if len(txt) > 0:
                            cur.setPosition(block.position())
                            cur.setPosition(block.position() + len(txt), QTextCursor.MoveMode.KeepAnchor)
                            bf = QTextCharFormat(); bf.setForeground(QBrush(text_col))
                            cur.mergeCharFormat(bf)
                block = block.next()
            self._fmt.setForeground(QBrush(self._colours(self._tag)[1]))
        self.viewport().update()

    def _paint_bubbles(self) -> None:
        doc = self.document()
        if doc.isEmpty():
            return
        vp = self.viewport()
        vw, vh = vp.width(), vp.height()
        if vw <= 4 or vh <= 4:
            return
        sx = self.horizontalScrollBar().value()
        sy = self.verticalScrollBar().value()
        layout = doc.documentLayout()
        if layout is None:
            return

        # Group consecutive (head, body) blocks belonging to one message
        groups: list[tuple[str, QRectF]] = []
        cur_tag = None
        cur_rect: QRectF | None = None
        block = doc.begin()
        while block.isValid():
            meta = block.userData()
            br = layout.blockBoundingRect(block)
            text_r = QRectF(br.left(), br.top(), br.width(), br.height())
            if isinstance(meta, _MsgMeta):
                if meta.role == "head":
                    if cur_rect is not None and cur_tag is not None:
                        groups.append((cur_tag, cur_rect))
                    cur_tag = meta.tag
                    cur_rect = text_r
                else:
                    if cur_tag == meta.tag and cur_rect is not None:
                        cur_rect = cur_rect.united(text_r)
                    else:
                        if cur_rect is not None and cur_tag is not None:
                            groups.append((cur_tag, cur_rect))
                        cur_tag = meta.tag
                        cur_rect = text_r
            block = block.next()
        if cur_rect is not None and cur_tag is not None:
            groups.append((cur_tag, cur_rect))

        if not groups:
            return

        p = QPainter(vp)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.translate(-sx, -sy)

        for tag, r in groups:
            if r.bottom() + 12 < sy or r.top() - 12 > sy + vh:
                continue
            bx = 3.0
            bw = max(24.0, vw - 6.0)
            card = QRectF(bx, r.top() - 7.0, bw, r.height() + 14.0)
            rad = 12.0
            if tag == "ai":
                # Elevated response bubble with soft ambient shadow
                p.setPen(Qt.PenStyle.NoPen)
                sh_a = 42 if QColor(C.BG).lightnessF() < 0.5 else 11
                p.setBrush(QColor(0, 0, 0, sh_a) if sh_a > 20 else QColor(15, 23, 42, 10))
                p.drawRoundedRect(card.adjusted(-1.0, 1.5, 1.0, 3.0), rad + 1.0, rad + 1.0)
                p.setBrush(QColor(0, 0, 0, int(sh_a * 0.7)) if sh_a > 20 else QColor(15, 23, 42, 14))
                p.drawRoundedRect(card.adjusted(0.0, 1.0, 0.0, 2.0), rad, rad)
                p.setBrush(qcol(C.AI_BUBBLE_BG))
                p.setPen(QPen(qcol(C.AI_BUBBLE_BD), 1.0))
                p.drawRoundedRect(card, rad, rad)
            elif tag == "you":
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(qcol(C.YOU_BUBBLE_BG))
                p.drawRoundedRect(card, rad, rad)
            elif tag == "err":
                p.setBrush(qcol(C.ERR_BG))
                p.setPen(QPen(qcol(C.ERR_BD), 1.0))
                p.drawRoundedRect(card, rad, rad)
            elif tag == "file":
                p.setBrush(qcol(C.OK_BG))
                p.setPen(QPen(qcol(C.OK_BD), 1.0))
                p.drawRoundedRect(card, rad, rad)
            else:
                # SYS: soft rounded bubble
                p.setBrush(qcol(C.SYS_BUBBLE_BG))
                p.setPen(QPen(qcol(C.SYS_BUBBLE_BD), 1.0))
                p.drawRoundedRect(card, rad, rad)

        p.end()

    def paintEvent(self, e):
        self._paint_bubbles()
        super().paintEvent(e)

    def _next(self):
        if not self._queue:
            self._typing = False
            return
        self._typing = True
        tag, label, words = self._split(self._queue.pop(0))
        self._tag, self._text, self._pos = tag, words, 0
        label_col, text_col = self._colours(tag)

        cur = self.textCursor()
        cur.movePosition(cur.MoveOperation.End)
        head = QTextBlockFormat()
        head.setLeftMargin(10)
        head.setRightMargin(10)
        if self.document().isEmpty():
            head.setTopMargin(8)
            cur.setBlockFormat(head)
        else:
            head.setTopMargin(22)
            cur.insertBlock(head)
        cur.block().setUserData(_MsgMeta(tag, "head"))

        lf = QTextCharFormat()
        lf.setFont(px_font(10, QFont.Weight.Bold, spacing=0.6))
        lf.setForeground(QBrush(label_col))
        cur.insertText(label, lf)
        sf = QTextCharFormat()
        sf.setFont(px_font(9.5, QFont.Weight.Medium, mono=True))
        sf.setForeground(QBrush(qcol(C.TIME_FG)))
        cur.insertText("   " + time.strftime("%H:%M:%S"), sf)

        body = QTextBlockFormat()
        body.setLeftMargin(10)
        body.setRightMargin(10)
        body.setTopMargin(2)
        body.setBottomMargin(1)
        cur.insertBlock(body)
        cur.block().setUserData(_MsgMeta(tag, "body"))

        self._fmt = QTextCharFormat()
        self._fmt.setFont(px_font(12.5))
        self._fmt.setForeground(QBrush(text_col))
        self.setTextCursor(cur)
        self.ensureCursorVisible()
        self._tmr.start(6)

    def _step(self):
        if self._pos < len(self._text):
            cur = self.textCursor()
            cur.movePosition(cur.MoveOperation.End)
            cur.insertText(self._text[self._pos], self._fmt)
            self.setTextCursor(cur)
            self.ensureCursorVisible()
            self._pos += 1
            self.viewport().update()
        else:
            self._tmr.stop()
            self.viewport().update()
            QTimer.singleShot(20, self._next)

_FILE_ICONS = {
    "image":   ("🖼", "#00d4ff"), "video":   ("🎬", "#ff6b00"),
    "audio":   ("🎵", "#cc44ff"), "pdf":     ("📄", "#ff4444"),
    "word":    ("📝", "#4488ff"), "excel":   ("📊", "#44bb44"),
    "code":    ("💻", "#ffcc00"), "archive": ("📦", "#ff8844"),
    "pptx":    ("📊", "#ff6622"), "text":    ("📃", "#aaaaaa"),
    "data":    ("🔧", "#88ddff"), "unknown": ("📎", "#888888"),
    "folder":  ("📁", "#ffcc00"),
}
_EXT_TO_CAT = {
    **dict.fromkeys(["jpg","jpeg","png","gif","webp","bmp","tiff","svg","ico"], "image"),
    **dict.fromkeys(["mp4","avi","mov","mkv","wmv","flv","webm","m4v"],         "video"),
    **dict.fromkeys(["mp3","wav","ogg","m4a","aac","flac","wma","opus"],        "audio"),
    **dict.fromkeys(["pdf"],                                                     "pdf"),
    **dict.fromkeys(["doc","docx"],                                              "word"),
    **dict.fromkeys(["xls","xlsx","ods"],                                        "excel"),
    **dict.fromkeys(["ppt","pptx"],                                              "pptx"),
    **dict.fromkeys(["py","js","ts","jsx","tsx","html","css","java","c","cpp",
                     "cs","go","rs","rb","php","swift","kt","sh","sql","lua"],   "code"),
    **dict.fromkeys(["zip","rar","tar","gz","7z","bz2","xz"],                   "archive"),
    **dict.fromkeys(["txt","md","rst","log"],                                    "text"),
    **dict.fromkeys(["csv","tsv","json","xml"],                                  "data"),
}

def _file_category(path: Path) -> str:
    if path.is_dir():
        return "folder"
    return _EXT_TO_CAT.get(path.suffix.lower().lstrip("."), "unknown")

def _fmt_size(size: int) -> str:
    if   size < 1024:    return f"{size} B"
    elif size < 1024**2: return f"{size/1024:.1f} KB"
    elif size < 1024**3: return f"{size/1024**2:.1f} MB"
    else:                return f"{size/1024**3:.1f} GB"


# Folders nobody means when they say "this project": dependencies, build output,
# version control. The same list dev_agent skips, so the count on the card is
# the count of files the coding model will actually look at.
_SKIP_DIRS = {".git", ".hg", ".svn", "node_modules", "venv", ".venv", "env",
              "__pycache__", ".mypy_cache", ".pytest_cache", "dist", "build",
              ".idea", ".vscode", ".next", "target", ".evaris_backup", ".jarvis_backup"}


def _count_files(folder: Path, cap: int = 5000) -> int:
    """Files in a project folder, stopping at `cap` — a whole drive dropped by
    mistake must not freeze the window while it is counted."""
    import os
    n = 0
    for _root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
        n += len(files)
        if n >= cap:
            return cap
    return n


class FileDropZone(QWidget):
    file_selected = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(46)
        self._current_file: str | None = None
        self._folder_files = 0
        self._hovering  = False
        self._drag_over = False
        self._dash_offset = 0.0
        self._anim_tmr = QTimer(self)
        self._anim_tmr.timeout.connect(self._animate)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self._canvas = _DropCanvas(self)
        layout.addWidget(self._canvas)

    def _sync_anim_timer(self):
        if (self._hovering or self._drag_over) and self.isVisible():
            if not self._anim_tmr.isActive():
                self._anim_tmr.start(40)
        elif self._anim_tmr.isActive():
            self._anim_tmr.stop()

    def _animate(self):
        if not (self._hovering or self._drag_over):
            self._anim_tmr.stop()
            return
        self._dash_offset = (self._dash_offset + 0.8) % 20
        self._canvas.update()

    def dragEnterEvent(self, e: QDragEnterEvent):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
            self._drag_over = True
            self._sync_anim_timer()
            self._canvas.update()

    def dragLeaveEvent(self, e):
        self._drag_over = False
        self._sync_anim_timer()
        self._canvas.update()

    def dropEvent(self, e: QDropEvent):
        self._drag_over = False
        self._sync_anim_timer()
        urls = e.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if Path(path).is_file() or Path(path).is_dir():
                self._set_file(path)
        self._canvas.update()

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self._browse()

    def enterEvent(self, e):
        self._hovering = True
        self._sync_anim_timer()
        self._canvas.update()

    def leaveEvent(self, e):
        self._hovering = False
        self._sync_anim_timer()
        self._canvas.update()

    def hideEvent(self, e):
        self._hovering = False
        self._drag_over = False
        self._anim_tmr.stop()
        super().hideEvent(e)

    def current_file(self) -> str | None:
        return self._current_file

    def clear_file(self):
        self._current_file = None; self._canvas.update()

    def _browse(self):
        # Qt has no single dialog that picks "a file or a folder", so the click
        # asks which — a folder is what the coding model works on.
        menu = QMenu(self)
        menu.setStyleSheet(
            f"QMenu {{ background: {C.PANEL}; color: {C.TEXT}; "
            f"border: 1px solid {C.BORDER_B}; border-radius: 10px; padding: 4px; }}"
            f"QMenu::item {{ padding: 7px 16px; border-radius: 6px; }}"
            f"QMenu::item:selected {{ background: {C.PRI_GHO}; color: {C.PRI}; }}")
        pick_file = menu.addAction("📄  Choose a file…")
        pick_dir = menu.addAction("📁  Choose a folder…  (for coding)")
        chosen = menu.exec(QCursor.pos())
        if chosen is pick_dir:
            path = QFileDialog.getExistingDirectory(
                self, "Select a project folder for EVARIS", str(Path.home()))
            if path:
                self._set_file(path)
            return
        if chosen is not pick_file:
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Select a file for EVARIS", str(Path.home()),
            "All Files (*.*);;"
            "Images (*.jpg *.jpeg *.png *.gif *.webp *.bmp *.svg);;"
            "Documents (*.pdf *.docx *.txt *.md *.pptx);;"
            "Data (*.csv *.xlsx *.json *.xml);;"
            "Code (*.py *.js *.ts *.html *.css *.java *.cpp *.go);;"
            "Audio (*.mp3 *.wav *.ogg *.m4a *.aac *.flac);;"
            "Video (*.mp4 *.avi *.mov *.mkv *.wmv *.webm);;"
            "Archives (*.zip *.rar *.tar *.gz *.7z)",
        )
        if path:
            self._set_file(path)

    def _set_file(self, path: str):
        self._current_file = path
        self._folder_files = _count_files(Path(path)) if Path(path).is_dir() else 0
        self._canvas.update()
        self.file_selected.emit(path)


class _DropCanvas(QWidget):
    """The drop zone as one slim row: an icon and a line of text — or, once a
    file is loaded, its name and size with a ✕ at the right end to clear it."""

    def __init__(self, zone: FileDropZone):
        super().__init__(zone)
        self._z = zone

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        z = self._z
        W, H = self.width(), self.height()

        if z._current_file:
            edge, fill = qcol(C.GREEN_D), qcol(C.OK_BG)
        elif z._drag_over:
            edge, fill = qcol(C.PRI), qcol(C.PRI_GHO)
        elif z._hovering:
            edge, fill = qcol(C.PRI), qcol(C.DROP_HOV_BG)
        else:
            edge, fill = qcol(C.DASH_BD), qcol(C.SURFACE_SOFT)
        p.setBrush(QBrush(fill))
        pen = QPen(edge, 1.3, Qt.PenStyle.SolidLine if z._current_file else Qt.PenStyle.CustomDashLine)
        if not z._current_file:
            pen.setDashPattern([4.0, 3.5])
            pen.setDashOffset(z._dash_offset)
        p.setPen(pen)
        p.drawRoundedRect(QRectF(1.0, 1.0, W - 2.0, H - 2.0), 12.0, 12.0)

        if z._current_file:
            self._paint_file(p, W, H)
        elif z._drag_over:
            self._paint_drag_over(p, W, H)
        else:
            self._paint_idle(p, W, H, z._hovering)
        p.end()

    def _paint_idle(self, p, W, H, hover):
        cy = H / 2
        icon_col = qcol(C.PRI) if hover else qcol(C.TEXT_DIM)
        p.setPen(QPen(icon_col, 1.7, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(QLineF(14, cy, 24, cy))
        p.drawLine(QLineF(19, cy - 5, 19, cy + 5))
        p.setFont(px_font(10.5, QFont.Weight.DemiBold, spacing=0.5))
        p.setPen(QPen(qcol(C.TEXT) if hover else qcol(C.TEXT_MED)))
        p.drawText(QRectF(32, 0, W - 40, H), Qt.AlignmentFlag.AlignVCenter,
                   p.fontMetrics().elidedText("DROP A FILE OR FOLDER · OR CLICK TO BROWSE…",
                                              Qt.TextElideMode.ElideRight, int(W - 40)))

    def _paint_drag_over(self, p, W, H):
        p.setFont(px_font(12, QFont.Weight.DemiBold, spacing=2))
        p.setPen(QPen(qcol(C.PRI)))
        p.drawText(QRectF(0, 0, W, H), Qt.AlignmentFlag.AlignCenter, "RELEASE TO LOAD")

    def _paint_file(self, p, W, H):
        path = Path(self._z._current_file)
        cat = _file_category(path)
        icon, icon_col = _FILE_ICONS.get(cat, _FILE_ICONS["unknown"])
        try:
            size_str = _fmt_size(path.stat().st_size)
        except OSError:
            size_str = "?"
        ext_str = path.suffix.upper().lstrip(".") or "FILE"
        if cat == "folder":
            n = self._z._folder_files
            ext_str, size_str = "FOLDER", f"{n}{'+' if n >= 5000 else ''} files"

        p.setFont(QFont("Segoe UI Emoji", 13) if _OS == "Windows" else QFont("Arial", 13))
        p.setPen(QPen(qcol(icon_col)))
        p.drawText(QRectF(8, 0, 26, H), Qt.AlignmentFlag.AlignCenter, icon)

        tw = W - 40 - 34
        p.setFont(px_font(12, QFont.Weight.DemiBold))
        p.setPen(QPen(qcol(C.WHITE)))
        name = p.fontMetrics().elidedText(path.name, Qt.TextElideMode.ElideMiddle, int(tw))
        p.drawText(QRectF(40, 2, tw, H / 2 - 1),
                   Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom, name)
        p.setFont(px_font(10, mono=True))
        p.setPen(QPen(qcol(C.TEXT_DIM)))
        p.drawText(QRectF(40, H / 2 + 1, tw, H / 2 - 3),
                   Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, f"{ext_str}  ·  {size_str}")

        # the ✕ that clears it (mousePressEvent treats the last 34 px as this)
        p.setPen(QPen(with_alpha(C.RED, 0.8), 1.6))
        xc, yc = W - 17, H / 2
        p.drawLine(QLineF(xc - 5, yc - 5, xc + 5, yc + 5))
        p.drawLine(QLineF(xc + 5, yc - 5, xc - 5, yc + 5))

    def mousePressEvent(self, e):
        z = self._z
        if z._current_file and e.pos().x() > self.width() - 34:
            z.clear_file()
        else:
            z.mousePressEvent(e)


class _CameraPreview(QWidget):
    """Floating overlay that briefly shows what the camera captured."""

    _W, _H = 244, 188

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(f"""
            _CameraPreview {{
                background: {C.PANEL};
                border: 1px solid {C.BORDER_B};
                border-radius: 14px;
            }}
        """)
        self.setFixedWidth(self._W)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 5, 6, 6)
        lay.setSpacing(4)

        hdr = QHBoxLayout()
        title = QLabel("◈  VISUAL INPUT")
        title.setFont(hud_font(7, QFont.Weight.Bold))
        title.setStyleSheet(f"color: {C.PRI}; background: transparent;")
        hdr.addWidget(title)
        hdr.addStretch()
        close_btn = QPushButton("✕")
        close_btn.setFixedSize(16, 16)
        close_btn.setFont(hud_font(8))
        close_btn.setStyleSheet(
            f"color: {C.TEXT_DIM}; background: transparent; border: none;"
        )
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.clicked.connect(self.hide)
        hdr.addWidget(close_btn)
        lay.addLayout(hdr)

        self._img_lbl = QLabel()
        self._img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._img_lbl.setStyleSheet("background: transparent;")
        lay.addWidget(self._img_lbl)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)

        self.hide()

    def show_frame(self, img_bytes: bytes) -> None:
        px = QPixmap()
        px.loadFromData(img_bytes)
        if not px.isNull():
            max_w = self._W - 12
            scaled = px.scaled(
                max_w, 160,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self._img_lbl.setPixmap(scaled)
            self._img_lbl.setFixedSize(scaled.width(), scaled.height())
            self.adjustSize()
        self.show()
        self.raise_()
        self._timer.start(6_000)   # auto-dismiss after 6 s


# ═════════════════════════════════════════════════════════════════════════════
#  EVARIS building blocks
# ═════════════════════════════════════════════════════════════════════════════
# All painted rather than styled: a stylesheet cannot cut a corner or light an
# edge, and painting reads the palette at paint time, so every one of these
# re-themes live with the accent picker at no cost.

class HoloPanel(QWidget):
    """A crisp white rounded card with a subtle drop shadow, bold charcoal
    title, and smooth pill-shaped header badge."""

    HEADER = 34

    def __init__(self, title: str = "", code: str = "", parent=None, pad: int = 12):
        super().__init__(parent)
        self._title, self._code = str(title or ""), str(code or "")
        self._header_widgets: list[QWidget] = []
        self.body = QVBoxLayout(self)
        top = self.HEADER + 8 if title else pad
        self.body.setContentsMargins(pad + 2, top, pad + 2, pad + 2)
        self.body.setSpacing(6)

    def set_title(self, text: str) -> None:
        self._title = str(text or "")
        self.update()

    def set_code(self, text: str) -> None:
        self._code = str(text or "")
        self.update()

    def add_header_widget(self, w: QWidget) -> None:
        w.setParent(self)
        self._header_widgets.append(w)
        w.show()
        self._place_header()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._place_header()

    def _header_right(self) -> float:
        x = self.width() - 14
        for w in self._header_widgets:
            if not w.isHidden():
                x -= w.width() + 6
        return x

    def _place_header(self) -> None:
        x = self.width() - 14
        for w in reversed(self._header_widgets):
            if w.isHidden():
                continue
            x -= w.width()
            w.move(int(x), int((self.HEADER - w.height()) / 2 + 5))
            x -= 6

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()
        rad = 16.0
        card = QRectF(2.0, 1.5, max(1.0, W - 4.0), max(1.0, H - 5.0))

        # Subtle soft drop shadow (compositor-free, zero lag on live updates)
        dark = QColor(C.BG).lightnessF() < 0.5
        sh_rgb = (0, 0, 0) if dark else (15, 23, 42)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(*sh_rgb, 36 if dark else 7))
        p.drawRoundedRect(card.adjusted(-1.5, 2.0, 1.5, 3.5), rad + 1.5, rad + 1.5)
        p.setBrush(QColor(*sh_rgb, 52 if dark else 11))
        p.drawRoundedRect(card.adjusted(-0.5, 1.0, 0.5, 2.2), rad + 0.5, rad + 0.5)
        p.setBrush(QColor(*sh_rgb, 60 if dark else 13))
        p.drawRoundedRect(card.adjusted(0.0, 0.8, 0.0, 1.4), rad, rad)

        # Card surface + subtle hairline border
        p.setBrush(qcol(C.PANEL))
        p.setPen(QPen(qcol(C.CARD_BD), 1.0))
        p.drawRoundedRect(card, rad, rad)

        if self._title:
            # Small vertical accent bar
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qcol(C.TEXT))
            p.drawRoundedRect(QRectF(14, 15.5, 2.8, 12.0), 1.4, 1.4)

            right = self._header_right()
            code_w = 0.0
            if self._code:
                p.setFont(px_font(9.5, QFont.Weight.DemiBold, spacing=0.5))
                tw_c = p.fontMetrics().horizontalAdvance(self._code)
                pill_w = tw_c + 16.0
                pill_h = 19.0
                pill_r = QRectF(right - pill_w, 12.0, pill_w, pill_h)
                code_w = pill_w + 8.0
                p.setBrush(qcol(C.SURFACE_SOFT))
                p.setPen(QPen(qcol(C.BORDER), 1.0))
                p.drawRoundedRect(pill_r, pill_h / 2.0, pill_h / 2.0)
                p.setPen(QPen(qcol(C.TEXT_DIM)))
                p.drawText(pill_r, Qt.AlignmentFlag.AlignCenter, self._code)

            p.setFont(px_font(11.5, QFont.Weight.Bold, spacing=0.5))
            p.setPen(QPen(qcol(C.TEXT)))
            room = max(10.0, right - code_w - 28.0)
            p.drawText(QRectF(23, 11.0, room, 21.0), Qt.AlignmentFlag.AlignVCenter,
                       p.fontMetrics().elidedText(self._title, Qt.TextElideMode.ElideRight, int(room)))

            # Subtle divider under header
            p.setPen(QPen(qcol(C.DIVIDER), 1.0))
            p.drawLine(QLineF(14.0, self.HEADER + 3.0, W - 14.0, self.HEADER + 3.0))
        p.end()


class PanelText:
    """Stands in for a QLabel whose words a HoloPanel now paints in its header,
    so code written against the label — setText, text — keeps working."""

    def __init__(self, panel: HoloPanel, which: str = "title"):
        self._panel, self._which = panel, which

    def setText(self, text) -> None:
        (self._panel.set_title if self._which == "title" else self._panel.set_code)(text)

    def text(self) -> str:
        return self._panel._title if self._which == "title" else self._panel._code

    def setStyleSheet(self, *_a) -> None:
        pass

    def setFont(self, *_a) -> None:
        pass


class RingGauge(QWidget):
    """Clean circular ring gauge: light gray track, vibrant coral-orange arc,
    bold charcoal reading in the centre, and secondary label beneath."""

    def __init__(self, label: str, parent=None):
        super().__init__(parent)
        self._label = label
        self._v, self._text = 0.0, "--"
        self.setMinimumSize(72, 82)

    def set_value(self, pct: float, text: str) -> None:
        v = max(0.0, min(100.0, float(pct)))
        if v == self._v and text == self._text:
            return
        self._v, self._text = v, text
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()
        label_h = 18.0
        avail_h = max(36.0, H - label_h)
        diam = max(34.0, min(W - 14.0, avail_h - 8.0))
        stroke = max(4.5, min(6.5, diam * 0.105))
        ar = (diam - stroke) / 2.0
        cx, cy = W / 2.0, avail_h / 2.0 + 1.0
        na = self._text in ("N/A", "--")
        col = (qcol(C.BAR_BG) if na else qcol(C.RED) if self._v > 88 else qcol(C.PRI))

        # Subtle soft circular disc shadow inside the panel
        dark = QColor(C.BG).lightnessF() < 0.5
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 40) if dark else QColor(15, 23, 42, 8))
        disc_r = ar + stroke / 2.0 + 1.0
        p.drawEllipse(QPointF(cx, cy + 1.5), disc_r, disc_r)
        p.setBrush(qcol(C.PANEL2 if dark else C.PANEL))
        p.drawEllipse(QPointF(cx, cy), ar + stroke / 2.0, ar + stroke / 2.0)

        box = QRectF(cx - ar, cy - ar, ar * 2.0, ar * 2.0)
        # Full 360° track
        track = QPen(qcol(C.BAR_BG), stroke)
        track.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(track)
        p.drawArc(box, 0, 360 * 16)

        # Progress arc clockwise from 12 o'clock
        span = int(round(-360.0 * 16.0 * self._v / 100.0))
        if not na and span:
            glow = QPen(with_alpha(col, 0.16), stroke + 4.0)
            glow.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(glow)
            p.drawArc(box, 90 * 16, span)
            arc = QPen(col, stroke)
            arc.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(arc)
            p.drawArc(box, 90 * 16, span)

        # Reading centered inside circle
        p.setFont(px_font(max(10.5, ar * 0.56), QFont.Weight.Bold))
        p.setPen(QPen(qcol(C.TEXT_DIM) if na else qcol(C.TEXT)))
        p.drawText(QRectF(cx - ar, cy - ar, ar * 2.0, ar * 2.0), Qt.AlignmentFlag.AlignCenter, self._text)

        # Label neatly centered underneath
        p.setFont(px_font(max(8.5, min(10.0, diam * 0.165)), QFont.Weight.DemiBold, spacing=0.6))
        p.setPen(QPen(qcol(C.TEXT_DIM)))
        p.drawText(QRectF(0, cy + ar + stroke / 2.0 + 3.0, W, label_h),
                   Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, self._label)
        p.end()


class Sparkline(QWidget):
    """A scrolling line graph over a faint grid. The scale follows the largest
    recent value but never drops below `floor`, so an idle line stays low
    instead of magnifying noise to full height."""

    def __init__(self, samples: int = 60, floor: float = 0.25, parent=None):
        super().__init__(parent)
        self._vals: deque = deque(maxlen=samples)
        self._floor = floor
        self.setMinimumHeight(48)

    def push(self, value: float) -> None:
        self._vals.append(max(0.0, float(value)))
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()
        p.setPen(QPen(qcol(C.DIVIDER), 1))
        for i in range(1, 4):
            p.drawLine(QLineF(0, H * i / 4, W, H * i / 4))
        for i in range(1, 8):
            p.drawLine(QLineF(W * i / 8, 0, W * i / 8, H))
        vals = list(self._vals)
        if len(vals) < 2:
            p.end()
            return
        top = max(self._floor, max(vals)) * 1.15
        n = self._vals.maxlen or len(vals)
        x0 = W * (n - len(vals)) / max(1, n - 1)
        pts = [QPointF(x0 + W * i / max(1, n - 1), H - 3 - (H - 8) * (v / top)) for i, v in enumerate(vals)]
        path = QPainterPath(pts[0])
        for pt in pts[1:]:
            path.lineTo(pt)
        area = QPainterPath(path)
        area.lineTo(pts[-1].x(), H)
        area.lineTo(pts[0].x(), H)
        area.closeSubpath()
        g = QLinearGradient(0, 0, 0, H)
        g.setColorAt(0, with_alpha(C.PRI, 0.24))
        g.setColorAt(1, with_alpha(C.PRI, 0.0))
        p.fillPath(area, QBrush(g))
        p.setPen(QPen(qcol(C.PRI), 1.8))
        p.drawPath(path)
        p.setPen(QPen(qcol(C.PANEL), 1.5))
        p.setBrush(QBrush(qcol(C.PRI)))
        p.drawEllipse(pts[-1], 3.2, 3.2)
        p.end()


class DataRow(QWidget):
    """KEY ........ value — one fact per row."""

    def __init__(self, key: str, value: str = "--", colour: str | None = None, parent=None):
        super().__init__(parent)
        self._key, self._value, self._colour = key, value, colour
        self.setFixedHeight(22)

    def set_value(self, value: str, colour: str | None = None) -> None:
        if value == self._value and colour == self._colour:
            return
        self._value, self._colour = value, colour
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        W, H = self.width(), self.height()
        p.setFont(px_font(10, QFont.Weight.DemiBold, spacing=0.5))
        p.setPen(QPen(qcol(C.TEXT_DIM)))
        kw = p.fontMetrics().horizontalAdvance(self._key) + 6
        p.drawText(QRectF(0, 0, W, H), Qt.AlignmentFlag.AlignVCenter, self._key)
        p.setFont(px_font(11, QFont.Weight.Bold))
        room = max(10, int(W - kw - 12))
        value = p.fontMetrics().elidedText(self._value, Qt.TextElideMode.ElideRight, room)
        vw = p.fontMetrics().horizontalAdvance(value) + 6
        p.setPen(QPen(qcol(_pal(self._colour) or C.TEXT)))
        p.drawText(QRectF(0, 0, W, H), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, value)
        p.setPen(QPen(qcol(C.BORDER), 1, Qt.PenStyle.DotLine))
        if W - vw > kw:
            p.drawLine(QLineF(kw, H / 2 + 3, W - vw, H / 2 + 3))
        p.end()


def paint_icon(p: QPainter, kind: str, r: QRectF, col: QColor) -> None:
    """Line icons drawn with the painter, so they look the same on every OS —
    emoji do not, and a missing glyph is a box."""
    cx, cy = r.center().x(), r.center().y()
    s = min(r.width(), r.height()) / 2
    pen = QPen(col, 1.6)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    if kind == "gear":
        pts = []
        for i in range(32):
            a = math.radians(i * 11.25 - 11.25)
            rad = s * (0.88 if (i % 4) in (1, 2) else 0.62)
            pts.append(QPointF(cx + math.cos(a) * rad, cy + math.sin(a) * rad))
        p.drawPolygon(QPolygonF(pts))
        p.drawEllipse(QPointF(cx, cy), s * 0.26, s * 0.26)
    elif kind == "sliders":
        for i, k in enumerate((0.3, 0.7, 0.45)):
            y = cy - s * 0.55 + i * s * 0.55
            p.drawLine(QLineF(cx - s * 0.8, y, cx + s * 0.8, y))
            p.setBrush(QBrush(col))
            p.drawEllipse(QPointF(cx - s * 0.8 + k * s * 1.6, y), 2.4, 2.4)
            p.setBrush(Qt.BrushStyle.NoBrush)
    elif kind == "expand":
        a, b = s * 0.75, s * 0.32
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            x, y = cx + sx * a, cy + sy * a
            p.drawLine(QLineF(x, y, x - sx * b, y))
            p.drawLine(QLineF(x, y, x, y - sy * b))
    elif kind in ("mic", "mic_off"):
        path = QPainterPath()
        path.addRoundedRect(QRectF(cx - s * 0.28, cy - s * 0.85, s * 0.56, s * 1.05), s * 0.28, s * 0.28)
        p.drawPath(path)
        p.drawArc(QRectF(cx - s * 0.55, cy - s * 0.55, s * 1.1, s * 1.0), 200 * 16, 140 * 16)
        p.drawLine(QLineF(cx, cy + s * 0.45, cx, cy + s * 0.85))
        if kind == "mic_off":
            p.drawLine(QLineF(cx - s * 0.8, cy - s * 0.8, cx + s * 0.8, cy + s * 0.8))
    elif kind == "stop":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(col))
        p.drawRoundedRect(QRectF(cx - s * 0.48, cy - s * 0.48, s * 0.96, s * 0.96), 2.0, 2.0)
    elif kind == "send":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(col))
        p.drawPolygon(QPolygonF([QPointF(cx - s * 0.58, cy - s * 0.65), QPointF(cx + s * 0.72, cy),
                                 QPointF(cx - s * 0.58, cy + s * 0.65), QPointF(cx - s * 0.28, cy)]))
    elif kind == "plus":
        p.drawLine(QLineF(cx - s * 0.6, cy, cx + s * 0.6, cy))
        p.drawLine(QLineF(cx, cy - s * 0.6, cx, cy + s * 0.6))
    elif kind == "close":
        p.drawLine(QLineF(cx - s * 0.5, cy - s * 0.5, cx + s * 0.5, cy + s * 0.5))
        p.drawLine(QLineF(cx + s * 0.5, cy - s * 0.5, cx - s * 0.5, cy + s * 0.5))
    elif kind == "sound":
        p.drawPolygon(QPolygonF([QPointF(cx - s * 0.8, cy - s * 0.3), QPointF(cx - s * 0.4, cy - s * 0.3),
                                 QPointF(cx, cy - s * 0.7), QPointF(cx, cy + s * 0.7),
                                 QPointF(cx - s * 0.4, cy + s * 0.3), QPointF(cx - s * 0.8, cy + s * 0.3)]))
        p.drawArc(QRectF(cx - s * 0.3, cy - s * 0.5, s * 0.8, s * 1.0), -60 * 16, 120 * 16)


class IconButton(QPushButton):
    """Modern painted button: soft rounded squares / circles for icon buttons,
    full pill shapes for primary actions (MIC ACTIVE, INTERRUPT).

    setText/text are kept so code that labels a button keeps working; the
    words are painted, never drawn by Qt's own button style."""

    def __init__(self, kind: str, size: int = 32, text: str = "", colour: str | None = None,
                 parent=None):
        super().__init__(parent)
        self._kind, self._label, self._colour = kind, str(text or ""), colour
        self._compact = not text
        self._solid_bg: str | None = None
        self._text_col: str | None = None
        self._icon_col: str | None = None
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        if self._compact:
            self.setFixedSize(size, size)
        else:
            self.setFixedHeight(size)
            self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setStyleSheet("QPushButton { background: transparent; border: none; }")

    def set_look(self, kind: str | None = None, text: str | None = None,
                 colour: str | None = None, fill_bg: str | None = None,
                 text_col: str | None = None, icon_col: str | None = None) -> None:
        if kind is not None:
            self._kind = kind
        if text is not None:
            self._label = str(text)
        self._colour = colour
        self._solid_bg = fill_bg
        self._text_col = text_col
        self._icon_col = icon_col
        self.update()

    def setText(self, text) -> None:          # noqa: N802 - Qt naming
        self._label = str(text or "")
        self.update()

    def text(self) -> str:
        return self._label

    def enterEvent(self, e):
        super().enterEvent(e)
        self.update()

    def leaveEvent(self, e):
        super().leaveEvent(e)
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()
        hot = self.underMouse() or self.isChecked() or self.isDown()
        pressed = self.isDown()

        if self._compact:
            if self._kind == "send":
                # Circular send button inside the pill Command input
                bg = qcol(C.PRI_DIM) if pressed else (qcol(C.PRI) if hot else qcol(C.SEND_IDLE_BG))
                if not self.isEnabled():
                    bg = qcol(C.BAR_BG)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(bg)
                p.drawEllipse(QRectF(1.0, 1.0, W - 2.0, H - 2.0))
                paint_icon(p, self._kind, QRectF(W * 0.27, H * 0.27, W * 0.46, H * 0.46), QColor("#ffffff"))
            elif self._kind == "close":
                bg = qcol(C.SURFACE_HOVER if hot else C.SURFACE_SOFT)
                p.setBrush(bg)
                p.setPen(QPen(qcol(C.BORDER_B if hot else C.BORDER), 1.0))
                p.drawEllipse(QRectF(0.5, 0.5, W - 1.0, H - 1.0))
                paint_icon(p, self._kind, QRectF(W * 0.29, H * 0.29, W * 0.42, H * 0.42),
                           qcol(C.TEXT if hot else C.TEXT_DIM))
            else:
                # Header icon buttons (Settings, Controls, Fullscreen): soft rounded square
                bg = qcol(C.SURFACE_HOVER) if pressed else qcol(C.SURFACE_SOFT if hot else C.PANEL2)
                if self.isChecked():
                    bg = qcol(C.PRI_GHO)
                bd = qcol(C.PRI) if self.isChecked() else qcol(C.BORDER_B if hot else C.BORDER)
                ic = qcol(C.PRI) if self.isChecked() else qcol(C.TEXT if hot else C.ICON_FG)
                if not self.isEnabled():
                    ic = qcol(C.TEXT_DIM)
                p.setBrush(bg)
                p.setPen(QPen(bd, 1.0))
                p.drawRoundedRect(QRectF(0.5, 0.5, W - 1.0, H - 1.0), 10.0, 10.0)
                paint_icon(p, self._kind, QRectF(W * 0.26, H * 0.26, W * 0.48, H * 0.48), ic)
        else:
            # Full pill-shaped action buttons (MIC ACTIVE, INTERRUPT)
            rad = (H - 3.0) / 2.0
            pill = QRectF(1.0, 1.0, W - 2.0, H - 3.0)
            if self._solid_bg:
                base_bg = QColor(_pal(self._solid_bg) or self._solid_bg)
            else:
                base_bg = qcol(_pal(self._colour) or C.PRI)
            if not self.isEnabled():
                base_bg = qcol(C.BAR_BG)
            elif pressed:
                base_bg = base_bg.darker(114)
            elif hot:
                base_bg = base_bg.lighter(108)

            # Soft ambient pill shadow
            sh_col = QColor(base_bg)
            sh_col.setAlpha(48 if self.isEnabled() else 0)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(sh_col)
            p.drawRoundedRect(pill.adjusted(0.0, 2.0, 0.0, 2.5), rad, rad)

            p.setBrush(base_bg)
            p.drawRoundedRect(pill, rad, rad)

            txt_c = QColor(_pal(self._text_col) if self._text_col else "#ffffff")
            ico_c = QColor(_pal(self._icon_col) if self._icon_col else "#ffffff")
            if not self.isEnabled():
                txt_c = ico_c = qcol(C.TEXT_DIM)

            p.setFont(px_font(10.5, QFont.Weight.Bold, spacing=0.8))
            fm = p.fontMetrics()
            label = fm.elidedText(self._label, Qt.TextElideMode.ElideRight, max(10, W - 38))
            tw = fm.horizontalAdvance(label)
            gap = 7.0
            ico_sz = 14.0
            total = ico_sz + gap + tw
            sx = max(12.0, (W - total) / 2.0)
            paint_icon(p, self._kind, QRectF(sx, pill.center().y() - ico_sz / 2.0, ico_sz, ico_sz), ico_c)
            p.setPen(QPen(txt_c))
            p.drawText(QRectF(sx + ico_sz + gap, pill.top(), W - (sx + ico_sz + gap) - 8.0, pill.height()),
                       Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, label)
        p.end()


class ArcLogo(QWidget):
    """Official transparent EVARIS logo displayed in the header, floating HUD, and dialogs."""

    def __init__(self, parent=None, *, size: int = 38, badge: bool = False):
        super().__init__(parent)
        self._sz = max(16, int(size))
        self._badge = bool(badge)
        self._pm_cache: QPixmap | None = None
        self._pm_key: tuple[int, float, bool] | None = None
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setFixedSize(self._sz, self._sz)

    def _pixmap_for(self, dpr: float) -> QPixmap:
        key = (self._sz, round(float(dpr), 2), self._badge)
        if self._pm_cache is not None and self._pm_key == key:
            return self._pm_cache
        try:
            from core.branding import evaris_logo_pixmap
            pm = evaris_logo_pixmap(self._sz, dpr=dpr, badge=self._badge)
        except Exception:
            pm = QPixmap()
        self._pm_cache = pm
        self._pm_key = key
        return pm

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        w, h = float(self.width()), float(self.height())
        cx, cy = w * 0.5, h * 0.5
        dpr = max(1.0, float(self.devicePixelRatioF())) if hasattr(self, "devicePixelRatioF") else 1.0

        pm = self._pixmap_for(dpr)
        if not pm.isNull():
            draw_sz = max(12.0, min(w, h))
            target = QRectF(cx - draw_sz * 0.5, cy - draw_sz * 0.5, draw_sz, draw_sz)
            p.drawPixmap(target, pm, QRectF(0.0, 0.0, float(pm.width()), float(pm.height())))
        p.end()


class StateChip(QWidget):
    """Glowing coral-orange pill badge in the centre of the header."""

    _COLOURS = {"LISTENING": "PRI", "SPEAKING": "PRI_DIM", "THINKING": "ACC2",
                "PROCESSING": "ACC2", "MUTED": "MUTED_C"}

    def __init__(self, parent=None):
        super().__init__(parent)
        self._state = "INITIALISING"
        self.setFixedSize(214, 44)

    def set_state(self, state: str) -> None:
        state = str(state or "").upper()
        if state != self._state:
            self._state = state
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()
        col = qcol(getattr(C, self._COLOURS.get(self._state, "PRI")))
        pill = QRectF(8.0, 5.0, W - 16.0, H - 10.0)
        rad = pill.height() / 2.0

        # Soft glowing halo around the pill
        p.setPen(Qt.PenStyle.NoPen)
        for expand, alpha in ((5.0, 18), (3.0, 34), (1.5, 48)):
            gc = QColor(col)
            gc.setAlpha(alpha)
            p.setBrush(gc)
            p.drawRoundedRect(pill.adjusted(-expand, -expand * 0.7, expand, expand * 0.9),
                              rad + expand, rad + expand)

        # Solid vibrant pill body
        grad = QLinearGradient(pill.left(), pill.top(), pill.right(), pill.bottom())
        grad.setColorAt(0.0, col.lighter(106))
        grad.setColorAt(1.0, col)
        p.setBrush(QBrush(grad))
        p.drawRoundedRect(pill, rad, rad)

        # Center dot + label cleanly inside the pill
        p.setFont(px_font(11.5, QFont.Weight.Bold, spacing=1.8))
        fm = p.fontMetrics()
        label = fm.elidedText(self._state, Qt.TextElideMode.ElideRight, int(pill.width() - 48.0))
        tw = fm.horizontalAdvance(label)
        dot_gap = 12.0
        total_w = 7.2 + dot_gap + tw
        dot_x = pill.center().x() - total_w / 2.0 + 3.6
        dot_y = pill.center().y()
        dg = QRadialGradient(dot_x, dot_y, 8.5)
        dg.setColorAt(0.0, QColor(255, 255, 255, 230))
        dg.setColorAt(0.55, QColor(255, 255, 255, 90))
        dg.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.setBrush(QBrush(dg))
        p.drawEllipse(QPointF(dot_x, dot_y), 8.5, 8.5)
        p.setBrush(QColor("#ffffff"))
        p.drawEllipse(QPointF(dot_x, dot_y), 3.6, 3.6)

        p.setPen(QPen(QColor("#ffffff")))
        tx = dot_x + 3.6 + dot_gap
        p.drawText(QRectF(tx, pill.top(), max(10.0, pill.right() - tx - 8.0), pill.height()),
                   Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, label)
        p.end()


class HeaderBar(QWidget):
    """Clean light header bar with a subtle bottom hairline."""

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        W, H = self.width(), self.height()
        g = QLinearGradient(0, 0, 0, H)
        g.setColorAt(0.0, qcol(C.HEADER_TOP))
        g.setColorAt(1.0, qcol(C.BG))
        p.fillRect(self.rect(), QBrush(g))
        p.setPen(QPen(qcol(C.BORDER), 1.0))
        p.drawLine(QLineF(0, H - 0.5, W, H - 0.5))
        p.end()


class StatusStrip(QWidget):
    """Clean light footer bar with dark readable status items and shortcuts."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(28)
        self._items: list[tuple[str, str]] = []
        self._right = ""

    def set_items(self, items) -> None:
        items = [(str(a), str(b)) for a, b in items]
        if items != self._items:
            self._items = items
            self.update()

    def set_right(self, text: str) -> None:
        self._right = str(text or "")
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()
        p.fillRect(self.rect(), qcol(C.FOOTER_BG))
        p.setPen(QPen(qcol(C.BORDER), 1.0))
        p.drawLine(QLineF(0, 0.5, W, 0.5))
        p.setFont(px_font(9.5, QFont.Weight.DemiBold, spacing=0.6))
        fm = p.fontMetrics()
        right_w = fm.horizontalAdvance(self._right) + 18
        x = 16.0
        for label, colour in self._items:
            w = fm.horizontalAdvance(label)
            if x + w + 12 > W - right_w - 10:
                break
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(qcol(_pal(colour) or C.PRI)))
            p.drawEllipse(QPointF(x + 3.0, H / 2.0), 3.0, 3.0)
            p.setPen(QPen(qcol(C.TEXT)))
            p.drawText(QRectF(x + 11.0, 0, w + 4, H), Qt.AlignmentFlag.AlignVCenter, label)
            x += w + 32.0
        p.setPen(QPen(qcol(C.TEXT_DIM)))
        p.drawText(QRectF(0, 0, W - 16, H), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                   self._right)
        p.end()


def _pal(colour):
    """A palette name ("GREEN") or a hex value ("#00ff88") -> a hex value.
    Names are resolved at paint time, so they follow a live re-theme."""
    if isinstance(colour, str) and colour and not colour.startswith("#"):
        return getattr(C, colour, None)
    return colour


class CommandFrame(QWidget):
    """White pill-shaped frame the command input sits in; glows softly coral on focus."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(42)
        app = QApplication.instance()
        if app is not None:
            app.focusChanged.connect(self._on_focus)

    def _on_focus(self, *_a):
        try:
            self.update()
        except RuntimeError:        # the C++ object is already gone at shutdown
            pass

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()
        fw = QApplication.focusWidget()
        focus = fw is not None and self.isAncestorOf(fw)
        pill = QRectF(1.5, 1.5, W - 3.0, H - 4.0)
        rad = pill.height() / 2.0

        # Subtle soft drop shadow / focus halo
        dark = QColor(C.BG).lightnessF() < 0.5
        p.setPen(Qt.PenStyle.NoPen)
        if focus:
            p.setBrush(with_alpha(C.PRI, 0.22 if dark else 0.16))
            p.drawRoundedRect(pill.adjusted(-2.0, -1.5, 2.0, 2.0), rad + 2.0, rad + 2.0)
        else:
            p.setBrush(QColor(0, 0, 0, 38) if dark else QColor(15, 23, 42, 9))
            p.drawRoundedRect(pill.adjusted(0.0, 1.2, 0.0, 2.0), rad, rad)

        p.setBrush(qcol(C.PANEL2 if dark else C.PANEL))
        p.setPen(QPen(qcol(C.PRI) if focus else qcol(C.BORDER), 1.3 if focus else 1.0))
        p.drawRoundedRect(pill, rad, rad)
        p.end()


class RoutineRow(QWidget):
    """One routine in the ROUTINES list: the name, when it next happens, and an
    on/off switch at the right. The switch turns it on or off; anywhere else on
    the row shows the routine in the content panel."""

    clicked = pyqtSignal(str)
    toggled = pyqtSignal(str, bool)
    SWITCH_W = 30

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(40)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._routine: dict | None = None

    def set_routine(self, routine: dict | None) -> None:
        self._routine = routine
        self.update()

    def mousePressEvent(self, e):
        r = self._routine
        if not r or e.button() != Qt.MouseButton.LeftButton:
            return
        if e.position().x() >= self.width() - self.SWITCH_W - 6:
            self.toggled.emit(r["id"], not r.get("enabled"))
        else:
            self.clicked.emit(r["id"])

    def enterEvent(self, e):
        super().enterEvent(e)
        self.update()

    def leaveEvent(self, e):
        super().leaveEvent(e)
        self.update()

    def paintEvent(self, _):
        r = self._routine
        p = QPainter(self)
        if not p.isActive() or not r:
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()
        on = bool(r.get("enabled"))
        col = qcol(C.GREEN if on else C.TEXT_DIM)
        card = QRectF(0.5, 0.5, W - 1.0, H - 1.0)
        p.setBrush(qcol(C.ROW_HOVER if self.underMouse() else C.SURFACE_CARD))
        p.setPen(QPen(qcol(C.BORDER_B if self.underMouse() else C.ROW_BD), 1.0))
        p.drawRoundedRect(card, 10.0, 10.0)

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(col))
        p.drawEllipse(QPointF(11, 13), 2.8, 2.8)

        sx = W - self.SWITCH_W - 8
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(qcol(C.GREEN if on else C.BAR_BG))
        p.drawRoundedRect(QRectF(sx, 6.0, self.SWITCH_W, 14.0), 7.0, 7.0)
        p.setBrush(QColor("#ffffff"))
        p.drawEllipse(QRectF(sx + self.SWITCH_W - 12.0 if on else sx + 2.0, 8.0, 10.0, 10.0))

        p.setFont(px_font(10.5, QFont.Weight.DemiBold))
        p.setPen(QPen(qcol(C.TEXT if on else C.TEXT_DIM)))
        room = max(10, int(W - 22 - self.SWITCH_W - 14))
        p.drawText(QRectF(19, 3, room, 19), Qt.AlignmentFlag.AlignVCenter,
                   p.fontMetrics().elidedText(r.get("name") or "", Qt.TextElideMode.ElideRight, room))

        p.setFont(px_font(9.5))
        p.setPen(QPen(qcol(C.TEXT_DIM)))
        p.drawText(QRectF(19, 21, W - 26, 15), Qt.AlignmentFlag.AlignVCenter,
                   p.fontMetrics().elidedText(r.get("_when") or "", Qt.TextElideMode.ElideRight, int(W - 26)))
        p.end()


class TaskRow(QWidget):
    """One background task in the TASKS panel: soft rounded card with status pill badge."""

    clicked = pyqtSignal(str)
    _COLOURS = {"running": "PRI", "queued": "TEXT_DIM", "scheduled": "ACC2",
                "waiting_quota": "ACC", "done": "GREEN", "failed": "RED", "cancelled": "TEXT_DIM"}
    _PILLS = {
        "done":          ("OK_BG",   "OK_FG"),
        "failed":        ("ERR_BG",  "ERR_FG"),
        "waiting_quota": ("WAIT_BG", "WAIT_FG"),
        "running":       ("PRI_GHO", "PRI"),
        "scheduled":     ("WARN_BG", "WARN_FG"),
        "queued":        ("BAR_BG",  "TEXT_DIM"),
        "cancelled":     ("BAR_BG",  "TEXT_DIM"),
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(52)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._task: dict | None = None

    def set_task(self, task: dict | None) -> None:
        self._task = task
        self.update()

    def mousePressEvent(self, e):
        if self._task and e.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self._task["id"])

    def enterEvent(self, e):
        super().enterEvent(e)
        self.update()

    def leaveEvent(self, e):
        super().leaveEvent(e)
        self.update()

    def _state_text(self, t: dict) -> str:
        s = t["status"]
        used = t["used"]["seconds"] / 60
        if s == "running":
            return f"{used:.0f}/{t['budget']['minutes']}m"
        if s == "scheduled":
            return time.strftime("%H:%M", time.localtime(t.get("not_before") or 0))
        return {"waiting_quota": "WAIT", "queued": "QUEUED", "done": "DONE",
                "failed": "FAILED", "cancelled": "STOPPED"}.get(s, s.upper())

    def paintEvent(self, _):
        t = self._task
        p = QPainter(self)
        if not p.isActive() or not t:
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()
        st = t["status"]
        col = qcol(getattr(C, self._COLOURS.get(st, "PRI")))
        bg_key, fg_key = self._PILLS.get(st, ("SURFACE_SOFT", "TEXT_DIM"))
        pill_bg, pill_fg = _pal(bg_key), _pal(fg_key)

        card = QRectF(0.5, 0.5, W - 1.0, H - 1.0)
        p.setBrush(qcol(C.ROW_HOVER if self.underMouse() else C.SURFACE_CARD))
        p.setPen(QPen(qcol(C.BORDER_B if self.underMouse() else C.ROW_BD), 1.0))
        p.drawRoundedRect(card, 11.0, 11.0)

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(col))
        p.drawEllipse(QPointF(11.0, 15.0), 2.8, 2.8)

        # Smooth pill-shaped status badge
        p.setFont(px_font(8.5, QFont.Weight.Bold, spacing=0.4))
        state = self._state_text(t)
        pw = p.fontMetrics().horizontalAdvance(state) + 14.0
        ph = 17.0
        pill = QRectF(W - pw - 8.0, 6.5, pw, ph)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(pill_bg))
        p.drawRoundedRect(pill, ph / 2.0, ph / 2.0)
        p.setPen(QPen(QColor(pill_fg)))
        p.drawText(pill, Qt.AlignmentFlag.AlignCenter, state)

        p.setFont(px_font(10.5, QFont.Weight.DemiBold))
        p.setPen(QPen(qcol(C.TEXT)))
        room = max(10, int(W - 20 - pw - 14))
        p.drawText(QRectF(19, 5, room, 20), Qt.AlignmentFlag.AlignVCenter,
                   p.fontMetrics().elidedText(t.get("title") or "", Qt.TextElideMode.ElideRight, room))

        # Slim rounded progress bar
        budget = max(1.0, t["budget"]["minutes"] * 60.0)
        frac = 1.0 if st == "done" else min(1.0, t["used"]["seconds"] / budget)
        bar_w = max(8.0, W - 28.0)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(qcol(C.BAR_BG))
        p.drawRoundedRect(QRectF(19, 27, bar_w, 3.0), 1.5, 1.5)
        if frac > 0:
            p.setBrush(col)
            p.drawRoundedRect(QRectF(19, 27, bar_w * frac, 3.0), 1.5, 1.5)

        last = ""
        for ev in reversed(t.get("events") or []):
            if ev.get("kind") in ("progress", "tool", "note", "finding") or st in ("failed", "waiting_quota"):
                last = ev.get("text") or ""
                break
        p.setFont(px_font(9.5))
        p.setPen(QPen(qcol(C.TEXT_DIM)))
        p.drawText(QRectF(19, 32, W - 26, 16), Qt.AlignmentFlag.AlignVCenter,
                   p.fontMetrics().elidedText(last, Qt.TextElideMode.ElideRight, int(W - 26)))
        p.end()
