"""
Interactive 3D mesh viewer for EVARIS's central HUD viewport.

Uses an offscreen 4x MSAA OpenGL 3.3 FBO (via QOffscreenSurface + QOpenGLContext,
matching ``core/avatar.py``) painted into QPainter so Qt drawers and overlays
always stack cleanly on top of the 3D view. Falls back to a depth-sorted CPU
painter when OpenGL is unavailable (e.g. headless offscreen tests).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np
from PyQt6.QtCore import Qt, QRectF, QTimer
from PyQt6.QtGui import (
    QColor, QImage, QMouseEvent, QPainter, QPaintEvent, QPen, QPolygonF, QWheelEvent,
)
from PyQt6.QtWidgets import QWidget

from gui.style import hud_font
from gui.theme import C, qcol

try:
    from OpenGL import GL as gl
    from PyQt6.QtGui import QOffscreenSurface, QOpenGLContext, QSurfaceFormat
    from PyQt6.QtOpenGL import QOpenGLFramebufferObject, QOpenGLFramebufferObjectFormat
    _HAS_GL = True
except Exception:
    gl = None
    _HAS_GL = False


_VERT_SHADER = """
#version 330 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_norm;
layout(location = 2) in vec3 a_col;

uniform mat4 u_mvp;
uniform mat3 u_rot;

out vec3 v_norm;
out vec3 v_col;
out vec3 v_world;

void main() {
    vec3 wp = u_rot * a_pos;
    v_world = wp;
    v_norm = normalize(u_rot * a_norm);
    v_col = a_col;
    gl_Position = u_mvp * vec4(a_pos, 1.0);
}
"""

_FRAG_SHADER = """
#version 330 core
in vec3 v_norm;
in vec3 v_col;
in vec3 v_world;

uniform vec3 u_rim_col;

out vec4 fragColor;

void main() {
    vec3 n = normalize(v_norm);
    if (!gl_FrontFacing) {
        n = -n;
    }
    vec3 key_dir = normalize(vec3(0.55, 0.72, 0.85));
    vec3 fill_dir = normalize(vec3(-0.70, 0.25, 0.35));
    vec3 view_dir = normalize(vec3(0.0, 0.0, 1.0));

    float key = max(dot(n, key_dir), 0.0);
    float fill = max(dot(n, fill_dir), 0.0);
    vec3 half_v = normalize(key_dir + view_dir);
    float spec = pow(max(dot(n, half_v), 0.0), 36.0) * 0.16;
    float rim = pow(clamp(1.0 - max(dot(n, view_dir), 0.0), 0.0, 1.0), 2.8) * 0.22;

    vec3 base = clamp(v_col, 0.02, 1.0);
    vec3 lit = base * (0.28 + 0.68 * key + 0.28 * fill) + vec3(spec) + u_rim_col * rim;
    fragColor = vec4(clamp(lit, 0.0, 1.0), 1.0);
}
"""


def load_mesh_arrays(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load a `.glb` / `.obj` / `.ply` mesh normalized into unit radius at origin.

    Returns `(positions, normals, colors)` shaped `(N_tris*3, 3)` float32 arrays.
    """
    import trimesh

    loaded = trimesh.load(str(path), process=True)
    if isinstance(loaded, trimesh.Scene):
        mesh = loaded.dump(concatenate=True)
    else:
        mesh = loaded

    if mesh is None or not hasattr(mesh, "faces") or len(mesh.faces) == 0:
        raise ValueError(f"3D file contains no mesh geometry: {path}")

    verts = np.asarray(mesh.vertices, dtype=np.float32).copy()
    faces = np.asarray(mesh.faces, dtype=np.int64)

    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    center = (vmin + vmax) * 0.5
    verts -= center
    scale = float(np.linalg.norm(vmax - vmin)) * 0.5
    if scale > 1e-6:
        verts /= scale

    # Extract per-vertex RGB colors [0..1]
    vcol = None
    try:
        vis = mesh.visual
        if hasattr(vis, "vertex_colors") and vis.vertex_colors is not None and len(vis.vertex_colors) == len(verts):
            vcol = np.asarray(vis.vertex_colors[:, :3], dtype=np.float32) / 255.0
        elif hasattr(vis, "to_color"):
            c_vis = vis.to_color()
            if hasattr(c_vis, "vertex_colors") and len(c_vis.vertex_colors) == len(verts):
                vcol = np.asarray(c_vis.vertex_colors[:, :3], dtype=np.float32) / 255.0
    except Exception:
        vcol = None
    if vcol is None:
        vcol = np.full((len(verts), 3), 0.78, dtype=np.float32)

    vnorms = np.asarray(mesh.vertex_normals, dtype=np.float32)
    if vnorms.shape != verts.shape:
        vnorms = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (len(verts), 1))

    idx = faces.ravel()
    pos_tri = np.ascontiguousarray(verts[idx], dtype=np.float32)
    nrm_tri = np.ascontiguousarray(vnorms[idx], dtype=np.float32)
    col_tri = np.ascontiguousarray(vcol[idx], dtype=np.float32)
    return pos_tri, nrm_tri, col_tri


def _perspective(fovy_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fovy_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(aspect, 1e-4)
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def _orbit_matrices(yaw: float, pitch: float, zoom: float, aspect: float) -> tuple[np.ndarray, np.ndarray]:
    """Return `(mvp_4x4, rot_3x3)` for orbit angles (`radians`) and camera `zoom`."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float32)
    rot = rot_x @ rot_y

    view = np.eye(4, dtype=np.float32)
    view[:3, :3] = rot
    view[2, 3] = -float(zoom)
    proj = _perspective(40.0, aspect, 0.1, 20.0)
    mvp = proj @ view
    return np.ascontiguousarray(mvp, dtype=np.float32), np.ascontiguousarray(rot, dtype=np.float32)


class _MeshGLRenderer:
    """Offscreen 4x MSAA OpenGL renderer for triangle-soup meshes."""

    def __init__(self) -> None:
        self._ready = False
        self._failed = False
        self._ctx: Optional[QOpenGLContext] = None
        self._surf: Optional[QOffscreenSurface] = None
        self._msaa_fbo = None
        self._res_fbo = None
        self._fbo_sz = (0, 0)
        self._prog = 0
        self._vao = 0
        self._vbo = 0
        self._n_verts = 0

    @staticmethod
    def _compile(src: str, kind: int) -> int:
        sid = gl.glCreateShader(kind)
        gl.glShaderSource(sid, src)
        gl.glCompileShader(sid)
        if not gl.glGetShaderiv(sid, gl.GL_COMPILE_STATUS):
            raise RuntimeError(gl.glGetShaderInfoLog(sid))
        return sid

    def _ensure_init(self) -> bool:
        if self._ready:
            return True
        if self._failed or not _HAS_GL:
            return False
        try:
            fmt = QSurfaceFormat()
            fmt.setVersion(3, 3)
            fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
            surf = QOffscreenSurface()
            surf.setFormat(fmt)
            surf.create()
            ctx = QOpenGLContext()
            ctx.setFormat(fmt)
            if not (ctx.create() and ctx.makeCurrent(surf)):
                self._failed = True
                return False

            vs = self._compile(_VERT_SHADER, gl.GL_VERTEX_SHADER)
            fs = self._compile(_FRAG_SHADER, gl.GL_FRAGMENT_SHADER)
            prog = gl.glCreateProgram()
            gl.glAttachShader(prog, vs)
            gl.glAttachShader(prog, fs)
            gl.glLinkProgram(prog)
            gl.glDeleteShader(vs)
            gl.glDeleteShader(fs)
            if not gl.glGetProgramiv(prog, gl.GL_LINK_STATUS):
                raise RuntimeError(gl.glGetProgramInfoLog(prog))

            vao = gl.glGenVertexArrays(1)
            vbo = gl.glGenBuffers(1)
            gl.glBindVertexArray(vao)
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, vbo)
            stride = 9 * 4
            gl.glEnableVertexAttribArray(0)
            gl.glVertexAttribPointer(0, 3, gl.GL_FLOAT, gl.GL_FALSE, stride, gl.ctypes.c_void_p(0))
            gl.glEnableVertexAttribArray(1)
            gl.glVertexAttribPointer(1, 3, gl.GL_FLOAT, gl.GL_FALSE, stride, gl.ctypes.c_void_p(12))
            gl.glEnableVertexAttribArray(2)
            gl.glVertexAttribPointer(2, 3, gl.GL_FLOAT, gl.GL_FALSE, stride, gl.ctypes.c_void_p(24))
            gl.glBindVertexArray(0)

            ctx.doneCurrent()
            self._surf = surf
            self._ctx = ctx
            self._prog = prog
            self._vao = vao
            self._vbo = vbo
            self._ready = True
            return True
        except Exception:
            self._failed = True
            return False

    def set_mesh(self, pos: np.ndarray, nrm: np.ndarray, col: np.ndarray) -> None:
        if not self._ensure_init():
            return
        try:
            if not self._ctx.makeCurrent(self._surf):
                return
            inter = np.ascontiguousarray(np.hstack([pos, nrm, col]), dtype=np.float32)
            self._n_verts = len(pos)
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._vbo)
            gl.glBufferData(gl.GL_ARRAY_BUFFER, inter.nbytes, inter, gl.GL_STATIC_DRAW)
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)
            self._ctx.doneCurrent()
        except Exception:
            self._failed = True

    def render(self, w: int, h: int, yaw: float, pitch: float, zoom: float,
               rim: QColor) -> Optional[QImage]:
        if self._n_verts <= 0 or not self._ensure_init():
            return None
        try:
            if not self._ctx.makeCurrent(self._surf):
                return None
            if self._fbo_sz != (w, h) or self._msaa_fbo is None:
                msaa_fmt = QOpenGLFramebufferObjectFormat()
                msaa_fmt.setAttachment(QOpenGLFramebufferObject.Attachment.CombinedDepthStencil)
                msaa_fmt.setSamples(4)
                self._msaa_fbo = QOpenGLFramebufferObject(w, h, msaa_fmt)
                self._res_fbo = QOpenGLFramebufferObject(w, h)
                self._fbo_sz = (w, h)

            mvp, rot = _orbit_matrices(yaw, pitch, zoom, w / max(1.0, float(h)))

            self._msaa_fbo.bind()
            gl.glViewport(0, 0, w, h)
            gl.glClearColor(0.0, 0.0, 0.0, 0.0)
            gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
            gl.glEnable(gl.GL_DEPTH_TEST)
            gl.glDepthFunc(gl.GL_LESS)
            gl.glDisable(gl.GL_BLEND)
            gl.glDisable(gl.GL_CULL_FACE)

            gl.glUseProgram(self._prog)
            gl.glUniformMatrix4fv(gl.glGetUniformLocation(self._prog, "u_mvp"), 1, gl.GL_TRUE, mvp)
            gl.glUniformMatrix3fv(gl.glGetUniformLocation(self._prog, "u_rot"), 1, gl.GL_TRUE, rot)
            gl.glUniform3f(gl.glGetUniformLocation(self._prog, "u_rim_col"),
                           rim.redF(), rim.greenF(), rim.blueF())

            gl.glBindVertexArray(self._vao)
            gl.glDrawArrays(gl.GL_TRIANGLES, 0, self._n_verts)
            gl.glBindVertexArray(0)
            self._msaa_fbo.release()

            QOpenGLFramebufferObject.blitFramebuffer(self._res_fbo, self._msaa_fbo)
            qimg = self._res_fbo.toImage()
            self._ctx.doneCurrent()
            return qimg
        except Exception:
            self._failed = True
            return None

    def clear(self) -> None:
        self._n_verts = 0
        try:
            if self._ready and self._ctx is not None and self._surf is not None and self._ctx.makeCurrent(self._surf):
                if self._vbo:
                    gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._vbo)
                    gl.glBufferData(gl.GL_ARRAY_BUFFER, 0, None, gl.GL_STATIC_DRAW)
                    gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)
                self._ctx.doneCurrent()
        except Exception:
            pass
        self._msaa_fbo = None
        self._res_fbo = None
        self._fbo_sz = (0, 0)


class MeshPreviewCanvas(QWidget):
    """Interactive mouse-rotatable 3D model canvas embedded inside the HUD."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.OpenHandCursor)

        self._has_mesh = False
        self._pos: Optional[np.ndarray] = None
        self._nrm: Optional[np.ndarray] = None
        self._col: Optional[np.ndarray] = None
        self._gl = _MeshGLRenderer()

        self._yaw = 0.45
        self._pitch = 0.25
        self._zoom = 2.75
        self._spinning = True
        self._drag_pos = None

        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)

    def load_mesh(self, path: str | Path) -> int:
        """Load mesh from `path`, reset view, start turntable spin, return face count."""
        pos, nrm, col = load_mesh_arrays(path)
        n_tris = len(pos) // 3
        self._gl.set_mesh(pos, nrm, col)
        self._has_mesh = True
        if self._gl._ready:
            # Uploaded to GPU VBO; release full CPU arrays immediately.
            self._pos = None
            self._nrm = None
            self._col = None
        else:
            self._pos, self._nrm, self._col = pos, nrm, col
        self.reset_view()
        self.set_spinning(True)
        self.update()
        return n_tris

    def clear_mesh(self) -> None:
        self._timer.stop()
        self._has_mesh = False
        self._pos = None
        self._nrm = None
        self._col = None
        self._gl.clear()

    def set_spinning(self, enabled: bool) -> None:
        self._spinning = bool(enabled)
        if self._spinning and self._has_mesh:
            if not self._timer.isActive():
                self._timer.start()
        else:
            self._timer.stop()

    def is_spinning(self) -> bool:
        return self._spinning

    def reset_view(self) -> None:
        self._yaw = 0.45
        self._pitch = 0.22
        self._zoom = 2.75
        self.update()

    def _tick(self) -> None:
        if not self._has_mesh or not self.isVisible():
            self._timer.stop()
            return
        self._yaw = (self._yaw + 0.022) % (2.0 * math.pi)
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            self._timer.stop()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_pos is None:
            return
        delta = event.position() - self._drag_pos
        self._drag_pos = event.position()
        self._yaw += float(delta.x()) * 0.011
        self._pitch = max(-1.45, min(1.45, self._pitch + float(delta.y()) * 0.011))
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = None
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            if self._spinning and self._has_mesh:
                self._timer.start()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        self.reset_view()
        self.set_spinning(True)

    def wheelEvent(self, event: QWheelEvent) -> None:
        steps = event.angleDelta().y() / 120.0
        self._zoom = max(1.35, min(5.5, self._zoom * (0.90 ** steps)))
        self.update()

    def _paint_cpu_fallback(self, p: QPainter, w: int, h: int) -> None:
        """Lightweight depth-sorted CPU fallback when OpenGL is unavailable."""
        if self._pos is None or self._col is None:
            return
        n_tris = len(self._pos) // 3
        step = max(1, n_tris // 3500)
        pts = self._pos.reshape(-1, 3, 3)[::step]
        cols = self._col.reshape(-1, 3, 3)[::step].mean(axis=1)
        _, rot = _orbit_matrices(self._yaw, self._pitch, self._zoom, w / max(1.0, float(h)))
        rpts = pts @ rot.T
        depths = rpts[:, :, 2].mean(axis=1)
        order = np.argsort(depths)
        k = min(w, h) * 0.85 / self._zoom
        cx, cy = w * 0.5, h * 0.5
        p.setPen(Qt.PenStyle.NoPen)
        for ti in order:
            tri = rpts[ti]
            c = cols[ti]
            p.setBrush(QColor(int(c[0] * 255), int(c[1] * 255), int(c[2] * 255)))
            poly = QPolygonF()
            for vx, vy, _vz in tri:
                poly.append(QPointF_safe(cx + float(vx) * k, cy - float(vy) * k))
            p.drawPolygon(poly)

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), qcol(C.HUD_MID))
        w = max(16, self.width())
        h = max(16, self.height())

        if self._has_mesh:
            dpr = max(1.0, float(self.devicePixelRatioF()))
            qimg = self._gl.render(
                int(round(w * dpr)), int(round(h * dpr)),
                self._yaw, self._pitch, self._zoom, qcol(C.PRI),
            )
            if qimg is not None and not qimg.isNull():
                p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                p.drawImage(QRectF(0.0, 0.0, float(w), float(h)), qimg)
            else:
                self._paint_cpu_fallback(p, w, h)

            p.setFont(hud_font(8))
            p.setPen(QPen(qcol(C.TEXT_DIM)))
            p.drawText(
                QRectF(0, h - 22, w, 18),
                Qt.AlignmentFlag.AlignCenter,
                "DRAG TO ROTATE  ·  SCROLL TO ZOOM  ·  DOUBLE-CLICK TO RESET",
            )


def QPointF_safe(x: float, y: float):
    from PyQt6.QtCore import QPointF
    return QPointF(x, y)
