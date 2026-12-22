"""
Holographic AI head for the HUD centre — the thing that used to be a ring stack
with the assistant's name in the middle.

Design notes
------------
* **The face is real human geometry.** `core.avatar_mesh` builds the head around
  MediaPipe's canonical face model, so eyelids, nostrils, lips and cheekbones
  are measured anatomy rather than fitted curves. This renderer's whole job is
  to light it, pose it and animate it.
* **Software rendered, on purpose.** Everything is QPainter, so there is no
  OpenGL context, no shader compile, no GPU driver to disagree with us and no
  new pip dependency. It looks the same on a gaming rig, a 2013 laptop, a VM
  and a remote desktop session.
* **Lip-sync comes from the audio pipeline, not from the avatar.** `main.py`
  already computes a real RMS level off the PCM (`_pcm_level`) for both the mic
  and EVARIS's own output. The avatar just consumes that number, so there is no
  second audio path to fall out of sync. The mouth only tracks the level while
  EVARIS is *speaking* — during listening the same level drives the aura, so the
  head never lip-syncs to the user's voice.

The renderer is theme-agnostic: `paint()` takes its colours as arguments, which
is what lets the HueWheel accent picker retint the avatar for free.
"""

from __future__ import annotations

import math
from pathlib import Path
import random

import numpy as np
from PyQt6.QtCore import QLineF, QPointF, QRectF, Qt
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QImage,
    QLinearGradient,
    QOffscreenSurface,
    QOpenGLContext,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QRadialGradient,
    QSurfaceFormat,
)

try:
    from PyQt6.QtOpenGL import QOpenGLFramebufferObject, QOpenGLFramebufferObjectFormat
    import OpenGL.GL as gl
    _HAS_GL = True
except Exception:
    QOpenGLFramebufferObject = None
    QOpenGLFramebufferObjectFormat = None
    gl = None
    _HAS_GL = False

try:
    import cv2
except Exception:
    cv2 = None

from core.avatar_mesh import JAW_MAX, JAW_PIVOT, get_head_mesh

_VISION_CACHE: dict | None = None
_VISION_TRIED = False


def _get_vision_assets() -> dict | None:
    """Process-wide cache of the 6-view 4K textured 3D Vision bust & detail map."""
    global _VISION_CACHE, _VISION_TRIED
    if _VISION_TRIED:
        return _VISION_CACHE
    _VISION_TRIED = True
    here = Path(__file__).resolve().parent
    npz_p = here / "vision_bust.npz"
    tex_p = here / "vision_tex.png"
    det_p = here / "vision_detail.png"
    if not (npz_p.is_file() and tex_p.is_file()):
        return None
    try:
        from PIL import Image
        data = np.load(npz_p)
        tex = np.array(Image.open(tex_p).convert("RGBA"), dtype=np.uint8)
        detail = None
        if det_p.is_file():
            detail = np.array(Image.open(det_p).convert("RGB"), dtype=np.uint8)
        _VISION_CACHE = {
            "verts": np.ascontiguousarray(data["verts"], dtype=np.float32),
            "vnorms": np.ascontiguousarray(data["vnorms"], dtype=np.float32),
            "uvs": np.ascontiguousarray(data["uvs"], dtype=np.float32),
            "jaw": np.ascontiguousarray(data["jaw"], dtype=np.float32),
            "brow": np.ascontiguousarray(data["brow"], dtype=np.float32),
            "lips": np.ascontiguousarray(data["lips"], dtype=np.float32),
            "lip_centre": np.ascontiguousarray(data["lip_centre"], dtype=np.float32),
            "faces": np.ascontiguousarray(data["faces"], dtype=np.int32),
            "face_type": np.ascontiguousarray(data["face_type"], dtype=np.int32),
            "gem_pos": np.ascontiguousarray(data["gem_pos"], dtype=np.float32),
            "eye_l_pos": np.ascontiguousarray(data["eye_l_pos"], dtype=np.float32),
            "eye_r_pos": np.ascontiguousarray(data["eye_r_pos"], dtype=np.float32),
            "span": np.ascontiguousarray(data["span"], dtype=np.float32),
            "tex": np.ascontiguousarray(tex, dtype=np.uint8),
            "detail": np.ascontiguousarray(detail, dtype=np.uint8) if detail is not None else None,
            "tex_path": tex_p,
            "det_path": det_p,
        }
    except Exception:
        _VISION_CACHE = None
    return _VISION_CACHE


def _ensure_vision_textures(va: dict) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Lazily reload 4K texture arrays only if not currently held in CPU RAM."""
    tex = va.get("tex")
    det = va.get("detail")
    if tex is not None:
        return tex, det
    try:
        from PIL import Image
        tex_p = va.get("tex_path")
        det_p = va.get("det_path")
        if tex_p is not None and Path(tex_p).is_file():
            tex = np.ascontiguousarray(np.array(Image.open(tex_p).convert("RGBA"), dtype=np.uint8), dtype=np.uint8)
            va["tex"] = tex
        if det is None and det_p is not None and Path(det_p).is_file():
            det = np.ascontiguousarray(np.array(Image.open(det_p).convert("RGB"), dtype=np.uint8), dtype=np.uint8)
            va["detail"] = det
    except Exception:
        pass
    return va.get("tex"), va.get("detail")


_VERT_SHADER = """
#version 330 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_norm;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_rig;

uniform float u_brow;
uniform float u_wide;
uniform float u_mouth;
uniform vec3 u_lip_c;
uniform mat3 u_rot;

out vec2 v_uv;
out vec3 v_norm;
out vec3 v_pos;
out float v_ftype;

void main() {
    vec3 p = a_pos;
    float jw = a_rig.x;
    float bw = a_rig.y;
    float lw = a_rig.z;
    v_ftype = a_rig.w;

    p.y += bw * (u_brow * 0.06);
    if (abs(u_wide) > 0.01 && u_mouth > 0.0) {
        float kw = lw * (u_wide * u_mouth);
        p.x += kw * (p.x - u_lip_c.x) * 0.45;
        p.y += kw * (p.y - u_lip_c.y) * 0.25;
        p.z -= kw * 0.035;
    }
    if (u_mouth > 0.004) {
        float ang = jw * (u_mouth * 0.25);
        float ca = cos(ang);
        float sa = sin(ang);
        float dy = p.y - (-0.05);
        float dz = p.z - (-0.10);
        p.y = -0.05 + dy * ca - dz * sa;
        p.z = -0.10 + dy * sa + dz * ca;
    }

    vec3 vr = u_rot * p;
    v_norm = normalize(u_rot * a_norm);
    v_pos = vr;
    v_uv = a_uv;

    float w_clip = max(0.35, 5.2 - vr.z) / 5.2;
    gl_Position = vec4(
        vr.x / 1.05,
        (vr.y + 0.16 * w_clip) / 1.26,
        clamp(-vr.z / 3.0, -0.95, 0.95) * w_clip,
        w_clip
    );
}
"""

_FRAG_SHADER = """
#version 330 core
in vec2 v_uv;
in vec3 v_norm;
in vec3 v_pos;
in float v_ftype;

uniform sampler2D u_tex;
uniform sampler2D u_detail;
uniform int u_has_detail;
uniform float u_blink;
uniform float u_glow;
uniform float u_mouth;
uniform vec2 u_gaze;
uniform vec3 u_primary;

out vec4 fragColor;

void main() {
    if (v_ftype > 0.5 && v_ftype < 1.5) {
        float depth_ao = clamp((v_pos.z + 0.05) * 2.2, 0.35, 1.0);
        vec3 cav = vec3(0.095, 0.022, 0.042) * depth_ao;
        fragColor = vec4(cav, 1.0);
        return;
    }
    if (v_ftype >= 1.5) {
        float lip_sh = 0.72 + 0.28 * clamp(u_mouth, 0.0, 1.0);
        vec3 teeth = vec3(0.68, 0.56, 0.58) * lip_sh;
        fragColor = vec4(teeth, 1.0);
        return;
    }

    vec4 texel = texture(u_tex, v_uv);
    if (texel.a < 0.14) discard;
    float alpha = smoothstep(0.14, 0.48, texel.a);

    vec3 col = texel.rgb;
    vec3 n = normalize(v_norm);

    if (u_has_detail != 0) {
        vec3 det = texture(u_detail, v_uv).rgb;
        vec2 bump = (det.rg - 0.5) * 0.90;
        n = normalize(n + vec3(bump.x, -bump.y, 0.0));
        float spec_m = det.b;
        vec3 h_vec = normalize(vec3(-0.34, 0.42, 0.84));
        float sp = pow(max(dot(n, h_vec), 0.0), mix(18.0, 40.0, spec_m));
        col += vec3(1.0, 0.96, 0.94) * (sp * spec_m * 0.17);
    }

    // Subtle animated corneal highlight shift in 4K iris sockets
    vec2 el_c = vec2(0.44083, 0.34334);
    vec2 er_c = vec2(0.55917, 0.34334);
    for (int ei = 0; ei < 2; ++ei) {
        vec2 ec = (ei == 0) ? el_c : er_c;
        vec2 g_off = vec2(u_gaze.x * 0.0008, -u_gaze.y * 0.0007);
        vec2 d_iris = (v_uv - (ec + g_off)) * vec2(1.0, 0.5);
        float gd = dot(d_iris, d_iris);
        col += vec3(0.65, 0.88, 1.0) * (exp(-gd * 360000.0) * 0.10);

        // Smooth organic upper eyelid blink in UV coordinates
        if (u_blink > 0.02) {
            vec2 de = (v_uv - ec) / vec2(0.025, 0.018);
            float e_mask = clamp(1.0 - dot(de, de), 0.0, 1.0);
            float v_top = ec.y - 0.015;
            float v_bot = v_top + 0.034 * u_blink;
            if (e_mask > 0.04 && v_uv.y >= v_top - 0.002 && v_uv.y <= v_bot + 0.002) {
                float edge = smoothstep(v_bot + 0.002, v_bot - 0.001, v_uv.y);
                float shade = 0.78 + 0.22 * smoothstep(v_top, v_bot, v_uv.y);
                vec3 lid = vec3(0.49, 0.12, 0.20) * shade;
                float lash = smoothstep(0.0022, 0.0, abs(v_uv.y - v_bot)) * 0.68;
                lid = mix(lid, vec3(0.10, 0.02, 0.04), lash);
                col = mix(col, lid, edge * smoothstep(0.04, 0.30, e_mask));
            }
        }
    }

    // Living Mind Stone bloom when speaking
    vec2 dg = (v_uv - vec2(0.500, 0.140)) * vec2(1.0, 0.5);
    float g_bloom = exp(-dot(dg, dg) * 1400.0) * (0.06 + 0.22 * u_glow);
    col += vec3(1.0, 0.86, 0.38) * g_bloom;

    // Subtle HUD Fresnel rim lighting
    float rim = pow(clamp(1.0 - max(n.z, 0.0), 0.0, 1.0), 2.7) * (0.20 + 0.18 * u_glow);
    col = mix(col, u_primary, rim);

    fragColor = vec4(clamp(col, 0.0, 1.0) * alpha, alpha);
}
"""


class _VisionGLRenderer:
    """Hardware-accelerated OpenGL 3.3 MSAA 4K bust renderer via QOffscreenSurface."""

    def __init__(self, va: dict) -> None:
        self._ready = False
        self._failed = False
        self._ctx: QOpenGLContext | None = None
        self._surf: QOffscreenSurface | None = None
        self._msaa_fbo = None
        self._res_fbo = None
        self._fbo_sz = (0, 0)
        self._prog = 0
        self._vao = 0
        self._vbo = 0
        self._tex_id = 0
        self._det_id = 0
        self._n_verts = 0
        self._va = va
        self._ulocs: dict[str, int] = {}
        self._last_render_key = None
        self._last_render_img: QImage | None = None

    def _compile_shader(self, src: str, stype: int) -> int:
        sid = gl.glCreateShader(stype)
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

            vs = self._compile_shader(_VERT_SHADER, gl.GL_VERTEX_SHADER)
            fs = self._compile_shader(_FRAG_SHADER, gl.GL_FRAGMENT_SHADER)
            prog = gl.glCreateProgram()
            gl.glAttachShader(prog, vs)
            gl.glAttachShader(prog, fs)
            gl.glLinkProgram(prog)
            gl.glDeleteShader(vs)
            gl.glDeleteShader(fs)
            if not gl.glGetProgramiv(prog, gl.GL_LINK_STATUS):
                raise RuntimeError(gl.glGetProgramInfoLog(prog))

            va = self._va
            faces = va["faces"]
            idx = faces.ravel()
            pos = va["verts"][idx]
            nrm = va["vnorms"][idx]
            uv = va["uvs"][idx]
            rig = np.stack([
                va["jaw"][idx],
                va["brow"][idx],
                va["lips"][idx],
                np.repeat(va["face_type"].astype(np.float32), 3),
            ], axis=1)
            inter = np.ascontiguousarray(np.hstack([pos, nrm, uv, rig]), dtype=np.float32)
            self._n_verts = len(idx)

            vao = gl.glGenVertexArrays(1)
            vbo = gl.glGenBuffers(1)
            gl.glBindVertexArray(vao)
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, vbo)
            gl.glBufferData(gl.GL_ARRAY_BUFFER, inter.nbytes, inter, gl.GL_STATIC_DRAW)

            stride = 12 * 4
            gl.glEnableVertexAttribArray(0)
            gl.glVertexAttribPointer(0, 3, gl.GL_FLOAT, gl.GL_FALSE, stride, gl.ctypes.c_void_p(0))
            gl.glEnableVertexAttribArray(1)
            gl.glVertexAttribPointer(1, 3, gl.GL_FLOAT, gl.GL_FALSE, stride, gl.ctypes.c_void_p(12))
            gl.glEnableVertexAttribArray(2)
            gl.glVertexAttribPointer(2, 2, gl.GL_FLOAT, gl.GL_FALSE, stride, gl.ctypes.c_void_p(24))
            gl.glEnableVertexAttribArray(3)
            gl.glVertexAttribPointer(3, 4, gl.GL_FLOAT, gl.GL_FALSE, stride, gl.ctypes.c_void_p(32))
            gl.glBindVertexArray(0)

            tex, det = _ensure_vision_textures(va)
            if tex is None:
                self._failed = True
                return False

            tex_id = gl.glGenTextures(1)
            gl.glBindTexture(gl.GL_TEXTURE_2D, tex_id)
            gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, tex.shape[1], tex.shape[0], 0,
                            gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, tex)
            gl.glGenerateMipmap(gl.GL_TEXTURE_2D)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR_MIPMAP_LINEAR)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_REPEAT)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)
            try:
                gl.glTexParameterf(gl.GL_TEXTURE_2D, 0x84FE, 16.0)
            except Exception:
                pass

            det_id = 0
            if det is not None:
                det_id = gl.glGenTextures(1)
                gl.glBindTexture(gl.GL_TEXTURE_2D, det_id)
                gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGB8, det.shape[1], det.shape[0], 0,
                                gl.GL_RGB, gl.GL_UNSIGNED_BYTE, det)
                gl.glGenerateMipmap(gl.GL_TEXTURE_2D)
                gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR_MIPMAP_LINEAR)
                gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
                gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_REPEAT)
                gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)

            self._ulocs = {
                name: gl.glGetUniformLocation(prog, name)
                for name in (
                    "u_brow", "u_wide", "u_mouth", "u_blink", "u_glow",
                    "u_gaze", "u_lip_c", "u_primary", "u_rot", "u_tex",
                    "u_has_detail", "u_detail",
                )
            }
            ctx.doneCurrent()
            # Textures now reside inside OpenGL VRAM; drop the ~117 MB CPU copies
            # (CPU fallback reloads lazily from disk only if ever needed).
            va["tex"] = None
            va["detail"] = None
            self._surf = surf
            self._ctx = ctx
            self._prog = prog
            self._vao = vao
            self._vbo = vbo
            self._tex_id = tex_id
            self._det_id = det_id
            self._ready = True
            return True
        except Exception:
            self._failed = True
            return False

    def release(self) -> None:
        """Free OpenGL textures, VBO/VAO, and FBOs cleanly when leaving Vision mode."""
        try:
            if self._ctx is not None and self._surf is not None and self._ctx.makeCurrent(self._surf):
                for tid in (self._tex_id, self._det_id):
                    if tid:
                        try:
                            gl.glDeleteTextures(1, [tid])
                        except Exception:
                            pass
                if self._vbo:
                    try:
                        gl.glDeleteBuffers(1, [self._vbo])
                    except Exception:
                        pass
                if self._vao:
                    try:
                        gl.glDeleteVertexArrays(1, [self._vao])
                    except Exception:
                        pass
                if self._prog:
                    try:
                        gl.glDeleteProgram(self._prog)
                    except Exception:
                        pass
                self._ctx.doneCurrent()
        except Exception:
            pass
        self._tex_id = 0
        self._det_id = 0
        self._vbo = 0
        self._vao = 0
        self._prog = 0
        self._msaa_fbo = None
        self._res_fbo = None
        self._fbo_sz = (0, 0)
        self._ctx = None
        self._surf = None
        self._ulocs = {}
        self._last_render_key = None
        self._last_render_img = None
        self._ready = False

    def render(self, bw: int, bh: int, rot: np.ndarray, brow: float, wide: float,
               mouth: float, blink: float, glow: float, gaze: list[float],
               primary: QColor) -> QImage | None:
        if not self._ensure_init():
            return None
        rkey = (
            bw, bh,
            round(float(rot[0, 0]), 3), round(float(rot[0, 2]), 3), round(float(rot[1, 0]), 3), round(float(rot[1, 1]), 3),
            round(float(brow), 2), round(float(wide), 2), round(float(mouth), 3),
            round(float(blink), 2), round(float(glow), 2),
            round(float(gaze[0]), 2), round(float(gaze[1]), 2),
            primary.rgb(),
        )
        if self._last_render_key == rkey and self._last_render_img is not None:
            return self._last_render_img
        try:
            if not self._ctx.makeCurrent(self._surf):
                return None
            if self._fbo_sz != (bw, bh) or self._msaa_fbo is None:
                msaa_fmt = QOpenGLFramebufferObjectFormat()
                msaa_fmt.setAttachment(QOpenGLFramebufferObject.Attachment.CombinedDepthStencil)
                msaa_fmt.setSamples(4)
                self._msaa_fbo = QOpenGLFramebufferObject(bw, bh, msaa_fmt)
                self._res_fbo = QOpenGLFramebufferObject(bw, bh)
                self._fbo_sz = (bw, bh)
                self._last_render_key = None
                self._last_render_img = None

            self._msaa_fbo.bind()
            gl.glViewport(0, 0, bw, bh)
            gl.glClearColor(0.0, 0.0, 0.0, 0.0)
            gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
            gl.glEnable(gl.GL_DEPTH_TEST)
            gl.glDepthFunc(gl.GL_LESS)
            gl.glDisable(gl.GL_BLEND)
            gl.glDisable(gl.GL_CULL_FACE)

            ul = self._ulocs
            gl.glUseProgram(self._prog)
            gl.glUniform1f(ul["u_brow"], float(brow))
            gl.glUniform1f(ul["u_wide"], float(wide))
            gl.glUniform1f(ul["u_mouth"], float(mouth))
            gl.glUniform1f(ul["u_blink"], float(blink))
            gl.glUniform1f(ul["u_glow"], float(glow))
            gl.glUniform2f(ul["u_gaze"], float(gaze[0]), float(gaze[1]))
            lc = self._va["lip_centre"]
            gl.glUniform3f(ul["u_lip_c"], float(lc[0]), float(lc[1]), float(lc[2]))
            gl.glUniform3f(ul["u_primary"], primary.redF(), primary.greenF(), primary.blueF())
            gl.glUniformMatrix3fv(ul["u_rot"], 1, gl.GL_TRUE, rot)

            gl.glActiveTexture(gl.GL_TEXTURE0)
            gl.glBindTexture(gl.GL_TEXTURE_2D, self._tex_id)
            gl.glUniform1i(ul["u_tex"], 0)

            gl.glUniform1i(ul["u_has_detail"], 1 if self._det_id else 0)
            if self._det_id:
                gl.glActiveTexture(gl.GL_TEXTURE1)
                gl.glBindTexture(gl.GL_TEXTURE_2D, self._det_id)
                gl.glUniform1i(ul["u_detail"], 1)

            gl.glBindVertexArray(self._vao)
            gl.glDrawArrays(gl.GL_TRIANGLES, 0, self._n_verts)
            gl.glBindVertexArray(0)
            self._msaa_fbo.release()

            QOpenGLFramebufferObject.blitFramebuffer(self._res_fbo, self._msaa_fbo)
            qimg = self._res_fbo.toImage()
            self._ctx.doneCurrent()
            self._last_render_key = rkey
            self._last_render_img = qimg
            return qimg
        except Exception:
            self._failed = True
            return None

# Perspective camera distance in head-half-heights. Large enough that the nose
# does not balloon, small enough to keep a sense of depth.
_CAM_D = 4.6

# Wireframe opacity buckets, so the whole lattice draws in a handful of batched
# drawLines() calls instead of one call per line.
_BUCKETS = 4
_MIN_ALPHA = 0.05

# Resolution of the surface-shading colour ramp. Banding across a filled facet
# is far more visible than banding in line alpha, so this is fine-grained — and
# being a lookup it costs nothing per face.
_LUT_N = 192

# How far the brows travel at full lift, in head-half-heights. Derived, not
# tuned: the brow-to-eye gap is 0.198 and a real raise covers about a third of
# it, then the drawn landmarks only carry half the rig weight.
_BROW_LIFT = 0.14

# Mouth timing, as time constants in seconds rather than per-frame fractions.
# A fixed per-frame lerp silently changes speed with the frame rate: the HUD
# runs at 60 Hz here, throttles its paint to 30, and drops to 20 when idle, so
# the same constant meant three different mouths. These do not.
#
# Shutting is the fastest of the three, and it is measured rather than chosen.
# A short closure occupies a single 20 ms schedule frame, so the mouth has one
# step to reach it: at 20 ms the jaw got a third of the way and the closure
# vanished, at 12 ms it arrives, and going below that changes nothing because
# the analysis window is then the limit, not the smoothing. Halving it doubled
# the closures the mouth visibly makes across a test paragraph, 5 of 21 to 10,
# with no loss of opening on the vowels. Only the return to rest, once talking
# has actually stopped, is leisurely.
_TAU_OPEN = 0.022     # jaw dropping toward a vowel
_TAU_SHUT = 0.012     # lips closing on a consonant, mid-word
_TAU_REST = 0.055     # settling back to rest after speech ends
_TAU_SHAPE = 0.018    # viseme openness following the schedule

# Only the microphone path needs a level floor: it has one coarse RMS and no way
# to tell speech from room tone. EVARIS's own voice arrives as a per-20 ms
# schedule whose silences are already silent, so it needs no floor and must not
# have one — a floor there swallows the gaps between words.
_MIC_FLOOR = 0.14

# How far below this voice's own loud level counts as a closure: -20 dB, which
# is what a stop consonant actually drops to. Expressed as a ratio so it holds
# at any speaker volume.
_CLOSE_FRAC = 0.10


def _rate(dt: float, tau: float) -> float:
    """Per-frame lerp factor for an exponential approach with time constant
    `tau`. Frame-rate independent: the motion takes the same wall-clock time at
    20, 30 or 60 fps, and a long frame catches up instead of stalling."""
    return 1.0 - math.exp(-dt / tau)


def _c(col: QColor, a: float) -> QColor:
    """Copy of `col` at alpha `a` (0-255, clamped)."""
    q = QColor(col)
    q.setAlpha(int(max(0.0, min(255.0, a))))
    return q


def _blend(bg: QColor, col: QColor, a: float) -> QColor:
    """`col` at alpha `a` pre-mixed onto `bg`, returned fully **opaque**.

    Qt's raster engine has a fast path for opaque antialiased lines and a much
    slower blended path for everything else — measured at 1.0 ms versus 2.9 ms
    for the same 780 lines. The HUD paints a flat background behind the avatar,
    so mixing the alpha in by hand is visually equivalent and three times cheaper.
    """
    f = max(0.0, min(1.0, a / 255.0))
    return QColor(int(bg.red() + (col.red() - bg.red()) * f),
                  int(bg.green() + (col.green() - bg.green()) * f),
                  int(bg.blue() + (col.blue() - bg.blue()) * f))


class HoloAvatar:
    """Animated holographic head. One instance per HUD canvas.

    Lifecycle:
        av = HoloAvatar()
        av.step(dt, amp, speaking=..., muted=...)          # once per tick
        av.paint(painter, cx, cy, r, primary, accent, bg)  # once per frame
    """

    # Look: True paints a lit, solid head with a wireframe over it; False is a
    # see-through glass wireframe. `vision` renders EVARIS's crimson & metallic
    # synthetic head silhouette with cybernetic seams and the forehead Mind Stone.
    shaded = True
    vision = False

    def __init__(self, vision_mode: bool | None = None) -> None:
        if vision_mode is None:
            try:
                from memory.config_manager import get_assistant_model
                vision_mode = (get_assistant_model() == "vision")
            except Exception:
                vision_mode = self.vision
        self.vision = bool(vision_mode)

        mesh = get_head_mesh(subdivide=False)
        self._v0 = mesh["verts"]
        self._n0 = mesh["normals"]
        self._jaw = mesh["jaw"]
        self._brow_w = mesh["brow"]
        self._lips_w = mesh["lips"]
        self._lip_c = mesh["lip_centre"]
        self._fade = mesh["fade"]
        self._f = mesh["faces"]
        self._fgroup = mesh["face_group"]
        self._tri_mat = mesh["tri_mat"]
        self._fa, self._fb, self._fc = (self._f[:, i] for i in range(3))
        self._e0 = mesh["edges"][:, 0]
        self._e1 = mesh["edges"][:, 1]
        self._lm = mesh["landmarks"]

        # Smooth surface-snapped 3D Vision trim curves: each point is a (3-vertex
        # inverse-distance weighted) anchor on the mesh so it deforms seamlessly
        # with the brow, jaw, and head rotation without jagged triangle edges.
        self._vcurves: list[tuple[np.ndarray, np.ndarray, str]] = self._build_vision_curves()

        # Sample surface z for forehead Mind Stone & x for metallic ear pods
        fh_mask = (np.abs(self._v0[:, 0]) < 0.08) & (self._v0[:, 1] > 0.43) & (self._v0[:, 1] < 0.56) & (self._v0[:, 2] > 0.20)
        fh_z = float(self._v0[fh_mask, 2].max()) if fh_mask.any() else 0.54
        self._gem_pos0 = np.array([0.0, 0.50, fh_z + 0.015], dtype=np.float32)

        ear_mask = (np.abs(self._v0[:, 0]) > 0.45) & (self._v0[:, 1] > -0.18) & (self._v0[:, 1] < 0.08) & (self._v0[:, 2] > -0.25) & (self._v0[:, 2] < 0.02)
        ear_x = float(np.abs(self._v0[ear_mask, 0]).max()) if ear_mask.any() else 0.64
        self._ear_pos0 = np.array([
            [-ear_x + 0.045, -0.05, -0.11],
            [ear_x - 0.045, -0.05, -0.11],
        ], dtype=np.float32)

        # The inner-lip ring runs lower-lip left→right, then upper-lip back.
        # Splitting it lets the upper arc anchor a strip of teeth, which is what
        # keeps an open mouth from reading as a hole punched in the face.
        lips_in = mesh["landmarks"]["lips_in"]
        self._lip_up = np.concatenate([lips_in[10:], lips_in[:1]])

        # Crown (+1.0) down to the bottom of the neck / collarbone bust.
        self._hologram_span = float(mesh["span"][0] - mesh["span"][1])
        self._vision_assets = None
        self._vv = None
        self._gl_vision = None
        self.SPAN = self._hologram_span

        self._lut_cache: list = []
        self._lut_key = None
        self._vis_lut_cache: tuple[list, list] | None = None
        self._vis_lut_key = None

        n = self._v0.shape[0]
        self._v = np.empty((n, 3), dtype=np.float32)

        self._t = 0.0
        self._sway = 0.0           # integrated sway phase — see step()
        self._yaw = 0.0
        self._pitch = 0.0
        self._mouth = 0.0          # 0..1 smoothed jaw opening
        self._glow = 0.0           # 0..1 smoothed overall energy
        self._scan = -1.6          # vertical position of the energy sweep
        self._blink = 0.0          # 0 = open, 1 = shut
        self._blink_at = 3.0

        # ── expression ──────────────────────────────────────────────────────
        # Speech is not just a moving jaw. Brows ride the loudness envelope,
        # eyes widen with the brows, and the gaze flicks between fixation
        # points — those three are what make it read as talking rather than as
        # a puppet chewing.
        self._amp_slow = 0.0
        self._expr = 0.0
        self._expr_tgt = 0.0
        self._expr_at = 0.0
        self._brow = 0.0           # smoothed brow lift, -0.4 .. 1.2
        self._emph = 0.0           # syllable emphasis, drives the head nod
        self._gaze = [0.0, 0.0]
        self._gaze_tgt = [0.0, 0.0]
        self._gaze_at = 0.0

        # ── state expression ────────────────────────────────────────────────
        # The face is the fastest status indicator in the app: you read a gaze
        # before you read a word. Saccades orbit a bias that the assistant's
        # state moves — eyes off to the side while it thinks, back on you while
        # it listens, lids low while it sleeps.
        self._gaze_bias = [0.0, 0.0]
        self._bias_tgt = [0.0, 0.0]
        self._bias_at = 0.0
        self._lids = 1.0           # 1 = wide, 0 = shut; low while asleep
        self._brow_bias = 0.0      # concentration pulls the brows down
        self._glance = None        # (dx, dy, until_t) — a deliberate look
        self._speech_tone = "neutral"

        # ── viseme ──────────────────────────────────────────────────────────
        # Loudness alone only answers "how far open", which is why an RMS-driven
        # mouth flaps rather than speaks. These two carry the *shape*: how open
        # the jaw is for this sound, and whether the lips are spread (/i/) or
        # rounded (/u/). They come from a formant read of the audio actually
        # being played — see `_pcm_visemes` in main.py.
        self._v_open = 1.0
        self._v_wide = 0.0
        self._wide = 0.0           # smoothed lip spread, -1 round .. +1 spread
        self._v_peak = 0.18        # running estimate of this voice's loud level

        if self.vision:
            self.set_vision_mode(True)

    def set_vision_mode(self, enabled: bool) -> None:
        """Switch instantaneously between the original EVARIS hologram face and
        the 4K photorealistic Vision 3D face."""
        want = bool(enabled)
        self.vision = want
        if want:
            if self._vision_assets is None:
                self._vision_assets = _get_vision_assets()
            if self._vision_assets is not None:
                sp = self._vision_assets["span"]
                self.SPAN = float(sp[0] - sp[1])
                if self._vv is None:
                    self._vv = np.empty_like(self._vision_assets["verts"])
                if self._gl_vision is None and _HAS_GL:
                    self._gl_vision = _VisionGLRenderer(self._vision_assets)
                return
        if self._gl_vision is not None:
            self._gl_vision.release()
            self._gl_vision = None
        self._vv = None
        self.SPAN = self._hologram_span

    def set_speech_tone(self, tone: str) -> None:
        """Apply spoken response tone ('happy', 'sad', 'surprised', 'confused', 'annoyed', 'neutral')."""
        t = str(tone or "neutral").strip().lower()
        self._speech_tone = t if t in ("neutral", "happy", "sad", "surprised", "confused", "annoyed") else "neutral"

    # ── animation ───────────────────────────────────────────────────────────

    def _mouth_step(self, dt: float, amp: float, live: bool,
                    v_open: float | None, v_level: float | None) -> None:
        """One increment of the jaw. Called once per viseme frame while EVARIS
        speaks, once per rendered frame otherwise."""
        if v_open is None:
            shape = 1.0
        else:
            self._v_open += (v_open - self._v_open) * _rate(dt, _TAU_SHAPE)
            shape = self._v_open

        if v_level is None:
            gated = max(0.0, (amp - _MIC_FLOOR) / (1.0 - _MIC_FLOOR))
            drive = (gated ** 0.6) * (shape ** 0.75)
        else:
            # Speech RMS spends most of its time well below full scale, so the
            # raw value alone would only ever half-open the jaw. Normalise it
            # against a running estimate of this voice's own loud level rather
            # than a constant: it then reads the same whether the user has the
            # volume low or the model happens to be speaking softly.
            self._v_peak = max(v_level, self._v_peak - dt * 0.55)
            ref = max(0.18, self._v_peak)
            # The floor is a fraction of this voice's own loud level, not a
            # fixed number, so it means the same thing at any volume and in any
            # language. A stop consonant drops 20 dB or more below the vowels
            # around it, which is this ratio — so a real closure lands at
            # exactly zero rather than at some small positive value the curve
            # would otherwise lift back up. That lift is what kept the mouth
            # from ever quite shutting between words.
            q = (v_level - _CLOSE_FRAC * ref) / (ref * (1.0 - _CLOSE_FRAC))
            drive = max(0.0, min(1.0, q)) ** 0.85 * (shape ** 0.75)

        target = min(1.0, drive) if live else 0.0
        if target > self._mouth:
            tau = _TAU_OPEN
        elif live:
            tau = _TAU_SHUT      # mid-word: a consonant, and it must shut now
        else:
            tau = _TAU_REST      # speech is over; settle, don't snap
        self._mouth += (target - self._mouth) * _rate(dt, tau)
        if self._mouth < 0.002:
            self._mouth = 0.0

    def step(self, dt: float, amp: float, speaking: bool = False,
             muted: bool = False, state: str = "",
             v_open: float | None = None, v_wide: float = 0.0,
             v_level: float | None = None,
             v_seq: list | None = None, v_hop: float = 0.02) -> None:
        """Advance the animation.

        `amp` is the 0..1 display audio level. `v_open` / `v_wide` / `v_level`
        are the viseme schedule's shape and true level for this instant; passing
        None falls back to loudness-only articulation, which is what the
        microphone path uses. `v_seq` is every schedule frame the last rendered
        frame spanned, so no closure is lost when the paint rate drops.
        """
        dt = max(0.001, min(0.10, float(dt)))
        self._t += dt
        t = self._t
        amp = max(0.0, min(1.0, float(amp)))
        live = speaking and not muted

        # Idle sway. The phase is *integrated* rather than taken as
        # sin(t * rate * speed): multiplying absolute time by a speed that
        # changes when EVARIS starts or stops talking jumps the phase by
        # t * rate * delta, which after a minute of uptime is several radians
        # and visibly teleports the head the instant a sentence ends.
        speed = (1.0 if not muted else 0.55) * (1.25 if live else 1.0)
        self._sway += dt * speed
        s = self._sway
        self._yaw = 0.26 * math.sin(s * 0.31) + 0.09 * math.sin(s * 0.73 + 1.3)
        self._pitch = (0.060 * math.sin(s * 0.23 + 0.7)
                       + 0.024 * math.sin(s * 0.61))

        # Mouth. Which level is driving it matters more than any rate here.
        #
        # `v_level` is this 20 ms frame's own RMS, taken from the very audio
        # about to be heard, so its silences are real silences. `amp` is the
        # waveform display's level, and that one is a *peak hold*: it keeps the
        # loudest value it has seen and decays gently, on purpose, so the bars
        # do not stutter between audio chunks. Driving a mouth from a peak hold
        # is why the gaps between words never closed — the hold spans exactly
        # the consonant it was supposed to reveal. So the schedule drives the
        # jaw whenever there is one, and `amp` is left to the microphone path,
        # which has nothing better.
        # Advance the mouth once per *schedule* frame rather than once per
        # rendered frame. A bilabial closure lasts around 40 ms — two frames of
        # a 50 Hz schedule — and the HUD throttles its paint to 30 fps and to 20
        # when idle. Point-sampling at 20 fps steps 50 ms at a time, so a whole
        # closure can fall between two samples and simply never be seen; that is
        # information loss no smoothing constant can recover. Sub-stepping costs
        # a few float operations per frame and makes the mouth identical at 20,
        # 30 and 60 fps.
        # An empty list is meaningful and is not the same as None: it says a
        # schedule is playing but this tick landed inside a frame already
        # spoken. The mouth's clock is the schedule's, so the right thing then
        # is to do nothing. Re-stepping the same frame — which is what a
        # truthiness test here would do — advances the jaw twice for one 20 ms
        # of audio, and at 60 fps that alone made the mouth behave differently
        # than at 20.
        if v_seq is not None:
            for lv, op, _wd in v_seq:
                self._mouth_step(v_hop, amp, live, op, lv)
        else:
            self._mouth_step(dt, amp, live, v_open, v_level)

        # Syllable emphasis. Applied unconditionally: `_emph` decays to zero on
        # its own once the mouth closes, whereas gating it on `live` deleted the
        # whole offset in a single frame and snapped the head at sentence end.
        self._emph += (self._mouth - self._emph) * _rate(
            dt, 0.055 if self._mouth > self._emph else 0.32)
        self._pitch -= self._emph * 0.028
        self._yaw += 0.018 * math.sin(t * 1.7) * self._emph
        tone = self._speech_tone
        if tone == "confused":
            self._yaw += 0.075
            self._pitch += 0.035
        elif tone == "sad":
            self._pitch -= 0.045
        elif tone == "surprised":
            self._pitch += 0.040

        # Loudness envelope, deliberately lazier than the mouth: brows track the
        # shape of a phrase, not individual syllables.
        env = amp if live else 0.0
        self._amp_slow += (env - self._amp_slow) * _rate(
            dt, 0.16 if env > self._amp_slow else 0.36)

        if live:
            if t >= self._expr_at:
                self._expr_tgt = random.uniform(-0.35, 1.0)
                self._expr_at = t + 1.1 + 2.0 * random.random()
        else:
            self._expr_tgt = 0.0
            self._expr_at = t + 0.8
        self._expr += (self._expr_tgt - self._expr) * 0.075

        brow_t = 0.55 * self._amp_slow + 0.60 * self._expr + self._brow_bias
        self._brow += (max(-0.4, min(1.2, brow_t)) - self._brow) * 0.20

        # ── what the state does to the face ─────────────────────────────────
        st = (state or "").upper()
        thinking = st in ("THINKING", "PROCESSING")
        asleep = st in ("SLEEPING", "STANDBY", "OFFLINE")

        if thinking:
            # People look away to think, and hold it. The direction re-rolls
            # slowly so it reads as thought rather than as scanning.
            if t >= self._bias_at:
                self._bias_tgt = [random.choice((-1.0, 1.0)) * random.uniform(0.45, 0.8),
                                  random.uniform(0.25, 0.55)]
                self._bias_at = t + 1.4 + 1.6 * random.random()
            brow_bias, lid_tgt = -0.28, 0.94
        elif asleep:
            self._bias_tgt = [0.0, -0.25]
            brow_bias, lid_tgt = -0.05, 0.22
        else:
            # LISTENING / idle / speaking: eyes come back to the user.
            self._bias_tgt = [0.0, 0.0]
            self._bias_at = 0.0
            brow_bias = 0.10 if st == "LISTENING" else 0.0
            lid_tgt = 1.0

        # Apply spoken response tone onto brows & eyelids
        if tone == "happy":
            brow_bias += 0.24
            lid_tgt = min(1.12, lid_tgt + 0.05)
        elif tone == "surprised":
            brow_bias += 0.58
            lid_tgt = min(1.18, lid_tgt + 0.12)
        elif tone == "confused":
            brow_bias += 0.34
        elif tone == "sad":
            brow_bias -= 0.22
            lid_tgt = min(lid_tgt, 0.80)
        elif tone == "annoyed":
            brow_bias -= 0.42
            lid_tgt = min(lid_tgt, 0.88)

        for i in (0, 1):
            self._gaze_bias[i] += (self._bias_tgt[i] - self._gaze_bias[i]) * 0.06
        self._lids += (lid_tgt - self._lids) * 0.08
        self._brow_bias += (brow_bias - self._brow_bias) * 0.06

        # Gaze: saccades are near-instant jumps between fixations, and they get
        # more frequent when there is something to say. While thinking they slow
        # right down — a darting eye reads as nervous, not thoughtful.
        if t >= self._gaze_at:
            reach = 0.9 if live else (0.35 if thinking else 0.55)
            self._gaze_tgt = [random.uniform(-1.0, 1.0) * reach,
                              random.uniform(-1.0, 1.0) * reach * 0.55]
            if live:
                self._gaze_at = t + 0.55 + 1.7 * random.random()
            elif thinking:
                self._gaze_at = t + 1.8 + 2.4 * random.random()
            else:
                self._gaze_at = t + 1.3 + 2.8 * random.random()

        # A deliberate glance (something appeared on screen) overrides the
        # wandering for a moment, then hands control back.
        if self._glance is not None:
            gx, gy, until = self._glance
            if t < until:
                self._gaze_tgt = [gx, gy]
            else:
                self._glance = None

        for i, b in enumerate(self._gaze_bias):
            tgt = max(-1.0, min(1.0, self._gaze_tgt[i] + b))
            self._gaze[i] += (tgt - self._gaze[i]) * 0.30

        # Lips lead the jaw slightly in real speech, so they track a touch
        # faster; they also relax to neutral the moment the voice stops.
        wide_t = v_wide if (live and v_open is not None) else 0.0
        self._wide += (max(-1.0, min(1.0, wide_t)) - self._wide) * _rate(dt, 0.030)

        self._glow += ((0.0 if muted else amp) - self._glow) * (
            0.35 if (0.0 if muted else amp) > self._glow else 0.10)

        self._scan += dt * (0.55 + 1.5 * self._glow)
        if self._scan > 1.35:
            self._scan = -1.75

        if self._blink > 0.0:
            self._blink = max(0.0, self._blink - dt * 8.5)
        elif t >= self._blink_at:
            # Concentration suppresses blinking; a sleeping face has no need of
            # it at all, since the lids are already down.
            if asleep:
                self._blink_at = t + 6.0
            else:
                self._blink = 1.0
                gap = 5.5 if thinking else 3.4
                self._blink_at = t + gap + 3.1 * random.random()

    def glance(self, dx: float, dy: float, hold: float = 1.1) -> None:
        """Look deliberately somewhere for `hold` seconds, then wander again.

        Used when something appears on screen: a face that looks at what just
        showed up tells the user it landed, without a word being spoken.
        """
        self._glance = (max(-1.0, min(1.0, float(dx))),
                        max(-1.0, min(1.0, float(dy))),
                        self._t + max(0.1, float(hold)))

    # ── posing ──────────────────────────────────────────────────────────────

    def _pose(self):
        """Jaw drop, brow lift and head rotation, applied to the real geometry."""
        v = self._v
        np.copyto(v, self._v0)

        if self._brow > 0.004 or self._brow < -0.004:
            # The brow-to-eye gap is 0.198 head-half-heights and a real raise
            # moves a third of it. The old 0.045 — halved again by the landmark
            # weights, which average 0.5 — worked out to six pixels on a 250 px
            # head, which is to say invisible.
            v[:, 1] += self._brow_w * (self._brow * _BROW_LIFT)

        if abs(self._wide) > 0.01 and self._mouth > 0.0:
            # Spread pulls the corners out and flattens the lips back; rounding
            # draws them in and pushes them forward into a purse.
            k = self._lips_w * (self._wide * self._mouth)
            v[:, 0] += k * (v[:, 0] - self._lip_c[0]) * 0.55
            v[:, 1] += k * (v[:, 1] - self._lip_c[1]) * 0.30
            v[:, 2] -= k * 0.055

        if self._mouth > 0.004:
            px, py, pz = JAW_PIVOT
            ang = self._jaw * (self._mouth * JAW_MAX)
            ca, sa = np.cos(ang), np.sin(ang)
            dy = v[:, 1] - py
            dz = v[:, 2] - pz
            v[:, 1] = py + dy * ca - dz * sa
            v[:, 2] = pz + dy * sa + dz * ca

        cy, sy = math.cos(self._yaw), math.sin(self._yaw)
        cp, sp = math.cos(self._pitch), math.sin(self._pitch)
        m = np.array([
            [cy, 0.0, sy],
            [sp * sy, cp, -sp * cy],
            [-cp * sy, sp, cp * cy],
        ], dtype=np.float32)

        self._rot_m = m
        return v @ m.T, self._n0 @ m.T

    def _snap_curve_xy(self, pts_xy: list[tuple[float, float]],
                       z_min: float = -0.22,
                       neck_only: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Bind smooth 2D silhouette curves onto the nearest 3D mesh vertices."""
        mask = self._v0[:, 2] > z_min
        if neck_only:
            mask &= self._v0[:, 1] < -0.78
        else:
            mask &= self._v0[:, 1] > -1.06
        cand = np.flatnonzero(mask)
        if cand.size < 3:
            cand = np.arange(len(self._v0))
        cxy = self._v0[cand, :2]
        v_idx = np.empty((len(pts_xy), 3), dtype=np.int32)
        v_w = np.empty((len(pts_xy), 3), dtype=np.float32)
        for pi, (px, py) in enumerate(pts_xy):
            d2 = (cxy[:, 0] - px) ** 2 + (cxy[:, 1] - py) ** 2
            top3 = np.argpartition(d2, 3)[:3]
            w = 1.0 / (np.sqrt(d2[top3]) + 0.02)
            w /= w.sum()
            v_idx[pi] = cand[top3]
            v_w[pi] = w
        return v_idx, v_w

    def _build_vision_curves(self) -> list[tuple[np.ndarray, np.ndarray, str]]:
        """Generate smooth gold armor seams & subtle cybernetic face lines."""
        curves: list[tuple[np.ndarray, np.ndarray, str]] = []

        # 1. Cowl hairline arching smoothly above Mind Stone across temples
        xs_cowl = np.linspace(-0.52, 0.52, 33)
        cowl_xy = [
            (float(x), float(0.68 - 0.44 * (x ** 2) + 0.03 * math.exp(-((abs(x) / 0.14) ** 2))))
            for x in xs_cowl
        ]
        curves.append((*self._snap_curve_xy(cowl_xy, z_min=-0.20), "gold"))

        # 2. Left & right swept cheek/temple armor borders
        ys_side = np.linspace(0.55, -0.76, 20)
        for sgn in (-1.0, 1.0):
            side_xy = [(float(sgn * (0.49 + 0.10 * y)), float(y)) for y in ys_side]
            side_xy += [(float(sgn * 0.36), -0.82), (float(sgn * 0.25), -0.86)]
            curves.append((*self._snap_curve_xy(side_xy, z_min=-0.26), "gold"))

        # 3. Delicate horizontal temple/forehead circuit lines beside Mind Stone
        for sgn in (-1.0, 1.0):
            fh_xy = [
                (float(sgn * 0.09), 0.50),
                (float(sgn * 0.24), 0.49),
                (float(sgn * 0.40), 0.44),
                (float(sgn * 0.48), 0.36),
            ]
            curves.append((*self._snap_curve_xy(fh_xy, z_min=0.05), "subtle"))

        # 4. Subtle cheekbone panel grooves
        for sgn in (-1.0, 1.0):
            ck_xy = [
                (float(sgn * 0.46), 0.06),
                (float(sgn * 0.39), -0.14),
                (float(sgn * 0.34), -0.44),
                (float(sgn * 0.24), -0.68),
            ]
            curves.append((*self._snap_curve_xy(ck_xy, z_min=-0.05), "subtle"))

        # 5. Clean slate chin center tab rim
        chin_xy = [
            (-0.125, -0.86),
            (-0.120, -0.94),
            (-0.105, -1.01),
            (0.0, -1.025),
            (0.105, -1.01),
            (0.120, -0.94),
            (0.125, -0.86),
            (0.0, -0.845),
            (-0.125, -0.86),
        ]
        curves.append((*self._snap_curve_xy(chin_xy, z_min=0.18), "gold"))

        # 6. Neck V-collar gold seam
        xs_neck = np.linspace(-0.42, 0.42, 21)
        neck_xy = [(float(x), float(-1.14 + 0.22 * abs(x))) for x in xs_neck]
        curves.append((*self._snap_curve_xy(neck_xy, z_min=-0.12, neck_only=True), "gold"))

        return curves

    # ── rendering ───────────────────────────────────────────────────────────

    @staticmethod
    def _ramp_color(stops: list[tuple[float, tuple[int, int, int]]], t: float) -> QColor:
        t = max(0.0, min(1.0, t))
        for i in range(len(stops) - 1):
            t0, c0 = stops[i]
            t1, c1 = stops[i + 1]
            if t <= t1:
                u = (t - t0) / max(1e-6, t1 - t0)
                return QColor(
                    int(c0[0] + (c1[0] - c0[0]) * u),
                    int(c0[1] + (c1[1] - c0[1]) * u),
                    int(c0[2] + (c1[2] - c0[2]) * u),
                )
        r, g, b = stops[-1][1]
        return QColor(r, g, b)

    def _vision_luts(self, bg: QColor, primary: QColor) -> tuple[list[QBrush], list[QBrush]]:
        """Cached paired LUTs for Vision's crimson synthetic skin and metallic slate armor."""
        key = (bg.rgb(), primary.rgb())
        if self._vis_lut_key != key:
            skin_stops = [
                (0.00, (34, 8, 16)),
                (0.26, (72, 18, 32)),
                (0.54, (124, 34, 54)),
                (0.80, (172, 58, 82)),
                (1.00, (228, 126, 146)),
            ]
            slate_stops = [
                (0.00, (18, 25, 27)),
                (0.28, (38, 52, 53)),
                (0.56, (64, 85, 86)),
                (0.82, (98, 122, 123)),
                (1.00, (164, 198, 204)),
            ]
            skin_lut = []
            slate_lut = []
            for i in range(_LUT_N):
                t = (i + 0.5) / _LUT_N
                sc = self._ramp_color(skin_stops, t)
                mc = self._ramp_color(slate_stops, t)
                # Blend only near 0 so lowest neck fade dissolves cleanly into HUD bg
                if i < 16:
                    fade_a = (i + 1) / 16.0
                    sc = _blend(bg, sc, 255.0 * fade_a)
                    mc = _blend(bg, mc, 255.0 * fade_a)
                skin_lut.append(QBrush(sc))
                slate_lut.append(QBrush(mc))
            self._vis_lut_cache = (skin_lut, slate_lut)
            self._vis_lut_key = key
        return self._vis_lut_cache

    def _lut(self, bg: QColor, primary: QColor):
        """Cached ramp of opaque surface brushes matching both Bright (porcelain-silver)
        and Dark (matte graphite-slate) themes with subtle coral rim warmth."""
        key = (bg.rgb(), primary.rgb())
        if self._lut_key != key:
            if bg.lightnessF() > 0.5:
                stops = [
                    (0.00, (176, 184, 198)),
                    (0.32, (206, 212, 224)),
                    (0.65, (232, 236, 243)),
                    (0.88, (247, 246, 248)),
                    (1.00, (255, 250, 248)),
                ]
            else:
                stops = [
                    (0.00, (24, 28, 36)),
                    (0.32, (42, 48, 60)),
                    (0.65, (68, 76, 92)),
                    (0.88, (108, 116, 134)),
                    (1.00, (158, 166, 184)),
                ]
            lut = []
            for i in range(_LUT_N):
                t = (i + 0.5) / _LUT_N
                sc = self._ramp_color(stops, t)
                if t > 0.72:
                    k = (t - 0.72) / 0.28 * (0.14 if bg.lightnessF() > 0.5 else 0.20)
                    sc = QColor(
                        int(sc.red() + (primary.red() - sc.red()) * k),
                        int(sc.green() + (primary.green() - sc.green()) * k),
                        int(sc.blue() + (primary.blue() - sc.blue()) * k),
                    )
                lut.append(QBrush(sc))
            self._lut_cache = lut
            self._lut_key = key
        return self._lut_cache

    def paint(self, p: QPainter, cx: float, cy: float, r: float,
              primary: QColor, accent: QColor, bg: QColor | None = None) -> None:
        """Draw the avatar with its head centre at (cx, cy).

        `r` is the head's half-height in pixels — the caller owns the layout, so
        the HUD can fit the head to whatever room the status line leaves it.
        """
        if bg is None:
            bg = QColor(0, 0, 0)
        amp = self._glow

        # ── aura ────────────────────────────────────────────────────────────
        ar = r * 1.95
        grad = QRadialGradient(cx, cy, ar)
        if self.vision:
            rim_col = _blend(QColor(150, 42, 68), primary, 110)
            grad.setColorAt(0.00, _c(rim_col, 24 + 50 * amp))
            grad.setColorAt(0.40, _c(primary, 14 + 30 * amp))
            grad.setColorAt(1.00, _c(primary, 0))
        else:
            grad.setColorAt(0.00, _c(primary, 34 + 66 * amp))
            grad.setColorAt(0.38, _c(primary, 20 + 40 * amp))
            grad.setColorAt(1.00, _c(primary, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(grad))
        p.drawEllipse(QRectF(cx - ar, cy - ar, ar * 2, ar * 2))

        if self.vision and self._vision_assets is not None:
            self._paint_vision_textured(p, cx, cy, r, primary, accent, amp)
            return

        verts, norms = self._pose()
        # ── project ─────────────────────────────────────────────────────────
        w = _CAM_D - verts[:, 2]
        np.maximum(w, 0.35, out=w)
        k = (_CAM_D / w) * r
        xs = cx + verts[:, 0] * k
        ys = cy - verts[:, 1] * k

        # Forward seam curves need 3D positions & normals to project smoothly
        self._verts_last = verts
        self._paint_ears_r = (cx, cy, r)
        if self.vision and self.shaded:
            self._paint_ears(p, cx, cy, r, far_only=True, amp=amp)
            self._paint_surface(p, xs, ys, norms, verts, primary, bg, amp)
            self._paint_ears(p, cx, cy, r, far_only=False, amp=amp)
            self._paint_vision_seams(p, cx, cy, r, norms, verts, amp)
            self._paint_gem(p, cx, cy, r, amp)
            self._paint_features(p, xs, ys, norms, r, primary, accent, bg, amp)
        else:
            if self.shaded:
                self._paint_surface(p, xs, ys, norms, verts, primary, bg, amp)
            self._paint_wire(p, xs, ys, norms, verts, primary, bg, amp)
            self._paint_features(p, xs, ys, norms, r, primary, accent, bg, amp)

    def _paint_vision_textured(self, p: QPainter, cx: float, cy: float, r: float,
                               primary: QColor, accent: QColor, amp: float) -> None:
        """Render the 4K 6-view textured 3D Vision bust using GPU OpenGL MSAA (with CPU fallback)."""
        va = self._vision_assets
        cy_r, sy_r = math.cos(self._yaw), math.sin(self._yaw)
        cp_r, sp_r = math.cos(self._pitch), math.sin(self._pitch)
        rot = np.array([
            [cy_r, 0.0, sy_r],
            [sp_r * sy_r, cp_r, -sp_r * cy_r],
            [-cp_r * sy_r, sp_r, cp_r * cy_r],
        ], dtype=np.float32)

        dev = p.device()
        dpr = float(dev.devicePixelRatioF()) if hasattr(dev, "devicePixelRatioF") else 1.0
        dpr = max(1.0, dpr)

        target_w = r * 2.10
        target_h = r * 2.52
        target_rect = QRectF(cx - target_w * 0.5, cy - r * 1.10, target_w, target_h)
        cam_d = 5.2

        # Hardware-accelerated OpenGL 4K MSAA FBO path (supersampled >= 1.5x for razor crispness)
        if self._gl_vision is not None:
            ss = max(dpr, 1.5)
            gl_w = max(320, min(2520, int(round(target_w * ss))))
            gl_h = max(384, min(3024, int(round(target_h * ss))))
            qimg_gl = self._gl_vision.render(
                gl_w, gl_h, rot, self._brow, self._wide, self._mouth,
                self._blink, amp, self._gaze, primary,
            )
            if qimg_gl is not None and not qimg_gl.isNull():
                prev_smooth = bool(p.renderHints() & QPainter.RenderHint.SmoothPixmapTransform)
                p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                p.drawImage(target_rect, qimg_gl)
                p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, prev_smooth)
                self._paint_gem_flare(p, cx, cy, r, cam_d, rot, va["gem_pos"], amp)
                return

        if cv2 is None:
            return

        v = self._vv
        np.copyto(v, va["verts"])

        # Facial animation: brow lift, lip shaping, jaw swing
        if abs(self._brow) > 0.004:
            v[:, 1] += va["brow"] * (self._brow * 0.06)

        if abs(self._wide) > 0.01 and self._mouth > 0.0:
            k_w = va["lips"] * (self._wide * self._mouth)
            lc = va["lip_centre"]
            v[:, 0] += k_w * (v[:, 0] - lc[0]) * 0.45
            v[:, 1] += k_w * (v[:, 1] - lc[1]) * 0.25
            v[:, 2] -= k_w * 0.035

        if self._mouth > 0.004:
            px, py, pz = 0.0, -0.05, -0.10
            ang = va["jaw"] * (self._mouth * 0.25)
            ca, sa = np.cos(ang), np.sin(ang)
            dy = v[:, 1] - py
            dz = v[:, 2] - pz
            v[:, 1] = py + dy * ca - dz * sa
            v[:, 2] = pz + dy * sa + dz * ca

        vr = v @ rot.T
        nr = va["vnorms"] @ rot.T

        r_buf = max(120.0, min(220.0, float(r) * dpr))
        bw = max(252, int(round(r_buf * 2.10)))
        bh = max(302, int(round(r_buf * 2.52)))
        bcx = bw * 0.5
        bcy = bh * (1.10 / 2.52)

        w = np.maximum(cam_d - vr[:, 2], 0.35)
        k = (cam_d / w) * r_buf
        xs = bcx + vr[:, 0] * k
        ys = bcy - vr[:, 1] * k

        faces = va["faces"]
        ft_all = va["face_type"]
        uvs = va["uvs"]
        a, b, c = faces[:, 0], faces[:, 1], faces[:, 2]
        area2 = (xs[b] - xs[a]) * (ys[c] - ys[a]) - (xs[c] - xs[a]) * (ys[b] - ys[a])
        nz_tri = (nr[a, 2] + nr[b, 2] + nr[c, 2]) * (1.0 / 3.0)
        if self._mouth > 0.02:
            vis = np.flatnonzero(((area2 > 0.04) & (nz_tri > -0.15)) | ((ft_all > 0) & (area2 > 0.005)))
        else:
            vis = np.flatnonzero((area2 > 0.04) & (nz_tri > -0.15) & (ft_all == 0))

        out = np.zeros((bh, bw, 4), dtype=np.uint8)
        if vis.size > 0:
            fz = (vr[a, 2][vis] + vr[b, 2][vis] + vr[c, 2][vis]) * (1.0 / 3.0)
            ft_v = ft_all[vis]
            fz = np.where(ft_v == 1, fz - 0.15, np.where(ft_v == 2, fz - 0.05, fz))
            order = np.argsort(fz, kind="stable")
            vis = vis[order]

            tri_uv = uvs[faces[vis]].copy()
            u_tri = tri_uv[:, :, 0]
            wrap = (u_tri.max(axis=1) - u_tri.min(axis=1)) > 0.5
            if wrap.any():
                uw = u_tri[wrap]
                uw[uw < 0.5] += 1.0
                u_tri[wrap] = uw
                tri_uv[:, :, 0] = u_tri

            tri_xy = np.stack([
                np.stack([xs[faces[vis, 0]], ys[faces[vis, 0]]], axis=1),
                np.stack([xs[faces[vis, 1]], ys[faces[vis, 1]]], axis=1),
                np.stack([xs[faces[vis, 2]], ys[faces[vis, 2]]], axis=1),
            ], axis=1).astype(np.float32)

            id_buf = np.full((bh, bw), -1, dtype=np.int32)
            pts_sub = np.round(tri_xy * 4.0).astype(np.int32)
            for i in range(len(vis)):
                cv2.fillConvexPoly(id_buf, pts_sub[i], int(i), lineType=cv2.LINE_8, shift=2)

            py_i, px_i = np.nonzero(id_buf >= 0)
            if py_i.size > 0:
                tids = id_buf[py_i, px_i]
                ft = ft_all[vis[tids]]

                p0, p1, p2 = tri_xy[tids, 0], tri_xy[tids, 1], tri_xy[tids, 2]
                v0 = p1 - p0
                v1 = p2 - p0
                v2 = np.stack([px_i - p0[:, 0], py_i - p0[:, 1]], axis=1)
                den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
                den = np.where(np.abs(den) < 1e-6, 1e-6, den)
                w1 = np.clip((v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den, -0.05, 1.05)
                w2 = np.clip((v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den, -0.05, 1.05)
                w0 = 1.0 - w1 - w2

                uv_p = w0[:, None] * tri_uv[tids, 0] + w1[:, None] * tri_uv[tids, 1] + w2[:, None] * tri_uv[tids, 2]
                tex, _ = _ensure_vision_textures(va)
                if tex is None:
                    return
                ht, wt = tex.shape[:2]
                fx = (uv_p[:, 0] % 1.0) * wt
                fy = np.clip(uv_p[:, 1] * (ht - 1), 0.0, ht - 1.001)
                x0 = np.floor(fx).astype(np.int32) % wt
                y0 = np.floor(fy).astype(np.int32)
                x1 = (x0 + 1) % wt
                y1 = np.minimum(y0 + 1, ht - 1)
                ax = (fx - np.floor(fx))[:, None]
                ay = (fy - y0)[:, None]
                c00 = tex[y0, x0].astype(np.float32)
                c10 = tex[y0, x1].astype(np.float32)
                c01 = tex[y1, x0].astype(np.float32)
                c11 = tex[y1, x1].astype(np.float32)
                col = (c00 * (1.0 - ax) + c10 * ax) * (1.0 - ay) + (c01 * (1.0 - ax) + c11 * ax) * ay

                is_cav = ft == 1
                is_teeth = ft == 2
                if is_cav.any():
                    col[is_cav, :3] = [26.0, 6.0, 12.0]
                    col[is_cav, 3] = 255.0
                if is_teeth.any():
                    col[is_teeth, :3] = [176.0, 142.0, 148.0]
                    col[is_teeth, 3] = 255.0

                n_p = (w0[:, None] * nr[faces[vis[tids], 0]]
                       + w1[:, None] * nr[faces[vis[tids], 1]]
                       + w2[:, None] * nr[faces[vis[tids], 2]])
                nz_p = np.clip(n_p[:, 2], 0.0, 1.0)
                rim = np.where(ft == 0, (1.0 - nz_p) ** 2.6 * (0.20 + 0.16 * amp), 0.0)
                col[:, 0] = col[:, 0] * (1.0 - rim) + primary.red() * rim
                col[:, 1] = col[:, 1] * (1.0 - rim) + primary.green() * rim
                col[:, 2] = col[:, 2] * (1.0 - rim) + primary.blue() * rim

                out[py_i, px_i] = np.clip(col, 0, 255).astype(np.uint8)

                alpha_ch = out[:, :, 3]
                blurred_a = cv2.GaussianBlur(alpha_ch, (3, 3), 0.65)
                edge_ring = (alpha_ch > 0) & (blurred_a < 235)
                out[edge_ring, 3] = np.minimum(alpha_ch[edge_ring], blurred_a[edge_ring])

        qimg = QImage(out.data, bw, bh, bw * 4, QImage.Format.Format_RGBA8888)
        prev_smooth = bool(p.renderHints() & QPainter.RenderHint.SmoothPixmapTransform)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.drawImage(target_rect, qimg)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, prev_smooth)

        if self._blink > 0.02:
            for epos0 in (va["eye_l_pos"], va["eye_r_pos"]):
                ep = epos0 @ rot.T
                en = (epos0 / max(1e-5, float(np.linalg.norm(epos0)))) @ rot.T
                if float(en[2]) <= 0.15:
                    continue
                ew = max(0.35, cam_d - float(ep[2]))
                ek = (cam_d / ew) * r
                ex = cx + float(ep[0]) * ek
                ey = cy - float(ep[1]) * ek
                erx = 0.095 * ek * max(0.3, float(en[2]))
                eh = 0.072 * ek * self._blink
                lid_rect = QRectF(ex - erx, ey - 0.034 * ek, erx * 2.0, eh)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QBrush(QColor(134, 34, 54, int(245 * self._blink))))
                p.drawEllipse(lid_rect)
                p.setPen(QPen(QColor(34, 6, 12, int(215 * self._blink)), 1.4))
                p.drawLine(QLineF(ex - erx * 0.88, lid_rect.bottom() - eh * 0.12,
                                 ex + erx * 0.88, lid_rect.bottom() - eh * 0.12))

        self._paint_gem_flare(p, cx, cy, r, cam_d, rot, va["gem_pos"], amp)

    @staticmethod
    def _paint_gem_flare(p: QPainter, cx: float, cy: float, r: float, cam_d: float,
                         rot: np.ndarray, gem_pos0: np.ndarray, amp: float) -> None:
        """Overlay living Mind Stone pulse & optical flare aligned to 3D forehead gem."""
        gp = gem_pos0 @ rot.T
        gn = np.array([0.0, 0.25, 0.97], dtype=np.float32) @ rot.T
        if float(gn[2]) > 0.15:
            gw = max(0.35, cam_d - float(gp[2]))
            gk = (cam_d / gw) * r
            gx = cx + float(gp[0]) * gk
            gy = cy - float(gp[1]) * gk
            gr = gk * (0.14 + 0.12 * amp)
            ag = QRadialGradient(gx, gy, gr)
            ag.setColorAt(0.0, QColor(255, 246, 168, int(85 + 125 * amp)))
            ag.setColorAt(0.45, QColor(255, 198, 70, int(35 + 55 * amp)))
            ag.setColorAt(1.0, QColor(255, 175, 40, 0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(ag))
            p.drawEllipse(QPointF(gx, gy), gr, gr * 0.72)
            fl_w = gk * (0.15 + 0.14 * amp)
            p.setPen(QPen(QColor(255, 244, 180, int(65 + 115 * amp)), 1.2))
            p.drawLine(QLineF(gx - fl_w, gy, gx + fl_w, gy))

    def _paint_surface(self, p: QPainter, xs, ys, norms, verts,
                       primary: QColor, bg: QColor, amp: float) -> None:
        """Fill the camera-facing triangles so the head reads as a lit volume."""
        a, b, c = self._fa, self._fb, self._fc

        # Flat normals, taken from each triangle's own posed geometry — NOT the
        # averaged vertex normals. Averaging smears the nose, lips and brow
        # relief into their neighbours and renders the face as a blank egg;
        # per-facet normals are exactly what makes the anatomy visible.
        fn = np.cross(verts[b] - verts[a], verts[c] - verts[a])
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-9)

        # Point them outwards by agreeing with the vertex normals, which were
        # oriented at build time. Flipping on the sign of n_z instead would
        # negate x and y as well and scramble the lighting into moiré.
        ref = norms[a] + norms[b] + norms[c]
        fn *= np.sign((fn * ref).sum(1))[:, None]

        nz = fn[:, 2]
        area = np.abs((xs[b] - xs[a]) * (ys[c] - ys[a])
                      - (xs[c] - xs[a]) * (ys[b] - ys[a]))
        vis = np.flatnonzero((nz > 0.015) & (area > (0.12 if self.vision else 3.0)))
        if vis.size == 0:
            return
        fn = fn[vis]
        nz = nz[vis]

        ax, ay = xs[a][vis], ys[a][vis]
        bx, by = xs[b][vis], ys[b][vis]
        cxx, cyy = xs[c][vis], ys[c][vis]

        if self.vision:
            # Blend flat facet normal with averaged vertex normal for smooth sculpted surfaces
            # while retaining subtle anatomical relief around the nose & lips.
            vn = ref[vis]
            vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-9)
            sn = 0.42 * fn + 0.58 * vn
            sn /= np.maximum(np.linalg.norm(sn, axis=1, keepdims=True), 1e-9)
            snz = np.clip(sn[:, 2], 0.0, 1.0)
            fres = np.clip(1.0 - snz, 0.0, 2.0) ** 1.7
            lam = np.clip(sn[:, 0] * -0.52 + sn[:, 1] * 0.48 + snz * 0.58, 0.0, 1.0)
            h_dot = np.clip(sn[:, 0] * -0.20 + sn[:, 1] * 0.22 + snz * 0.95, 0.0, 1.0)
            is_slate = self._tri_mat[vis] == 1
            spec = np.where(is_slate, h_dot ** 14 * 0.44, h_dot ** 10 * 0.22)
            bright = 0.22 + 0.14 * fres + 0.58 * (lam ** 1.05) + spec
            bright *= (self._fade[a][vis] + self._fade[b][vis] + self._fade[c][vis]) / 3.0
            bright *= 0.94 + 0.12 * amp
        else:
            fres = np.clip(1.0 - nz, 0.0, 2.0) ** 1.7
            lam = np.clip(fn[:, 0] * -0.55 + fn[:, 1] * 0.50 + nz * 0.52, 0.0, 1.0)
            bright = 0.26 + 0.20 * fres + 0.66 * lam ** 1.05
            bright *= (self._fade[a][vis] + self._fade[b][vis] + self._fade[c][vis]) / 3.0
            bright *= 0.88 + 0.24 * amp

        idx = np.clip((bright * _LUT_N).astype(np.int32), 0, _LUT_N - 1)

        fz = (verts[a, 2][vis] + verts[b, 2][vis] + verts[c, 2][vis]) * (1.0 / 3.0)
        order = np.argsort(self._fgroup[vis] * 1000.0 + fz, kind="stable")
        tris = np.stack([ax, ay, bx, by, cxx, cyy], axis=1)[order].tolist()
        shade = idx[order].tolist()

        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        p.setPen(Qt.PenStyle.NoPen)
        set_brush = p.setBrush
        draw_poly = p.drawPolygon
        qpoly = QPolygonF
        qpt = QPointF
        if self.vision:
            lut_skin, lut_slate = self._vision_luts(bg, primary)
            mats = (self._tri_mat[vis][order] == 1).tolist()
            prev_key = None
            for q, sh, is_arm in zip(tris, shade, mats):
                key = (sh, is_arm)
                if key != prev_key:
                    set_brush(lut_slate[sh] if is_arm else lut_skin[sh])
                    prev_key = key
                draw_poly(qpoly([qpt(q[0], q[1]), qpt(q[2], q[3]), qpt(q[4], q[5])]))
        else:
            lut = self._lut(bg, primary)
            prev_sh = -1
            for q, sh in zip(tris, shade):
                if sh != prev_sh:
                    set_brush(lut[sh])
                    prev_sh = sh
                draw_poly(qpoly([qpt(q[0], q[1]), qpt(q[2], q[3]), qpt(q[4], q[5])]))
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    def _paint_ears(self, p: QPainter, cx: float, cy: float, r: float,
                    far_only: bool, amp: float) -> None:
        """Draw metallic slate-teal ear pods foreshortened by the head yaw."""
        m = self._rot_m
        ears = self._ear_pos0 @ m.T
        norms = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32) @ m.T
        for i in range(2):
            nz = float(norms[i, 2])
            if far_only and nz >= -0.05:
                continue
            if (not far_only) and nz < -0.05:
                continue
            vx, vy, vz = float(ears[i, 0]), float(ears[i, 1]), float(ears[i, 2])
            w = max(0.35, _CAM_D - vz)
            k = (_CAM_D / w) * r
            px = cx + vx * k
            py = cy - vy * k
            rx = max(3.0, abs(nz) * 0.145 * k + 0.03 * k)
            ry = 0.155 * k

            p.save()
            p.translate(px, py)
            p.rotate(math.degrees(-self._pitch) * (1.0 if i == 1 else -1.0) * 0.35)
            # Outer slate metallic disc
            grad = QLinearGradient(-rx, -ry, rx, ry)
            grad.setColorAt(0.0, QColor(98, 124, 126))
            grad.setColorAt(0.5, QColor(56, 75, 76))
            grad.setColorAt(1.0, QColor(24, 34, 36))
            p.setPen(QPen(QColor(186, 158, 102, 165), 1.1))
            p.setBrush(QBrush(grad))
            p.drawRoundedRect(QRectF(-rx, -ry, rx * 2, ry * 2), rx * 0.72, ry * 0.52)
            # Inner mechanical recess
            irx, iry = rx * 0.56, ry * 0.58
            p.setPen(QPen(QColor(22, 32, 34), 1.0))
            p.setBrush(QBrush(QColor(34, 48, 50)))
            p.drawEllipse(QRectF(-irx, -iry, irx * 2, iry * 2))
            p.restore()

    def _paint_vision_seams(self, p: QPainter, cx: float, cy: float, r: float,
                            norms, verts, amp: float) -> None:
        """Smooth projected 3D gold armor seams and subtle cybernetic panel lines."""
        gold_a = int(min(242, 185 + 45 * amp))
        pen_groove = QPen(QColor(22, 16, 18, 195), 3.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        pen_gold = QPen(QColor(224, 198, 138, gold_a), 1.55, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        pen_subtle = QPen(QColor(54, 14, 22, 150), 1.15, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)

        p.setBrush(Qt.BrushStyle.NoBrush)
        for v_idx, v_w, style in self._vcurves:
            pts3 = (verts[v_idx] * v_w[:, :, None]).sum(axis=1)
            nrms = (norms[v_idx] * v_w[:, :, None]).sum(axis=1)
            nrms /= np.maximum(np.linalg.norm(nrms, axis=1, keepdims=True), 1e-6)
            pts3 = pts3 + nrms * 0.010

            w = np.maximum(_CAM_D - pts3[:, 2], 0.35)
            k = (_CAM_D / w) * r
            px = cx + pts3[:, 0] * k
            py = cy - pts3[:, 1] * k
            nz = nrms[:, 2]

            segs: list[QLineF] = []
            for i in range(len(px) - 1):
                if nz[i] > 0.02 and nz[i + 1] > 0.02:
                    segs.append(QLineF(float(px[i]), float(py[i]), float(px[i + 1]), float(py[i + 1])))
            if not segs:
                continue

            if style == "gold":
                p.setPen(pen_groove)
                p.drawLines(segs)
                p.setPen(pen_gold)
                p.drawLines(segs)
            else:
                p.setPen(pen_subtle)
                p.drawLines(segs)

    def _paint_gem(self, p: QPainter, cx: float, cy: float, r: float, amp: float) -> None:
        """Glowing forehead Mind Stone seated in a sculpted gold bezel."""
        m = self._rot_m
        gpos = self._gem_pos0 @ m.T
        gnorm = np.array([0.0, 0.24, 0.97], dtype=np.float32) @ m.T
        if float(gnorm[2]) <= 0.12:
            return
        w = max(0.35, _CAM_D - float(gpos[2]))
        k = (_CAM_D / w) * r
        gx = cx + float(gpos[0]) * k
        gy = cy - float(gpos[1]) * k
        fore = max(0.20, float(gnorm[2]))
        gw = 0.068 * k * fore
        gh = 0.105 * k

        # Radial Mind Stone aura
        aura_r = gh * (2.5 + 1.1 * amp)
        ag = QRadialGradient(gx, gy, aura_r)
        ag.setColorAt(0.0, QColor(255, 240, 140, int(135 + 85 * amp)))
        ag.setColorAt(0.38, QColor(255, 198, 70, int(55 + 50 * amp)))
        ag.setColorAt(1.0, QColor(255, 180, 40, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(ag))
        p.drawEllipse(QPointF(gx, gy), aura_r, aura_r * 0.72)

        # Gold kite bezel
        bw, bh = gw * 1.32, gh * 1.24
        bezel = QPolygonF([
            QPointF(gx, gy - bh),
            QPointF(gx + bw, gy - bh * 0.18),
            QPointF(gx + bw * 0.72, gy + bh * 0.65),
            QPointF(gx, gy + bh),
            QPointF(gx - bw * 0.72, gy + bh * 0.65),
            QPointF(gx - bw, gy - bh * 0.18),
        ])
        p.setPen(QPen(QColor(46, 22, 16, 180), 1.0))
        p.setBrush(QBrush(QColor(198, 170, 108)))
        p.drawPolygon(bezel)

        # Inner glowing Mind Stone diamond
        gem = QPolygonF([
            QPointF(gx, gy - gh),
            QPointF(gx + gw, gy - gh * 0.15),
            QPointF(gx + gw * 0.65, gy + gh * 0.58),
            QPointF(gx, gy + gh),
            QPointF(gx - gw * 0.65, gy + gh * 0.58),
            QPointF(gx - gw, gy - gh * 0.15),
        ])
        cg = QRadialGradient(gx, gy - gh * 0.1, gh * 1.1)
        cg.setColorAt(0.0, QColor(255, 253, 220))
        cg.setColorAt(0.55, QColor(255, 214, 78))
        cg.setColorAt(1.0, QColor(218, 146, 28))
        p.setPen(QPen(QColor(255, 245, 185, 200), 0.9))
        p.setBrush(QBrush(cg))
        p.drawPolygon(gem)

        # Subtle horizontal optical lens flare
        fl_w = gh * (1.8 + 0.9 * amp)
        p.setPen(QPen(QColor(255, 244, 178, int(90 + 90 * amp)), 1.2))
        p.drawLine(QLineF(gx - fl_w, gy, gx + fl_w, gy))

    def _paint_wire(self, p: QPainter, xs, ys, norms, verts,
                    primary: QColor, bg: QColor, amp: float) -> None:
        nz = norms[:, 2]
        fres = np.abs(1.0 - np.abs(nz)) ** 1.5
        if self.shaded:
            # The lit surface underneath is opaque, so back-facing edges would
            # float on top of the face — cull them and let the wire read as
            # structure lines over skin.
            front = nz > -0.05
            va = np.where(front, 0.10 + 0.42 * fres, 0.0)
            va += 0.30 * np.exp(-((verts[:, 1] - self._scan) / 0.13) ** 2) * front
        else:
            va = np.where(nz < 0.0, 0.13 + 0.26 * fres, 0.28 + 0.72 * fres)
            va += 0.42 * np.exp(-((verts[:, 1] - self._scan) / 0.13) ** 2)
        va *= self._fade * (0.80 + 0.45 * amp)

        ea = 0.5 * (va[self._e0] + va[self._e1])
        keep = np.flatnonzero(ea > _MIN_ALPHA)
        if keep.size == 0:
            return

        # Sort by opacity bucket once so each bucket is a contiguous *slice* of
        # one QLineF list; masking and rebuilding per bucket cost more than the
        # drawing itself.
        bucket = np.clip((ea[keep] * _BUCKETS).astype(np.int32), 0, _BUCKETS - 1)
        order = np.argsort(bucket, kind="stable")
        keep = keep[order]
        bounds = np.searchsorted(bucket[order], np.arange(_BUCKETS + 1))

        e0, e1 = self._e0[keep], self._e1[keep]
        x0s = xs[e0].tolist()
        y0s = ys[e0].tolist()
        x1s = xs[e1].tolist()
        y1s = ys[e1].tolist()

        light_bg = bg.lightnessF() > 0.5
        skin = (QColor(228, 232, 240) if light_bg else QColor(60, 68, 82)) if self.shaded else bg
        wire_col = QColor(148, 156, 172) if light_bg else QColor(168, 176, 194)
        p.setBrush(Qt.BrushStyle.NoBrush)
        qlf = QLineF
        for b in range(_BUCKETS):
            lo, hi = int(bounds[b]), int(bounds[b + 1])
            if hi <= lo:
                continue
            seg = [qlf(a, b_, c, d) for a, b_, c, d in zip(x0s[lo:hi], y0s[lo:hi], x1s[lo:hi], y1s[lo:hi])]
            a = 255.0 * min(1.0, (b + 0.5) / _BUCKETS)
            if self.shaded:
                t_c = min(0.45, 0.08 + 0.30 * amp) if b >= _BUCKETS - 1 else 0.0
                wc = QColor(
                    int(wire_col.red() + (primary.red() - wire_col.red()) * t_c),
                    int(wire_col.green() + (primary.green() - wire_col.green()) * t_c),
                    int(wire_col.blue() + (primary.blue() - wire_col.blue()) * t_c),
                )
                p.setPen(QPen(_blend(skin, wc, a * (0.42 if light_bg else 0.48)), 0.9))
            else:
                p.setPen(QPen(_blend(bg, wire_col, a * 0.55), 1.0))
            p.drawLines(seg)

    # ── face ────────────────────────────────────────────────────────────────

    def _ring(self, xs, ys, idx) -> QPolygonF:
        return QPolygonF([QPointF(float(x), float(y))
                          for x, y in zip(xs[idx], ys[idx])])

    def _paint_features(self, p: QPainter, xs, ys, norms, r: float,
                        primary: QColor, accent: QColor, bg: QColor,
                        amp: float) -> None:
        """Eyes, brows and the mouth cavity, drawn from the real landmark rings.

        The canonical model's eyes and lips are closed skin — the geometry gives
        the *shape* of the lids and mouth but no opening, so the openings are
        painted here, exactly on the landmarks that bound them.
        """
        face = max(0.0, math.cos(self._yaw) * math.cos(self._pitch)) ** 2
        if face < 0.02:
            return

        lm = self._lm
        vis = 1.0 - self._blink

        # ── eyes ────────────────────────────────────────────────────────────
        for key in ("eye_l", "eye_r"):
            idx = lm[key]
            ex, ey = xs[idx], ys[idx]
            mid_y = float(ey.mean())
            if vis < 0.999:
                ey = mid_y + (ey - mid_y) * max(0.04, vis)
            poly = QPolygonF([QPointF(float(a), float(b)) for a, b in zip(ex, ey)])

            p.setPen(Qt.PenStyle.NoPen)
            if self.vision:
                p.setBrush(QBrush(QColor(210, 224, 232, int(235 * face))))  # pale sclera
                p.drawPolygon(poly)
                if vis > 0.25:
                    br = poly.boundingRect()
                    gx = br.center().x() + self._gaze[0] * br.width() * 0.16
                    gy = br.center().y() + self._gaze[1] * br.height() * 0.20
                    cpt = QPointF(gx, gy)
                    rad = min(br.height() * 0.68, br.width() * 0.22)
                    p.setClipPath(self._poly_path(poly))
                    # Pale ice-blue synthetic iris with crisp dark limbus & pupil
                    p.setPen(QPen(QColor(46, 108, 138, int(210 * face * vis)), 1.0))
                    p.setBrush(QBrush(QColor(140, 212, 240, int((225 + 25 * amp) * face * vis))))
                    p.drawEllipse(cpt, rad, rad * vis)
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QBrush(QColor(12, 22, 30, int(245 * face * vis))))
                    p.drawEllipse(cpt, rad * 0.42, rad * 0.42 * vis)
                    # Specular eye catchlight
                    p.setBrush(QBrush(QColor(255, 255, 255, int(235 * face * vis))))
                    p.drawEllipse(QPointF(gx - rad * 0.28, gy - rad * 0.28 * vis),
                                  max(1.0, rad * 0.17), max(1.0, rad * 0.17 * vis))
                    p.setClipping(False)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(QColor(54, 14, 24, int(225 * face)), 1.5))
                p.drawPolygon(poly)
            else:
                light_bg = bg.lightnessF() > 0.5
                p.setBrush(QBrush(QColor(214, 219, 228, int(210 * face)) if light_bg else QColor(18, 22, 30, int(225 * face))))
                p.drawPolygon(poly)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(QColor(118, 126, 142, int(190 * face)) if light_bg else QColor(176, 184, 200, int(170 * face)), 1.3))
                p.drawPolygon(poly)

                if vis > 0.35:
                    br = poly.boundingRect()
                    gx = br.center().x() + self._gaze[0] * br.width() * 0.16
                    gy = br.center().y() + self._gaze[1] * br.height() * 0.20
                    cpt = QPointF(gx, gy)
                    rad = min(br.height() * 0.62, br.width() * 0.20)
                    # Soft warm peach-coral eye glow for both Bright and Dark themes
                    eg = QRadialGradient(cpt, rad * 2.1)
                    eg.setColorAt(0.0, _c(accent, (145 if light_bg else 180) * face * vis + 55 * amp * face * vis))
                    eg.setColorAt(0.45, _c(accent, (55 if light_bg else 80) * face * vis + 35 * amp * face * vis))
                    eg.setColorAt(1.0, _c(accent, 0))
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QBrush(eg))
                    p.drawEllipse(cpt, rad * 2.1, rad * 1.8 * vis)
                    iris_c = QColor(
                        min(255, accent.red() + 28),
                        min(255, accent.green() + 48),
                        min(255, accent.blue() + 42),
                        int((195 + 35 * amp) * face * vis),
                    )
                    p.setBrush(QBrush(iris_c))
                    p.drawEllipse(cpt, rad * 0.92, rad * 0.92 * vis)
                    p.setBrush(QBrush(QColor(255, 250, 246, int(240 * face * vis))))
                    p.drawEllipse(cpt, rad * 0.44, rad * 0.44 * vis)

        # ── brows ───────────────────────────────────────────────────────────
        p.setBrush(Qt.BrushStyle.NoBrush)
        if self.vision:
            p.setPen(QPen(QColor(68, 15, 28, int(135 * face)), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            for key in ("brow_l", "brow_r"):
                idx = lm[key][1:-1] if len(lm[key]) > 3 else lm[key]
                p.drawPolyline(self._ring(xs, ys, idx))
        else:
            brow_col = QColor(124, 132, 148) if bg.lightnessF() > 0.5 else QColor(172, 180, 198)
            p.setPen(QPen(_c(brow_col, (125 if bg.lightnessF() > 0.5 else 140) * face), 1.6))
            for key in ("brow_l", "brow_r"):
                idx = lm[key]
                p.drawPolyline(self._ring(xs, ys, idx))

        # ── mouth ───────────────────────────────────────────────────────────
        inner = self._ring(xs, ys, lm["lips_in"])
        outer = self._ring(xs, ys, lm["lips_out"])
        open_h = inner.boundingRect().height()

        if self.vision:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(QColor(134, 36, 58, int(235 * face))))
            p.drawPolygon(outer)
            if self._mouth > 0.02:
                p.setBrush(QBrush(QColor(34, 8, 15, int(245 * face))))
                p.drawPolygon(inner)

                ux = xs[self._lip_up]
                uy = ys[self._lip_up]
                if len(ux) > 4:
                    ux, uy = ux[2:-2], uy[2:-2]
                th = open_h * 0.27
                taper = [math.sin(math.pi * (i + 0.5) / max(1, len(ux))) for i in range(len(ux))]
                pts = [QPointF(float(x), float(y)) for x, y in zip(ux, uy)]
                pts += [QPointF(float(x), float(y) + th * tp)
                        for x, y, tp in zip(ux[::-1], uy[::-1], taper[::-1])]
                p.setBrush(QBrush(QColor(228, 212, 216, int((185 + 55 * self._mouth) * face))))
                p.drawPolygon(QPolygonF(pts))

            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(68, 16, 28, int((195 + 45 * self._mouth) * face)), 1.35))
            p.drawPolygon(inner)
            p.setPen(QPen(QColor(82, 20, 36, int(115 * face)), 1.0))
            p.drawPolygon(outer)
        else:
            light_bg = bg.lightnessF() > 0.5
            p.setPen(Qt.PenStyle.NoPen)
            if self._mouth > 0.02:
                if light_bg:
                    p.setBrush(QBrush(QColor(112, 118, 132, int((150 + 70 * self._mouth) * face))))
                    p.drawPolygon(inner)

                    ux, uy = xs[self._lip_up], ys[self._lip_up]
                    th = open_h * 0.30
                    pts = [QPointF(float(x), float(y)) for x, y in zip(ux, uy)]
                    pts += [QPointF(float(x), float(y) + th)
                            for x, y in zip(ux[::-1], uy[::-1])]
                    p.setBrush(QBrush(QColor(250, 250, 252, int((200 + 45 * self._mouth) * face))))
                    p.drawPolygon(QPolygonF(pts))
                else:
                    p.setBrush(QBrush(_blend(bg, primary, 16 + 26 * self._mouth)))
                    p.drawPolygon(inner)

                    ux, uy = xs[self._lip_up], ys[self._lip_up]
                    th = open_h * 0.30
                    pts = [QPointF(float(x), float(y)) for x, y in zip(ux, uy)]
                    pts += [QPointF(float(x), float(y) + th)
                            for x, y in zip(ux[::-1], uy[::-1])]
                    p.setBrush(QBrush(_blend(bg, primary, 150 + 60 * self._mouth)))
                    p.drawPolygon(QPolygonF(pts))

                    p.setBrush(QBrush(_c(accent, 40 * self._mouth * face)))
                    p.drawPolygon(inner)

            lip_col = QColor(126, 134, 150) if light_bg else QColor(168, 176, 194)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(_c(lip_col, (145 + 60 * self._mouth) * face), 1.3))
            p.drawPolygon(inner)                       # lip edge
            p.setPen(QPen(_c(lip_col, 95 * face), 1.0))
            p.drawPolygon(outer)

    @staticmethod
    def _poly_path(poly: QPolygonF) -> QPainterPath:
        path = QPainterPath()
        path.addPolygon(poly)
        return path
