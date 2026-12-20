"""One-shot builder for outputs/torus_knot_2_5.glb — a (2,5) torus-knot tube with hue-gradient colors.

PONYTAIL note: standalone because no EVARIS tool wants "unique parametric shape" yet; promote to
an action or a shape option in generate_3d_model when that happens.
"""
import numpy as np
import trimesh

P, Q, R, R_TUBE = 2, 5, 1.0, 0.32
SEG, TUBE = 1400, 48


def centerline(u: np.ndarray) -> np.ndarray:
    v = Q * u
    w = P * u
    r = R + R_TUBE * 0.6 * np.cos(w)
    x = r * np.cos(v)
    y = r * np.sin(v)
    z = -R_TUBE * 0.6 * np.sin(w)
    return np.stack([x, y, z], axis=1)


def build() -> trimesh.Trimesh:
    u = np.linspace(0.0, 2 * np.pi, SEG + 1)
    c = centerline(u[:-1])
    t = np.roll(c, -1, axis=0) - c
    t[-1] = c[0] - c[-1]
    t = t / np.linalg.norm(t, axis=1, keepdims=True)

    ref = np.tile(np.array([1.0, 0.0, 0.0]), (len(t), 1))
    ref[np.abs(t[:, 0]) >= 0.99] = [0.0, 1.0, 0.0]
    n = np.cross(ref, t)
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    b = np.cross(t, n)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)

    # endpoint=False: sample j=0..TUBE-1 around the tube cross-section, so j=0 and j=TUBE-1 stay distinct
    th = np.linspace(0.0, 2 * np.pi, TUBE, endpoint=False)
    ring = np.stack([np.cos(th), np.sin(th)], axis=1)

    pos = c[:, None, :] + R_TUBE * (ring[None, :, 0:1] * n[:, None, :] + ring[None, :, 1:2] * b[:, None, :])
    pos = pos.reshape(-1, 3)

    i = np.repeat(np.arange(SEG), TUBE)
    j = np.tile(np.arange(TUBE), SEG)
    jn = (j + 1) % TUBE
    row0 = i * TUBE
    row1 = np.where(i == SEG - 1, 0, (i + 1) * TUBE)
    q0, q1 = row0 + j, row0 + jn
    faces = np.stack([
        np.c_[q0, row0 + jn, row1 + jn],
        np.c_[q0, row1 + jn, row1 + j],
    ], axis=1).reshape(-1, 3)

    # cosine rainbow palette (IQ) — smooth hue wheel, no color lib needed
    hue = np.linspace(0.0, 0.85, TUBE, endpoint=False)
    col = 0.5 + 0.45 * np.cos(2.0 * np.pi * (hue[:, None] + np.array([0.0, 1.0 / 3.0, 2.0 / 3.0])))
    col = np.clip(col, 0.0, 1.0)
    col = np.repeat(col, SEG, axis=0)

    mesh = trimesh.Trimesh(vertices=pos, faces=faces)  # no .process(): dedup would merge the loop seams
    cols = np.c_[np.round(col * 255.0).astype(np.uint8), np.full((len(col), 1), 255, dtype=np.uint8)]
    mesh.visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=cols)
    return mesh


def main() -> None:
    import pathlib
    out = pathlib.Path(__file__).parent.parent / "outputs" / "torus_knot_2_5.glb"
    m = build()
    m.export(str(out))
    assert m.is_watertight, "mesh must close (knot + tube)"
    assert np.isfinite(m.vertices).all(), "no NaN in geometry"
    assert len(m.faces) == SEG * TUBE * 2
    print(f"ok: {out}  verts={len(m.vertices)} faces={len(m.faces)} watertight={m.is_watertight}")


if __name__ == "__main__":
    main()
