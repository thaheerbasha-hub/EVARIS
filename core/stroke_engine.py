"""core/stroke_engine.py — convert clean line art (or SVG paths) into smooth,
ordered, single-pass cursor strokes ready for ultra-precise Paint replay.

Why skeletonization instead of naive `cv2.findContours`:
    `findContours` traces BOTH edges of every black ink stroke, so every line
    gets drawn twice slightly offset. Morphological skeletonization collapses
    every line of any width to a 1-pixel mathematical centerline, and our
    junction-aware tracer follows smooth forward continuations across T/X
    crossings so curves (like an elephant's trunk, ears, and legs) come out as
    clean, natural, single-pass strokes.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np


Stroke = list[tuple[float, float]]   # normalized coordinates in [0..1] x [0..1]


@dataclass
class StrokePlan:
    """An ordered set of normalized strokes + source image dimensions."""
    strokes: list[Stroke]
    aspect: float          # width / height of the source artwork
    source: str            # "skeleton" | "edges" | "svg"
    total_points: int
    total_length: float    # sum of normalized arc lengths


# 8-connected neighbor offsets (dx, dy)
_NEIGHBORS = (
    (-1, -1), (0, -1), (1, -1),
    (-1, 0),           (1, 0),
    (-1, 1),  (0, 1),  (1, 1),
)


def _binarize_line_art(
    bgr: np.ndarray,
    *,
    work_max_dim: int = 768,
    detail: str = "outline",
) -> tuple[np.ndarray, float]:
    """Convert BGR line art (or general image) into a clean 1-channel ink mask.

    Returns (binary_uint8_0_or_255, crop_aspect_ratio).
    """
    h, w = bgr.shape[:2]
    scale = min(1.0, float(work_max_dim) / float(max(1, h, w)))
    if scale < 1.0:
        bgr = cv2.resize(
            bgr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Detect whether this is light-background line art (expected) or a photo/dark image
    border_vals = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    median_bg = float(np.median(border_vals))
    white_frac = float((gray > 215).mean())

    # Detect filled silhouettes / photos / dark-background images vs true line art!
    # A filled silhouette (solid black shape on white) has thick interior distance
    # transform values; skeletonizing it yields a stick-figure medial axis, so
    # crisp contour edges are vastly better for filled shapes.
    is_line_art = False
    if median_bg >= 180 and white_frac >= 0.45:
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        otsu_t, otsu_inv = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        safe_t = min(210.0, max(95.0, float(otsu_t)))
        _, cand_ink = cv2.threshold(blur, safe_t, 255, cv2.THRESH_BINARY_INV)
        if cand_ink.any():
            dt = cv2.distanceTransform(cand_ink, cv2.DIST_L2, 3)
            max_half_w = float(dt.max())
            p95_half_w = float(np.percentile(dt[cand_ink > 0], 95))
            # True ink line art has thin strokes (typical half-width <= 8 px at 720p)
            is_line_art = (p95_half_w <= 8.5 and max_half_w <= 16.0)

    if is_line_art:
        # Crisp ink on light paper: adaptive threshold handles slight gray paper/gradients
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        otsu_t, otsu_inv = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        safe_t = min(210.0, max(95.0, float(otsu_t)))
        _, ink = cv2.threshold(blur, safe_t, 255, cv2.THRESH_BINARY_INV)
        if detail == "detailed":
            adap = cv2.adaptiveThreshold(
                blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV, 15, 9,
            )
            ink = cv2.bitwise_or(ink, cv2.bitwise_and(adap, otsu_inv))
    else:
        # Filled silhouettes, photos, shaded/dark-background inputs -> clean edges
        blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
        lo, hi = (45, 130) if detail == "detailed" else (60, 165)
        ink = cv2.Canny(blur, lo, hi)
        ink = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)), iterations=1)

    # Remove tiny speckle noise while preserving eyes/dots/details
    min_blob = 10 if detail == "detailed" else (18 if detail == "simple" else 14)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    cleaned = np.zeros_like(ink)
    for lbl in range(1, n_labels):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_blob:
            cleaned[labels == lbl] = 255

    # Gently close 1-2px breaks inside outlines (helps skeletonization form clean curves)
    if detail != "detailed":
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k, iterations=1)

    # Crop tightly around actual ink with 4% breathing margin
    ys, xs = np.nonzero(cleaned)
    if xs.size == 0 or ys.size == 0:
        return cleaned, 1.0
    ch, cw = cleaned.shape
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    pad = max(6, int(0.04 * max(x1 - x0 + 1, y1 - y0 + 1)))
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(cw - 1, x1 + pad)
    y1 = min(ch - 1, y1 + pad)
    cropped = cleaned[y0:y1 + 1, x0:x1 + 1]
    aspect = float(cropped.shape[1]) / float(max(1, cropped.shape[0]))
    return cropped, aspect


def _skeletonize(mask: np.ndarray) -> np.ndarray:
    """Collapse binary ink mask (0/255) to a 1-pixel boolean centerline."""
    binary = mask > 0
    try:
        from skimage.morphology import skeletonize as _sk_skeletonize
        return np.asarray(_sk_skeletonize(binary), dtype=np.uint8)
    except Exception:
        pass
    # Pure-OpenCV fallback (Zhang-Suen-like iterative morphological thinning)
    img = (binary.astype(np.uint8) * 255).copy()
    skel = np.zeros_like(img)
    elem = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    for _ in range(128):
        eroded = cv2.erode(img, elem)
        opened = cv2.dilate(eroded, elem)
        temp = cv2.subtract(img, opened)
        skel = cv2.bitwise_or(skel, temp)
        img = eroded
        if cv2.countNonZero(img) == 0:
            break
    return (skel > 0).astype(np.uint8)


def _trace_skeleton_paths(skel: np.ndarray, *, min_points: int = 4) -> list[list[tuple[int, int]]]:
    """Junction-aware centerline tracer on a 1-px boolean skeleton grid.

    Traces open endpoint chains first, then remaining closed loops, always
    picking the neighbor with the smallest turning angle at junctions so smooth
    anatomical curves stay intact instead of fragmenting.
    """
    h, w = skel.shape
    ys, xs = np.nonzero(skel)
    if xs.size == 0:
        return []

    pix = skel > 0
    deg = np.zeros((h, w), dtype=np.uint8)
    for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
        y_src = slice(max(0, -dy), h - max(0, dy))
        x_src = slice(max(0, -dx), w - max(0, dx))
        y_dst = slice(max(0, dy), h - max(0, -dy))
        x_dst = slice(max(0, dx), w - max(0, -dx))
        deg[y_dst, x_dst] += pix[y_src, x_src].astype(np.uint8)
    deg = deg * pix.astype(np.uint8)

    visited_edges: set[tuple[int, int, int, int]] = set()
    visited_nodes = np.zeros((h, w), dtype=np.bool_)

    def edge_key(ax: int, ay: int, bx: int, by: int) -> tuple[int, int, int, int]:
        return (ax, ay, bx, by) if (ax, ay) <= (bx, by) else (bx, by, ax, ay)

    def unvisited_neighbors(x: int, y: int) -> list[tuple[int, int]]:
        out = []
        for dx, dy in _NEIGHBORS:
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and pix[ny, nx]:
                ek = edge_key(x, y, nx, ny)
                if ek not in visited_edges:
                    out.append((nx, ny))
        return out

    def walk_from(sx: int, sy: int, first_nx: int, first_ny: int) -> list[tuple[int, int]]:
        path = [(sx, sy)]
        visited_nodes[sy, sx] = True
        ek = edge_key(sx, sy, first_nx, first_ny)
        visited_edges.add(ek)
        cx, cy = first_nx, first_ny
        prev_dx, prev_dy = float(cx - sx), float(cy - sy)
        path.append((cx, cy))
        visited_nodes[cy, cx] = True

        # Prevent tiny 1px stair-step branches from stealing a straight curve:
        # prefer the unvisited neighbor best aligned with the incoming tangent.
        for _ in range(12_000):
            nbs = unvisited_neighbors(cx, cy)
            if not nbs:
                break
            if len(nbs) == 1:
                nx, ny = nbs[0]
            else:
                norm_p = math.hypot(prev_dx, prev_dy) or 1.0
                best_nb = nbs[0]
                best_score = -2.0
                for cand_x, cand_y in nbs:
                    cdx, cdy = float(cand_x - cx), float(cand_y - cy)
                    norm_c = math.hypot(cdx, cdy) or 1.0
                    cos_a = (prev_dx * cdx + prev_dy * cdy) / (norm_p * norm_c)
                    # Slight bonus for unvisited nodes so we don't re-enter completed loops
                    bonus = 0.08 if not visited_nodes[cand_y, cand_x] else 0.0
                    score = cos_a + bonus
                    if score > best_score:
                        best_score = score
                        best_nb = (cand_x, cand_y)
                nx, ny = best_nb

            # Stop only if sharp hairpin back into a junction already crossed
            visited_edges.add(edge_key(cx, cy, nx, ny))
            # Use smoothed recent tangent for stability on 45° pixel steps
            ax, ay = path[max(0, len(path) - 4)]
            prev_dx, prev_dy = float(nx - ax), float(ny - ay)
            cx, cy = nx, ny
            path.append((cx, cy))
            visited_nodes[cy, cx] = True
            if (cx, cy) == (sx, sy):
                break
            # Avoid looping infinitely on already-visited dense hubs
            if deg[cy, cx] >= 3 and len(unvisited_neighbors(cx, cy)) == 0:
                break
        return path

    paths: list[list[tuple[int, int]]] = []

    # Pass 1: endpoints (degree 1) produce clean natural open strokes
    end_ys, end_xs = np.nonzero((deg == 1) & pix)
    for y, x in zip(end_ys.tolist(), end_xs.tolist()):
        for nx, ny in unvisited_neighbors(x, y):
            p = walk_from(x, y, nx, ny)
            if len(p) >= min_points:
                paths.append(p)

    # Pass 2: remaining unvisited edges (closed loops like eyes, ears, body outline)
    for y, x in zip(ys.tolist(), xs.tolist()):
        while True:
            nbs = unvisited_neighbors(x, y)
            if not nbs:
                break
            nx, ny = nbs[0]
            p = walk_from(x, y, nx, ny)
            if len(p) >= min_points:
                paths.append(p)

    return paths


def _smooth_and_simplify(
    pts: list[tuple[int, int]],
    w: int,
    h: int,
    *,
    eps_px: float = 1.15,
    smooth_passes: int = 2,
) -> Stroke:
    """Convert raw integer pixel chain into clean, gently smoothed normalized stroke."""
    if len(pts) < 2:
        return []

    closed = (math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 2.2) and len(pts) >= 6
    arr = np.asarray(pts, dtype=np.float32)

    # Gentle Chaikin/moving-average smoothing removes 1px staircase aliasing
    for _ in range(smooth_passes):
        if len(arr) < 4:
            break
        nxt = arr.copy()
        nxt[1:-1] = 0.25 * arr[:-2] + 0.5 * arr[1:-1] + 0.25 * arr[2:]
        if closed:
            avg_end = 0.25 * arr[-2] + 0.5 * arr[0] + 0.25 * arr[1]
            nxt[0] = avg_end
            nxt[-1] = avg_end
        arr = nxt

    # Ramer-Douglas-Peucker simplification keeps curves faithful while dropping collinear noise
    contour = arr.reshape(-1, 1, 2)
    approx = cv2.approxPolyDP(contour, float(eps_px), closed=closed)
    out = approx.reshape(-1, 2)
    if closed and len(out) >= 3:
        out = np.vstack([out, out[0]])

    sw = float(max(1, w - 1))
    sh = float(max(1, h - 1))
    return [(float(p[0]) / sw, float(p[1]) / sh) for p in out]


def _order_strokes(strokes: list[Stroke]) -> list[Stroke]:
    """Order strokes so major outlines draw first and pen-up travel is minimal."""
    if len(strokes) <= 1:
        return strokes

    def slen(s: Stroke) -> float:
        return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(s, s[1:]))

    lengths = [slen(s) for s in strokes]
    # Start on the longest stroke (usually the main silhouette/body!)
    start_idx = max(range(len(strokes)), key=lambda i: lengths[i])
    remaining = list(range(len(strokes)))
    remaining.remove(start_idx)

    ordered: list[Stroke] = [strokes[start_idx]]
    cur_x, cur_y = ordered[0][-1]

    while remaining:
        best_i = remaining[0]
        best_rev = False
        best_cost = float("inf")
        for idx in remaining:
            s = strokes[idx]
            d_fwd = math.hypot(s[0][0] - cur_x, s[0][1] - cur_y)
            d_rev = math.hypot(s[-1][0] - cur_x, s[-1][1] - cur_y)
            d, rev = (d_fwd, False) if d_fwd <= d_rev else (d_rev, True)
            # Mild bias toward continuing nearby lines before jumping to tiny details
            cost = d
            if cost < best_cost:
                best_cost = cost
                best_i = idx
                best_rev = rev
        remaining.remove(best_i)
        nxt = list(reversed(strokes[best_i])) if best_rev else strokes[best_i]
        ordered.append(nxt)
        cur_x, cur_y = nxt[-1]

    return ordered


def _stroke_length(s: Stroke) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(s, s[1:]))


def _merge_touching_strokes(strokes: list[Stroke], gap: float = 0.012) -> list[Stroke]:
    """Join consecutive strokes whose endpoints nearly touch to avoid visible breaks."""
    if len(strokes) <= 1:
        return strokes
    merged: list[Stroke] = [list(strokes[0])]
    for s in strokes[1:]:
        prev = merged[-1]
        if math.hypot(s[0][0] - prev[-1][0], s[0][1] - prev[-1][1]) <= gap:
            prev.extend(s[1:] if len(s) > 1 else s)
        else:
            merged.append(list(s))
    return merged


def image_to_strokes(
    image_path: str | Path,
    *,
    detail: str = "outline",
    max_strokes: int = 260,
    max_points: int = 6500,
) -> StrokePlan:
    """Load an image file and extract clean, ordered, normalized single-pass strokes."""
    path = Path(image_path)
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise ValueError(f"Could not read image file: {path}")

    style = (detail or "outline").strip().lower()
    if style not in ("simple", "outline", "detailed"):
        style = "outline"

    # Tune resolution/thresholds by requested detail profile
    if style == "simple":
        work_dim, min_pts, min_len, eps = 560, 7, 0.022, 0.95
        max_strokes = min(max_strokes, 110)
    elif style == "detailed":
        work_dim, min_pts, min_len, eps = 840, 4, 0.008, 0.45
        max_strokes = max(max_strokes, 420)
    else:
        work_dim, min_pts, min_len, eps = 720, 5, 0.012, 0.55

    mask, aspect = _binarize_line_art(bgr, work_max_dim=work_dim, detail=style)
    h, w = mask.shape

    # Preserve tiny compact filled dots (eyes, pupils, buttons) that skeletonize()
    # would otherwise collapse to a single pixel and drop.
    dot_strokes: list[Stroke] = []
    n_cc, _lbl_cc, stats_cc, cents_cc = cv2.connectedComponentsWithStats(mask, connectivity=8)
    sw, sh = float(max(1, w - 1)), float(max(1, h - 1))
    for lbl in range(1, n_cc):
        area = int(stats_cc[lbl, cv2.CC_STAT_AREA])
        bw = int(stats_cc[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats_cc[lbl, cv2.CC_STAT_HEIGHT])
        if 35 <= area <= 450 and max(bw, bh) <= 28 and 0.6 <= (bw / float(max(1, bh))) <= 1.65:
            fill = area / float(max(1, bw * bh))
            if fill >= 0.62:
                cx, cy = float(cents_cc[lbl][0]), float(cents_cc[lbl][1])
                r = max(1.5, min(bw, bh) * 0.28)
                ring = [
                    (
                        max(0.0, min(1.0, (cx + r * math.cos(a)) / sw)),
                        max(0.0, min(1.0, (cy + r * math.sin(a)) / sh)),
                    )
                    for a in np.linspace(0.0, 2.0 * math.pi, 9)
                ]
                dot_strokes.append(ring)

    skel = _skeletonize(mask)
    raw_paths = _trace_skeleton_paths(skel, min_points=min_pts)

    strokes: list[Stroke] = []
    for p in raw_paths:
        s = _smooth_and_simplify(p, w, h, eps_px=eps, smooth_passes=3)
        if len(s) >= 2 and _stroke_length(s) >= min_len:
            strokes.append(s)
    strokes.extend(dot_strokes)

    # Keep the most significant strokes if an image is ultra busy
    if len(strokes) > max_strokes:
        strokes.sort(key=_stroke_length, reverse=True)
        strokes = strokes[:max_strokes]

    strokes = _order_strokes(strokes)
    strokes = _merge_touching_strokes(strokes, gap=0.010)

    # Cap total vertices smoothly if needed
    total_pts = sum(len(s) for s in strokes)
    if total_pts > max_points and strokes:
        ratio = max_points / float(total_pts)
        reduced: list[Stroke] = []
        for s in strokes:
            if len(s) <= 3:
                reduced.append(s)
            else:
                keep = max(2, int(round(len(s) * ratio)))
                idxs = np.linspace(0, len(s) - 1, keep).round().astype(int)
                reduced.append([s[i] for i in idxs])
        strokes = reduced
        total_pts = sum(len(s) for s in strokes)

    return StrokePlan(
        strokes=strokes,
        aspect=max(0.2, min(5.0, aspect)),
        source="skeleton",
        total_points=total_pts,
        total_length=sum(_stroke_length(s) for s in strokes),
    )


def map_strokes_to_canvas(
    plan: StrokePlan,
    canvas_rect: tuple[int, int, int, int],
    *,
    margin_frac: float = 0.08,
    safety_px: int = 8,
) -> list[list[tuple[int, int]]]:
    """Fit normalized strokes into `canvas_rect` preserving exact aspect ratio."""
    cl, ct, cw, ch = canvas_rect
    pad_x = max(safety_px, int(cw * margin_frac))
    pad_y = max(safety_px, int(ch * margin_frac))
    avail_w = max(20, cw - 2 * pad_x)
    avail_h = max(20, ch - 2 * pad_y)

    if avail_w / float(avail_h) > plan.aspect:
        fit_h = float(avail_h)
        fit_w = fit_h * plan.aspect
    else:
        fit_w = float(avail_w)
        fit_h = fit_w / plan.aspect

    off_x = cl + (cw - fit_w) / 2.0
    off_y = ct + (ch - fit_h) / 2.0

    min_x, max_x = cl + safety_px, cl + cw - safety_px
    min_y, max_y = ct + safety_px, ct + ch - safety_px

    out: list[list[tuple[int, int]]] = []
    for s in plan.strokes:
        mapped: list[tuple[int, int]] = []
        for nx, ny in s:
            x = max(min_x, min(max_x, int(round(off_x + nx * fit_w))))
            y = max(min_y, min(max_y, int(round(off_y + ny * fit_h))))
            if not mapped or mapped[-1] != (x, y):
                mapped.append((x, y))
        if len(mapped) >= 2:
            out.append(mapped)
    return out


def resample_stroke_px(
    pts: list[tuple[int, int]],
    step_px: float = 3.0,
) -> list[tuple[int, int]]:
    """Arc-length resample a polyline so Paint receives evenly spaced dense points."""
    if len(pts) < 2:
        return pts
    step = max(1.0, float(step_px))
    out: list[tuple[int, int]] = [pts[0]]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        dist = math.hypot(x1 - x0, y1 - y0)
        if dist < 0.5:
            continue
        n = max(1, int(math.ceil(dist / step)))
        for i in range(1, n + 1):
            t = i / float(n)
            px = int(round(x0 + (x1 - x0) * t))
            py = int(round(y0 + (y1 - y0) * t))
            if px != out[-1][0] or py != out[-1][1]:
                out.append((px, py))
    return out


def parse_polylines_json(data: object) -> Optional[StrokePlan]:
    """Build a StrokePlan from LLM-emitted JSON polylines (fallback when raster gen fails).

    Expected shape: {"strokes": [[[x, y], ...], ...]} with coords in [0..1000] or [0..1].
    """
    if not isinstance(data, dict):
        return None
    raw = data.get("strokes")
    if not isinstance(raw, list) or not raw:
        return None
    max_val = 0.0
    parsed: list[Stroke] = []
    for item in raw:
        if not isinstance(item, list) or len(item) < 2:
            continue
        pts: Stroke = []
        for p in item:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                try:
                    x, y = float(p[0]), float(p[1])
                except Exception:
                    continue
                max_val = max(max_val, abs(x), abs(y))
                pts.append((x, y))
        if len(pts) >= 2:
            parsed.append(pts)
    if not parsed:
        return None
    scale = 1000.0 if max_val > 2.0 else 1.0
    norm: list[Stroke] = [
        [(max(0.0, min(1.0, x / scale)), max(0.0, min(1.0, y / scale))) for x, y in s]
        for s in parsed
    ]
    norm = _order_strokes(norm)
    return StrokePlan(
        strokes=norm,
        aspect=1.0,
        source="svg",
        total_points=sum(len(s) for s in norm),
        total_length=sum(_stroke_length(s) for s in norm),
    )


def render_preview_png(
    plan: StrokePlan,
    out_path: str | Path,
    *,
    width: int = 960,
    height: int = 720,
    thickness: int = 2,
) -> Path:
    """Render the exact stroke plan onto a white PNG to verify accuracy visually."""
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    mapped = map_strokes_to_canvas(plan, (0, 0, width, height))
    for s in mapped:
        arr = np.asarray(s, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [arr], isClosed=False, color=(20, 20, 20),
                      thickness=thickness, lineType=cv2.LINE_AA)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas)
    return out
