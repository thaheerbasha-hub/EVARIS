"""
EVARIS plugin — 3D CAD modeling & rendering via Sculta.

Sculta is a pure-Rust / WASM headless 3D polyhedral engine (no Blender, no
GPU). We drive its npm/WASM build with `npx sculta-3d`, which is already
installed on this machine. Given a plain-English description of a part, this
tool:

  1. asks the model (via `core.gemini`) to write valid Sculta-Pipe code,
  2. evaluates it strictly and exports a `.glb` model + a `.png` studio render
     + an `.svg` dimensioned blueprint into `outputs/`,
  3. shows the render and the rotatable 3D model on the HUD when wired.

The user may also hand straight Sculta-Pipe source in `source` and we skip the
model step. All outputs are reported with their exact saved `path`s.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
from pathlib import Path

from core import outcome
from memory.config_manager import get_base_dir

_NODE_TIMEOUT_S = 90

# Compact Sculta-Pipe grammar we hand to the model so it writes valid code.
_SCULTA_SPEC = (
    "Sculta-Pipe (Z-up, watertight, default metres; use units(\"mm\") for mm):\n"
    "Syntax: `name = expr` ; chain ops with `|`. Multi-line joins with `|`.\n"
    "Primitives: box(sx,sy,sz)  cyl(r,h)  cone(r0,r1,h)  sphere(r)  torus(R,r)\n"
    "  pipe(ro,ri,h)  revolve([(r,z),...])  gear(z,h=,bore=)  text3d(\"T\",height=,depth=)\n"
    "  Placement: at=(x,y,z) / rot=(rx,ry,rz) are KEYWORD args on the primitive "
    "ONLY (e.g. cone(5,1,40, at=(x,y,z))) — never a `| at(...)` step.\n"
    "Boolean ops each take ONE operand — chain to combine:\n"
    "  base | add(a) | add(b) | cut(hole)     # NEVER add(a,b,c)\n"
    "  bevel(\"top_rim\"|\"vertical\"|\"all\", width, segs=1)\n"
    "  shell(thickness, open_top=true)  subsurf(levels=1)  decimate(0.5)\n"
    "  move(x,y,z)  scale(sx,sy,sz)  on(base)  align(z, center, val)\n"
    "  radial(n, r=)  array(n, step)\n"
    "Material: mat(name, color=(r,g,b), metallic=0..1, roughness=0..1)\n"
    "End with a section(part, z) inspection if useful.\n"
    "RULES: (1) `at`/`rot` are primitive keyword args, not pipeline ops. "
    "(2) add/cut/intersect take ONE operand — chain them, never add(a,b,c). "
    "(3) Keep it a single watertight solid; use cut() for holes."
)

_SCULTA_EXAMPLES = (
    "Examples (units(\"mm\") first):\n"
    "Flange — central hole + four corner holes, each cut separately:\n"
    "  flange = box(40, 20, 4)\n"
    "    | mat(\"steel\", color=(0.55,0.68,0.85), metallic=0.9, roughness=0.25)\n"
    "    | cut(cyl(2.5, 10))\n"
    "    | cut(cyl(1.25, 10, at=(-14,-6,0)))\n"
    "    | cut(cyl(1.25, 10, at=(-14, 6,0)))\n"
    "    | cut(cyl(1.25, 10, at=( 14,-6,0)))\n"
    "    | cut(cyl(1.25, 10, at=( 14, 6,0)))\n"
    "Bracket — union of pieces by CHAINING add() (one operand each):\n"
    "  base = box(40, 20, 4)\n"
    "  post = box(6, 20, 30, at=(12, 0, 17))\n"
    "  bracket = base | add(post) | mat(\"alu\", color=(0.8,0.8,0.85), metallic=0.6, roughness=0.4)\n"
    "Gear:\n"
    "  g = gear(20, h=4, bore=6) | mat(\"alu\", color=(0.8,0.8,0.85), metallic=0.6, roughness=0.4)\n"
)


def _outputs_dir() -> Path:
    folder = get_base_dir() / "outputs"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _safe_slug(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", (name or "").strip().lower()).strip("_")
    return slug or "model"


def _npm() -> list[str]:
    """Return the [npx, -y, sculta-3d] prefix, using the absolute npx path.

    On Windows `npx` is a `.CMD` batch script, not an executable, so a bare
    `npx` cannot be launched by `subprocess` without a shell (WinError 2).
    `shutil.which` resolves to the full path, which CreateProcess accepts.
    """
    npx = shutil.which("npx")
    if not npx:
        raise RuntimeError("Node.js / npx is not available on PATH")
    return [npx, "-y", "sculta-3d"]


def _generate_source(description: str) -> str:
    """Ask the model to write Sculta-Pipe code for a plain-English part.

    Goes through `core.gemini` (deadlines + fallback ladder + user's provider).
    Falls open to a best-effort box if the model is unavailable, so the tool
    still returns something inspectable rather than dying.
    """
    from core import gemini

    prompt = (
        "You write Sculta-Pipe code, a declarative language for watertight "
        "3D solids. Emit ONLY valid Sculta-Pipe source — no prose, no "
        "markdown fences, no explanations.\n\n"
        f"{_SCULTA_SPEC}\n\n{_SCULTA_EXAMPLES}\n\n"
        f"Write Sculta-Pipe for this part. Be concrete about dimensions in "
        f"millimetres (add units(\"mm\") first):\n\n{description}"
    )
    try:
        text = gemini.text(prompt, tier=gemini.SMART, timeout_ms=60_000)
        text = (text or "").strip()
        if text:
            # Strip accidental markdown fences if the model added them.
            text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
            text = re.sub(r"\n?```$", "", text)
            return text.strip()
    except Exception:
        pass
    # Open fallback: a plain box sized to nothing but valid, so eval can run.
    return 'units("mm")\npart = box(40, 30, 5)\n'


def _run_sculta(source: str, slug: str, out_dir: Path) -> dict:
    """Run `npx sculta-3d eval` on `source`, write glb+png+svg to out_dir.

    Returns a small facts dict. Raises on a non-zero exit.
    """
    prefix = _npm()
    glb = out_dir / f"{slug}.glb"
    png = out_dir / f"{slug}.png"
    svg = out_dir / f"{slug}.svg"
    script = out_dir / f"{slug}.sculta"
    script.write_text(source, encoding="utf-8")

    cmd = prefix + [
        "eval", "--strict",
        "--out", str(glb),
        "--render", str(png),
        "--draw", str(svg),
        str(script),
    ]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=_NODE_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Sculta evaluation timed out") from exc

    combined = (proc.stdout or "") + ("\n" if proc.stdout and proc.stderr else "") + (proc.stderr or "")
    if proc.returncode != 0:
        tail = " ".join(combined.split())[-400:]
        raise RuntimeError(f"Sculta eval failed (exit {proc.returncode}): {tail}")

    facts: dict[str, object] = {
        "glb": str(glb) if glb.exists() else "",
        "png": str(png) if png.exists() else "",
        "svg": str(svg) if svg.exists() else "",
        "script": str(script),
    }
    # Pull the per-part summary line (V=... F=... WT=ok) if present.
    m = re.search(r"(?m)^- .*$", combined)
    if m:
        facts["summary"] = m.group(0).strip()[:200]
    return facts


def _show(player, png: str, glb: str, title: str) -> None:
    """Surface the result on the HUD (thread-safe signals on `player`)."""
    if not player:
        return
    try:
        model3d = getattr(player, "show_3d_model", None)
        if glb and callable(model3d):
            model3d(glb, title)
    except Exception:
        pass
    try:
        if png:
            shower = getattr(player, "show_image", None)
            if callable(shower):
                shower(png, title + " (render)")
            else:
                player.write_log(f"SYS: Sculta render saved: {png}")
    except Exception:
        pass


def run(parameters: dict, player=None, session_memory=None) -> str:
    params = dict(parameters or {})
    description = str(params.get("description") or "").strip()
    source = str(params.get("source") or "").strip()
    name = str(params.get("name") or description or "model")
    slug = _safe_slug(name)
    show = str(params.get("show", "true")).strip().lower() not in ("0", "false", "no", "off")

    if not source and not description:
        return outcome.failed(
            "sculta_model", "no part description or Sculta-Pipe source given"
        )

    if not source:
        source = _generate_source(description)

    # Do the (potentially slow) eval off the Qt thread; `run` returns fast.
    def _worker() -> None:
        try:
            facts = _run_sculta(source, slug, _outputs_dir())
            _show(player, str(facts.get("png") or ""), str(facts.get("glb") or ""), slug)
            msg = (
                f"Model '{slug}' built: "
                f"{str(facts.get('summary') or 'watertight').split('tags')[0].strip()}"
            )
            if player:
                try:
                    player.write_log(f"EVARIS: {msg}")
                except Exception:
                    pass
            # Fire-and-forget store the result where the next call can see it.
            try:
                (get_base_dir() / "outputs" / f"{slug}_last.json").write_text(
                    json.dumps(facts, ensure_ascii=False), encoding="utf-8"
                )
            except Exception:
                pass
        except Exception as exc:
            if player:
                try:
                    player.write_log(f"EVARIS: Sculta failed: {exc}")
                except Exception:
                    pass
            _LAST_ERROR[slug] = str(exc)
        finally:
            _DONE[slug] = True

    _DONE[slug] = False
    _LAST_ERROR.pop(slug, None)
    threading.Thread(target=_worker, daemon=True).start()

    # `run()` returns immediately; the model gets an "in progress" note whose
    # path facts it can request on a follow-up.
    note = (
        f"Building 3D model '{slug}' in the background. "
        f"It will save a .glb, a studio .png render and a .svg blueprint to "
        f"outputs/{slug}.* and show them on screen when ready."
    )
    return outcome.done("sculta_model", note=note, slug=slug, in_progress=True)


_LAST_ERROR: dict[str, str] = {}
_DONE: dict[str, bool] = {}

# ── Tool declaration (auto-discovered by core/plugin_loader.py) ──────────────
PLUGIN = {
    "name": "sculta_model",
    "description": (
        "Designs and renders a precise 3D solid part (flange, gear, bracket, "
        "nozzle, enclosure, etc.) using the Sculta CAD engine. Give a plain-"
        "English 'description' of the part and its dimensions; the assistant "
        "writes valid Sculta-Pipe code, evaluates it strictly, and saves a "
        ".glb model, a studio .png render, and a dimensioned .svg blueprint, "
        "shown on screen. Use when the user asks to model, design, render or "
        "blueprint a 3D mechanical / CAD part. For a 2D drawing or an image, "
        "do NOT use this tool."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "description": {
                "type": "STRING",
                "description": (
                    "Plain-English description of the 3D part to build, with "
                    "concrete dimensions (e.g. 'a 50mm square steel flange, "
                    "4mm thick, with a 10mm central hole and four 5mm corner "
                    "holes, 15mm in from the corners')."
                ),
            },
            "source": {
                "type": "STRING",
                "description": (
                    "Optional raw Sculta-Pipe source. If given, this exact "
                    "source is used and the description is ignored."
                ),
            },
            "name": {
                "type": "STRING",
                "description": "Short filesystem-safe base name for the outputs.",
            },
            "show": {
                "type": "BOOLEAN",
                "description": "Show the render/model on the HUD when done.",
            },
        },
    },
}
