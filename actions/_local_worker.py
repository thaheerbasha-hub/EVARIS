"""actions/_local_worker.py — Isolated on-demand subprocess runner for heavy local AI.

Running PyTorch / CUDA / Diffusers / TripoSR / rembg / ONNX Runtime inside the
main EVARIS GUI+voice process leaves 7-11+ GB of model weights, 3.7 GB of CUDA
DLLs, and 25+ GB of WDDM/CUDA private commit pinned in memory permanently even
after a task completes.

Executing those heavy jobs in a short-lived worker subprocess keeps EVARIS's
resident RAM around ~350-450 MB at all times while preserving identical
generation quality: the moment the image or 3D mesh is written, the worker
exits and the OS immediately reclaims 100% of its CPU RAM, virtual commit,
and VRAM allocations.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

_WORKER_ENV_FLAG = "EVARIS_LOCAL_WORKER"
_IS_WIN = platform.system() == "Windows"

_PROC_LOCK = threading.Lock()
_ACTIVE_PROCS: set[subprocess.Popen] = set()


def is_in_worker() -> bool:
    """True when executing inside an isolated `_local_worker` child process."""
    return os.environ.get(_WORKER_ENV_FLAG) == "1"


def terminate_active_workers() -> int:
    """Forcefully terminate any in-flight local AI worker subprocesses."""
    with _PROC_LOCK:
        procs = list(_ACTIVE_PROCS)
    killed = 0
    for p in procs:
        try:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=1.5)
                except Exception:
                    p.kill()
                killed += 1
        except Exception:
            pass
    return killed


def _resolve_python_exe(repo_root: Path) -> str:
    """Return headless-capable Python matching EVARIS's active environment."""
    exe = Path(sys.executable)
    if _IS_WIN and exe.name.lower() == "pythonw.exe":
        sib = exe.with_name("python.exe")
        if sib.is_file():
            return str(sib)
    return str(exe)


def _worker_env() -> dict[str, str]:
    env = os.environ.copy()
    env[_WORKER_ENV_FLAG] = "1"
    env.setdefault("OPENBLAS_NUM_THREADS", "2")
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    env.setdefault("NUMEXPR_NUM_THREADS", "2")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    env.setdefault("TQDM_DISABLE", "1")
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def run_worker_task(
    payload: dict[str, Any],
    *,
    timeout_s: float = 360.0,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> dict[str, Any]:
    """Run `payload` in an isolated subprocess and return its JSON result dict."""
    repo_root = Path(__file__).resolve().parent.parent
    worker_script = Path(__file__).resolve()
    tmp_dir = Path(tempfile.mkdtemp(prefix="evaris_worker_"))
    req_path = tmp_dir / "request.json"
    res_path = tmp_dir / "result.json"
    log_path = tmp_dir / "worker.log"

    try:
        req_path.write_text(json.dumps(payload), encoding="utf-8")

        popen_kw: dict[str, Any] = {
            "cwd": str(repo_root),
            "env": _worker_env(),
            "stdin": subprocess.DEVNULL,
        }
        if _IS_WIN:
            popen_kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

        with open(log_path, "wb") as log_f:
            popen_kw["stdout"] = log_f
            popen_kw["stderr"] = subprocess.STDOUT
            proc = subprocess.Popen(
                [_resolve_python_exe(repo_root), str(worker_script), str(req_path), str(res_path)],
                **popen_kw,
            )

            with _PROC_LOCK:
                _ACTIVE_PROCS.add(proc)

            try:
                deadline = time.monotonic() + max(10.0, float(timeout_s))
                while proc.poll() is None:
                    if cancel_check is not None and cancel_check():
                        try:
                            proc.terminate()
                            proc.wait(timeout=1.5)
                        except Exception:
                            proc.kill()
                        return {"ok": False, "cancelled": True, "error": "cancelled by user"}
                    if time.monotonic() > deadline:
                        try:
                            proc.terminate()
                            proc.wait(timeout=1.5)
                        except Exception:
                            proc.kill()
                        return {"ok": False, "error": f"worker timed out after {int(timeout_s)}s"}
                    time.sleep(0.15)
            finally:
                with _PROC_LOCK:
                    _ACTIVE_PROCS.discard(proc)

        if res_path.is_file():
            try:
                data = json.loads(res_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception as exc:
                return {"ok": False, "error": f"invalid worker result JSON: {exc}"}

        tail = ""
        try:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-400:].strip()
        except Exception:
            pass
        return {
            "ok": False,
            "error": f"worker exited (code={proc.returncode}) without output"
                     + (f": {tail}" if tail else ""),
        }
    finally:
        # Callers read output files (e.g. out_path) only AFTER copying/reading
        # into EVARIS outputs or caller temp files if created outside tmp_dir.
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Subprocess entrypoint
# ---------------------------------------------------------------------------
def _handle_sdxl(req: dict[str, Any]) -> dict[str, Any]:
    from actions.image_generator import _generate_local_inproc

    png_bytes, model_id, err = _generate_local_inproc(
        prompt=str(req.get("prompt") or ""),
        ratio=str(req.get("ratio") or ""),
        preferred_model=str(req.get("preferred_model") or ""),
        negative_prompt=str(req.get("negative_prompt") or ""),
    )
    out_path = str(req.get("out_png_path") or "").strip()
    if png_bytes and out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(png_bytes)
        return {"ok": True, "model": model_id, "out_path": str(p)}
    return {"ok": False, "model": model_id, "error": err or "no image bytes produced"}


def _handle_triposr(req: dict[str, Any]) -> dict[str, Any]:
    from actions.model_3d_generator import _run_triposr_inproc

    img_path = Path(str(req.get("image_path") or ""))
    resolution = int(req.get("resolution") or 256)
    out_mesh_path = Path(str(req.get("out_mesh_path") or ""))
    out_mesh_path.parent.mkdir(parents=True, exist_ok=True)

    mesh = _run_triposr_inproc(img_path, resolution=resolution)
    mesh.export(str(out_mesh_path))
    return {
        "ok": True,
        "out_path": str(out_mesh_path),
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
    }


def _main() -> int:
    os.environ[_WORKER_ENV_FLAG] = "1"
    if len(sys.argv) < 3:
        print("Usage: _local_worker.py <request.json> <result.json>", file=sys.stderr)
        return 2

    req_path = Path(sys.argv[1])
    res_path = Path(sys.argv[2])
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    try:
        req = json.loads(req_path.read_text(encoding="utf-8"))
        kind = str(req.get("kind") or "").strip().lower()
        if kind == "sdxl":
            res = _handle_sdxl(req)
        elif kind == "triposr":
            res = _handle_triposr(req)
        else:
            res = {"ok": False, "error": f"unknown worker task kind: {kind!r}"}
    except Exception as exc:
        res = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}

    try:
        res_path.write_text(json.dumps(res), encoding="utf-8")
    except Exception:
        pass
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(_main())
