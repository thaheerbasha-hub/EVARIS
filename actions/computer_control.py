#computer_control.py
import io
import json
import platform
import re
import string
import subprocess
import sys

if platform.system() == "Windows":
    _WIN_HIDE: dict = {"creationflags": subprocess.CREATE_NO_WINDOW}
else:
    _WIN_HIDE: dict = {}
import time
import random
from pathlib import Path

from core import appidentity, outcome
from core.lazyimport import LazyModule, installed

# pyautogui and pyperclip are imported on first USE, not at launch — see
# core/lazyimport.py for why and for what stays the same. The flags still mean
# "is it installed?" and still answer without importing anything.
_PYAUTOGUI = installed("pyautogui")
_PYPERCLIP = installed("pyperclip")


def _configure_pyautogui(module) -> None:
    """Settings that used to sit beside the import, run once when it happens."""
    module.FAILSAFE = True
    module.PAUSE    = 0.05


pyautogui = LazyModule("pyautogui", _configure_pyautogui)
pyperclip = LazyModule("pyperclip")

def _base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path(__file__).resolve().parent.parent


_BASE         = _base_dir()
_CONFIG_PATH  = _BASE / "config" / "api_keys.json"
_MEMORY_PATH  = _BASE / "memory" / "long_term.json"

def _load_config() -> dict:
    try:
        return json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}

def _platform_os() -> str:
    return {"Windows": "windows", "Darwin": "mac", "Linux": "linux"}.get(
        platform.system(), "linux"
    )

def _get_os() -> str:
    return _load_config().get("os_system", _platform_os()).lower()


def _get_api_key() -> str:
    return _load_config().get("gemini_api_key", "")

_SAFE_SCREENSHOT_ROOTS = (
    Path.home(),
)

def _safe_screenshot_path(requested: str | None) -> Path:
    fallback = Path.home() / "Desktop" / "evaris_screenshot.png"
    if not requested:
        return fallback
    try:
        p = Path(requested).expanduser().resolve()
        for root in _SAFE_SCREENSHOT_ROOTS:
            if p.is_relative_to(root.resolve()):
                p.parent.mkdir(parents=True, exist_ok=True)
                return p
    except Exception:
        pass
    return fallback

def _require_pyautogui():
    """Refuse early, with the sentence that says what to install.

    The import itself is the module `__getattr__`'s job; this stays exactly
    what it was — the check that turns a missing optional dependency into an
    instruction rather than a traceback.
    """
    if not _PYAUTOGUI:
        raise RuntimeError("PyAutoGUI not installed. Run: pip install pyautogui")


def _require_pyperclip() -> bool:
    """Is the clipboard usable? Returns a bool rather than raising, because
    every caller already has a hotkey fallback written for the case where it
    is not — turning that into an exception would break the path built to
    survive it."""
    return _PYPERCLIP

_FIRST_NAMES = [
    "Alex", "Jordan", "Taylor", "Morgan", "Casey", "Riley", "Drew", "Quinn",
    "Avery", "Blake", "Cameron", "Dakota", "Emerson", "Finley", "Harper",
]
_LAST_NAMES = [
    "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller",
    "Davis", "Wilson", "Moore", "Taylor", "Anderson", "Thomas", "Jackson",
]
_DOMAINS = ["gmail.com", "yahoo.com", "outlook.com", "proton.me", "mail.com"]


def _random_data(data_type: str) -> str:
    dt = data_type.lower().strip()

    if dt == "first_name":
        return random.choice(_FIRST_NAMES)

    if dt == "last_name":
        return random.choice(_LAST_NAMES)

    if dt == "name":
        return f"{random.choice(_FIRST_NAMES)} {random.choice(_LAST_NAMES)}"

    if dt == "email":
        first = random.choice(_FIRST_NAMES).lower()
        last  = random.choice(_LAST_NAMES).lower()
        num   = random.randint(10, 999)
        return f"{first}.{last}{num}@{random.choice(_DOMAINS)}"

    if dt == "username":
        return f"{random.choice(_FIRST_NAMES).lower()}{random.randint(100, 9999)}"

    if dt == "password":
        chars = string.ascii_letters + string.digits + "!@#$%"
        raw   = (
            random.choice(string.ascii_uppercase)
            + random.choice(string.digits)
            + random.choice("!@#$%")
            + "".join(random.choices(chars, k=9))
        )
        return "".join(random.sample(raw, len(raw)))

    if dt == "phone":
        return f"+1{random.randint(200,999)}{random.randint(1_000_000, 9_999_999)}"

    if dt == "birthday":
        y = random.randint(1980, 2000)
        m = random.randint(1, 12)
        d = random.randint(1, 28)
        return f"{m:02d}/{d:02d}/{y}"

    if dt == "address":
        num    = random.randint(100, 9999)
        street = random.choice(["Main St", "Oak Ave", "Park Blvd", "Elm St", "Cedar Ln"])
        return f"{num} {street}"

    if dt == "zip_code":
        return str(random.randint(10000, 99999))

    if dt == "city":
        return random.choice(["New York", "Los Angeles", "Chicago", "Houston", "Phoenix"])

    return f"random_{data_type}_{random.randint(1000, 9999)}"

def _user_profile() -> dict:
    """Read identity fields from long-term memory."""
    try:
        if _MEMORY_PATH.exists():
            data     = json.loads(_MEMORY_PATH.read_text(encoding="utf-8"))
            identity = data.get("identity", {})
            return {k: v.get("value", "") for k, v in identity.items()}
    except Exception:
        pass
    return {}

def _type(text: str, interval: float = 0.03) -> str:
    """Type via guarded, Unicode-safe, interruptible screenact (no pyautogui drift)."""
    from core import screenact
    act = screenact.type_text(str(text if text is not None else ""))
    if act.ok:
        return f"Typed: {text[:60]}{'…' if len(text) > 60 else ''}"
    return f"Type blocked: {act.error or str(act)}"


def _smart_type(text: str, clear_first: bool = True, description: str = "") -> str:
    from core import screenact
    from core.input_arbiter import ActionCancelled, arbiter
    from core.live_screen import live_screen

    target = None
    if description:
        live_screen.boost(6.0)
        with arbiter.action("smart_type") as token:
            try:
                gt = live_screen.locate_element(description, token=token)
                if gt is None:
                    return f"Element not found on screen: '{description}'"
                fresh, why = live_screen.verify_fresh(gt)
                if not fresh:
                    if why.startswith("yielded:"):
                        return f"Type cancelled ({why})"
                    gt = live_screen.locate_element(description, token=token)
                    if gt is None:
                        return f"Element disappeared after UI update: '{description}'"
                target = gt.element if gt.element is not None else screenact.Point(
                    gt.point[0], gt.point[1], origin=gt.origin, label=gt.label,
                )
            except ActionCancelled as e:
                return f"Type aborted: {e.reason}"

    base_fr = live_screen.latest()
    act = screenact.type_text(str(text if text is not None else ""), target=target, clear_first=bool(clear_first))
    if not act.ok:
        return f"Smart-type blocked: {act.error or str(act)}"
    suffix = ""
    if base_fr is not None:
        try:
            rep = live_screen.wait_for_change(
                base_fr.frame_id,
                since_hwnd=base_fr.fg_hwnd,
                since_title=base_fr.fg_title,
                region=target.rect if (target is not None and hasattr(target, "rect")) else None,
                timeout_s=0.45,
            )
            suffix = f" [verified: {rep.reason}]" if rep.changed else " [no visible change yet]"
        except Exception:
            pass
    return f"Smart-typed: {text[:60]}{'…' if len(text) > 60 else ''}{suffix}"


def _click(x=None, y=None, button: str = "left", clicks: int = 1) -> str:
    """Click via guarded, tagged SendInput + live verification."""
    from core import screenact
    from core.live_screen import live_screen

    live_screen.ensure_started(wait_first_frame_s=0.25)
    live_screen.boost(6.0)
    base_fr = live_screen.latest()
    if x is not None and y is not None:
        px, py = int(round(float(x))), int(round(float(y)))
        target = screenact.Point(px, py, origin="vision", label=f"({px},{py})")
        region = (max(0, px - 48), max(0, py - 48), 96, 96)
    else:
        cx, cy = (base_fr.cursor if base_fr else (0, 0))
        target = screenact.Point(cx, cy, origin="user", label="current cursor")
        region = (max(0, cx - 48), max(0, cy - 48), 96, 96)

    act = screenact.click(target, button=button, clicks=clicks)
    if not act.ok:
        return f"Click blocked: {act.error or str(act)}"
    verdict = ""
    if base_fr is not None:
        try:
            rep = live_screen.wait_for_change(
                base_fr.frame_id,
                since_hwnd=base_fr.fg_hwnd,
                since_title=base_fr.fg_title,
                region=region,
                timeout_s=0.65,
            )
            verdict = f" [verified: {rep.reason}]" if rep.changed else " [no visible change]"
        except Exception:
            pass
    kind = "Double-clicked" if clicks == 2 else ("Right-clicked" if button == "right" else "Clicked")
    return f"{kind} {act.point} [{button}]{verdict}"


def _hotkey(*keys) -> str:
    from core import screenact
    from core.live_screen import live_screen
    live_screen.boost(5.0)
    base_fr = live_screen.latest()
    chord = "+".join(str(k).strip() for k in keys if str(k).strip())
    act = screenact.press(chord)
    if not act.ok:
        return f"Hotkey blocked: {act.error or str(act)}"
    if base_fr is not None:
        try:
            rep = live_screen.wait_for_change(
                base_fr.frame_id,
                since_hwnd=base_fr.fg_hwnd,
                since_title=base_fr.fg_title,
                timeout_s=0.5,
            )
            if rep.changed:
                return f"Hotkey: {act.target} [verified: {rep.reason}]"
        except Exception:
            pass
    return f"Hotkey: {act.target}"


def _press(key: str) -> str:
    from core import screenact
    from core.live_screen import live_screen
    live_screen.boost(5.0)
    base_fr = live_screen.latest()
    act = screenact.press(str(key or "enter"))
    if not act.ok:
        return f"Key blocked: {act.error or str(act)}"
    if base_fr is not None:
        try:
            rep = live_screen.wait_for_change(
                base_fr.frame_id,
                since_hwnd=base_fr.fg_hwnd,
                since_title=base_fr.fg_title,
                timeout_s=0.45,
            )
            if rep.changed:
                return f"Pressed: {act.target} [verified: {rep.reason}]"
        except Exception:
            pass
    return f"Pressed: {act.target}"


def _scroll(direction: str = "down", amount: int = 3, description: str = "") -> str:
    from core import screenact
    from core.input_arbiter import ActionCancelled, arbiter
    from core.live_screen import live_screen

    live_screen.boost(5.0)
    target = None
    if description:
        try:
            with arbiter.action("scroll_locate") as token:
                gt = live_screen.locate_element(description, token=token)
                if gt is not None:
                    target = gt.element if gt.element is not None else screenact.Point(
                        gt.point[0], gt.point[1], origin=gt.origin, label=gt.label,
                    )
        except ActionCancelled as e:
            return f"Scroll aborted: {e.reason}"

    base_fr = live_screen.latest()
    act = screenact.scroll(direction=direction, amount=amount, target=target)
    if not act.ok:
        return f"Scroll blocked: {act.error or str(act)}"
    if base_fr is not None:
        try:
            rep = live_screen.wait_for_change(
                base_fr.frame_id,
                since_hwnd=base_fr.fg_hwnd,
                since_title=base_fr.fg_title,
                timeout_s=0.45,
            )
            if rep.changed:
                return f"Scrolled {direction} ×{amount} [verified: {rep.reason}]"
        except Exception:
            pass
    return f"Scrolled {direction} ×{amount}"


def _move(x: int, y: int, duration: float = 0.2) -> str:
    from core import screenact
    from core.live_screen import live_screen
    live_screen.boost(4.0)
    act = screenact.hover(screenact.Point(int(x), int(y), origin="vision", label=f"({x},{y})"))
    if not act.ok:
        return f"Move blocked: {act.error or str(act)}"
    return f"Mouse → ({act.point[0]}, {act.point[1]})"


def _drag(x1: int, y1: int, x2: int, y2: int, duration: float = 0.35) -> str:
    from core import screenact
    from core.live_screen import live_screen
    live_screen.boost(5.0)
    base_fr = live_screen.latest()
    act = screenact.drag(
        screenact.Point(int(x1), int(y1), origin="vision", label="drag start"),
        screenact.Point(int(x2), int(y2), origin="vision", label="drag end"),
        duration=duration,
    )
    if not act.ok:
        return f"Drag blocked: {act.error or str(act)}"
    verdict = ""
    if base_fr is not None:
        try:
            rep = live_screen.wait_for_change(
                base_fr.frame_id,
                since_hwnd=base_fr.fg_hwnd,
                since_title=base_fr.fg_title,
                timeout_s=0.55,
            )
            verdict = f" [verified: {rep.reason}]" if rep.changed else " [no visible change]"
        except Exception:
            pass
    return f"Dragged ({x1},{y1}) → ({x2},{y2}){verdict}"


def _clipboard_get() -> str:
    if _require_pyperclip():
        return pyperclip.paste()
    _hotkey("ctrl", "c")
    time.sleep(0.2)
    return "(copied — pyperclip unavailable for read)"


def _clipboard_paste(text: str) -> str:
    if _require_pyperclip():
        pyperclip.copy(text)
        time.sleep(0.1)
        _require_pyautogui()
        paste_key = "command" if _get_os() == "mac" else "ctrl"
        pyautogui.hotkey(paste_key, "v")
        return f"Pasted: {text[:60]}{'…' if len(text) > 60 else ''}"
    return "pyperclip not available"


def _screenshot(save_path: str | None = None) -> str:
    _require_pyautogui()
    path = _safe_screenshot_path(save_path)
    img  = pyautogui.screenshot()
    img.save(str(path))
    return f"Screenshot saved: {path}"


def _clear_field() -> str:
    from core import screenact
    a1 = screenact.press("ctrl+a")
    if not a1.ok:
        return f"Clear blocked: {a1.error or str(a1)}"
    a2 = screenact.press("delete")
    if not a2.ok:
        return f"Clear blocked: {a2.error or str(a2)}"
    return "Field cleared"

def _focus_window(title: str) -> str:
    os_name = _get_os()

    if os_name == "windows":
        try:
            script = f'(New-Object -ComObject WScript.Shell).AppActivate("{title}")'
            subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                capture_output=True, timeout=5, **_WIN_HIDE,
            )
            time.sleep(0.3)
            return f"Focused window: {title}"
        except Exception as e:
            return f"focus_window (Windows) failed: {e}"

    if os_name == "mac":
        script = (
            f'tell application "System Events" to '
            f'set frontmost of (first process whose name contains "{title}") to true'
        )
        try:
            subprocess.run(
                ["osascript", "-e", script],
                capture_output=True, timeout=5,
            )
            time.sleep(0.3)
            return f"Focused window: {title}"
        except Exception as e:
            return f"focus_window (macOS) failed: {e}"

    if os_name == "linux":
        try:
            result = subprocess.run(
                ["wmctrl", "-a", title],
                capture_output=True, timeout=5,
            )
            if result.returncode == 0:
                time.sleep(0.3)
                return f"Focused window: {title}"
        except FileNotFoundError:
            pass
        try:
            result = subprocess.run(
                ["xdotool", "search", "--name", title, "windowactivate"],
                capture_output=True, timeout=5,
            )
            time.sleep(0.3)
            return f"Focused window: {title}"
        except FileNotFoundError:
            return "focus_window (Linux) requires wmctrl or xdotool"
        except Exception as e:
            return f"focus_window (Linux) failed: {e}"

    return f"focus_window: unknown OS '{os_name}'"

def _close_app(app_name: str, confirmed_index: int | None = None) -> str:
    """Close the application the user named — that one, and never this one.

    THE BUG THIS REPLACES
        `computer_settings.close_app` was two lines:

            if _OS == "Darwin": pyautogui.hotkey("command", "q")
            else:               pyautogui.hotkey("alt", "f4")

        No target. It sent Alt+F4 to whatever window had focus, and while
        somebody is talking to the assistant the window with focus is very
        often the assistant — which is why people reported that asking it to
        close an app closed EVARIS itself. It also returned nothing at all, so
        the model announced a success it had no information about.

        The keystroke is not fixable by aiming it better. "The focused window"
        is the wrong idea: the user named an application, so the application is
        what should be found and asked to close.

    HOW THIS ONE BEHAVES
        * The name is matched against what is actually RUNNING — no list of
          applications, so anything on any machine in any country works.
        * The assistant's own process tree is never a candidate. When the only
          thing matching is the assistant, that is said out loud rather than
          obeyed.
        * Two equally good matches is a question, not a coin toss. Closing the
          wrong window loses somebody's unsaved work.
        * It asks politely — WM_CLOSE on Windows, SIGTERM elsewhere — so an
          application with unsaved changes gets to say so, and it NEVER
          escalates to a kill.
        * It then checks whether the process is gone, and answers `done` only
          if it is.
    """
    app_name = (app_name or "").strip()
    if not app_name:
        return outcome.failed("close_app", "no application name was given")

    if not appidentity._PSUTIL:
        return outcome.failed(
            "close_app",
            "psutil is not installed, so running applications cannot be found "
            "- run: pip install psutil",
            app=app_name,
        )

    matches = appidentity.running(app_name)

    if not matches:
        # Nothing, or nothing that is not us. Telling those two apart matters:
        # "it is not running" and "the only thing by that name is me" need
        # completely different sentences.
        including_self = appidentity.running(app_name, include_self=True)
        if any(m.is_self for m in including_self):
            return outcome.failed(
                "close_app",
                "the only thing matching that name is the assistant itself, "
                "and it will not close itself - if the user really wants the "
                "assistant closed they should close its window themselves",
                app=app_name,
            )
        return outcome.failed(
            "close_app",
            "no running application matches that name - it may already be "
            "closed, or be running under a different name",
            app=app_name,
        )

    # Group by process NAME, because twenty `opera.exe` are one application
    # with nineteen helpers, not twenty applications — and closing "Opera"
    # means all of them. `matches` is already best-first, so insertion order
    # here ranks the groups.
    by_name: dict[str, list] = {}
    for match in matches:
        by_name.setdefault(match.label, []).append(match)

    ranked = list(by_name.items())          # [(name, [matches...]), ...]
    target_name, group = ranked[0]

    # Two DIFFERENT applications that answer equally well is a question, not a
    # coin toss. Only when they tie: "discord" beating "discordcanary" on an
    # exact match is a clear winner and interrupting the user to confirm it
    # would be the assistant refusing to do an unambiguous thing.
    if len(ranked) > 1 and not confirmed_index:
        best_score = group[0].score
        tied = [name for name, ms in ranked if ms[0].score == best_score]
        if len(tied) > 1:
            return outcome.ask(
                "close_app",
                f"more than one application matches '{app_name}' equally well: "
                f"{', '.join(tied[:4])} - which one should be closed?",
                app=app_name, candidates=len(tied),
            )
        print(f"[ComputerControl] close_app: '{app_name}' -> {target_name} "
              f"(also matched: {', '.join(n for n, _ in ranked[1:5])})")

    closed, still_open, reason = 0, 0, ""
    for match in group:
        gone, detail = appidentity.request_close(match)
        if gone:
            closed += 1
        else:
            still_open += 1
            reason = reason or detail

    if closed and not still_open:
        return outcome.done(
            "close_app", app=app_name, closed=target_name,
            processes=closed, verified=True,
        )

    if closed and still_open:
        # Partly gone. Common and benign for multi-process applications: the
        # window is shut and a background helper is taking its time. Said as
        # `unverified` because that is exactly what it is.
        return outcome.unverified(
            "close_app",
            f"{closed} of {closed + still_open} processes closed; the rest are "
            f"still running - {reason}",
            app=app_name, closed=target_name,
        )

    return outcome.failed(
        "close_app", reason or "the application did not close",
        app=app_name, matched=target_name,
    )


def _screen_find_element(description: str):
    """Find a named on-screen control using the live perception cache first."""
    desc = (description or "").strip()
    if not desc:
        return None
    try:
        from core.live_screen import live_screen
        gt = live_screen.locate_element(desc, allow_vision=False, allow_ocr_refine=False)
        if gt is not None and gt.element is not None:
            return gt.element
    except Exception as e:
        print(f"[ComputerControl] live tree lookup failed: {e}")
    return None


def _screen_find(description: str) -> tuple[int, int] | None:
    """Locate via live stream + normalized [0..1000] cloud bbox grounding."""
    try:
        from core.live_screen import live_screen
        gt = live_screen.locate_element(description, allow_vision=True, allow_ocr_refine=True)
        if gt is not None:
            return int(gt.point[0]), int(gt.point[1])
    except Exception as e:
        print(f"[ComputerControl] ⚠️ screen_find failed: {e}")
    return None


def _live_grounded_click(description: str, *, button: str = "left", clicks: int = 1) -> str:
    """Locate -> staleness check (with 1 live re-ground) -> tagged click -> live verify."""
    from core import screenact
    from core.input_arbiter import ActionCancelled, arbiter
    from core.live_screen import live_screen

    desc = (description or "").strip()
    if not desc:
        return "No element description provided."

    live_screen.ensure_started(wait_first_frame_s=0.6)
    live_screen.boost(6.0)

    try:
        with arbiter.action(f"screen_click:{desc[:24]}") as token:
            gt = live_screen.locate_element(desc, allow_vision=True, allow_ocr_refine=True, token=token)
            if gt is None:
                return f"Element not found on live screen: '{desc}'"

            # Staleness guard: never click outdated coordinates if UI shifted during inference
            fresh, why = live_screen.verify_fresh(gt)
            if not fresh:
                if why.startswith("yielded:"):
                    return f"Click cancelled ({why}) — user has control."
                print(f"[ComputerControl] ↻ Re-grounding '{desc}' (stale: {why})")
                gt = live_screen.locate_element(desc, allow_vision=True, allow_ocr_refine=True, token=token)
                if gt is None:
                    return f"Element disappeared after UI changed: '{desc}'"
                fresh2, why2 = live_screen.verify_fresh(gt)
                if not fresh2:
                    if why2.startswith("yielded:"):
                        return f"Click cancelled ({why2}) — user has control."
                    return f"Screen kept changing before click could land safely ({why2}); aborted."

            arbiter.check(token)
            target = (
                gt.element
                if gt.element is not None
                else screenact.Point(gt.point[0], gt.point[1], origin=gt.origin, label=gt.label or desc)
            )
            act = screenact.click(
                target,
                button=button,
                clicks=clicks,
                expect_process=gt.fg_app,
            )
            if not act.ok:
                return f"Click on '{desc}' blocked: {act.error or str(act)}"

            # Closed-loop live verification directly from the stream (no extra screenshot!)
            rep = live_screen.wait_for_change(
                gt.frame_id,
                since_hwnd=gt.fg_hwnd,
                since_title=gt.fg_title,
                region=gt.bbox,
                timeout_s=0.85,
                token=token,
            )
            warn = f" warn: {'; '.join(act.warnings)}" if act.warnings else ""
            verdict = f"verified ({rep.reason}, {rep.elapsed_ms:.0f}ms)" if rep.changed else "unverified (no visible change)"
            return (
                f"Clicked '{gt.label or desc}' at {act.point} "
                f"via {gt.origin} (conf={gt.confidence:.2f}) — {verdict}{warn}"
            )
    except ActionCancelled as e:
        return f"Action cancelled ({e.reason}) — yielded control."

def computer_control(
    parameters: dict,
    response=None,
    player=None,
    session_memory=None,
) -> str:
    """
    Dispatch table for all computer control actions.

    parameters keys (all optional unless noted):
      action        : (required) one of the actions listed below
      text          : text to type or paste
      x, y          : screen coordinates
      button        : 'left' | 'right' (default: left)
      keys          : hotkey string, e.g. 'ctrl+c'
      key           : single key name, e.g. 'enter'
      direction     : 'up' | 'down' | 'left' | 'right'
      amount        : scroll amount (default: 3)
      seconds       : wait duration
      title         : window title fragment for focus_window
      description   : natural-language element description for screen_find/click
      type          : data type for random_data
      field         : memory field name for user_data
      clear_first   : bool, clear field before typing (default: true)
      path          : save path for screenshot (must be inside home dir)

    Actions:
      type          — type text at cursor
      smart_type    — clear field + type (clipboard-backed)
      click         — left click
      double_click  — double left click
      right_click   — right click
      move          — move mouse
      drag          — click-drag between two points
      hotkey        — key combination
      press         — single key
      scroll        — scroll the wheel
      copy          — read clipboard
      paste         — write + paste clipboard
      screenshot    — capture screen (safe path only)
      wait          — sleep N seconds
      clear_field   — select-all + delete
      focus_window  — bring window to foreground
      screen_find   — AI element finder (returns x,y)
      screen_click  — AI element finder + click
      random_data   — generate fake form data
      user_data     — pull real data from memory
    """
    params = parameters or {}
    action = params.get("action", "").lower().strip()

    if not action:
        return "No action specified for computer_control."

    if player:
        # Terminal, not the HUD: the activity log is for the conversation and
        # for problems, not a receipt for every keystroke. See
        # core/outcome.is_problem().
        print(f"[ComputerControl] {action}")

    print(f"[ComputerControl] ▶ {action}  {params}")

    try:

        if action == "type":
            desc = (params.get("description") or "").strip()
            if desc:
                return _smart_type(params.get("text", ""), clear_first=False, description=desc)
            return _type(params.get("text", ""))

        if action == "smart_type":
            return _smart_type(
                params.get("text", ""),
                clear_first=params.get("clear_first", True),
                description=(params.get("description") or "").strip(),
            )

        if action in ("click", "left_click"):
            desc = (params.get("description") or "").strip()
            if desc:
                return _live_grounded_click(desc, button="left", clicks=1)
            return _click(params.get("x"), params.get("y"), "left", 1)

        if action == "double_click":
            desc = (params.get("description") or "").strip()
            if desc:
                return _live_grounded_click(desc, button="left", clicks=2)
            return _click(params.get("x"), params.get("y"), "left", 2)

        if action == "right_click":
            desc = (params.get("description") or "").strip()
            if desc:
                return _live_grounded_click(desc, button="right", clicks=1)
            return _click(params.get("x"), params.get("y"), "right", 1)

        if action in ("move", "hover"):
            desc = (params.get("description") or "").strip()
            if desc:
                from core import screenact
                from core.input_arbiter import ActionCancelled, arbiter
                from core.live_screen import live_screen
                try:
                    with arbiter.action("hover") as token:
                        gt = live_screen.locate_element(desc, token=token)
                        if gt is None:
                            return f"Element not found on live screen: '{desc}'"
                        act = screenact.hover(
                            gt.element if gt.element is not None
                            else screenact.Point(gt.point[0], gt.point[1], origin=gt.origin, label=gt.label)
                        )
                        return f"Mouse → {act.point} ({gt.label})" if act.ok else f"Move blocked: {act.error}"
                except ActionCancelled as e:
                    return f"Move aborted: {e.reason}"
            return _move(int(params.get("x", 0)), int(params.get("y", 0)))

        if action == "drag":
            return _drag(
                int(params.get("x1", 0)), int(params.get("y1", 0)),
                int(params.get("x2", 0)), int(params.get("y2", 0)),
            )

        if action == "hotkey":
            raw  = params.get("keys", "")
            keys = [k.strip() for k in raw.split("+")] if isinstance(raw, str) else raw
            return _hotkey(*keys)

        if action == "press":
            return _press(params.get("key", "enter"))

        if action == "scroll":
            return _scroll(
                direction=params.get("direction", "down"),
                amount=int(params.get("amount", 3)),
                description=(params.get("description") or "").strip(),
            )

        if action == "copy":
            return _clipboard_get()

        if action == "paste":
            return _clipboard_paste(params.get("text", ""))

        if action == "screenshot":
            return _screenshot(params.get("path"))

        if action == "screen_find":
            desc = params.get("description", "")
            from core.live_screen import live_screen
            gt = live_screen.locate_element(desc, allow_vision=True, allow_ocr_refine=True)
            if gt is not None:
                return f"{gt.point[0]},{gt.point[1]} ({gt.origin}, conf={gt.confidence:.2f}, {gt.label})"
            return "NOT_FOUND"

        if action == "screen_click":
            return _live_grounded_click(
                params.get("description", ""),
                button=str(params.get("button") or "left").lower(),
                clicks=int(params.get("clicks") or 1),
            )

        if action == "screen_state":
            from core.live_screen import live_screen
            live_screen.ensure_started(wait_first_frame_s=0.4)
            st = live_screen.stats()
            view = live_screen.get_view(force_fresh=False, budget_s=0.5, allow_ocr=False)
            return f"{live_screen.context_summary()} | stream={st} | ui={view.summary()}"

        if action == "stop":
            from core.input_arbiter import arbiter
            did = arbiter.cancel("stopped by command")
            return "Stopped active computer action." if did else "No active computer action was running."

        if action == "wait":
            from core.input_arbiter import ActionCancelled, arbiter
            secs = min(float(params.get("seconds", 1.0)), 30.0)
            try:
                with arbiter.action("wait") as token:
                    arbiter.sleep(secs, token)
                return f"Waited {secs}s"
            except ActionCancelled as e:
                return f"Wait stopped early ({e.reason})"

        if action == "clear_field":
            return _clear_field()

        if action == "focus_window":
            return _focus_window(params.get("title", ""))

        if action in ("close_app", "close_application", "quit_app"):
            return _close_app(
                params.get("app_name") or params.get("text") or "",
                confirmed_index=params.get("confirmed"),
            )

        if action == "random_data":
            dt     = params.get("type", "name")
            result = _random_data(dt)
            print(f"[ComputerControl] 🎲 random {dt} → {result}")
            return result

        if action == "user_data":
            field   = params.get("field", "name")
            profile = _user_profile()
            value   = profile.get(field, "")
            if not value:
                value = _random_data(field)
                print(f"[ComputerControl] ⚠️ No '{field}' in memory, using random: {value}")
            return value

        return f"Unknown action: '{action}'"

    except Exception as e:
        print(f"[ComputerControl] ❌ {action}: {e}")
        return f"computer_control '{action}' failed: {e}"


# ── Tool declaration (auto-discovered by core/action_loader.py) ──────────────
TOOL = {
    "name": "computer_control",
    "description": (
        "Direct live-grounded computer control: click, double_click, right_click, "
        "hover/move, drag, type, smart_type, hotkeys, scroll, screenshots, screen_state, "
        "stop, and CLOSE an application. "
        "PREFER passing 'description' (e.g. action='screen_click' or 'click', "
        "description='Save button in the top right toolbar') instead of guessing raw x,y "
        "pixels — EVARIS uses live screen streaming + accessibility trees + visual "
        "grounding to locate the exact element, checks freshness before clicking, and "
        "verifies the result on the live feed. "
        "If a tool returns 'aborted'/'yielded' (because the user moved the mouse, pressed "
        "a key, or hit Stop), stop immediately and report that control returned to the user. "
        "Use action='close_app' with 'app_name' whenever the user asks to "
        "close, quit or exit a program. To OPEN an application use open_app. "
        "ONLY act when explicitly instructed by the user."
    ),
    # Used in place of `description` only when a small model is on a tool
    # budget - Gemini still gets the full text. See providers/schema.py.
    "brief": (
        "Live-grounded computer control: pass description for click/screen_click/smart_type/hover, or x/y, hotkey, press, scroll, stop, screen_state, close_app (app_name)."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "action": {
                "type": "STRING",
                "description": "type | smart_type | click | double_click | right_click | hotkey | press | scroll | move | hover | drag | copy | paste | screenshot | wait | clear_field | focus_window | close_app | screen_find | screen_click | screen_state | stop | random_data | user_data"
            },
            "app_name": {
                "type": "STRING",
                "description": (
                    "For close_app: the application to close, named as the "
                    "user said it. Any application running on the machine "
                    "works - there is no fixed list. Never leave this empty."
                )
            },
            "confirmed": {
                "type": "BOOLEAN",
                "description": (
                    "For close_app: set true only after the tool asked which "
                    "application was meant AND the user answered. Pass their "
                    "answer in 'app_name'."
                )
            },
            "text": {
                "type": "STRING",
                "description": "Text to type or paste"
            },
            "x": {
                "type": "INTEGER",
                "description": "X coordinate"
            },
            "y": {
                "type": "INTEGER",
                "description": "Y coordinate"
            },
            "keys": {
                "type": "STRING",
                "description": "Key combination e.g. 'ctrl+c'"
            },
            "key": {
                "type": "STRING",
                "description": "Single key e.g. 'enter'"
            },
            "direction": {
                "type": "STRING",
                "description": "up | down | left | right"
            },
            "amount": {
                "type": "INTEGER",
                "description": "Scroll amount (default: 3)"
            },
            "seconds": {
                "type": "NUMBER",
                "description": "Seconds to wait"
            },
            "title": {
                "type": "STRING",
                "description": "Window title for focus_window"
            },
            "description": {
                "type": "STRING",
                "description": "Element description for screen_find/screen_click"
            },
            "type": {
                "type": "STRING",
                "description": "Data type for random_data"
            },
            "field": {
                "type": "STRING",
                "description": "Field for user_data: name|email|city"
            },
            "clear_first": {
                "type": "BOOLEAN",
                "description": "Clear field before typing (default: true)"
            },
            "path": {
                "type": "STRING",
                "description": "Save path for screenshot"
            }
        },
        "required": [
            "action"
        ]
    },
    "handler": computer_control,
}
