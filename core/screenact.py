"""
core/screenact.py — the hands. The twin of core/screenview.py, which is the eyes.

THE ONE RULE THIS FILE EXISTS TO ENFORCE
    A click lands on an ELEMENT, not on a coordinate a model made up.

    That sentence is the difference between a screen agent that works and one
    that occasionally buys something. A language model asked "where is the send
    button" answers with two numbers, and those two numbers are a guess made
    from a downscaled picture. When the guess is off by forty pixels it does not
    fail — it clicks whatever is forty pixels away, reports success, and there
    is no undo for a click.

    So the model's job is reduced to naming what it wants. Finding it is
    screenview's job, and it does that from the accessibility tree, which knows
    the exact rectangle. This module then acts on that rectangle. A raw
    coordinate can still be used — the vision fallback has to put one somewhere
    — but it arrives as a Point that must declare where it came from, and every
    result says which it was. Nothing here accepts an anonymous pair of numbers.

WHY PERCEPTION AND ACTUATION ARE SEPARATE FILES BUT THE SAME PAIR
    They share one contract and it is easy to break: every rectangle, every
    click, every drag in this project is in LOGICAL coordinates, the space the
    mouse is driven in, never the physical pixels a screenshot is made of.
    screenview converts on the way out. This file assumes that and converts
    nothing, which is why there is no scale factor anywhere below.

    Keeping them apart is what makes perception free of side effects: look() can
    be called in a loop, in a test, on a timer, and nothing moves.

WHAT IT REFUSES TO DO, AND WHY REFUSING IS THE FEATURE
    * A disabled control. Clicking one does nothing and the agent then believes
      it did something.
    * A control that is off screen. It needs scrolling into view first, and
      clicking where it "would be" hits whatever is actually there.
    * A control with no real area.
    * Typing into a field the operating system marks as secret. Not because a
      label said "password" — labels are in every language and can lie — but
      because the platform itself flagged it. This one is unconditional: there
      is no parameter that turns it off.
    * Anything at all, on a system that does not permit it. Wayland and an
      ungranted macOS both accept synthetic input and silently discard it, so
      here it is an honest failure instead of a click that never happened.

EVERY RESULT IS AN OBSERVATION, NOT AN INTENTION
    An Act says what was attempted, whether it went, and what could be checked.
    `ok` means the input was delivered. It does NOT mean the application did
    what you hoped — nothing at this layer can know that, and pretending
    otherwise is exactly the false success core/outcome.py was built to end.
    Whether the goal advanced is the executor's question, answered by looking
    again.

NO LANGUAGE, ANYWHERE
    Key names are ASCII identifiers from the pyautogui vocabulary plus aliases
    for what people actually say. Modifier names are mapped per platform, so
    "ctrl+s" is Command+S on a Mac without any caller knowing. Text is sent as
    CHARACTERS through each platform's Unicode input, never as key presses,
    because a key-press typist produces what a US keyboard produces and most of
    the world does not use one.
"""
from __future__ import annotations

import os
import platform as _platform
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Union

from core.input_arbiter import EVARIS_INPUT_MAGIC, ActionCancelled, arbiter
from core.lazyimport import LazyModule, installed
from core.screenview import Element

_HAS_PYAUTOGUI = installed("pyautogui")
_HAS_PYPERCLIP = installed("pyperclip")
_IS_WIN = _platform.system() == "Windows"

# Track any button or modifier EVARIS is holding so cancel/Stop releases it immediately.
_held_lock = threading.Lock()
_held_buttons: set[str] = set()
_held_vks: set[int] = set()


# ---------------------------------------------------------------------------
# Native Win32 SendInput backend (tagged with EVARIS_INPUT_MAGIC so the
# physical-input hook can tell EVARIS apart from the user with zero ambiguity)
# ---------------------------------------------------------------------------
if _IS_WIN:
    import ctypes as _ct
    from ctypes import wintypes as _wt

    _ULONG_PTR = _ct.c_size_t
    _INPUT_MOUSE = 0
    _INPUT_KEYBOARD = 1

    _MOUSEEVENTF_MOVE = 0x0001
    _MOUSEEVENTF_LEFTDOWN = 0x0002
    _MOUSEEVENTF_LEFTUP = 0x0004
    _MOUSEEVENTF_RIGHTDOWN = 0x0008
    _MOUSEEVENTF_RIGHTUP = 0x0010
    _MOUSEEVENTF_MIDDLEDOWN = 0x0020
    _MOUSEEVENTF_MIDDLEUP = 0x0040
    _MOUSEEVENTF_WHEEL = 0x0800
    _MOUSEEVENTF_HWHEEL = 0x1000
    _MOUSEEVENTF_VIRTUALDESK = 0x4000
    _MOUSEEVENTF_ABSOLUTE = 0x8000

    _KEYEVENTF_KEYUP = 0x0002
    _KEYEVENTF_EXTENDEDKEY = 0x0001

    _SM_XVIRTUALSCREEN = 76
    _SM_YVIRTUALSCREEN = 77
    _SM_CXVIRTUALSCREEN = 78
    _SM_CYVIRTUALSCREEN = 79

    class _WKEYBDINPUT(_ct.Structure):
        _fields_ = [
            ("wVk", _wt.WORD), ("wScan", _wt.WORD),
            ("dwFlags", _wt.DWORD), ("time", _wt.DWORD),
            ("dwExtraInfo", _ULONG_PTR),
        ]

    class _WMOUSEINPUT(_ct.Structure):
        _fields_ = [
            ("dx", _wt.LONG), ("dy", _wt.LONG),
            ("mouseData", _wt.DWORD), ("dwFlags", _wt.DWORD),
            ("time", _wt.DWORD), ("dwExtraInfo", _ULONG_PTR),
        ]

    class _WUNION(_ct.Union):
        _fields_ = [("ki", _WKEYBDINPUT), ("mi", _WMOUSEINPUT)]

    class _WINPUT(_ct.Structure):
        _anonymous_ = ("u",)
        _fields_ = [("type", _wt.DWORD), ("u", _WUNION)]

    class _WPT(_ct.Structure):
        _fields_ = [("x", _wt.LONG), ("y", _wt.LONG)]

    _win_u32 = _ct.WinDLL("user32", use_last_error=True)
    _win_u32.SendInput.argtypes = [_wt.UINT, _ct.POINTER(_WINPUT), _ct.c_int]
    _win_u32.SendInput.restype = _wt.UINT
    _win_u32.GetCursorPos.argtypes = [_ct.POINTER(_WPT)]
    _win_u32.GetCursorPos.restype = _wt.BOOL
    _win_u32.GetSystemMetrics.argtypes = [_ct.c_int]
    _win_u32.GetSystemMetrics.restype = _ct.c_int

    _BTN_FLAGS = {
        "left": (_MOUSEEVENTF_LEFTDOWN, _MOUSEEVENTF_LEFTUP),
        "right": (_MOUSEEVENTF_RIGHTDOWN, _MOUSEEVENTF_RIGHTUP),
        "middle": (_MOUSEEVENTF_MIDDLEDOWN, _MOUSEEVENTF_MIDDLEUP),
    }

    _WIN_VK = {
        "ctrl": 0x11, "lctrl": 0xA2, "rctrl": 0xA3,
        "shift": 0x10, "lshift": 0xA0, "rshift": 0xA1,
        "alt": 0x12, "lalt": 0xA4, "ralt": 0xA5,
        "winleft": 0x5B, "winright": 0x5C, "win": 0x5B,
        "enter": 0x0D, "tab": 0x09, "esc": 0x1B, "space": 0x20,
        "backspace": 0x08, "delete": 0x2E, "insert": 0x2D,
        "home": 0x24, "end": 0x23, "pageup": 0x21, "pagedown": 0x22,
        "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
        "capslock": 0x14, "numlock": 0x90, "scrolllock": 0x91,
        "printscreen": 0x2C, "prtsc": 0x2C, "pause": 0x13,
        "apps": 0x5D, "menu": 0x5D,
        "f1": 0x70, "f2": 0x71, "f3": 0x72, "f4": 0x73,
        "f5": 0x74, "f6": 0x75, "f7": 0x76, "f8": 0x77,
        "f9": 0x78, "f10": 0x79, "f11": 0x7A, "f12": 0x7B,
        "volumemute": 0xAD, "volumedown": 0xAE, "volumeup": 0xAF,
        "nexttrack": 0xB0, "prevtrack": 0xB1, "stop": 0xB2, "playpause": 0xB3,
        ";": 0xBA, "=": 0xBB, ",": 0xBC, "-": 0xBD, ".": 0xBE, "/": 0xBF,
        "`": 0xC0, "[": 0xDB, "\\": 0xDC, "]": 0xDD, "'": 0xDE,
    }
    _EXTENDED_VKS = frozenset({
        0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28,
        0x2D, 0x2E, 0x5B, 0x5C, 0x5D, 0xA3, 0xA5,
    })

    def _to_abs_virtual(x: int, y: int) -> tuple[int, int]:
        vx = _win_u32.GetSystemMetrics(_SM_XVIRTUALSCREEN)
        vy = _win_u32.GetSystemMetrics(_SM_YVIRTUALSCREEN)
        vw = max(1, _win_u32.GetSystemMetrics(_SM_CXVIRTUALSCREEN) - 1)
        vh = max(1, _win_u32.GetSystemMetrics(_SM_CYVIRTUALSCREEN) - 1)
        ax = int(round(((x - vx) * 65535.0) / float(vw)))
        ay = int(round(((y - vy) * 65535.0) / float(vh)))
        return max(0, min(65535, ax)), max(0, min(65535, ay))

    def _win_send(inputs: list[_WINPUT]) -> bool:
        if not inputs:
            return True
        arr = (_WINPUT * len(inputs))(*inputs)
        sent = _win_u32.SendInput(len(inputs), arr, _ct.sizeof(_WINPUT))
        return sent == len(inputs)

    def _win_cursor_pos() -> tuple[int, int]:
        pt = _WPT()
        if _win_u32.GetCursorPos(_ct.byref(pt)):
            return int(pt.x), int(pt.y)
        return 0, 0

    def _win_move_abs(x: int, y: int) -> bool:
        ax, ay = _to_abs_virtual(int(x), int(y))
        inp = _WINPUT(type=_INPUT_MOUSE)
        inp.mi = _WMOUSEINPUT(
            dx=ax, dy=ay, mouseData=0,
            dwFlags=_MOUSEEVENTF_MOVE | _MOUSEEVENTF_ABSOLUTE | _MOUSEEVENTF_VIRTUALDESK,
            time=0, dwExtraInfo=EVARIS_INPUT_MAGIC,
        )
        ok = _win_send([inp])
        if ok:
            arbiter.note_injected_cursor(int(x), int(y))
        return ok

    def _win_btn(button: str, down: bool) -> bool:
        pair = _BTN_FLAGS.get(button.lower(), _BTN_FLAGS["left"])
        flag = pair[0] if down else pair[1]
        inp = _WINPUT(type=_INPUT_MOUSE)
        inp.mi = _WMOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=flag,
                              time=0, dwExtraInfo=EVARIS_INPUT_MAGIC)
        ok = _win_send([inp])
        with _held_lock:
            if down:
                _held_buttons.add(button.lower())
            else:
                _held_buttons.discard(button.lower())
        return ok

    def _win_wheel(amount: int, *, horizontal: bool = False) -> bool:
        inp = _WINPUT(type=_INPUT_MOUSE)
        inp.mi = _WMOUSEINPUT(
            dx=0, dy=0, mouseData=int(amount) & 0xFFFFFFFF,
            dwFlags=_MOUSEEVENTF_HWHEEL if horizontal else _MOUSEEVENTF_WHEEL,
            time=0, dwExtraInfo=EVARIS_INPUT_MAGIC,
        )
        return _win_send([inp])

    def _key_to_vk(part: str) -> Optional[int]:
        p = str(part or "").strip().lower()
        if p in _WIN_VK:
            return _WIN_VK[p]
        if len(p) == 1 and ("a" <= p <= "z" or "0" <= p <= "9"):
            return ord(p.upper())
        return None

    def _win_vk(vk: int, *, down: bool) -> bool:
        flags = 0 if down else _KEYEVENTF_KEYUP
        if vk in _EXTENDED_VKS:
            flags |= _KEYEVENTF_EXTENDEDKEY
        inp = _WINPUT(type=_INPUT_KEYBOARD)
        inp.ki = _WKEYBDINPUT(wVk=vk, wScan=0, dwFlags=flags, time=0,
                              dwExtraInfo=EVARIS_INPUT_MAGIC)
        ok = _win_send([inp])
        with _held_lock:
            if down:
                _held_vks.add(vk)
            else:
                _held_vks.discard(vk)
        return ok

    def _win_hotkey(parts: list[str]) -> bool:
        vks = [_key_to_vk(p) for p in parts]
        if not vks or any(v is None for v in vks):
            return False
        pressed: list[int] = []
        try:
            for vk in vks:
                assert vk is not None
                if not _win_vk(vk, down=True):
                    return False
                pressed.append(vk)
                time.sleep(0.008)
            time.sleep(0.012)
        finally:
            for vk in reversed(pressed):
                _win_vk(vk, down=False)
        return True


def _release_all_held() -> None:
    """Release any mouse button or modifier EVARIS might still be holding."""
    if not _IS_WIN:
        return
    with _held_lock:
        buttons = list(_held_buttons)
        vks = list(_held_vks)
        _held_buttons.clear()
        _held_vks.clear()
    for b in buttons:
        try:
            pair = _BTN_FLAGS.get(b, _BTN_FLAGS["left"])
            inp = _WINPUT(type=_INPUT_MOUSE)
            inp.mi = _WMOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=pair[1],
                                  time=0, dwExtraInfo=EVARIS_INPUT_MAGIC)
            _win_send([inp])
        except Exception:
            pass
    for vk in reversed(vks):
        try:
            flags = _KEYEVENTF_KEYUP | (_KEYEVENTF_EXTENDEDKEY if vk in _EXTENDED_VKS else 0)
            inp = _WINPUT(type=_INPUT_KEYBOARD)
            inp.ki = _WKEYBDINPUT(wVk=vk, wScan=0, dwFlags=flags, time=0,
                                  dwExtraInfo=EVARIS_INPUT_MAGIC)
            _win_send([inp])
        except Exception:
            pass


arbiter.bind_release_callback(_release_all_held)


def _configure_pyautogui(module: Any) -> None:
    # Slamming the mouse into the top-left corner aborts whatever is running.
    # It is the only stop control that needs no software to be listening, which
    # makes it the only one that still works when everything else is wedged.
    module.FAILSAFE = True
    # Settling is this module's job and it does it deliberately, per action.
    # A blanket pause would be paid by every keystroke of a long paste.
    module.PAUSE = 0.0


pyautogui = LazyModule("pyautogui", _configure_pyautogui)
pyperclip = LazyModule("pyperclip")


# ---------------------------------------------------------------------------
# Timing.
#
# These are small on purpose. The executor waits for the SCREEN to settle after
# an action, which is a measurement; these are only the millisecond-scale
# waits that the input stack itself needs, and making them generous here would
# be paying twice.
# ---------------------------------------------------------------------------
MOVE_S = 0.16          # cursor travel, long enough for hover states to fire
HOVER_S = 0.05         # let a hover-activated control notice the cursor
AFTER_CLICK_S = 0.05
AFTER_KEY_S = 0.03
CLIPBOARD_S = 0.07     # the clipboard is asynchronous on every platform
ASCII_INTERVAL = 0.012


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Point:
    """A bare coordinate, and a statement of where it came from.

    `origin` is not decoration. When something clicks the wrong thing, the
    first question is whether the coordinate was read from the accessibility
    tree or guessed by a model, and a log that cannot answer that is a log that
    cannot be debugged. It also lets a caller apply a stricter policy to
    guessed points than to known ones without inspecting types.

    Accepted origins:
        "element"   the centre of a real control (built by from_element)
        "vision"    a model looked at a marked-up screenshot and chose a box
        "user"      a person pointed at it
        "relative"  computed from another element, e.g. a drag destination
    """

    x: int
    y: int
    origin: str = "vision"
    label: str = ""

    @staticmethod
    def from_element(el: Element) -> "Point":
        cx, cy = el.center
        return Point(cx, cy, origin="element", label=el.label)


Target = Union[Element, Point]


@dataclass
class Act:
    """What happened when we tried.

    Deliberately shaped like core/outcome.py's vocabulary without importing it:
    this layer reports facts, and the tool that called it turns those into the
    done / unverified / failed line the model reads. Two translations of the
    same event would be one too many.
    """

    ok: bool
    action: str
    detail: str = ""
    error: str = ""
    target: str = ""          # what we aimed at, in the screen's own language
    origin: str = ""          # where the coordinate came from
    point: tuple[int, int] = (0, 0)
    warnings: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.ok

    def __str__(self) -> str:
        head = self.action if self.ok else f"{self.action} FAILED"
        bits = [head]
        if self.target:
            bits.append(repr(self.target[:48]))
        if self.detail:
            bits.append(self.detail)
        if self.error:
            bits.append(f"({self.error})")
        if self.warnings:
            bits.append("warn: " + "; ".join(self.warnings))
        return " ".join(bits)


def _fail(action: str, error: str, **kw) -> Act:
    return Act(ok=False, action=action, error=error, **kw)


# ---------------------------------------------------------------------------
# Can this machine be driven at all?
#
# Asked once and cached. platform_support.detect() reads the environment and
# the OS, neither of which changes inside a session, and asking it before every
# keystroke would put a filesystem probe in the input path.
# ---------------------------------------------------------------------------
_support: Any = None
_support_lock = threading.Lock()


def _permitted() -> tuple[bool, str]:
    """(may we drive input, why not). Never raises."""
    global _support
    with _support_lock:
        if _support is None:
            try:
                from core import platform_support
                _support = platform_support.detect()
            except Exception:
                _support = False        # sentinel: could not tell, assume yes
    if _support is False or _support is None:
        return True, ""
    if getattr(_support, "can_control_input", True):
        return True, ""
    notes = "; ".join(getattr(_support, "notes", []) or [])
    return False, (notes or "this session does not permit programs to drive "
                            "the keyboard and mouse")


def available() -> tuple[bool, str]:
    """Is actuation possible here at all? ((True, "") when it is.)"""
    if not _IS_WIN and not _HAS_PYAUTOGUI:
        return False, "pyautogui is not installed. Run: pip install pyautogui"
    return _permitted()


# ---------------------------------------------------------------------------
# Aiming
# ---------------------------------------------------------------------------
def _screen_size() -> tuple[int, int]:
    if _IS_WIN:
        try:
            from core import screenview
            m = screenview.monitors()
            prim = m[1] if len(m) > 1 else m[0]
            if prim["width"] and prim["height"]:
                return int(prim["width"]), int(prim["height"])
        except Exception:
            pass
    try:
        w, h = pyautogui.size()
        return int(w), int(h)
    except Exception:
        return 0, 0


def _on_screen(x: int, y: int) -> bool:
    """Is this point on ANY monitor?

    The primary monitor alone was the old test, so every control on a second
    screen was refused as "outside the visible screen" — a whole display the
    agent could see in a window list and never touch.
    """
    try:
        from core import screenview
        rect = screenview.virtual_rect()
        left, top = int(rect["left"]), int(rect["top"])
        width, height = int(rect["width"]), int(rect["height"])
    except Exception:
        left, top = 0, 0
        width, height = _screen_size()
    if not (width and height):
        return True               # nobody could say; the OS clamps anyway
    return left <= x < left + width and top <= y < top + height


# ---------------------------------------------------------------------------
# The assistant's own windows are never a target
#
# The agent's HUD sits on the same desktop it works on, shows the goal and a log
# of every step, and is very often the window in front when a task starts. A
# click that lands on it, or keystrokes delivered while it has the keyboard, do
# something to the assistant instead of to the task — and a vision model shown
# the HUD is shown exactly the words it is looking for. So these two checks run
# before input is delivered, on every platform, and refuse rather than warn.
# ---------------------------------------------------------------------------
SELF_POINT = ("that spot is on the assistant's own window; bring the program "
              "the task is in to the front first")
SELF_FOCUS = ("the assistant's own window has the keyboard, so keys would go to "
              "the assistant; bring the program the task is in to the front "
              "first")


def _lands_on_self(x: int, y: int) -> bool:
    try:
        from core import screenview
        pid = screenview.window_pid_at(int(x), int(y))
        return bool(pid) and screenview.is_own_pid(pid)
    except Exception:
        return False


def _self_has_keyboard() -> bool:
    try:
        from core import screenview
        pid = screenview.foreground_pid()
        return bool(pid) and screenview.is_own_pid(pid)
    except Exception:
        return False


def _resolve(target: Target, action: str, *, for_typing: bool = False
             ) -> tuple[Optional[Point], Optional[Act]]:
    """A target to a point, or a refusal that says exactly what was wrong.

    Every guard here answers a failure that has actually been seen in screen
    agents, and each one is cheap: none of them costs a model call, a
    screenshot or a round trip.
    """
    if isinstance(target, Point):
        # A bare point has already skipped every check an element allows, which
        # is precisely why its origin is recorded and surfaced.
        if not _on_screen(target.x, target.y):
            return None, _fail(action, "that point is off the screen",
                               origin=target.origin, point=(target.x, target.y))
        return target, None

    el = target
    if el.width < 2 or el.height < 2:
        return None, _fail(action, "that control has no clickable area",
                           target=el.label, origin="element")

    if not el.enabled:
        return None, _fail(
            action,
            "that control is disabled, so clicking it would do nothing",
            target=el.label, origin="element")

    if for_typing and el.protected:
        # The one refusal with no override. See the module docstring.
        return None, _fail(
            action,
            "that is a password or other secret field; the user has to type "
            "in it themselves",
            target=el.label, origin="element")

    cx, cy = el.center
    if not _on_screen(cx, cy):
        return None, _fail(
            action,
            "that control is outside the visible screen; scroll it into view "
            "first",
            target=el.label, origin="element", point=(cx, cy))

    return Point.from_element(el), None


# A control this large is a container wearing a control's role: a page body, a
# canvas, an editor surface. Its centre is the middle of the screen and clicking
# there hits whatever happens to be under it. The aim is reported as imprecise
# rather than refused, because a maximised text editor really is one big field
# and clicking it to focus is a legitimate thing to want.
OVERSIZED_FRACTION = 0.6


def _aim_warnings(target: Target) -> list[str]:
    if not isinstance(target, Element):
        return []
    width, height = _screen_size()
    if not (width and height):
        return []
    if target.area >= OVERSIZED_FRACTION * width * height:
        return ["that control covers most of the screen, so its centre is not "
                "a precise place to click"]
    return []


def _occluding_process(point: Point) -> str:
    """The process owning whatever is actually at this point, when the platform
    will say cheaply. Empty string when it will not.

    A BEST EFFORT ON PURPOSE
        A control can be perfectly real, enabled and on screen and still be
        underneath something — a notification, a dropdown, a dialog that opened
        between the look and the click. Windows will name the window at a point
        for the cost of one call, which is worth taking.

        It is reported, never enforced. The check has false positives of its
        own (layered windows, a click-through overlay), and refusing to act on
        one would trade a rare misclick for a common refusal. The executor sees
        the warning next to the outcome and decides.
    """
    try:
        from core import screenview
        pid = screenview.window_pid_at(int(point.x), int(point.y))
        if not pid:
            return ""
        import psutil
        return str(psutil.Process(int(pid)).name() or "")
    except Exception:
        return ""


def _move_to(point: Point, *, duration: Optional[float] = None, token=None) -> None:
    """Smooth, interruptible ease-out cursor move; checks human takeover every ~8ms."""
    arbiter.check(token)
    dur = MOVE_S if duration is None else max(0.0, float(duration))
    if _IS_WIN:
        sx, sy = _win_cursor_pos()
        tx, ty = int(point.x), int(point.y)
        dist = ((tx - sx) ** 2 + (ty - sy) ** 2) ** 0.5
        if dist < 2.0 or dur <= 0.01:
            _win_move_abs(tx, ty)
            if HOVER_S:
                arbiter.sleep(HOVER_S, token)
            return
        # Adaptive snappy duration: short hop ~70ms, cross-screen ~150ms
        eff_dur = min(dur, max(0.06, 0.05 + dist / 14000.0)) if duration is None else dur
        steps = max(4, min(28, int(eff_dur / 0.008)))
        step_s = eff_dur / float(steps)
        for i in range(1, steps + 1):
            arbiter.check(token)
            t = i / float(steps)
            # Ease-out quadratic for natural deceleration onto the exact target
            e = 1.0 - (1.0 - t) * (1.0 - t)
            nx = int(round(sx + (tx - sx) * e))
            ny = int(round(sy + (ty - sy) * e))
            _win_move_abs(nx, ny)
            arbiter.sleep(step_s, token)
        if HOVER_S:
            arbiter.sleep(HOVER_S, token)
        return

    pyautogui.moveTo(point.x, point.y, duration=dur)
    if HOVER_S:
        arbiter.sleep(HOVER_S, token)


# ---------------------------------------------------------------------------
# Pointer
# ---------------------------------------------------------------------------
def click(target: Target, *, button: str = "left", clicks: int = 1,
          expect_process: str = "") -> Act:
    """Click a control.

    `expect_process` is the executable the caller believes owns this control.
    When given, and when the platform can answer, the process actually at that
    point is compared and a mismatch is attached as a warning. It is how "a
    notification slid over the button" stops being invisible.
    """
    action = {1: "click", 2: "double_click", 3: "triple_click"}.get(clicks, "click")
    if button == "right":
        action = "right_click"

    ok, why = available()
    if not ok:
        return _fail(action, why)

    point, refusal = _resolve(target, action)
    if refusal is not None:
        return refusal
    assert point is not None

    warnings: list[str] = _aim_warnings(target)
    try:
        with arbiter.action(action) as token:
            arbiter.check(token)
            _move_to(point, token=token)
            arbiter.check(token)

            if _lands_on_self(point.x, point.y):
                return _fail(action, SELF_POINT, target=point.label,
                             origin=point.origin, point=(point.x, point.y))

            if expect_process:
                actual = _occluding_process(point)
                if actual and _differs(actual, expect_process):
                    warnings.append(
                        f"the window at that point belongs to {actual}, not "
                        f"{expect_process}; something may be covering it")

            n = max(1, int(clicks))
            if _IS_WIN:
                btn = button.lower()
                for i in range(n):
                    arbiter.check(token)
                    _win_btn(btn, True)
                    time.sleep(0.015)
                    _win_btn(btn, False)
                    if i + 1 < n:
                        arbiter.sleep(0.055, token)
            else:
                pyautogui.click(button=button, clicks=n,
                                interval=0.06 if n > 1 else 0.0)
            arbiter.sleep(AFTER_CLICK_S, token)
    except ActionCancelled as e:
        return _fail(action, f"aborted: {e.reason}", target=point.label,
                     origin=point.origin, point=(point.x, point.y))
    except Exception as e:
        if type(e).__name__ == "FailSafeException":
            return _fail(action, "aborted by the mouse-corner failsafe",
                         target=point.label, origin=point.origin,
                         point=(point.x, point.y))
        return _fail(action, f"the click could not be delivered: {e}",
                     target=point.label, origin=point.origin,
                     point=(point.x, point.y))

    return Act(ok=True, action=action, target=point.label, origin=point.origin,
               point=(point.x, point.y), warnings=warnings,
               detail=f"at {point.x},{point.y}")


def double_click(target: Target, **kw) -> Act:
    return click(target, clicks=2, **kw)


def right_click(target: Target, **kw) -> Act:
    return click(target, button="right", **kw)


def hover(target: Target) -> Act:
    """Move the cursor onto something without pressing anything.

    Menus that open on hover, tooltips that hold the only readable label, a
    control that only appears once the row under the cursor lights up: all of
    them need this, and none of them needs a click that might commit to
    something.
    """
    ok, why = available()
    if not ok:
        return _fail("hover", why)
    point, refusal = _resolve(target, "hover")
    if refusal is not None:
        return refusal
    assert point is not None
    try:
        with arbiter.action("hover") as token:
            _move_to(point, token=token)
    except ActionCancelled as e:
        return _fail("hover", f"aborted: {e.reason}",
                     target=point.label, origin=point.origin)
    except Exception as e:
        return _fail("hover", f"the cursor could not be moved: {e}",
                     target=point.label, origin=point.origin)
    return Act(ok=True, action="hover", target=point.label, origin=point.origin,
               point=(point.x, point.y))


def drag(start: Target, end: Target, *, duration: float = 0.35) -> Act:
    ok, why = available()
    if not ok:
        return _fail("drag", why)

    a, refusal = _resolve(start, "drag")
    if refusal is not None:
        return refusal
    b, refusal = _resolve(end, "drag")
    if refusal is not None:
        return refusal
    assert a is not None and b is not None

    try:
        # The destination is checked before anything is pressed: a drag that
        # has started cannot be taken back halfway.
        if _lands_on_self(b.x, b.y):
            return _fail("drag", SELF_POINT, target=b.label, origin=b.origin)
        if _lands_on_self(a.x, a.y):
            return _fail("drag", SELF_POINT, target=a.label, origin=a.origin)

        with arbiter.action("drag") as token:
            _move_to(a, token=token)
            arbiter.check(token)
            if _IS_WIN:
                _win_btn("left", True)
                try:
                    arbiter.sleep(0.03, token)
                    _move_to(b, duration=max(0.1, duration), token=token)
                finally:
                    _win_btn("left", False)
            else:
                pyautogui.dragTo(b.x, b.y, duration=max(0.1, duration), button="left")
    except ActionCancelled as e:
        _release_all_held()
        return _fail("drag", f"aborted: {e.reason}", target=a.label, origin=a.origin)
    except Exception as e:
        _release_all_held()
        if type(e).__name__ == "FailSafeException":
            return _fail("drag", "aborted by the mouse-corner failsafe")
        return _fail("drag", f"the drag could not be delivered: {e}",
                     target=a.label, origin=a.origin)
    return Act(ok=True, action="drag", target=a.label, origin=a.origin,
               point=(b.x, b.y), detail=f"{a.x},{a.y} -> {b.x},{b.y}")


def draw_strokes(
    strokes: list[list[tuple[int, int]]],
    *,
    bounds: Optional[tuple[int, int, int, int]] = None,
    speed: str = "balanced",
    expect_hwnd: int = 0,
) -> Act:
    """Replay a list of polylines with sub-pixel-clamped, tagged Win32 SendInput.

    Designed for precision drawing in apps like MS Paint:
    * Every coordinate is clamped strictly inside `bounds` (cannot drift onto UI chrome).
    * Arc-length resampling keeps curves smooth without Paint's WM_MOUSEMOVE dropping corners.
    * Pen-down / pen-up settle delays prevent missed dots or phantom bridge lines.
    * Checks physical mouse/keyboard takeover, Stop, and foreground-window focus
      continuously; any interruption immediately lifts the left mouse button.
    """
    ok, why = available()
    if not ok:
        return _fail("draw_strokes", why)
    if not strokes:
        return _fail("draw_strokes", "no strokes to draw")

    from core.stroke_engine import resample_stroke_px

    sp = (speed or "balanced").strip().lower()
    if sp == "fast":
        step_px, pt_delay, down_settle, up_settle, jump_settle = 5.0, 0.0007, 0.005, 0.006, 0.005
    elif sp == "precise":
        step_px, pt_delay, down_settle, up_settle, jump_settle = 2.0, 0.0020, 0.009, 0.009, 0.008
    else:
        step_px, pt_delay, down_settle, up_settle, jump_settle = 3.0, 0.0012, 0.007, 0.008, 0.006

    def _clamp(x: int, y: int) -> tuple[int, int]:
        if bounds is None:
            return int(x), int(y)
        bl, bt, bw, bh = bounds
        return (
            max(bl, min(bl + max(1, bw - 1), int(x))),
            max(bt, min(bt + max(1, bh - 1), int(y))),
        )

    def _fg_matches() -> bool:
        if not (_IS_WIN and expect_hwnd):
            return True
        try:
            return int(_win_u32.GetForegroundWindow() or 0) == int(expect_hwnd)
        except Exception:
            return True

    drawn_strokes = 0
    drawn_points = 0
    t0 = time.monotonic()

    try:
        with arbiter.action("paint_draw") as token:
            for stroke in strokes:
                arbiter.check(token)
                if not _fg_matches():
                    _release_all_held()
                    return Act(
                        ok=False,
                        action="draw_strokes",
                        error=f"aborted: Paint lost focus after {drawn_strokes}/{len(strokes)} strokes",
                        detail=f"{drawn_strokes} strokes, {drawn_points} pts",
                    )

                clamped = [_clamp(px, py) for px, py in stroke]
                dense = resample_stroke_px(clamped, step_px=step_px)
                if len(dense) < 2:
                    continue

                sx, sy = dense[0]
                if _lands_on_self(sx, sy):
                    return _fail("draw_strokes", SELF_POINT, point=(sx, sy))

                # Travel pen-up cleanly to stroke start
                if _IS_WIN:
                    _win_move_abs(sx, sy)
                else:
                    pyautogui.moveTo(sx, sy, duration=0.0)
                time.sleep(jump_settle)
                arbiter.check(token)

                # Pen-down -> trace exact resampled curve -> pen-up
                if _IS_WIN:
                    _win_btn("left", True)
                else:
                    pyautogui.mouseDown(button="left")
                try:
                    time.sleep(down_settle)
                    for px, py in dense[1:]:
                        arbiter.check(token)
                        cx, cy = _clamp(px, py)
                        if _IS_WIN:
                            _win_move_abs(cx, cy)
                        else:
                            pyautogui.moveTo(cx, cy, duration=0.0)
                        drawn_points += 1
                        if pt_delay > 0:
                            time.sleep(pt_delay)
                finally:
                    if _IS_WIN:
                        _win_btn("left", False)
                    else:
                        pyautogui.mouseUp(button="left")
                time.sleep(up_settle)
                drawn_strokes += 1

    except ActionCancelled as e:
        _release_all_held()
        return Act(
            ok=False,
            action="draw_strokes",
            error=f"aborted: {e.reason} after {drawn_strokes}/{len(strokes)} strokes",
            detail=f"{drawn_strokes} strokes, {drawn_points} pts in {time.monotonic() - t0:.1f}s",
        )
    except Exception as e:
        _release_all_held()
        return _fail(
            "draw_strokes",
            f"drawing stopped: {e} after {drawn_strokes}/{len(strokes)} strokes",
            detail=f"{drawn_strokes} strokes, {drawn_points} pts",
        )

    elapsed = time.monotonic() - t0
    return Act(
        ok=True,
        action="draw_strokes",
        detail=f"{drawn_strokes} strokes, {drawn_points} pts in {elapsed:.1f}s",
    )


# What one notch of a mouse wheel is, in the unit each platform's scroll call
# counts in. pyautogui passes its number straight through, and the three
# platforms read it three different ways:
#
#     Windows   wheel delta; one notch is 120 (WHEEL_DELTA)
#     macOS     lines; a notch is about three
#     X11       button 4/5 clicks; one click is one notch
#
# The old code sent 120 everywhere, which was right on Windows and asked macOS
# for 360 lines and X11 for 360 separate wheel clicks per notch.
_NOTCH = {"windows": 120, "mac": 3, "linux": 1}


def _wheel(direction: str, notches: int) -> None:
    """Turn the wheel `notches` times, in any of the four directions."""
    d = direction.strip().lower()
    horizontal = d.startswith(("l", "r"))
    # Up and right are positive on every platform's scroll API.
    sign = 1 if d.startswith(("u", "r")) else -1
    amount = sign * notches * _NOTCH.get(_OS, 1)
    if _IS_WIN:
        # Tagged native SendInput wheel/hwheel (no pyautogui mis-scaling or untagged event)
        _win_wheel(amount, horizontal=horizontal)
        return
    if not horizontal:
        pyautogui.scroll(amount)
        return
    pyautogui.hscroll(amount)


def scroll(direction: str = "down", amount: int = 3, *,
           target: Optional[Target] = None) -> Act:
    """Scroll, optionally with the cursor parked over a particular container.

    Where the cursor is matters: a page with a scrollable sidebar scrolls
    whichever of the two the pointer is over, and an agent that scrolls the
    wrong panel then reports that the item it wanted is still not visible.
    """
    ok, why = available()
    if not ok:
        return _fail("scroll", why)

    label, origin = "", ""
    clicks = max(1, min(60, int(amount or 3)))
    try:
        with arbiter.action("scroll") as token:
            if target is not None:
                point, refusal = _resolve(target, "scroll")
                if refusal is not None:
                    return refusal
                assert point is not None
                label, origin = point.label, point.origin
                _move_to(point, token=token)
                if _lands_on_self(point.x, point.y):
                    return _fail("scroll", SELF_POINT, target=label, origin=origin)
            arbiter.check(token)
            _wheel(str(direction or "down"), clicks)
            arbiter.sleep(AFTER_KEY_S, token)
    except ActionCancelled as e:
        return _fail("scroll", f"aborted: {e.reason}", target=label, origin=origin)
    except Exception as e:
        return _fail("scroll", f"the scroll could not be delivered: {e}")

    return Act(ok=True, action="scroll", target=label, origin=origin,
               detail=f"{direction} x{clicks}")


# ---------------------------------------------------------------------------
# Keyboard
#
# The alias table maps what people and models actually write onto what
# pyautogui accepts. Everything in it is an ASCII identifier, not a word in
# anybody's language: "enter" is the name of a key in the library's vocabulary,
# the same way "Button" is the name of a role in UIA's.
# ---------------------------------------------------------------------------
_OS = {"Windows": "windows", "Darwin": "mac"}.get(_platform.system(), "linux")

_KEY_ALIASES = {
    "return": "enter", "cr": "enter", "newline": "enter",
    "escape": "esc",
    "del": "delete", "ins": "insert",
    "pgup": "pageup", "pgdn": "pagedown", "pagedn": "pagedown",
    "control": "ctrl", "ctl": "ctrl",
    "option": "alt", "opt": "alt",
    "cmd": "command", "meta": "command", "apple": "command",
    "super": "winleft", "win": "winleft", "windows": "winleft", "start": "winleft",
    "spacebar": "space", "spc": "space",
    "caps": "capslock",
    "back": "backspace", "bksp": "backspace",
    "arrowup": "up", "arrowdown": "down",
    "arrowleft": "left", "arrowright": "right",
}


def normalise_key(name: str) -> str:
    """One key name, in pyautogui's vocabulary, correct for this platform.

    The platform swap is the point. A caller writes "ctrl+s" once and it is
    Command+S on macOS and Control+S everywhere else, so no plugin, prompt or
    plan ever has to branch on the operating system to save a file.

    That promise was only half kept: "cmd" became Control off the Mac, but
    "ctrl" stayed Control ON the Mac, so every "ctrl+s", "ctrl+a" and "ctrl+v" a
    planner wrote did nothing there. "ctrl" and "cmd" are now both the
    platform's shortcut modifier. The rare shortcut that needs the physical
    Control key on a Mac is written "macctrl".
    """
    key = str(name or "").strip().lower()
    if key == "macctrl":
        return "ctrl"
    key = _KEY_ALIASES.get(key, key)
    if key in ("ctrl", "command"):
        return "command" if _OS == "mac" else "ctrl"
    if key == "winleft" and _OS == "mac":
        key = "command"
    return key


def press(keys: str, *, presses: int = 1) -> Act:
    """A key or a chord: "enter", "esc", "ctrl+s", "alt+tab", "ctrl+shift+n"."""
    ok, why = available()
    if not ok:
        return _fail("press", why)

    parts = [normalise_key(k) for k in re.split(r"[+\s]+", str(keys or "")) if k.strip()]
    if not parts:
        return _fail("press", "no key was given")
    if _self_has_keyboard():
        return _fail("press", SELF_FOCUS, target="+".join(parts))

    presses = max(1, min(50, int(presses or 1)))
    try:
        with arbiter.action("press") as token:
            for _ in range(presses):
                arbiter.check(token)
                used_win = False
                if _IS_WIN:
                    used_win = _win_hotkey(parts)
                if not used_win:
                    if len(parts) == 1:
                        pyautogui.press(parts[0])
                    else:
                        pyautogui.hotkey(*parts)
                arbiter.sleep(AFTER_KEY_S, token)
    except ActionCancelled as e:
        _release_all_held()
        return _fail("press", f"aborted: {e.reason}", target="+".join(parts))
    except Exception as e:
        _release_all_held()
        if type(e).__name__ == "FailSafeException":
            return _fail("press", "aborted by the mouse-corner failsafe")
        return _fail("press", f"the keystroke could not be delivered: {e}")

    shown = "+".join(parts)
    return Act(ok=True, action="press", target=shown,
               detail=shown if presses == 1 else f"{shown} x{presses}")


# ---------------------------------------------------------------------------
# Typing
# ---------------------------------------------------------------------------
def _is_ascii(text: str) -> bool:
    try:
        text.encode("ascii")
        return True
    except Exception:
        return False


def type_text(text: str, *, target: Optional[Target] = None,
              clear_first: bool = False) -> Act:
    """Type into the focused field, or into `target` after clicking it.

    TEXT IS SENT AS CHARACTERS, NOT AS KEYS
        pyautogui types by pressing the keys a US keyboard would need, and asks
        the active layout which key that is — then adds Shift whenever the
        character needs Shift on a US keyboard. Measured on a Turkish Q layout:
        "@" went out as Ctrl+Alt+Shift+Q and '"' as Shift+the key left of 1,
        both wrong characters, silently. A web address with an @ in it could not
        be typed at all. The same happens on German, French, Nordic and most
        other layouts, and on every non-Latin one.

        So text never goes through key presses. Each platform has a way to
        deliver a character itself, independent of the layout:

            Windows   SendInput with KEYEVENTF_UNICODE
            macOS     a keyboard event carrying a Unicode string
            X11       xdotool type, when it is installed

        When that route is unavailable the clipboard carries it instead, and
        the clipboard the user had is put back afterwards.

    CLEARING A FIELD NEEDS A FIELD
        `clear_first` selects everything and deletes it. With a named field it
        empties that field. Without one it would select all of whatever has the
        keyboard — every file in a folder window, a whole document — and delete
        it. So without a target nothing is cleared, and the result says so.

    A field the platform marks as secret is refused before any of this, and
    that refusal has no override.
    """
    ok, why = available()
    if not ok:
        return _fail("type", why)

    text = str(text if text is not None else "")
    label, origin = "", ""
    warnings: list[str] = []

    try:
        with arbiter.action("type") as token:
            if target is not None:
                point, refusal = _resolve(target, "type", for_typing=True)
                if refusal is not None:
                    return refusal
                assert point is not None
                label, origin = point.label, point.origin
                clicked = click(target)
                if not clicked.ok:
                    return _fail("type", f"the field could not be focused: {clicked.error}",
                                 target=label, origin=origin)
                arbiter.sleep(HOVER_S, token)
            elif _self_has_keyboard():
                return _fail("type", SELF_FOCUS)

            if clear_first:
                if target is None:
                    warnings.append("nothing was cleared first, because no field was "
                                    "named and select-all would have hit whatever has "
                                    "the keyboard")
                else:
                    cleared = press("ctrl+a")
                    if cleared.ok:
                        press("delete")

            arbiter.check(token)
            how, error = _deliver_text(text)
    except ActionCancelled as e:
        _release_all_held()
        return _fail("type", f"aborted: {e.reason}", target=label, origin=origin)
    except Exception as e:
        _release_all_held()
        if type(e).__name__ == "FailSafeException":
            return _fail("type", "aborted by the mouse-corner failsafe")
        how, error = "", str(e)
    if error:
        return _fail("type", f"the text could not be typed: {error}",
                     target=label, origin=origin)

    shown = text if len(text) <= 40 else text[:40] + "..."
    return Act(ok=True, action="type", target=label, origin=origin,
               warnings=warnings,
               detail=f"typed {shown!r} ({len(text)} chars, {how})")


def _deliver_text(text: str) -> tuple[str, str]:
    """(how it was delivered, "") or ("", why it could not be)."""
    if not text:
        return "nothing to type", ""
    reasons: list[str] = []
    native = {"windows": _type_windows, "mac": _type_mac,
              "linux": _type_linux}.get(_OS)
    if native is not None:
        try:
            problem = native(text)
        except Exception as e:
            problem = str(e)
        if problem is None:
            return "unicode input", ""
        reasons.append(problem)

    problem = _paste(text)
    if problem is None:
        return "clipboard", ""
    reasons.append(problem)

    # The last resort, and only for plain ASCII: key presses, which are right
    # on a US layout and may alter symbols on others. Said in the result.
    if _is_ascii(text):
        pyautogui.write(text, interval=ASCII_INTERVAL)
        return "key presses (symbols may differ on non-US keyboard layouts)", ""
    return "", "; ".join(reasons)


def _type_windows(text: str) -> Optional[str]:
    """SendInput with KEYEVENTF_UNICODE. None on success, else why not.

    Every character goes as its UTF-16 code units, so a character outside the
    Basic Multilingual Plane (most emoji) travels as its surrogate pair, which
    is exactly what the receiving window expects. Line breaks and tabs are sent
    as the real Enter and Tab keys: a Unicode "\\n" is not a keystroke to most
    applications.
    """
    import ctypes
    from ctypes import wintypes

    ulong_ptr = ctypes.c_size_t

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD),
                    ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                    ("dwExtraInfo", ulong_ptr)]

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG),
                    ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                    ("time", wintypes.DWORD), ("dwExtraInfo", ulong_ptr)]

    class _UNION(ctypes.Union):
        # MOUSEINPUT is the largest member, and the union has to be that size
        # or SendInput rejects every record with ERROR_INVALID_PARAMETER.
        _fields_ = [("ki", KEYBDINPUT), ("mi", MOUSEINPUT)]

    class INPUT(ctypes.Structure):
        _anonymous_ = ("u",)
        _fields_ = [("type", wintypes.DWORD), ("u", _UNION)]

    INPUT_KEYBOARD, KEYUP, UNICODE = 1, 0x0002, 0x0004
    VK_RETURN, VK_TAB = 0x0D, 0x09

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int)
    user32.SendInput.restype = wintypes.UINT

    records: list[INPUT] = []

    def key(vk: int = 0, scan: int = 0, flags: int = 0) -> None:
        record = INPUT(type=INPUT_KEYBOARD)
        record.ki = KEYBDINPUT(wVk=vk, wScan=scan, dwFlags=flags, time=0,
                               dwExtraInfo=EVARIS_INPUT_MAGIC)
        records.append(record)

    for ch in text.replace("\r\n", "\n").replace("\r", "\n"):
        if ch == "\n" or ch == "\t":
            vk = VK_RETURN if ch == "\n" else VK_TAB
            key(vk=vk)
            key(vk=vk, flags=KEYUP)
            continue
        data = ch.encode("utf-16-le")
        for i in range(0, len(data), 2):
            unit = int.from_bytes(data[i:i + 2], "little")
            key(scan=unit, flags=UNICODE)
            key(scan=unit, flags=UNICODE | KEYUP)

    # In batches, with a breath between them: an application reading its
    # message queue slowly drops characters from one enormous burst.
    batch = 64
    for start in range(0, len(records), batch):
        if arbiter.is_cancelled():
            raise ActionCancelled(arbiter.stop_reason or "stopped by user")
        chunk = records[start:start + batch]
        array = (INPUT * len(chunk))(*chunk)
        sent = user32.SendInput(len(chunk), array, ctypes.sizeof(INPUT))
        if sent != len(chunk):
            return (f"Windows accepted {sent} of {len(chunk)} input records "
                    f"(error {ctypes.get_last_error()})")
        time.sleep(0.01)
    return None


def _type_mac(text: str) -> Optional[str]:
    """Quartz keyboard events carrying Unicode strings. None on success."""
    import Quartz

    RETURN, TAB = 36, 48          # virtual key codes; positions, not letters

    def post_string(chunk: str) -> None:
        units = len(chunk.encode("utf-16-le")) // 2
        for down in (True, False):
            event = Quartz.CGEventCreateKeyboardEvent(None, 0, down)
            Quartz.CGEventKeyboardSetUnicodeString(event, units, chunk)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)
        time.sleep(0.008)

    def post_key(code: int) -> None:
        for down in (True, False):
            Quartz.CGEventPost(Quartz.kCGHIDEventTap,
                               Quartz.CGEventCreateKeyboardEvent(None, code, down))
        time.sleep(0.008)

    # macOS reads at most 20 UTF-16 units from one event, so text goes in short
    # runs that never split a character.
    run = ""
    for ch in text.replace("\r\n", "\n").replace("\r", "\n"):
        if ch in "\n\t":
            if run:
                post_string(run)
                run = ""
            post_key(RETURN if ch == "\n" else TAB)
            continue
        if len((run + ch).encode("utf-16-le")) // 2 > 16:
            post_string(run)
            run = ""
        run += ch
    if run:
        post_string(run)
    return None


def _type_linux(text: str) -> Optional[str]:
    """xdotool on X11. None on success, else why not."""
    import shutil
    import subprocess

    if os.environ.get("WAYLAND_DISPLAY") and not os.environ.get("DISPLAY"):
        return "a Wayland session does not accept typed input from programs"
    tool = shutil.which("xdotool")
    if not tool:
        return "xdotool is not installed"
    result = subprocess.run(
        [tool, "type", "--clearmodifiers", "--delay", "8", "--", text],
        capture_output=True, timeout=max(10.0, len(text) * 0.05))
    if result.returncode != 0:
        return (result.stderr or b"").decode("utf-8", "replace").strip() \
            or f"xdotool exited with {result.returncode}"
    return None


def _paste(text: str) -> Optional[str]:
    """Put `text` in the field through the clipboard. None on success, else why not."""
    if not _HAS_PYPERCLIP:
        return "pyperclip is not installed. Run: pip install pyperclip"

    previous = None
    try:
        previous = pyperclip.paste()
    except Exception:
        previous = None

    try:
        pyperclip.copy(text)
    except Exception as e:
        return f"the clipboard could not be written: {e}"

    time.sleep(CLIPBOARD_S)
    try:
        if not (_IS_WIN and _win_hotkey(["ctrl", "v"])):
            pyautogui.hotkey(normalise_key("ctrl"), "v")
        time.sleep(CLIPBOARD_S * 2)
    finally:
        # Restored in a finally block on purpose: a failed paste is no reason
        # to also keep somebody else's text on the user's clipboard. An empty
        # reading is not restored, because text is all pyperclip can read: an
        # image on the clipboard reads as "" and writing "" back would erase it.
        if previous:
            try:
                pyperclip.copy(previous)
            except Exception:
                pass
    return None


# ---------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------
def _differs(a: str, b: str) -> bool:
    from core.appidentity import fold
    sa = fold(str(a).rsplit(".", 1)[0])
    sb = fold(str(b).rsplit(".", 1)[0])
    if not sa or not sb:
        return False
    return sa not in sb and sb not in sa


def focus_app(name: str) -> Act:
    """Bring an application's window to the front, by name, on any platform.

    Delegated to core/appidentity.py rather than reimplemented: that module
    already matches a spoken name against what is actually running, already
    knows the Windows foreground-lock dance, and already refuses to touch the
    assistant's own processes. Two implementations of "which app did they
    mean" would be one too many, and the second one would be the one without
    the guards.
    """
    ok, why = available()
    if not ok:
        return _fail("focus_app", why)
    try:
        from core import appidentity
        matches = appidentity.running(name)
        if not matches:
            return _fail("focus_app", f"nothing called {name!r} appears to be running",
                         target=name)
        if appidentity.focus(matches[0]):
            return Act(ok=True, action="focus_app", target=name,
                       detail="window raised")
        return _fail("focus_app",
                     "the window could not be raised; the system refused the "
                     "request", target=name)
    except Exception as e:
        return _fail("focus_app", f"the window could not be raised: {e}", target=name)


# ---------------------------------------------------------------------------
# Self test — `python -m core.screenact`
#
# It moves the mouse and it never presses anything. That is the only honest way
# to check aim: a probe that clicks to prove it can click has already done the
# thing you were trying to find out whether it should do.
# ---------------------------------------------------------------------------
def _self_test() -> None:
    from core import screenview

    ok, why = available()
    print(f"actuation available: {ok}" + (f" ({why})" if why else ""))
    print(f"platform key mapping: ctrl+s -> "
          f"{'+'.join(normalise_key(k) for k in ('ctrl', 's'))}")
    print(f"                      cmd+q  -> "
          f"{'+'.join(normalise_key(k) for k in ('cmd', 'q'))}")
    if not ok:
        return

    view = screenview.look()
    print(f"\n{view.summary()}")

    buttons = [el for el in view.elements if el.interactable]
    if not buttons:
        print("nothing interactable to aim at; open a window with buttons in it")
        return

    # A named control of ordinary size. Picking the LARGEST was the first
    # version and it picked a full-window content surface every time, which is
    # exactly the target this module warns about rather than a fair test of aim.
    named = [el for el in buttons if el.label and el.area < 120_000] or buttons
    biggest = max(named, key=lambda el: el.area)
    print(f"\naiming at [{biggest.eid}] {biggest.role} {biggest.label[:50]!r} "
          f"rect={biggest.rect}")
    result = hover(biggest)
    print(f"  {result}")

    print("\nguards (nothing is clicked):")
    disabled = Element(999, screenview.ROLE_BUTTON, "pretend", "", 10, 10, 40, 20,
                       enabled=False)
    print(f"  disabled control -> {click(disabled)}")
    secret = Element(998, screenview.ROLE_EDIT, "pretend", "", 10, 10, 40, 20,
                     protected=True)
    print(f"  secret field     -> {type_text('hunter2', target=secret)}")
    offscreen = Element(997, screenview.ROLE_BUTTON, "pretend", "",
                        -5000, -5000, 40, 20)
    print(f"  off screen       -> {click(offscreen)}")

    # Resolved but NOT clicked. A self test that proves it can click by
    # clicking has already done the thing you were checking whether it should
    # do, and at these coordinates that would be a click on the user's desktop.
    guessed = Point(120, 120, origin="vision", label="a box a model chose")
    resolved, refusal = _resolve(guessed, "click")
    verdict = refusal.error if refusal else f"allowed, origin={resolved.origin}"
    print(f"  guessed point    -> {verdict}   [resolved only, not clicked]")


if __name__ == "__main__":
    _self_test()
