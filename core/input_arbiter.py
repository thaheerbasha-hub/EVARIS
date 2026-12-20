"""core/input_arbiter.py — shared cancellation, instant Stop, and physical input priority.

Every automated mouse or keyboard action runs inside an `arbiter.action(...)`
lease. While a lease is active on Windows, lightweight low-level hooks
(`WH_MOUSE_LL` and `WH_KEYBOARD_LL`) watch for genuine *physical* human input:

* Every synthetic event EVARIS sends via Win32 `SendInput` is tagged with
  `dwExtraInfo = EVARIS_INPUT_MAGIC` (and Windows also sets the `INJECTED`
  bit). The hook ignores those completely.
* Any non-injected mouse click, wheel tick, key press, or mouse movement past
  a small jitter threshold immediately cancels the active lease, releases any
  held mouse buttons or modifier keys, and yields control back to the user in
  a few milliseconds.
* When no lease is active, the hooks are NOT installed — zero global hook
  overhead during idle desktop use and zero interference with games or apps.

`arbiter.cancel(reason)` is also triggered by the Stop button, Escape,
`EvarisLive.interrupt()`, and superseding user commands.
"""
from __future__ import annotations

import ctypes
import platform
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Optional

_IS_WIN = platform.system() == "Windows"

# Magic tag stamped into INPUT.dwExtraInfo for all EVARIS synthetic input.
# ("EVAR" in ASCII)
EVARIS_INPUT_MAGIC = 0x45564152

# Ignore sub-10px desk vibrations while still yielding instantly to a real move.
_MOUSE_YIELD_PX = 12


class ActionCancelled(RuntimeError):
    """Raised when an ongoing computer action is stopped or yielded to the user."""

    def __init__(self, reason: str = "cancelled"):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class ActionToken:
    """Snapshot identifying one action lease; invalidated by cancel/supersede."""
    epoch: int
    name: str
    started_at: float


# ---------------------------------------------------------------------------
# Win32 low-level input watcher (active ONLY while an action lease is held)
# ---------------------------------------------------------------------------
if _IS_WIN:
    from ctypes import wintypes

    _WH_KEYBOARD_LL = 13
    _WH_MOUSE_LL = 14
    _WM_MOUSEMOVE = 0x0200
    _WM_LBUTTONDOWN = 0x0201
    _WM_RBUTTONDOWN = 0x0204
    _WM_MBUTTONDOWN = 0x0207
    _WM_MOUSEWHEEL = 0x020A
    _WM_MOUSEHWHEEL = 0x020E
    _WM_XBUTTONDOWN = 0x020B
    _WM_KEYDOWN = 0x0100
    _WM_SYSKEYDOWN = 0x0104
    _WM_QUIT = 0x0012
    _WM_USER_QUIT = 0x0401
    _PM_REMOVE = 0x0001
    _QS_ALLINPUT = 0x04FF

    _LLMHF_INJECTED = 0x00000001
    _LLMHF_LOWER_IL_INJECTED = 0x00000002
    _LLKHF_INJECTED = 0x00000010
    _LLKHF_LOWER_IL_INJECTED = 0x00000002

    _VK_ESCAPE = 0x1B

    _LRESULT = ctypes.c_ssize_t
    _ULONG_PTR = ctypes.c_size_t
    _HHOOK = ctypes.c_void_p

    class _POINT(ctypes.Structure):
        _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]

    class _MSLLHOOKSTRUCT(ctypes.Structure):
        _fields_ = [
            ("pt", _POINT),
            ("mouseData", wintypes.DWORD),
            ("flags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", _ULONG_PTR),
        ]

    class _KBDLLHOOKSTRUCT(ctypes.Structure):
        _fields_ = [
            ("vkCode", wintypes.DWORD),
            ("scanCode", wintypes.DWORD),
            ("flags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", _ULONG_PTR),
        ]

    class _MSG(ctypes.Structure):
        _fields_ = [
            ("hwnd", wintypes.HWND),
            ("message", wintypes.UINT),
            ("wParam", wintypes.WPARAM),
            ("lParam", wintypes.LPARAM),
            ("time", wintypes.DWORD),
            ("pt", _POINT),
        ]

    _HOOKPROC = ctypes.WINFUNCTYPE(_LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)

    _u32 = ctypes.WinDLL("user32", use_last_error=True)
    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)

    _u32.SetWindowsHookExW.argtypes = [ctypes.c_int, _HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD]
    _u32.SetWindowsHookExW.restype = _HHOOK
    _u32.UnhookWindowsHookEx.argtypes = [_HHOOK]
    _u32.UnhookWindowsHookEx.restype = wintypes.BOOL
    _u32.CallNextHookEx.argtypes = [_HHOOK, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
    _u32.CallNextHookEx.restype = _LRESULT
    _u32.GetMessageW.argtypes = [ctypes.POINTER(_MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
    _u32.GetMessageW.restype = ctypes.c_int
    _u32.PeekMessageW.argtypes = [ctypes.POINTER(_MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT]
    _u32.PeekMessageW.restype = wintypes.BOOL
    _u32.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    _u32.PostThreadMessageW.restype = wintypes.BOOL
    _u32.GetCursorPos.argtypes = [ctypes.POINTER(_POINT)]
    _u32.GetCursorPos.restype = wintypes.BOOL
    _k32.GetCurrentThreadId.argtypes = []
    _k32.GetCurrentThreadId.restype = wintypes.DWORD
    _k32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    _k32.GetModuleHandleW.restype = wintypes.HMODULE


class _PhysicalInputMonitor:
    """Installs temporary Windows LL mouse/keyboard hooks during active actions."""

    def __init__(self, on_human_input: Callable[[str], None]):
        self._on_human_input = on_human_input
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._tid: int = 0
        self._ready = threading.Event()
        self._stopping = False
        self._active = False
        self._origin_xy: Optional[tuple[int, int]] = None
        self._h_mouse = None
        self._h_kbd = None
        self._mouse_proc = None
        self._kbd_proc = None

    @property
    def active(self) -> bool:
        return self._active

    def start(self) -> bool:
        if not _IS_WIN:
            return False
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return self._active
            self._stopping = False
            self._origin_xy = None
            self._ready.clear()
            th = threading.Thread(
                target=self._run, name="evaris-input-guard", daemon=True,
            )
            self._thread = th
            th.start()
        self._ready.wait(timeout=0.35)
        return self._active

    def stop(self) -> None:
        if not _IS_WIN:
            return
        with self._lock:
            self._stopping = True
            tid = self._tid
            th = self._thread
            self._thread = None
            self._tid = 0
        if tid:
            try:
                _u32.PostThreadMessageW(tid, _WM_QUIT, 0, 0)
            except Exception:
                pass
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=0.35)
        self._active = False

    def _run(self) -> None:
        self._tid = int(_k32.GetCurrentThreadId())
        # Ensure the thread has a message queue before hooks/PostThreadMessage.
        msg = _MSG()
        _u32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)

        def mouse_cb(nCode: int, wParam: int, lParam: int) -> int:
            if nCode >= 0 and not self._stopping:
                try:
                    info = ctypes.cast(lParam, ctypes.POINTER(_MSLLHOOKSTRUCT)).contents
                    injected = bool(
                        info.flags & (_LLMHF_INJECTED | _LLMHF_LOWER_IL_INJECTED)
                    ) or info.dwExtraInfo == EVARIS_INPUT_MAGIC
                    if not injected:
                        if wParam in (
                            _WM_LBUTTONDOWN, _WM_RBUTTONDOWN, _WM_MBUTTONDOWN,
                            _WM_XBUTTONDOWN, _WM_MOUSEWHEEL, _WM_MOUSEHWHEEL,
                        ):
                            self._on_human_input("user used the physical mouse")
                        elif wParam == _WM_MOUSEMOVE:
                            x, y = int(info.pt.x), int(info.pt.y)
                            orig = self._origin_xy
                            if orig is None:
                                self._origin_xy = (x, y)
                            else:
                                dx = x - orig[0]
                                dy = y - orig[1]
                                if dx * dx + dy * dy >= _MOUSE_YIELD_PX * _MOUSE_YIELD_PX:
                                    self._on_human_input("user moved the physical mouse")
                except Exception:
                    pass
            return _u32.CallNextHookEx(self._h_mouse, nCode, wParam, lParam)

        def kbd_cb(nCode: int, wParam: int, lParam: int) -> int:
            if nCode >= 0 and not self._stopping:
                try:
                    info = ctypes.cast(lParam, ctypes.POINTER(_KBDLLHOOKSTRUCT)).contents
                    injected = bool(
                        info.flags & (_LLKHF_INJECTED | _LLKHF_LOWER_IL_INJECTED)
                    ) or info.dwExtraInfo == EVARIS_INPUT_MAGIC
                    if not injected and wParam in (_WM_KEYDOWN, _WM_SYSKEYDOWN):
                        if info.vkCode == _VK_ESCAPE:
                            self._on_human_input("user pressed Escape")
                        else:
                            self._on_human_input("user pressed a key on the keyboard")
                except Exception:
                    pass
            return _u32.CallNextHookEx(self._h_kbd, nCode, wParam, lParam)

        self._mouse_proc = _HOOKPROC(mouse_cb)
        self._kbd_proc = _HOOKPROC(kbd_cb)
        hmod = _k32.GetModuleHandleW(None)
        try:
            self._h_mouse = _u32.SetWindowsHookExW(_WH_MOUSE_LL, self._mouse_proc, hmod, 0)
            self._h_kbd = _u32.SetWindowsHookExW(_WH_KEYBOARD_LL, self._kbd_proc, hmod, 0)
            self._active = bool(self._h_mouse or self._h_kbd)
        except Exception:
            self._active = False
        finally:
            self._ready.set()

        if not self._active:
            self._cleanup()
            return

        try:
            while not self._stopping:
                res = _u32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                if res <= 0:
                    break
        finally:
            self._cleanup()

    def _cleanup(self) -> None:
        self._active = False
        hm, self._h_mouse = self._h_mouse, None
        hk, self._h_kbd = self._h_kbd, None
        if hm:
            try:
                _u32.UnhookWindowsHookEx(hm)
            except Exception:
                pass
        if hk:
            try:
                _u32.UnhookWindowsHookEx(hk)
            except Exception:
                pass


class InputArbiter:
    """Coordinates active computer-control leases, cancellation, and human priority."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._epoch = 0
        self._depth = 0
        self._action_name = ""
        self._cancel_event = threading.Event()
        self._stop_reason = ""
        self._last_human_ts = 0.0
        self._last_human_reason = ""
        self._last_injected_xy: Optional[tuple[int, int]] = None
        self._cleanup_hooks: list[Callable[[], None]] = []
        self._state_listeners: list[Callable[[bool, str], None]] = []
        self._release_cb: Optional[Callable[[], None]] = None
        self._monitor = _PhysicalInputMonitor(self._on_human_input)
        self._guard_enabled = True

    def set_guard_enabled(self, enabled: bool) -> None:
        self._guard_enabled = bool(enabled)

    def bind_release_callback(self, cb: Callable[[], None]) -> None:
        """Called on cancel so screenact can immediately release held buttons/keys."""
        self._release_cb = cb

    def add_state_listener(self, cb: Callable[[bool, str], None]) -> None:
        """Notify UI/HUD when an automated input action starts or ends."""
        with self._lock:
            if cb not in self._state_listeners:
                self._state_listeners.append(cb)

    def _notify_state(self, active: bool, label: str) -> None:
        with self._lock:
            listeners = list(self._state_listeners)
        for cb in listeners:
            try:
                cb(active, label)
            except Exception:
                pass

    def _on_human_input(self, reason: str) -> None:
        """Called from the Win32 LL hook thread — MUST stay non-blocking!

        Never call SendInput/release() or wait on contended locks inside a
        low-level Windows hook callback, or Windows can stall/unhook the mouse.
        The action thread checks `_cancel_event` every ~8 ms and releases all
        held inputs immediately in its `check()`/`finally` path.
        """
        now = time.monotonic()
        self._last_human_ts = now
        self._last_human_reason = reason
        if self._depth > 0 and not self._cancel_event.is_set():
            self._stop_reason = reason
            self._epoch += 1
            self._cancel_event.set()
            print(f"[InputArbiter] ✋ Yielded to human input: {reason}")

    # ── Status ───────────────────────────────────────────────────────────────

    @property
    def active(self) -> bool:
        with self._lock:
            return self._depth > 0

    @property
    def action_name(self) -> str:
        with self._lock:
            return self._action_name

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    @property
    def stop_reason(self) -> str:
        with self._lock:
            return self._stop_reason

    @property
    def last_human_ts(self) -> float:
        with self._lock:
            return self._last_human_ts

    def user_intervened_since(self, ts: float) -> tuple[bool, str]:
        with self._lock:
            if self._last_human_ts > ts:
                return True, self._last_human_reason or "user took control"
            return False, ""

    def note_injected_cursor(self, x: int, y: int) -> None:
        with self._lock:
            self._last_injected_xy = (int(x), int(y))

    def check_cursor_drift(self) -> Optional[str]:
        """Fallback takeover check if LL hooks could not be installed."""
        if not _IS_WIN or not self._guard_enabled:
            return None
        with self._lock:
            expected = self._last_injected_xy
            active = self._depth > 0
            hook_on = self._monitor.active
        if not active or hook_on or expected is None:
            return None
        try:
            pt = _POINT()
            if _u32.GetCursorPos(ctypes.byref(pt)):
                dx = int(pt.x) - expected[0]
                dy = int(pt.y) - expected[1]
                if dx * dx + dy * dy >= (_MOUSE_YIELD_PX + 6) ** 2:
                    self._on_human_input("user moved the physical mouse")
                    return "user moved the physical mouse"
        except Exception:
            pass
        return None

    # ── Control ──────────────────────────────────────────────────────────────

    def cancel(self, reason: str = "stopped by user", *, from_human: bool = False) -> bool:
        """Immediately abort any active computer action and release held inputs.

        Returns True if an active action was interrupted.
        """
        was_active = False
        release = None
        with self._lock:
            was_active = self._depth > 0
            self._epoch += 1
            self._stop_reason = reason
            self._cancel_event.set()
            if from_human:
                self._last_human_ts = time.monotonic()
                self._last_human_reason = reason
            release = self._release_cb
        if release is not None:
            try:
                release()
            except Exception:
                pass
        if was_active:
            print(f"[InputArbiter] ✋ Action aborted: {reason}")
        return was_active

    def clear_cancel(self) -> None:
        """Clear cancellation before starting a brand-new user-instructed action."""
        with self._lock:
            self._cancel_event.clear()
            self._stop_reason = ""

    def is_cancelled(self, token: Optional[ActionToken] = None) -> bool:
        with self._lock:
            if self._cancel_event.is_set():
                return True
            if token is not None and token.epoch != self._epoch:
                return True
            return False

    def check(self, token: Optional[ActionToken] = None) -> None:
        drift = self.check_cursor_drift()
        if drift:
            raise ActionCancelled(drift)
        with self._lock:
            if self._cancel_event.is_set():
                raise ActionCancelled(self._stop_reason or "stopped by user")
            if token is not None and token.epoch != self._epoch:
                raise ActionCancelled(self._stop_reason or "superseded by a newer command")

    def sleep(self, seconds: float, token: Optional[ActionToken] = None) -> None:
        """Interruptible sleep that wakes immediately on Stop or physical input."""
        deadline = time.monotonic() + max(0.0, float(seconds))
        while True:
            self.check(token)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            self._cancel_event.wait(timeout=min(remaining, 0.025))

    def begin_action(self, name: str, *, clear_previous_cancel: bool = True) -> ActionToken:
        start_monitor = False
        is_outer = False
        with self._lock:
            if self._depth == 0:
                if clear_previous_cancel:
                    self._cancel_event.clear()
                    self._stop_reason = ""
                self._last_injected_xy = None
                self._action_name = name
                self._depth = 1
                self._epoch += 1
                token = ActionToken(self._epoch, name, time.monotonic())
                is_outer = True
                start_monitor = self._guard_enabled and _IS_WIN
            else:
                self._depth += 1
                token = ActionToken(self._epoch, self._action_name or name, time.monotonic())
        if start_monitor:
            self._monitor.start()
        if is_outer:
            self._notify_state(True, name)
        return token

    def end_action(self) -> None:
        stop_monitor = False
        release = None
        with self._lock:
            if self._depth <= 0:
                return
            self._depth -= 1
            if self._depth == 0:
                self._action_name = ""
                self._last_injected_xy = None
                stop_monitor = True
                release = self._release_cb
        if release is not None:
            try:
                release()
            except Exception:
                pass
        if stop_monitor:
            self._monitor.stop()
            self._notify_state(False, "")

    @contextmanager
    def action(self, name: str, *, clear_previous_cancel: bool = True):
        token = self.begin_action(name, clear_previous_cancel=clear_previous_cancel)
        try:
            yield token
        finally:
            self.end_action()


arbiter = InputArbiter()
