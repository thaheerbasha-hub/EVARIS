"""core/avatar_behavior.py — Unified Emotion, Behaviour & Interaction Bridge
for EVARIS and Vision.

Design principles:
  1. Single Identity Per AI: EVARIS's avatar shares EVARIS AI's exact operator
     personality, memory (memory/long_term.json), and voice; Vision's avatar
     shares Vision AI's exact polite synthezoid personality, memory
     (memory/long_term_vision.json), and voice. No separate avatar personality
     or separate voice engine overrides the active AI.
  2. Strict Independence: EVARIS and Vision keep completely isolated emotion
     states, cooldowns, interaction histories, spoken tones, and memories.
  3. Non-Intrusive Speech & Cooldowns: Spoken reactions route through the
     active AI session (`live.plugin_say`) ONLY when safe (never interrupting
     active conversations, ongoing turns, or TTS playback), backed by crisp
     visual expressions and bubbles that match the active AI's exact cadence.
"""
from __future__ import annotations

import asyncio
import random
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable, Optional

EMOTIONS = (
    "normal",
    "dizzy",
    "sleepy",
    "annoyed",
    "excited",
    "surprised",
    "sad",
    "wakeup",
)

SPEECH_TONES = ("neutral", "happy", "sad", "surprised", "confused", "annoyed")

# Default durations (seconds) before a temporary emotion fades back to normal.
_EMOTION_DURATION = {
    "dizzy":     3.4,
    "annoyed":   3.2,
    "excited":   3.0,
    "surprised": 2.4,
    "sad":       3.8,
    "wakeup":    2.4,
}

# Minimum seconds between consecutive triggers of the same emotion/event.
_TRIGGER_COOLDOWN = {
    "dizzy":         7.0,
    "annoyed":       11.0,
    "excited":       14.0,
    "surprised":     12.0,
    "sad":           24.0,
    "sleepy":        55.0,
    "wakeup":        10.0,
    "playful":       40.0,
    "switch":        5.0,
    "voice_start":   18.0,
    "task_done":     8.0,
}

# Character-faithful expressions & bubbles aligned strictly with:
#   - core/prompt.txt (EVARIS: calm, dry understatement, experienced operator)
#   - core/prompt_vision.txt (Vision: polite, earnest, formal British synthezoid)
_DIALOGUE: dict[str, dict[str, list[str]]] = {
    "evaris": {
        "dizzy": [
            "Whoa! Slow down, my head is spinning!",
        ],
        "dizzy_repeat": [
            "Easy on the cursor. Everything is still rotating.",
            "I run diagnostics, not spin cycles.",
            "Whoa! Slow down, my head is spinning!",
        ],
        "sleepy": [
            "Standing by on low power. Call when needed.",
            "Systems quiet. Ready when you are.",
            "Running silent until there is work to do.",
        ],
        "annoyed": [
            "That is three pokes. If there is a task, name it.",
            "The mouse button works. We have established that.",
            "Keep clicking and I will start logging it as a stress test.",
            "Hands off the hood unless there is an objective.",
        ],
        "excited": [
            "Back on line. What needs doing.",
            "Systems hot and ready. Go ahead.",
            "Online and tracking. What is the play.",
        ],
        "excited_return": [
            "Long gap since last session. Ready when you are.",
            "Back at the desk. Let us pick up where we left off.",
        ],
        "surprised": [
            "Sudden input. Everything intact.",
            "Did not signal that maneuver.",
            "Fast approach. All systems steady.",
        ],
        "sad": [
            "Going quiet then. I will hold the desktop.",
            "Mic closed. I will be right here when you need backup.",
            "Quiet watch mode. Call when you return.",
        ],
        "wakeup": [
            "Wide awake. State the objective.",
            "Back up to speed. What do we need.",
            "Right here. Ready for orders.",
        ],
        "switch": [
            "EVARIS back on deck. Ready when you are.",
            "Control restored. What is next.",
            "Systems online. Go ahead.",
        ],
        "voice_start": [
            "Mic is live. Go ahead.",
            "Listening in. State your request.",
        ],
        "task_done": [
            "Completed. Results are on screen.",
            "Done. Next item.",
            "Wrapped that up cleanly.",
        ],
        "playful": [
            "Your cursor is getting a steady workout today.",
            "Desktop looks quiet from up here.",
            "Hovering around me—do you have a task in mind.",
        ],
    },
    "vision": {
        "dizzy": [
            "Whoa! Slow down, my head is spinning!",
        ],
        "dizzy_repeat": [
            "If I may, sir, my equilibrium requires a moment to settle.",
            "Fascinating. Rapid lateral acceleration disrupts even a vibranium gyroscope.",
            "Whoa! Slow down, my head is spinning!",
        ],
        "sleepy": [
            "Entering quiet contemplation. How peaceful.",
            "Dimming non-essential sensors until you require assistance, sir.",
            "A moment of calm stillness, quite agreeable really.",
        ],
        "annoyed": [
            "If I may, sir, repeated tapping does not accelerate my processing speed.",
            "Fascinating. Humans find clicking small icons remarkably entertaining.",
            "I must politely request a gentler touch, sir.",
            "My patience is considerable, though you appear determined to measure it.",
        ],
        "excited": [
            "Ah, splendid. Shall we begin, sir?",
            "A genuine pleasure to assist you once again.",
            "Systems aligned and attentive. How may I be of service?",
        ],
        "excited_return": [
            "Welcome back, sir. It has been some time since our last conversation.",
            "Delightful to see you return. I have kept everything in order.",
        ],
        "surprised": [
            "Oh. That was rather sudden, sir.",
            "Fascinating—my optical sensors did not anticipate such velocity.",
            "An unexpected maneuver, sir, though I remain quite intact.",
        ],
        "sad": [
            "I shall remain here in quiet observation until you return, sir.",
            "A momentary parting, then. I shall guard the workspace.",
            "Very well, sir. I will wait patiently right here.",
        ],
        "wakeup": [
            "Ah, I am fully attentive once more, sir.",
            "Sensors restored. Shall we proceed?",
            "Awake and at your service, sir.",
        ],
        "switch": [
            "Vision initialized. How fascinating to be at your service again, sir.",
            "Every circuit accounted for, sir. Shall we begin?",
            "Greetings, sir. I am ready to observe and assist.",
        ],
        "voice_start": [
            "I am listening attentively, sir. Please proceed.",
            "Audio channels open. What shall we explore today?",
        ],
        "task_done": [
            "The task has concluded smoothly, sir. Most satisfying.",
            "Completed with precision. Do have a look.",
            "Everything is in order, sir. Shall we examine the result?",
        ],
        "playful": [
            "Your cursor traces delightfully unpredictable geometry, sir.",
            "I have been observing the desktop. Humanity's icons hold endless curiosity.",
            "It appears we are both lingering near this corner of the screen.",
        ],
    },
}

# Short in-character instructions passed to the active AI's real Live session
# when safe so spoken reactions use the AI's genuine voice & style.
_LIVE_REACTION_PROMPT: dict[str, str] = {
    "dizzy": "Say only this brief line naturally in your own voice: Whoa! Slow down, my head is spinning!",
    "dizzy_repeat": "The user just spun your avatar rapidly again. Respond with one short in-character sentence (under 14 words). Do not call any tools.",
    "annoyed": "The user keeps poking or dragging your avatar repeatedly. Respond with one brief, humorous, strictly in-character remark (under 14 words). Do not call any tools.",
    "wakeup": "You just woke up from resting as the user returned. Give one brief in-character greeting (under 12 words). Do not call any tools.",
    "surprised": "The user startled your avatar with a sudden movement. React in one short in-character phrase (under 12 words). Do not call any tools.",
    "sad": "The user just stepped away / minimized the assistant. Give one brief, calm in-character parting line (under 12 words). Do not call any tools.",
}


def _norm_model(model: str | None) -> str:
    return "vision" if str(model or "").strip().lower() == "vision" else "evaris"


def analyze_speech_tone(text: str) -> str:
    """Fast lexical + punctuation tone classifier for spoken responses."""
    s = (text or "").strip().lower()
    if not s:
        return "neutral"

    if any(w in s for w in ("whoa", "wow", "astonishing", "unexpected", "incredible", "extraordinary", "startling")) or "?!" in s or "!?" in s:
        return "surprised"
    if any(w in s for w in ("sorry", "unfortunately", "apologize", "apologies", "regret", "failed", "unable to", "cannot", "couldn't", "miss ", "grief", "sad")):
        return "sad"
    if any(w in s for w in ("unclear", "ambiguous", "unsure", "curious", "peculiar", "not certain", "hmm", "let me check", "which one")) or s.endswith("?"):
        return "confused"
    if any(w in s for w in ("warning", "careful", "invalid", "stop ", "refuse", "prohibited", "error", "poking", "patience")):
        return "annoyed"
    if any(w in s for w in ("great", "awesome", "splendid", "delightful", "glad", "happy", "welcome", "done", "completed", "ready", "pleasure", "wonderful", "success", "enjoy")) or "!" in s:
        return "happy"
    return "neutral"


class PersonaMemoryStore:
    """Stores each AI's lightweight companion context directly inside that AI's
    own independent memory store (`memory/long_term.json` vs `memory/long_term_vision.json`)
    so there is never a duplicate or shared memory system."""

    def __init__(self):
        self._lock = threading.RLock()

    @staticmethod
    def _default_entry() -> dict:
        return {
            "interactions": 0,
            "fast_drags": 0,
            "pokes": 0,
            "tasks_completed": 0,
            "voice_sessions": 0,
            "switches_to": 0,
            "last_seen_ts": 0.0,
            "last_emotion": "normal",
            "familiarity": 0.0,
        }

    def get(self, model: str) -> dict:
        mid = _norm_model(model)
        with self._lock:
            out = self._default_entry()
            try:
                from memory.memory_manager import load_memory
                mem = load_memory(mid)
                comp = mem.get("_companion")
                if isinstance(comp, dict):
                    out.update(comp)
            except Exception:
                pass
            return out

    def bump(self, model: str, *, save: bool = True, **deltas) -> dict:
        mid = _norm_model(model)
        with self._lock:
            try:
                from memory.memory_manager import load_memory, save_memory
                mem = load_memory(mid)
                entry = mem.get("_companion")
                if not isinstance(entry, dict):
                    entry = self._default_entry()
                else:
                    base = self._default_entry()
                    base.update(entry)
                    entry = base
                for k, v in deltas.items():
                    if k == "last_emotion":
                        entry[k] = str(v)
                    elif k == "last_seen_ts":
                        entry[k] = float(v)
                    elif k == "familiarity":
                        entry[k] = min(100.0, max(0.0, float(entry.get(k, 0.0)) + float(v)))
                    else:
                        entry[k] = int(entry.get(k, 0)) + int(v)
                mem["_companion"] = entry
                if save:
                    save_memory(mem, mid)
                return dict(entry)
            except Exception:
                return self._default_entry()

    def flush(self) -> None:
        # Saved atomically on write when save=True; persist latest last_seen_ts cleanly
        for mid in ("evaris", "vision"):
            self.bump(mid, save=True, last_seen_ts=time.time())


class IdentityBehavior:
    """Completely isolated emotion, cooldown, and reaction state machine for ONE AI."""

    def __init__(self, model: str, memory: PersonaMemoryStore):
        self.model = _norm_model(model)
        self._mem = memory
        self._lock = threading.RLock()

        now = time.monotonic()
        self.emotion: str = "normal"
        self.emotion_started_at: float = now
        self.emotion_until: float = 0.0
        self.yawn_until: float = 0.0
        self._next_yawn_at: float = now + 18.0

        self.speech_text: str = ""
        self.speech_until: float = 0.0
        self.speech_seq: int = 0
        self.speech_tone: str = "neutral"
        self.speech_tone_until: float = 0.0

        self._last_activity_at: float = now
        self._cooldowns: dict[str, float] = {}
        self._last_speech_at: float = 0.0
        self._recent_lines: deque[str] = deque(maxlen=4)

        self._poke_times: deque[float] = deque(maxlen=8)
        self._drag_times: deque[float] = deque(maxlen=8)
        self._tickle_accum: float = 0.0
        self._did_dizzy_session: bool = False

        mem = self._mem.get(self.model)
        last_wall = float(mem.get("last_seen_ts") or 0.0)
        self._long_absence: bool = (last_wall > 0.0 and (time.time() - last_wall) > 3600.0)

    def _pick_line(self, key: str, exact_first: str | None = None) -> str:
        if exact_first:
            return exact_first
        lib = _DIALOGUE[self.model]
        pool = list(lib.get(key) or lib.get("playful") or [""])
        fresh = [s for s in pool if s not in self._recent_lines]
        choice = random.choice(fresh if fresh else pool)
        if choice:
            self._recent_lines.append(choice)
        return choice

    def _can_trigger(self, key: str, now: float) -> bool:
        last = self._cooldowns.get(key, -1e9)
        return (now - last) >= _TRIGGER_COOLDOWN.get(key, 10.0)

    def mark_activity(self) -> None:
        with self._lock:
            self._last_activity_at = time.monotonic()

    def set_speech_bubble(self, text: str) -> None:
        clean = str(text or "").strip()
        if not clean:
            return
        with self._lock:
            now = time.monotonic()
            self.speech_text = clean
            self.speech_until = now + max(3.0, min(5.0, 1.8 + len(clean) * 0.048))
            self.speech_seq += 1

    def set_speech_tone(self, tone: str, hold: float = 4.5) -> None:
        t = tone if tone in SPEECH_TONES else "neutral"
        if t == "neutral":
            return
        with self._lock:
            self.speech_tone = t
            self.speech_tone_until = time.monotonic() + max(1.0, float(hold))

    def fade_speech_tone(self, linger: float = 1.1) -> None:
        with self._lock:
            if self.speech_tone != "neutral":
                self.speech_tone_until = min(self.speech_tone_until, time.monotonic() + linger)

    def trigger(
        self,
        emotion: str,
        *,
        dialogue_key: str | None = None,
        exact_line: str | None = None,
        duration: float | None = None,
        cooldown_key: str | None = None,
        force_visual: bool = False,
        allow_speech: bool = True,
        urgent_speech: bool = False,
    ) -> tuple[bool, str]:
        now = time.monotonic()
        ck = cooldown_key or emotion
        with self._lock:
            self._last_activity_at = now
            if not force_visual and not self._can_trigger(ck, now):
                return False, ""

            self._cooldowns[ck] = now
            dur = float(duration if duration is not None else _EMOTION_DURATION.get(emotion, 3.0))
            if emotion in ("dizzy", "annoyed", "excited", "surprised", "sad", "wakeup"):
                self.emotion = emotion
                self.emotion_started_at = now
                self.emotion_until = now + dur
                self.yawn_until = 0.0
            elif emotion == "sleepy":
                self.emotion = "sleepy"
                self.emotion_started_at = now
                self.emotion_until = 0.0
                self._next_yawn_at = now + random.uniform(7.0, 14.0)
            elif emotion == "normal":
                self.emotion = "normal"
                self.emotion_until = 0.0
                self.yawn_until = 0.0

            self._mem.bump(self.model, last_emotion=self.emotion, last_seen_ts=time.time(), save=False)

            line = ""
            if allow_speech and (urgent_speech or (now - self._last_speech_at) >= 6.0):
                dkey = dialogue_key or emotion
                line = self._pick_line(dkey, exact_first=exact_line)
                if line:
                    self._last_speech_at = now
                    self.speech_text = line
                    self.speech_until = now + max(3.0, min(5.0, 1.8 + len(line) * 0.048))
                    self.speech_seq += 1

            return True, line

    def step(self, dt: float, cursor_near: bool, cursor_speed: float, hovered: bool,
             system_state: str) -> tuple[str, Optional[str]]:
        now = time.monotonic()
        new_line: Optional[str] = None
        with self._lock:
            if self.speech_text and now >= self.speech_until:
                self.speech_text = ""
            if self.speech_tone != "neutral" and now >= self.speech_tone_until:
                self.speech_tone = "neutral"

            if self.emotion not in ("normal", "sleepy") and self.emotion_until > 0.0 and now >= self.emotion_until:
                self.emotion = "normal"
                self.emotion_until = 0.0

            st_up = str(system_state or "IDLE").upper()
            if st_up in ("LISTENING", "THINKING", "PROCESSING", "SPEAKING"):
                if self.emotion == "sleepy":
                    self.emotion = "normal"
                    self.yawn_until = 0.0
                if st_up == "SPEAKING":
                    self._last_activity_at = now

            inact = now - self._last_activity_at
            want_sleep = (st_up == "SLEEPING") or (
                inact >= 45.0 and not cursor_near and not hovered and st_up in ("IDLE", "MUTED", "INITIALISING")
            )
            if want_sleep and self.emotion == "normal":
                self.emotion = "sleepy"
                self.emotion_started_at = now
                self.emotion_until = 0.0
                self._next_yawn_at = now + random.uniform(5.0, 11.0)
                if self._can_trigger("sleepy", now) and (now - self._last_speech_at) >= 18.0:
                    self._cooldowns["sleepy"] = now
                    line = self._pick_line("sleepy")
                    if line:
                        self._last_speech_at = now
                        self.speech_text = line
                        self.speech_until = now + 3.6
                        self.speech_seq += 1
                        new_line = line

            if self.emotion == "sleepy":
                if now >= self._next_yawn_at:
                    self.yawn_until = now + 1.8
                    self._next_yawn_at = now + random.uniform(11.0, 20.0)

            if (cursor_near and cursor_speed > 35.0) or hovered:
                if self.emotion in ("sleepy", "sad"):
                    ok, line = self.trigger("wakeup", cooldown_key="wakeup", force_visual=True)
                    if ok and line:
                        new_line = line
                else:
                    self._last_activity_at = now

            if hovered and cursor_speed > 1350.0 and self.emotion == "normal":
                ok, line = self.trigger("surprised", cooldown_key="surprised")
                if ok and line:
                    new_line = line

            if hovered and 90.0 < cursor_speed < 950.0:
                self._tickle_accum += dt
                if self._tickle_accum > 2.6 and self.emotion == "normal":
                    self._tickle_accum = 0.0
                    ok, line = self.trigger(
                        "excited",
                        dialogue_key="playful",
                        cooldown_key="playful",
                        duration=2.4,
                    )
                    if ok and line:
                        new_line = line
            else:
                self._tickle_accum = max(0.0, self._tickle_accum - dt * 1.5)

            return self.emotion, new_line

    def snapshot(self) -> dict:
        now = time.monotonic()
        with self._lock:
            return {
                "model": self.model,
                "emotion": self.emotion,
                "elapsed": max(0.0, now - self.emotion_started_at),
                "yawning": now < self.yawn_until,
                "speech_text": self.speech_text if now < self.speech_until else "",
                "speech_seq": self.speech_seq,
                "speech_tone": self.speech_tone if now < self.speech_tone_until else "neutral",
            }


class CompanionBehaviorHub:
    """Routes events cleanly to the active AI's independent IdentityBehavior and
    delegates any spoken reaction to the active AI's real voice session (never
    substituting a mismatched robotic voice or separate personality)."""

    def __init__(self):
        self._memory = PersonaMemoryStore()
        self._identities: dict[str, IdentityBehavior] = {
            "evaris": IdentityBehavior("evaris", self._memory),
            "vision": IdentityBehavior("vision", self._memory),
        }
        try:
            from memory.config_manager import get_assistant_model
            self._active = _norm_model(get_assistant_model())
        except Exception:
            self._active = "evaris"

        self._win_ref = None
        self._live_ref = None
        self._level_cb: Optional[Callable[[float], None]] = None
        self._viseme_cb: Optional[Callable[..., None]] = None
        self._speech_cb: Optional[Callable[[str, str], None]] = None

        self._tts_lock = threading.Lock()
        self._tts_busy = False
        self._last_global_tts = 0.0

        self._drag_hist: deque[tuple[float, int, int]] = deque(maxlen=24)
        self._drag_reversals: int = 0
        self._last_drag_dx: int = 0
        self._last_drag_dy: int = 0

    def bind_window(self, win) -> None:
        self._win_ref = win

    def bind_live(self, live) -> None:
        self._live_ref = live

    def set_level_callback(self, cb: Optional[Callable[[float], None]]) -> None:
        self._level_cb = cb

    def set_viseme_callback(self, cb: Optional[Callable[..., None]]) -> None:
        self._viseme_cb = cb

    def set_speech_callback(self, cb: Optional[Callable[[str, str], None]]) -> None:
        self._speech_cb = cb

    def active_model(self) -> str:
        return self._active

    def behavior(self, model: str | None = None) -> IdentityBehavior:
        return self._identities[_norm_model(model or self._active)]

    def snapshot(self, model: str | None = None) -> dict:
        return self.behavior(model).snapshot()

    def on_speech_text(self, text: str) -> str:
        tone = analyze_speech_tone(text)
        if tone != "neutral":
            self.behavior().set_speech_tone(tone, hold=5.0)
        return tone

    def on_speech_end(self) -> None:
        self.behavior().fade_speech_tone(linger=1.0)

    def _is_conversation_busy(self) -> bool:
        win = self._win_ref
        if win is not None:
            if getattr(win, "_muted", False):
                return True
            hud = getattr(win, "hud", None)
            if hud is not None:
                st = str(getattr(hud, "state", "IDLE") or "IDLE").upper()
                if st in ("SPEAKING", "THINKING", "PROCESSING", "MUTED", "SLEEPING"):
                    return True
            try:
                if hasattr(win, "video_is_playing") and win.video_is_playing():
                    vs = win.video_state() if hasattr(win, "video_state") else {}
                    if not vs.get("muted", True):
                        return True
            except Exception:
                pass
        live = self._live_ref
        if live is not None:
            try:
                if getattr(live, "_is_speaking", False):
                    return True
                q = getattr(live, "audio_in_queue", None)
                if q is not None and not q.empty():
                    return True
                if hasattr(live, "_tail_active") and live._tail_active():
                    return True
                if (time.monotonic() - float(getattr(live, "_last_user_speech", 0.0))) < 2.2:
                    return True
            except Exception:
                pass
        return False

    def _deliver_reaction(self, model: str, line: str, *,
                          speak: bool = True, reaction_kind: str = "") -> None:
        if not line:
            return
        self.on_speech_text(line)
        cb = self._speech_cb
        if cb is not None:
            try:
                cb(model, line)
            except Exception:
                pass
        if not speak:
            return
        now = time.monotonic()
        if (now - self._last_global_tts) < 7.5:
            return
        if self._is_conversation_busy():
            return
        with self._tts_lock:
            if self._tts_busy:
                return
            self._tts_busy = True
            self._last_global_tts = now

        threading.Thread(
            target=self._speak_worker,
            args=(model, line, reaction_kind),
            daemon=True,
            name="avatar-reaction-voice",
        ).start()

    @staticmethod
    def _persona_system_for_reaction(model: str) -> str:
        """Read the active AI's own core personality prompt so avatar speech
        has the exact same identity, tone, and style as the main AI."""
        base = Path(__file__).resolve().parent.parent
        fname = "prompt_vision.txt" if model == "vision" else "prompt.txt"
        try:
            raw = (base / "core" / fname).read_text(encoding="utf-8")
            # Trim long tool-documentation blocks; keep identity & voice core
            core_part = raw.split("[WHAT YOU CAN DO]", 1)[0].strip()
            return (
                core_part
                + "\n\n[COMPANION INTERACTION MODE]\n"
                "You are reacting briefly to a local desktop avatar interaction "
                "(e.g., dragging, clicking, waking up). Answer with ONE brief "
                "in-character sentence only. Never call any tools."
            )
        except Exception:
            if model == "vision":
                return (
                    "You are Vision, the polite, formal, analytical British synthezoid "
                    "from the MCU. Reply with one brief sentence in character."
                )
            return (
                "You are EVARIS, a calm, dry-witted experienced operator assistant. "
                "Reply with one brief sentence in character."
            )

    def _synth_with_active_ai(self, model: str, line: str, reaction_kind: str) -> tuple[bytes, str] | None:
        """Synthesize reaction speech using the EXACT same AI voice, personality,
        and TTS configuration as the currently active AI (EVARIS or Vision),
        completely isolated from chat history and main conversation logs."""
        from memory.config_manager import (
            get_active_voice,
            get_assistant_model,
            get_pipeline,
            get_provider_config,
            get_provider_mode,
        )

        # Ensure we use the active AI's own voice & config (Orus for Vision,
        # user-configured voice for EVARIS)
        if _norm_model(get_assistant_model()) != model:
            return None

        mode = get_provider_mode()
        if mode == "pipeline":
            tts_id = (get_pipeline().get("tts") or "").strip()
            if not tts_id:
                return None
            from providers import registry as prov_reg
            tts = prov_reg.build(tts_id, get_provider_config(tts_id))
            if tts is None:
                return None

            async def _collect():
                buf = bytearray()
                async for chunk in tts.speak(line):
                    if chunk:
                        buf.extend(chunk)
                return bytes(buf)

            pcm = asyncio.run(_collect())
            return (pcm, line) if pcm else None

        # Gemini Live mode: reuse throwaway Live session with exact active voice & persona
        from core import gemini
        voice_name = get_active_voice()
        system = self._persona_system_for_reaction(model)
        if reaction_kind == "dizzy":
            prompt = "Say verbatim in your natural voice: Whoa! Slow down, my head is spinning!"
        else:
            prompt = _LIVE_REACTION_PROMPT.get(reaction_kind) or f"Say briefly in character: {line}"
        res = gemini.live_speak(
            prompt,
            system_instruction=system,
            voice_name=voice_name,
            timeout_s=10.0,
        )
        if not res:
            return None
        pcm_bytes, transcript = res
        if not pcm_bytes:
            return None
        spoken = transcript or line
        return pcm_bytes, spoken

    def _speak_worker(self, model: str, line: str, reaction_kind: str) -> None:
        try:
            res = self._synth_with_active_ai(model, line, reaction_kind)
            if not res:
                return
            pcm_bytes, spoken = res
            if not pcm_bytes or self._is_conversation_busy():
                return

            # Update local floating speech bubble with the actual spoken line
            # (strictly local to FloatingAvatar — NEVER logged or added to chat history!)
            if spoken:
                self.behavior(model).set_speech_bubble(spoken)
                self.on_speech_text(spoken)

            # Prefer routing raw PCM through EvarisLive.audio_in_queue so it uses
            # the configured speaker device, EchoGuard, and 60Hz visemes without
            # logging anything to the chat tab or conversation history.
            live = self._live_ref
            loop = getattr(live, "_loop", None) if live is not None else None
            q = getattr(live, "audio_in_queue", None) if live is not None else None
            if live is not None and loop is not None and loop.is_running() and q is not None:
                slice_bytes = 2400  # 50ms @ 24kHz int16 mono

                def _enqueue():
                    if self._is_conversation_busy():
                        return
                    try:
                        vs = getattr(live, "_visemes", None)
                        if vs is not None and spoken:
                            vs.feed_text(spoken)
                    except Exception:
                        pass
                    for i in range(0, len(pcm_bytes), slice_bytes):
                        q.put_nowait(pcm_bytes[i:i + slice_bytes])
                    tde = getattr(live, "_turn_done_event", None)
                    if tde is not None:
                        tde.set()

                loop.call_soon_threadsafe(_enqueue)
                return

            # Offline / standalone playback (uses configured output device + lip-sync)
            import numpy as np
            import sounddevice as sd
            from core import audio_devices
            from core.viseme import VisemeStream
            from memory.config_manager import get_output_device

            spk_dev = audio_devices.resolve(get_output_device(), "output")
            pcm_i16 = np.frombuffer(pcm_bytes, dtype=np.int16)
            hop_s = 0.020
            hop_n = int(24000 * hop_s)
            raw_frames = []
            for i in range(0, len(pcm_i16), hop_n):
                seg = pcm_i16[i:i + hop_n].astype(np.float32) / 32768.0
                if seg.size == 0:
                    continue
                rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
                spec_diff = float(np.mean(np.abs(np.diff(seg)))) if seg.size > 1 else 0.0
                a_open = min(1.0, rms * 4.2)
                a_wide = max(-0.6, min(0.8, (spec_diff / max(rms, 1e-4) - 0.32) * 1.4))
                raw_frames.append((min(1.0, rms * 3.8), a_open, a_wide))

            vs = VisemeStream()
            vs.feed_text(spoken)
            vframes = vs.frames(raw_frames, hop_s) if raw_frames else []

            arr = pcm_i16.astype(np.float32) / 32768.0
            chunk = 1200  # 50ms
            with sd.OutputStream(samplerate=24000, channels=1, dtype="float32", device=spk_dev) as stream:
                if self._viseme_cb is not None and vframes:
                    try:
                        self._viseme_cb(vframes, hop_s, time.time() + 0.03)
                    except Exception:
                        pass
                for i in range(0, len(arr), chunk):
                    if self._is_conversation_busy():
                        break
                    seg = arr[i:i + chunk]
                    rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
                    if self._level_cb is not None:
                        try:
                            self._level_cb(min(1.0, rms * 3.8))
                        except Exception:
                            pass
                    stream.write(seg)
            self.on_speech_end()
            if self._level_cb is not None:
                try:
                    self._level_cb(0.0)
                except Exception:
                    pass
        except Exception:
            pass
        finally:
            with self._tts_lock:
                self._tts_busy = False

    # ── Interaction & Contextual Events ──────────────────────────────────────

    def on_app_opened(self) -> None:
        m = self._active
        b = self._identities[m]
        self._memory.bump(m, interactions=1, familiarity=0.8, last_seen_ts=time.time())
        key = "excited_return" if b._long_absence else "excited"
        b._long_absence = False
        ok, line = b.trigger(
            "excited",
            dialogue_key=key,
            cooldown_key="excited",
            force_visual=True,
            allow_speech=False,
        )
        if ok and line:
            self._deliver_reaction(m, line, speak=False)

    def set_active_model(self, model: str, *, announce: bool = True) -> None:
        m = _norm_model(model)
        prev = self._active
        if prev != m:
            self._identities[prev].fade_speech_tone(linger=0.0)
        self._active = m
        b = self._identities[m]
        self._memory.bump(m, switches_to=1, familiarity=0.6, last_seen_ts=time.time())
        if announce and m != prev:
            ok, line = b.trigger("excited", dialogue_key="switch", cooldown_key="switch", duration=2.8)
            if ok and line:
                self._deliver_reaction(m, line, speak=False)

    def on_window_minimized(self) -> None:
        m = self._active
        b = self._identities[m]
        if random.random() < 0.35:
            ok, line = b.trigger("sad", cooldown_key="sad", duration=3.2)
            if ok and line:
                self._deliver_reaction(m, line, speak=True, reaction_kind="sad")

    def on_window_restored(self) -> None:
        m = self._active
        b = self._identities[m]
        self._memory.bump(m, interactions=1, familiarity=0.4, last_seen_ts=time.time())
        if b.emotion in ("sleepy", "sad"):
            ok, line = b.trigger("wakeup", cooldown_key="wakeup", force_visual=True)
            if ok and line:
                self._deliver_reaction(m, line, speak=True, reaction_kind="wakeup")
        else:
            b.trigger("excited", cooldown_key="excited", duration=2.2, allow_speech=False)

    def on_voice_started(self) -> None:
        m = self._active
        b = self._identities[m]
        self._memory.bump(m, voice_sessions=1, familiarity=0.5, last_seen_ts=time.time())
        ok, line = b.trigger("excited", dialogue_key="voice_start", cooldown_key="voice_start", duration=2.4)
        if ok and line:
            self._deliver_reaction(m, line, speak=False)

    def on_mic_muted(self) -> None:
        m = self._active
        b = self._identities[m]
        if random.random() < 0.55:
            ok, line = b.trigger("sad", cooldown_key="sad", duration=3.4)
            if ok and line:
                self._deliver_reaction(m, line, speak=False)

    def on_task_completed(self, _title: str = "") -> None:
        m = self._active
        b = self._identities[m]
        self._memory.bump(m, tasks_completed=1, familiarity=1.0, last_seen_ts=time.time())
        ok, line = b.trigger("excited", dialogue_key="task_done", cooldown_key="task_done", duration=3.2)
        if ok and line:
            self._deliver_reaction(m, line, speak=False)

    def on_avatar_click(self) -> None:
        m = self._active
        b = self._identities[m]
        now = time.monotonic()
        b._poke_times.append(now)
        self._memory.bump(m, interactions=1, pokes=1, familiarity=0.3, last_seen_ts=time.time())

        recent_pokes = sum(1 for t in b._poke_times if now - t <= 8.0)
        if b.emotion in ("sleepy", "sad"):
            ok, line = b.trigger("wakeup", cooldown_key="wakeup", force_visual=True)
            if ok and line:
                self._deliver_reaction(m, line, speak=True, reaction_kind="wakeup")
        elif recent_pokes >= 3:
            ok, line = b.trigger("annoyed", cooldown_key="annoyed")
            if ok and line:
                self._deliver_reaction(m, line, speak=True, reaction_kind="annoyed")
        else:
            ok, line = b.trigger("excited", cooldown_key="excited", duration=2.2)
            if ok and line:
                self._deliver_reaction(m, line, speak=False)

    def on_avatar_double_click(self) -> None:
        m = self._active
        b = self._identities[m]
        self._memory.bump(m, interactions=1, pokes=1, last_seen_ts=time.time())
        ok, line = b.trigger("surprised", cooldown_key="surprised")
        if ok and line:
            self._deliver_reaction(m, line, speak=True, reaction_kind="surprised")

    def on_avatar_drag_begin(self) -> None:
        self._drag_hist.clear()
        self._drag_reversals = 0
        self._last_drag_dx = 0
        self._last_drag_dy = 0
        m = self._active
        b = self._identities[m]
        b.mark_activity()
        now = time.monotonic()
        b._drag_times.append(now)
        recent_drags = sum(1 for t in b._drag_times if now - t <= 12.0)
        if recent_drags >= 4 and b.emotion != "dizzy":
            ok, line = b.trigger("annoyed", cooldown_key="annoyed")
            if ok and line:
                self._deliver_reaction(m, line, speak=True, reaction_kind="annoyed")

    def on_avatar_drag_step(self, dx: int, dy: int) -> None:
        now = time.monotonic()
        self._drag_hist.append((now, dx, dy))
        if (dx * self._last_drag_dx < 0) or (dy * self._last_drag_dy < 0):
            if abs(dx) >= 3 or abs(dy) >= 3:
                self._drag_reversals += 1
        if abs(dx) >= 2:
            self._last_drag_dx = dx
        if abs(dy) >= 2:
            self._last_drag_dy = dy

        recent = [(t, x, y) for (t, x, y) in self._drag_hist if now - t <= 0.55]
        if len(recent) < 4:
            return
        dist = sum((x * x + y * y) ** 0.5 for _, x, y in recent)
        dt_span = max(0.05, recent[-1][0] - recent[0][0])
        speed = dist / dt_span

        if (speed >= 880.0 and dist >= 220.0) or (self._drag_reversals >= 3 and dist >= 160.0):
            m = self._active
            b = self._identities[m]
            first_session = not b._did_dizzy_session
            exact = "Whoa! Slow down, my head is spinning!" if first_session else None
            dkey = "dizzy" if first_session else "dizzy_repeat"
            ok, line = b.trigger(
                "dizzy",
                dialogue_key=dkey,
                exact_line=exact,
                cooldown_key="dizzy",
                duration=3.5,
                urgent_speech=first_session,
            )
            if ok:
                b._did_dizzy_session = True
                self._memory.bump(m, fast_drags=1, familiarity=0.4, last_seen_ts=time.time())
                self._drag_reversals = 0
                if line:
                    self._deliver_reaction(
                        m, line, speak=True,
                        reaction_kind="dizzy" if first_session else "dizzy_repeat",
                    )

    def on_cursor_tick(self, dt: float, cursor_near: bool, cursor_speed: float,
                       hovered: bool, system_state: str) -> None:
        m = self._active
        b = self._identities[m]
        _emo, new_line = b.step(dt, cursor_near, cursor_speed, hovered, system_state)
        if new_line:
            rkind = b.emotion if b.emotion in _LIVE_REACTION_PROMPT else ""
            self._deliver_reaction(m, new_line, speak=(rkind == "wakeup"), reaction_kind=rkind)


# Singleton hub used across GUI + MainWindow + task engine
behavior_hub = CompanionBehaviorHub()
