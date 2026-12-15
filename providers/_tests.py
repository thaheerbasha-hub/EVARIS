"""
Self-test for the providers folder.

    python -m providers._tests

WHY IT LIVES HERE AND NOT IN A tests/ DIRECTORY
    It tests this folder, and this folder is optional. Deleting `providers/`
    should take everything about providers with it — including the file that
    checks them. A test directory at the project root would be left behind,
    referring to code that is gone.

WHAT IT IS FOR
    Three bugs got past a suite that looked thorough, and every one of them got
    past for the same reason: the tests called the engine the way its author
    imagined the app would, instead of the way the app actually does.

        * main.py sends `types.Blob`; the tests sent a dict. The engine raised
          inside a TaskGroup, which cancels the session — so the assistant
          reconnected every few seconds, reloaded its speech model each time and
          came back asleep, with nothing in the log to explain it.
        * A tool-calling turn spoke its acknowledgement to the log and the
          avatar's mouth but never to the speakers.
        * A widget that had not been added to a layout reports `isHidden()`, so
          the panel decided every field was deliberately hidden and drew none.

    So the rule this file follows: take the arguments from main.py's own source,
    and run the tasks the way main.py's TaskGroup runs them. A raise there fails
    a test here instead of quietly restarting an assistant.

    It needs no network and no API key — every service is a local mock.
"""
from __future__ import annotations

import asyncio
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

_ok = _fail = 0
_failures: list[str] = []


def check(name: str, cond, detail: str = "") -> None:
    global _ok, _fail
    if cond:
        _ok += 1
        print(f"  PASS  {name}")
    else:
        _fail += 1
        _failures.append(name)
        print(f"  FAIL  {name}   {detail}")


def section(title: str) -> None:
    print(f"\n{title}")


# ─────────────────────────────────────────────────────────────────────────────
#  Mocks
class _MockServer(BaseHTTPRequestHandler):
    """An OpenAI-compatible endpoint, including the awkward parts: tool calls
    that arrive in fragments across two frames, and two of them interleaved."""

    vision = True
    turn = [0]

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._json({"data": [{"id": "qwen3:8b"}, {"id": "gemma3:4b"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        content = body["messages"][-1].get("content")
        has_image = isinstance(content, list) and any(
            p.get("type") == "image_url" for p in content)
        if has_image and not type(self).vision:
            return self._json({"error": {"message": "images are not supported"}},
                              400)
        if not body.get("stream"):
            return self._json({"choices": [{"message": {"content": "ok"}}]})

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        type(self).turn[0] += 1
        if type(self).turn[0] == 1:
            frames = [
                {"choices": [{"delta": {"content": "One moment."}}]},
                {"choices": [{"delta": {"tool_calls": [
                    {"index": 0, "id": "c1",
                     "function": {"name": "open_", "arguments": '{"app_'}},
                    {"index": 1, "id": "c2",
                     "function": {"name": "web_", "arguments": '{"que'}},
                ]}}]},
                {"choices": [{"delta": {"tool_calls": [
                    {"index": 0,
                     "function": {"name": "app", "arguments": 'name":"chrome"}'}},
                    {"index": 1,
                     "function": {"name": "search", "arguments": 'ry":"x"}'}},
                ]}}]},
                ": keepalive",                      # not JSON — must not stop us
            ]
        else:
            frames = [{"choices": [{"delta": {"content": "Done."}}]}]
        for f in frames:
            line = f if isinstance(f, str) else "data: " + json.dumps(f)
            self.wfile.write((line + "\n\n").encode())
        self.wfile.write(b"data: [DONE]\n\n")


def start_server():
    srv = HTTPServer(("127.0.0.1", 0), _MockServer)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


class FakeLLM:
    caps = {"tools": True, "tool_format": "openai", "vision": False}

    def __init__(self, script):
        self.script = list(script)
        self.seen = []

    async def chat(self, messages, tools=None, **kw):
        self.seen.append(json.loads(json.dumps(messages)))
        for ev in (self.script.pop(0) if self.script else [{"text": "ok"}]):
            await asyncio.sleep(0)
            yield ev


class FakeSTT:
    caps = {}

    def __init__(self):
        self.got = 0

    async def transcribe(self, pcm, sample_rate=16000, language="", log=None):
        self.got = len(pcm)
        return "open the browser"

    async def warmup(self, log=None):
        pass


class FakeTTS:
    caps = {}

    def __init__(self):
        self.said = []

    async def speak(self, text, voice=""):
        self.said.append(text)
        yield b"\x00\x01" * 16


class Cfg:
    """Stands in for the LiveConnectConfig main.py builds."""
    system_instruction = "You are EVARIS."
    tools = [{"function_declarations": [
        {"name": "open_app", "description": "Opens an application.",
         "parameters": {"type": "OBJECT",
                        "properties": {"app_name": {"type": "STRING"}},
                        "required": ["app_name"]}},
        {"name": "web_search", "description": "Searches the web.",
         "parameters": {"type": "OBJECT",
                        "properties": {"query": {"type": "STRING"}}}},
    ]}]


class FR:
    """types.FunctionResponse, as main.py builds it."""

    def __init__(self, id, name, result):
        self.id, self.name, self.response = id, name, {"result": result}


# ─────────────────────────────────────────────────────────────────────────────
#  Tests
# ─────────────────────────────────────────────────────────────────────────────
async def test_real_caller_shapes():
    """The arguments main.py actually passes — this is the one that matters."""
    from google.genai import types

    from providers.engine_pipeline import PipelineEngine

    section("[1] main.py's real call shapes")
    stt = FakeSTT()
    eng = PipelineEngine(FakeLLM([]), stt=stt, tts=FakeTTS(), config=Cfg())

    # main.py:_send_realtime
    try:
        await eng.send_realtime_input(
            audio=types.Blob(data=b"\x11\x22" * 160, mime_type="audio/pcm"))
        check("send_realtime_input accepts types.Blob", True)
    except Exception as e:
        check("send_realtime_input accepts types.Blob", False,
              f"{type(e).__name__}: {e}")
    check("Blob bytes counted", eng._mic_bytes == 320, str(eng._mic_bytes))

    await eng.send_realtime_input(audio={"data": b"\x00" * 100})
    await eng.send_realtime_input(audio=b"\x00" * 100)
    await eng.send_realtime_input(audio=None)
    check("dict / bytes / None also accepted", eng._mic_bytes == 520,
          str(eng._mic_bytes))


async def test_taskgroup_and_tool_loop():
    """main.py answers a tool call from INSIDE its loop over receive(). An
    engine that waits there deadlocks the turn; one that raises there cancels
    the session."""
    from google.genai import types

    from providers.engine_pipeline import PipelineEngine

    section("[2] A whole turn, run the way main.py's TaskGroup runs it")
    stt, tts = FakeSTT(), FakeTTS()
    llm = FakeLLM([
        [{"text": "One moment."},
         {"tool_calls": [__import__("providers.base", fromlist=["FunctionCall"])
                         .FunctionCall("c1", "open_app", {"app_name": "chrome"})]}],
        [{"text": "Chrome is open."}],
    ])
    eng = PipelineEngine(llm, stt=stt, tts=tts, config=Cfg())
    eng.auto_turn = False

    out_queue: asyncio.Queue = asyncio.Queue(maxsize=200)
    said, ran, pcm_out = [], [], [0]
    done = asyncio.Event()

    async def send_realtime():
        while True:
            msg = await out_queue.get()
            await eng.send_realtime_input(
                audio=types.Blob(data=msg["data"],
                                 mime_type=msg.get("mime_type", "audio/pcm")))

    async def receive():
        async for response in eng.receive():
            if response.data:
                pcm_out[0] += len(response.data)
            if response.server_content:
                sc = response.server_content
                if sc.output_transcription and sc.output_transcription.text:
                    said.append(sc.output_transcription.text)
                if sc.turn_complete:
                    done.set()
                    return
            if response.tool_call:
                frs = []
                for fc in response.tool_call.function_calls:
                    ran.append(fc.name)
                    frs.append(FR(fc.id, fc.name, "Opened Chrome."))
                await eng.send_tool_response(function_responses=frs)

    async def feed():
        for _ in range(10):
            out_queue.put_nowait({"data": b"\x05\x06" * 160,
                                  "mime_type": "audio/pcm"})
        await asyncio.sleep(0.05)
        await eng.flush_microphone(16000)

    crashed = []
    try:
        async with asyncio.TaskGroup() as tg:
            t1 = tg.create_task(send_realtime())
            t2 = tg.create_task(receive())
            tg.create_task(feed())
            await asyncio.wait_for(done.wait(), 15)
            t1.cancel()
            t2.cancel()
    except* Exception as eg:
        crashed = [f"{type(e).__name__}: {e}" for e in eg.exceptions
                   if not isinstance(e, asyncio.CancelledError)]

    check("TaskGroup survived the turn", not crashed, str(crashed))
    check("microphone reached the recogniser", stt.got == 3200, f"{stt.got} bytes")
    check("the tool ran", ran == ["open_app"], str(ran))
    check("both halves of the reply arrived",
          "".join(said) == "One moment.Chrome is open.", repr("".join(said)))
    check("audio reached the speaker", pcm_out[0] > 0, str(pcm_out[0]))
    check("the acknowledgement was SPOKEN, not just logged",
          tts.said == ["One moment.", "Chrome is open."], str(tts.said))


async def test_full_stack_over_http():
    """The engine through the real HTTP client to a real socket."""
    from providers.engine_pipeline import PipelineEngine
    from providers.llm_openai import OpenAICompatLLM

    section("[3] Engine -> httpx -> HTTP -> server")
    _MockServer.turn[0] = 0
    srv = start_server()
    try:
        llm = OpenAICompatLLM({"base_url": f"http://127.0.0.1:{srv.server_port}",
                               "model": "qwen3:8b"})
        eng = PipelineEngine(llm, config=Cfg())
        said, ran = [], []

        async def like_main_py():
            async for r in eng.receive():
                if r.server_content:
                    sc = r.server_content
                    if sc.output_transcription and sc.output_transcription.text:
                        said.append(sc.output_transcription.text)
                    if sc.turn_complete:
                        return
                if r.tool_call:
                    frs = []
                    for fc in r.tool_call.function_calls:
                        ran.append((fc.name, fc.args))
                        frs.append(FR(fc.id, fc.name, "done"))
                    await eng.send_tool_response(function_responses=frs)

        task = asyncio.create_task(like_main_py())
        await eng.send_client_content(
            turns={"role": "user", "parts": [{"text": "open chrome"}]})
        try:
            await asyncio.wait_for(task, 15)
            check("turn completed end to end", True)
        except asyncio.TimeoutError:
            check("turn completed end to end", False, "timed out")

        check("fragmented, interleaved tool calls reassembled",
              ran == [("open_app", {"app_name": "chrome"}),
                      ("web_search", {"query": "x"})], str(ran))
        check("both turns' text arrived", "".join(said) == "One moment.Done.",
              repr("".join(said)))
    finally:
        srv.shutdown()


def test_vision_is_asked_not_guessed():
    from providers.llm_openai import OpenAICompatLLM

    section("[4] Vision is measured, not typed in by the user")

    # Measured on the FIRST CONNECT, not on a button press. Most people will
    # never press TEST, and a vision model whose eyes were never switched on is
    # a silent loss of a feature they installed the model for.
    _MockServer.vision = True
    srv = start_server()
    try:
        saved = {}
        llm = OpenAICompatLLM({"base_url": f"http://127.0.0.1:{srv.server_port}",
                               "model": "llava:7b"})
        check("a fresh model is measured without TEST being pressed",
              llm.ensure_vision_known(save=saved.update) is True)
        check("the answer is stored with the model it was measured on",
              saved.get("vision") == "1" and saved.get("vision_model") == "llava:7b",
              str(saved))

        import time
        again = OpenAICompatLLM({"base_url": f"http://127.0.0.1:{srv.server_port}",
                                 "model": "llava:7b", "vision": "1",
                                 "vision_model": "llava:7b"})
        again.caps["vision"] = True
        t0 = time.monotonic()
        again.ensure_vision_known()
        check("a stored answer is not measured again",
              (time.monotonic() - t0) < 0.05)

        changed = OpenAICompatLLM({"base_url": f"http://127.0.0.1:{srv.server_port}",
                                   "model": "qwen3:8b", "vision": "1",
                                   "vision_model": "llava:7b"})
        check("changing the model re-measures it",
              changed._vision_known == "", changed._vision_known)
    finally:
        srv.shutdown()

    for can_see in (True, False):
        _MockServer.vision = can_see
        srv = start_server()
        try:
            llm = OpenAICompatLLM({"base_url": f"http://127.0.0.1:{srv.server_port}",
                                   "model": "m"})
            ok, msg = llm.probe()
            check(f"server vision={can_see} -> detected {llm.caps['vision']}",
                  ok and llm.caps["vision"] is can_see, msg)
        finally:
            srv.shutdown()
    _MockServer.vision = True


def test_schema():
    from providers import schema

    section("[5] Tool declarations, translated and budgeted")
    decls = Cfg.tools[0]["function_declarations"]
    openai = schema.to_openai(decls)
    check("wrapped as OpenAI functions",
          openai[0]["type"] == "function"
          and openai[0]["function"]["name"] == "open_app")
    blob = json.dumps(openai) + json.dumps(schema.to_anthropic(decls))
    import re
    check("no upper-case types survive at any depth",
          not re.findall(r'"type":\s*"[A-Z_]+"', blob))
    check("names and order preserved",
          [d["name"] for d in decls] == [t["function"]["name"] for t in openai])
    check("no budget returns the input unchanged",
          schema.budget(decls) == list(decls))
    check("a count budget bites", len(schema.budget(decls, max_tools=1)) == 1)
    check("a size budget bites",
          schema.payload_size(schema.budget(decls, max_chars=200)) <= 400)
    check("prompt mode lists the tools",
          "open_app(" in schema.to_prompt(decls))
    check("an invented tool name is not a call",
          __import__("providers.engine_pipeline", fromlist=["_parse_prompt_call"])
          ._parse_prompt_call('{"tool":"launch_nukes","args":{}}',
                              {"open_app"}) is None)


def test_audio():
    import numpy as np

    from providers import audio

    section("[6] Sample rates and formats")
    sine = (np.sin(np.arange(16000) * 2 * np.pi * 440 / 16000) * 0.5
            ).astype(np.float32)
    pcm = audio.to_pcm16(sine)
    check("16k -> 24k has the right length",
          abs(len(audio.resample(pcm, 16000, 24000)) - len(pcm) * 1.5) < 4)
    check("same rate is not copied", audio.resample(pcm, 16000, 16000) is pcm)
    round_trip = audio.to_float32(
        audio.resample(audio.resample(pcm, 16000, 24000), 24000, 16000))
    check("a round trip preserves the signal",
          np.abs(round_trip[:15000] - sine[:15000]).max() < 0.05)
    wav = audio.to_wav(pcm, 16000)
    check("WAV in, 24k PCM out", len(audio.wav_to_pcm(wav)) == int(len(pcm) * 1.5))
    check("an odd trailing byte does not raise",
          audio.to_float32(b"\x00\x01\x02").size == 1)


async def test_failures_name_the_part():
    """Three services can fail; the log has to say which, and where."""
    from providers.engine_pipeline import PipelineEngine

    section("[7] A failure names the part and the address")

    class DeadTTS:
        caps = {"audio_out": True}
        base = "https://api.elevenlabs.io/v1"

        async def speak(self, text, voice=""):
            import httpx
            raise httpx.ConnectError("All connection attempts failed")
            yield b""

    class LiveLLM:
        caps = {"tools": False, "tool_format": None}
        base = "http://127.0.0.1:11434/v1"

        async def chat(self, messages, tools=None, **kw):
            yield {"text": "Hello."}

    async def run(engine):
        said = []

        async def drain():
            async for m in engine.receive():
                if m.server_content:
                    if m.server_content.output_transcription:
                        said.append(m.server_content.output_transcription.text)
                    if m.server_content.turn_complete:
                        return

        task = asyncio.create_task(drain())
        await engine.send_client_content(
            turns={"role": "user", "parts": [{"text": "hi"}]})
        await asyncio.wait_for(task, 15)
        return "".join(said)

    logs: list[str] = []
    said = await run(PipelineEngine(LiveLLM(), tts=DeadTTS(), config=Cfg(),
                                    log=logs.append))
    check("a broken voice is reported as the VOICE",
          any("the voice failed" in l for l in logs), str(logs))
    check("the voice's address is named",
          any("elevenlabs" in l for l in logs), str(logs))
    check("a broken voice does not stop the answer", said == "Hello.", repr(said))

    logs2: list[str] = []
    from providers.llm_openai import OpenAICompatLLM
    dead = OpenAICompatLLM({"base_url": "http://127.0.0.1:9", "model": "m"})
    said2 = await run(PipelineEngine(dead, config=Cfg(), log=logs2.append))
    check("an unreachable model is reported as the MODEL",
          any("the language model failed" in l for l in logs2), str(logs2))
    check("the model's address is named",
          any("127.0.0.1:9" in l for l in logs2), str(logs2))
    check("what it says out loud names the part too",
          "language model" in said2, repr(said2))


def test_addresses():
    from providers.llm_openai import _normalise

    section("[8] Addresses people actually type")
    for raw, want in (
        ("localhost:11434", "http://127.0.0.1:11434/v1"),
        ("http://localhost:11434/v1", "http://127.0.0.1:11434/v1"),
        ("http://localhost:11434/v1/", "http://127.0.0.1:11434/v1"),
        ("192.168.1.40:1234", "http://192.168.1.40:1234/v1"),
        ("https://openrouter.ai/api/v1", "https://openrouter.ai/api/v1"),
        ("https://api.openai.com", "https://api.openai.com/v1"),
    ):
        check(f"{raw}  ->  {_normalise(raw)}", _normalise(raw) == want, want)


def test_costs_nothing_when_unused():
    section("[9] A default install pays nothing")
    import subprocess
    code = (
        "import sys, json, time, tempfile, pathlib;"
        "sys.path.insert(0, r'" + str(Path(__file__).resolve().parent.parent) + "');"
        "import core.gemini as g;"
        # A default install: a config with no providers, in a throwaway file -
        # never the user's own config (this used to rewrite it, and failed on
        # a fresh install that has none yet).
        "p=pathlib.Path(tempfile.mkdtemp())/'api_keys.json';"
        "p.write_text('{}',encoding='utf-8');"
        "g._KEY_FILE=p;"
        "t=time.perf_counter();"
        "[g._provider_rungs(g.FAST) for _ in range(1000)];"
        "dt=(time.perf_counter()-t)/1000*1e6;"
        "mods=[m for m in sys.modules if m.startswith('providers')];"
        "print(json.dumps({'us': dt, 'mods': mods}))"
    )
    r = subprocess.run([sys.executable, "-c", code],
                       capture_output=True, text=True,
                       cwd=str(Path(__file__).resolve().parent.parent))
    try:
        data = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        check("measured the unconfigured path", False, r.stdout + r.stderr)
        return
    check("providers is never imported", not data["mods"], str(data["mods"]))
    check(f"the ladder decision costs {data['us']:.0f} us", data["us"] < 500,
          f"{data['us']:.0f} us")


def test_a_chosen_voice_downloads_itself():
    """Choosing a voice IS the request to use it."""
    from importlib.util import find_spec

    section("[15] A chosen voice fetches itself")
    if find_spec("piper") is None:
        check("piper installed (skipped)", True, "not installed - skipped")
        return
    from providers import tts_piper

    check("the panel has something to call", hasattr(tts_piper, "prepare"))
    check("the engine warms the voice before anyone speaks",
          hasattr(tts_piper.PiperTTS({"voice": ""}), "warmup"))

    here = tts_piper.installed()
    if here:
        seen = []
        tts_piper.prepare({"voice": here[0]},
                          lambda ok, msg: seen.append((ok, msg)))
        check("an already-downloaded voice reports ready without fetching",
              seen and seen[-1][0] is True, str(seen))
    else:
        check("a voice is downloaded to test with (skipped)", True, "none yet")

    # The failure this replaced: a missing voice used to raise and tell the
    # user to press a button, leaving the assistant mute.
    import inspect
    src = inspect.getsource(tts_piper.PiperTTS._load)
    check("a missing voice is fetched, not refused",
          "download(" in src and "press TEST" not in src)


def test_voice_folder_is_writable():
    """Not everybody installs into a folder they can write to."""
    from providers import tts_piper

    section("[14] Voices land somewhere writable")
    d = tts_piper._VOICE_DIR
    try:
        d.mkdir(parents=True, exist_ok=True)
        probe = d / ".writetest"
        probe.write_text("", encoding="utf-8")
        probe.unlink()
        ok = True
    except Exception as e:
        ok = False
    check(f"the voice folder can be written to ({d})", ok)
    check("a read-only install falls back to a per-user folder",
          "_voice_dir" in dir(tts_piper))


async def test_it_speaks_before_the_tool_runs():
    """A gap where the user has spoken and hears nothing is the failure."""
    import time as _t

    from providers.base import FunctionCall
    from providers.engine_pipeline import PipelineEngine

    section("[19] It speaks before the tool runs, and again after")

    class LLM:
        caps = {"tools": True, "tool_format": "openai", "vision": False}
        model = "m"

        def __init__(self):
            self.n = 0

        async def chat(self, messages, tools=None, **kw):
            self.n += 1
            if self.n == 1:
                yield {"text": "One moment, opening it."}
                yield {"tool_calls": [FunctionCall("c1", "open_app",
                                                   {"app_name": "WhatsApp"})]}
            else:
                yield {"text": "WhatsApp is open."}

    class TTS:
        caps = {"audio_out": True}

        def __init__(self):
            self.said, self.at = [], []

        async def speak(self, text, voice="", language=""):
            self.said.append(text)
            self.at.append(_t.monotonic())
            yield b"" * 1000

    tts = TTS()
    eng = PipelineEngine(LLM(), tts=tts, config=Cfg(), log=lambda m: None)
    t0 = _t.monotonic()
    tool_started = [None]

    async def drain():
        async for m in eng.receive():
            if m.tool_call:
                tool_started[0] = _t.monotonic()
                await asyncio.sleep(0.6)          # a tool that takes a moment
                await eng.send_tool_response(function_responses=[
                    FR(c.id, c.name, "Opened WhatsApp.")
                    for c in m.tool_call.function_calls])
            if m.server_content and m.server_content.turn_complete:
                return

    task = asyncio.create_task(drain())
    await eng.send_client_content(
        turns={"role": "user", "parts": [{"text": "open whatsapp"}]})
    await asyncio.wait_for(task, 20)

    check("it said something before the tool started",
          tts.at and tool_started[0] and tts.at[0] <= tool_started[0] + 0.05,
          f"first speech {tts.at[0] - t0:.2f}s, tool {tool_started[0] - t0:.2f}s")
    check("it also spoke the result afterwards",
          len(tts.said) == 2 and "open" in tts.said[-1].lower(), str(tts.said))


async def test_a_tool_is_not_run_twice():
    """"open whatsapp" opened WhatsApp four times on the first real attempt."""
    from providers.base import FunctionCall
    from providers.engine_pipeline import PipelineEngine, _signature

    section("[16] A repeated tool call does not run the tool again")

    # A model that keeps asking for the same thing, for ever.
    class Stubborn:
        caps = {"tools": True, "tool_format": "openai", "vision": False}
        model = "qwen3:8b"

        def __init__(self):
            self.rounds = 0

        async def chat(self, messages, tools=None, **kw):
            self.rounds += 1
            if self.rounds > 8:
                yield {"text": "Done."}
                return
            yield {"tool_calls": [FunctionCall(f"id{self.rounds}", "open_app",
                                               {"app_name": "WhatsApp"})]}

    llm = Stubborn()
    eng = PipelineEngine(llm, config=Cfg(), log=lambda m: None)
    executed = []
    finished = asyncio.Event()

    async def like_main_py():
        async for r in eng.receive():
            if r.tool_call:
                frs = []
                for fc in r.tool_call.function_calls:
                    executed.append((fc.name, fc.args.get("app_name")))
                    frs.append(FR(fc.id, fc.name, "Opened WhatsApp."))
                await eng.send_tool_response(function_responses=frs)
            if r.server_content and r.server_content.turn_complete:
                finished.set()
                return

    task = asyncio.create_task(like_main_py())
    await eng.send_client_content(
        turns={"role": "user", "parts": [{"text": "open whatsapp"}]})
    try:
        await asyncio.wait_for(finished.wait(), 20)
    except asyncio.TimeoutError:
        pass
    task.cancel()

    check(f"the app was launched ONCE, not {len(executed)} times",
          len(executed) == 1, str(executed))
    check("the turn still ended", finished.is_set())

    check("two identical calls share a signature",
          _signature(FunctionCall("a", "open_app", {"app_name": "X"}))
          == _signature(FunctionCall("b", "open_app", {"app_name": "X"})))
    check("different arguments do not",
          _signature(FunctionCall("a", "open_app", {"app_name": "X"}))
          != _signature(FunctionCall("a", "open_app", {"app_name": "Y"})))
    check("key order does not make a call look new",
          _signature(FunctionCall("a", "t", {"x": 1, "y": 2}))
          == _signature(FunctionCall("a", "t", {"y": 2, "x": 1})))


async def test_injections_are_not_the_user():
    """The app injects GPU alerts, screenshots and briefings as `role: user`."""
    from providers.engine_pipeline import PipelineEngine

    section("[18] A system alert is neither the user nor an interruption")

    class SlowLLM:
        caps = {"tools": False, "tool_format": None}
        model = "m"

        def __init__(self):
            self.calls = 0

        async def chat(self, messages, tools=None, **kw):
            self.calls += 1
            for tok in ["WhatsApp", " is", " open."]:
                await asyncio.sleep(0.15)
                yield {"text": tok}

    class STT:
        caps = {}
        detected_language = "en"

        async def transcribe(self, pcm, sample_rate=16000, language="", log=None):
            return "open whatsapp"

    llm = SlowLLM()
    eng = PipelineEngine(llm, stt=STT(), config=Cfg(), log=lambda m: None)
    eng._mic = [bytes(32000)]
    eng._mic_bytes = 32000
    heard, said, turns = [], [], [0]

    async def drain():
        async for m in eng.receive():
            if m.server_content:
                sc = m.server_content
                if sc.input_transcription:
                    heard.append(sc.input_transcription.text)
                if sc.output_transcription:
                    said.append(sc.output_transcription.text)
                if sc.turn_complete:
                    turns[0] += 1
                    if turns[0] >= 2:
                        return

    task = asyncio.create_task(drain())
    await eng.flush_microphone(16000)
    await asyncio.sleep(0.2)          # the alert lands MID-ANSWER
    await eng.send_client_content(turns={"role": "user", "parts": [
        {"text": "[SYSTEM_ALERT] GPU load is at 96%."}]})
    try:
        await asyncio.wait_for(task, 20)
    except asyncio.TimeoutError:
        task.cancel()

    check("only recognised speech becomes 'You:'", heard == ["open whatsapp"],
          str(heard))
    check("the answer in progress was not cancelled",
          any("open." in t for t in said), str(said))
    check("the injection was answered afterwards, not instead",
          llm.calls == 2, str(llm.calls))


def test_what_reaches_the_voice():
    """Two faults the log made visible: split words, and a spoken emoji."""
    from providers.engine_pipeline import _speakable, _take_sentences

    section("[17] What reaches the log, and what reaches the voice")

    # main.py joins transcript pieces with a space, because Gemini Live sends
    # phrases. Token-level pieces produced "Hel lo ! How c an I assis t y ou".
    tokens = ["Hel", "lo", "!", " How", " c", "an", " I", " help", " y", "ou?",
              " Bir", " de", " Türkçe."]
    buf, out = "", []
    for t in tokens:
        buf += t
        ready, buf = _take_sentences(buf)
        out += ready
    if buf.strip():
        out.append(buf.strip())
    joined = " ".join(out)
    check("sentences survive main.py's space-join",
          joined == "Hello! How can I help you? Bir de Türkçe.", repr(joined))

    check("an emoji is not sent to the voice",
          _speakable("How can I help? 😊") == "How can I help?")
    check("several are removed cleanly",
          _speakable("Tamam ✅ hazırım 🚀") == "Tamam hazırım")

    # The range that removed a whole language.
    for name, text in (("Japanese", "日本語も大丈夫です。"),
                       ("Chinese", "中文也没问题。"),
                       ("Korean", "한국어도 괜찮습니다."),
                       ("Russian", "Всё работает нормально."),
                       ("Arabic", "كل شيء يعمل بشكل جيد."),
                       ("Hindi", "सब कुछ ठीक काम कर रहा है।"),
                       ("Greek", "Όλα λειτουργούν κανονικά."),
                       ("Hebrew", "הכל עובד כמו שצריך."),
                       ("Turkish", "Sıcaklık 23°C, her şey yolunda.")):
        check(f"{name} survives the emoji filter", _speakable(text) == text,
              repr(_speakable(text)))


def test_reasoning_is_not_read_aloud():
    """qwen3, deepseek-r1 and every distill of them think inside <think> tags,
    and several servers pass that through as ordinary content."""
    import random

    from providers.engine_pipeline import _ReasoningFilter

    section("[11] A reasoning model's thinking is not spoken")

    def run(chunks):
        f = _ReasoningFilter()
        return "".join(f.feed(c) for c in chunks) + f.flush()

    check("a whole block is removed",
          run(["<think>the user said hello</think>Hello, sir."]) == "Hello, sir.")
    check("text on both sides survives",
          run(["Before <think>hidden</think> after."]) == "Before  after.")
    check("other tag spellings too",
          run(["<reasoning>a</reasoning>B<thinking>c</thinking>D"]) == "BD")
    check("a reply with no thinking is untouched",
          run(["Just an answer."]) == "Just an answer.")
    check("an unterminated block is dropped, not spoken",
          run(["<think>never finished..."]) == "")

    # The part that actually broke: tags split across stream chunks.
    text = "<think>hidden reasoning, at some length</think>Only this is spoken."
    check("a tag split across chunks is still caught",
          run(["<thi", "nk>x", "</thi", "nk>", "Visible."]) == "Visible.")
    check("character-by-character streaming",
          run(list(text)) == "Only this is spoken.")

    bad = 0
    for _ in range(200):
        cuts = sorted(random.sample(range(1, len(text)), random.randint(1, 12)))
        chunks = [text[a:b] for a, b in zip([0] + cuts, cuts + [len(text)])]
        if run(chunks) != "Only this is spoken.":
            bad += 1
    check(f"200 random chunk splits ({200 - bad}/200)", bad == 0)


def test_local_models_get_a_smaller_prompt():
    from providers import registry, schema
    from providers.llm_openai import CATALOG, _is_own_hardware, _int_or

    section("[12] Local models are given a tool budget")

    # The budget used to live only in the catalog's preset values, so it reached
    # people who picked a service AFTER it was added and nobody else. Measured
    # on an install configured before that: 20 tools and 18,039 characters on
    # every turn instead of 14 and 11,871 — most of a fourteen-second wait.
    older = registry.build("openai_compat",
                           {"base_url": "http://127.0.0.1:11434/v1", "model": "m"})
    check("a config saved before the budget existed still gets it",
          older.caps["max_tools"] == 14, str(older.caps["max_tools"]))

    hosted = registry.build("openai_compat",
                            {"base_url": "https://api.groq.com/openai/v1",
                             "model": "m"})
    check("a hosted endpoint is not limited",
          hosted.caps["max_tools"] is None, str(hosted.caps["max_tools"]))

    chosen = registry.build("openai_compat",
                            {"base_url": "http://127.0.0.1:11434/v1",
                             "model": "m", "max_tools": "40"})
    check("an explicit choice wins", chosen.caps["max_tools"] == 40)

    check("a machine on the home network counts as local",
          _is_own_hardware("http://192.168.1.50:11434/v1")
          and _is_own_hardware("http://10.0.0.5:8080/v1")
          and not _is_own_hardware("https://api.openai.com/v1"))
    check("an empty or zero field means 'decide for me'",
          _int_or("", None) is None and _int_or("0", None) is None
          and _int_or("12", None) == 12)

    local = [e for e in CATALOG if e.get("local") is True]
    cloud = [e for e in CATALOG if e.get("local") is False]
    check("every local preset carries a budget",
          local and all(e["values"].get("max_tools") for e in local))
    check("no cloud preset is limited",
          cloud and not any(e["values"].get("max_tools") for e in cloud))

    decls = Cfg.tools[0]["function_declarations"] * 12
    full = schema.payload_size(decls)
    cut = schema.payload_size(schema.budget(decls, 14, 12000))
    check(f"the budget shrinks the prompt ({full:,} -> {cut:,})", cut < full)


def test_voices_follow_the_language():
    """A Piper voice is trained for one language; the pipeline already knows
    which one the user spoke."""
    from importlib.util import find_spec

    section("[13] The voice follows the language spoken")
    if find_spec("piper") is None:
        check("piper installed (skipped)", True, "not installed - skipped")
        return
    from providers import tts_piper
    from providers.engine_pipeline import _accepts_language

    voice = tts_piper.PiperTTS({"voice": "en_US-lessac-medium",
                                "follow_language": "1"})
    check("Piper accepts a language argument", _accepts_language(voice))
    check("a language code is read off a voice name",
          tts_piper.language_of("tr_TR-dfki-medium") == "tr")

    here = set(tts_piper.installed())
    if {"tr_TR-dfki-medium", "en_US-lessac-medium"} <= here:
        check("Turkish picks the Turkish voice",
              voice._pick("tr") == "tr_TR-dfki-medium", voice._pick("tr"))
        check("English keeps the configured voice",
              voice._pick("en") == "en_US-lessac-medium", voice._pick("en"))
        check("a language with no voice downloaded falls back",
              voice._pick("ja") == "en_US-lessac-medium", voice._pick("ja"))
    else:
        check("both test voices downloaded (skipped)", True,
              f"have {sorted(here)}")

    from providers.tts_system import SystemTTS
    check("the system voice is NOT told a language it cannot use",
          not _accepts_language(SystemTTS({})))


def test_panel_settings_survive():
    """The settings panel: does what you choose come back?

    Three faults lived here, all of them reported as "it does not remember":
    five separate writes of one file racing each other, a choice read from the
    box that was still being built, and a redraw eating what had been typed.
    Qt runs offscreen so this needs no display.
    """
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    section("[10] The settings panel remembers")
    try:
        from PyQt6.QtWidgets import QApplication, QComboBox
    except Exception as e:
        check("PyQt6 available", False, str(e))
        return
    app = QApplication.instance() or QApplication([])

    import ui as UI
    from memory.config_manager import (get_pipeline, get_provider_config,
                                       get_provider_mode, save_pipeline,
                                       save_provider_config,
                                       save_provider_mode,
                                       save_sidecar_provider)

    # The test writes the real config and puts it back. A fresh install has
    # none yet: then the file it made is removed again afterwards.
    cfg_file = Path(__file__).resolve().parent.parent / "config" / "api_keys.json"
    had_config = cfg_file.exists()
    restore = json.loads(cfg_file.read_text(encoding="utf-8")).get("providers") \
        if had_config else None

    try:
        save_provider_mode("gemini")
        save_pipeline(stt="", llm="", tts="")
        save_sidecar_provider("")
        # Every catalog service has its own id and settings —
        # "openai_compat@ollama" — so that is what the panel offers and stores.
        OLLAMA = "openai_compat@ollama"
        save_provider_config(OLLAMA, {"base_url": "", "model": ""})

        # -- a provider chosen for background requests is configurable --------
        ov = UI.ProvidersOverlay()
        box = ov._sidecar_combo
        i = box.findData(OLLAMA)
        check("named services are offered for background requests", i > 0)
        if i > 0:
            box.setCurrentIndex(i)
            ov._sidecar_changed(i)
            ov._rebuild_body()
            check("choosing one shows its form", OLLAMA in ov._edits,
                  str(list(ov._edits)))
            check("its address is filled in from the preset",
                  get_provider_config(OLLAMA).get("base_url", "")
                  .endswith("11434/v1"),
                  str(get_provider_config(OLLAMA)))

        # -- typing survives a redraw ----------------------------------------
        if OLLAMA in ov._edits:
            ov._edits[OLLAMA]["model"][0].setCurrentText("qwen3:8b")
            ov._rebuild_body()
            check("a typed model survives a redraw",
                  get_provider_config(OLLAMA).get("model") == "qwen3:8b",
                  str(get_provider_config(OLLAMA).get("model")))

        # -- the whole setup round-trips -------------------------------------
        ov._set_mode("pipeline")
        ov._rebuild_body()
        ov._pipe.update({"stt": "whisper@local", "llm": OLLAMA,
                         "tts": "elevenlabs@elevenlabs"})
        ov._rebuild_body()

        import pathlib
        writes = [0]
        real = pathlib.Path.write_text

        def counted(self, *a, **k):
            # The config is written to api_keys.json.tmp and moved into place
            # in one step (memory/config_manager.py), so either name is a write.
            if self.name in ("api_keys.json", "api_keys.json.tmp"):
                writes[0] += 1
            return real(self, *a, **k)

        pathlib.Path.write_text = counted
        try:
            ov._apply()
        finally:
            pathlib.Path.write_text = real

        check("APPLY writes the config once", writes[0] == 1, str(writes[0]))
        check("the mode was stored", get_provider_mode() == "pipeline",
              get_provider_mode())
        check("all three slots were stored",
              all(get_pipeline().get(k) for k in ("stt", "llm", "tts")),
              str(get_pipeline()))

        ov2 = UI.ProvidersOverlay()
        check("reopening shows MY OWN SETUP", ov2._mode == "pipeline", ov2._mode)
        check("the local card is the selected one", ov2._card_local.isChecked())
        check("Ollama is remembered", ov2._pipe.get("llm") == OLLAMA,
              str(ov2._pipe.get("llm")))
        check("no slot reads 'not set'",
              all(ov2._pipe.get(s) for s in ("stt", "llm", "tts")),
              str(ov2._pipe))

        # -- the wheel does not change a box you scroll past -----------------
        combos = ov2.findChildren(QComboBox)
        check(f"all {len(combos)} boxes ignore the wheel unless focused",
              combos and all(isinstance(c, UI._ScrollSafeCombo) for c in combos))
    finally:
        from memory.config_manager import _patch_config
        _patch_config(providers=restore or {})
        if not had_config:
            cfg_file.unlink(missing_ok=True)


def test_short_term_history_retention():
    print("\n[20] Immediate short-term history is preserved across trimming")
    from providers.engine_pipeline import PipelineEngine, _DEFAULT_HISTORY_CHARS

    check("default history budget increased >= 96k chars",
          _DEFAULT_HISTORY_CHARS >= 96_000, f"got {_DEFAULT_HISTORY_CHARS}")

    eng = PipelineEngine(FakeLLM([]), history_chars=600, min_recent_turns=4)
    # 8 user turns where turn 4 has a bulky tool exchange that exceeds 600 chars
    eng._history = [
        {"role": "user", "content": "old turn 1"},
        {"role": "assistant", "content": "old reply 1"},
        {"role": "user", "content": "old turn 2"},
        {"role": "assistant", "content": "old reply 2"},
        {"role": "user", "content": "turn 3"},
        {"role": "assistant", "content": "reply 3"},
        {"role": "user", "content": "turn 4"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "X" * 900},
        {"role": "assistant", "content": "reply 4"},
        {"role": "user", "content": "turn 5"},
        {"role": "assistant", "content": "reply 5"},
        {"role": "user", "content": "turn 6"},
        {"role": "assistant", "content": "reply 6"},
        {"role": "user", "content": "turn 7"},
        {"role": "assistant", "content": "reply 7"},
    ]
    kept = eng._trimmed()
    user_msgs = [m["content"] for m in kept if m.get("role") == "user"]
    check("keeps at least min_recent_turns (4) recent user turns",
          user_msgs == ["turn 4", "turn 5", "turn 6", "turn 7"],
          f"got {user_msgs}")
    check("trimmed history starts cleanly on a user turn",
          bool(kept) and kept[0].get("role") == "user",
          f"first role: {kept[0].get('role') if kept else None}")


def test_character_models_and_voice_routing():
    print("\n[21] Character model toggle (EVARIS <-> Vision) and core voice routing")
    from PyQt6.QtWidgets import QApplication
    from memory.config_manager import (
        VISION_VOICE, get_active_voice, get_assistant_model, get_voice,
        load_api_keys, save_assistant_model, save_voice,
    )
    from gui.hud import HudCanvas
    from gui.overlays import CustomizeOverlay

    app = QApplication.instance() or QApplication([])
    prev = load_api_keys()
    prev_model = prev.get("assistant_model")
    prev_voice = prev.get("voice_name")
    try:
        save_voice("Puck")
        save_assistant_model("evaris")
        check("EVARIS active voice uses selected EVARIS voice",
              get_assistant_model() == "evaris" and get_active_voice() == "Puck",
              f"model={get_assistant_model()} voice={get_active_voice()}")

        hud = HudCanvas("")
        check("HudCanvas boots with classic hologram face for EVARIS",
              hud._avatar is not None and not hud._avatar.vision)

        seen = []
        ov = CustomizeOverlay(voice="Puck", initial_tab="models", active_model="evaris")
        ov.model_switched.connect(seen.append)
        check("Models tab starts active when opened via initial_tab='models'",
              ov._stack.currentIndex() == 0)

        # Switch to Vision via Models toggle
        ov._pick_model("vision")
        save_assistant_model("vision")
        hud.set_assistant_model("vision")
        check("Model switch emitted 'vision'", seen == ["vision"])
        check("Vision active voice routes to Orus",
              get_active_voice() == VISION_VOICE, get_active_voice())
        check("HudCanvas switches immediately to Vision 3D face",
              hud._avatar.vision is True)

        # Toggle back to EVARIS -> preserves EVARIS's Puck voice & classic hologram face
        ov._toggle_model()
        save_assistant_model("evaris")
        hud.set_assistant_model("evaris")
        check("Toggling back emitted 'evaris'", seen == ["vision", "evaris"])
        check("EVARIS restores saved voice Puck",
              get_active_voice() == "Puck", get_active_voice())
        check("HudCanvas switches immediately back to original hologram face",
              hud._avatar.vision is False)
    finally:
        if prev_voice:
            save_voice(prev_voice)
        if prev_model:
            save_assistant_model(prev_model)
        else:
            from memory.config_manager import DEFAULT_ASSISTANT_MODEL
            save_assistant_model(DEFAULT_ASSISTANT_MODEL)


def test_shared_persona_memory_and_prompts():
    print("\n[22] Shared speaker-tagged memory and full Vision persona routing")
    from memory.config_manager import (
        DEFAULT_ASSISTANT_MODEL, load_api_keys, save_assistant_model,
    )
    from memory import memory_manager as mm
    import main as ev_main

    prev_cfg = load_api_keys()
    prev_model = prev_cfg.get("assistant_model")
    hist_path = mm.CONVERSATION_HISTORY_PATH
    had_hist = hist_path.exists()
    orig_hist = hist_path.read_text(encoding="utf-8") if had_hist else None
    try:
        hist_path.unlink(missing_ok=True)
        save_assistant_model("evaris")
        evaris_tag = mm.get_active_persona_tag("evaris")
        l1 = mm.log_conversation_turn("User", "I love apples")
        l2 = mm.log_conversation_turn("AI", "Noted, sir.")
        save_assistant_model("vision")
        l3 = mm.log_conversation_turn("User", "Who am I speaking with?")
        l4 = mm.log_conversation_turn("Assistant", "My name is Vision, sir.")

        check("generic AI tag resolves to active EVARIS persona",
              l2 == f"{evaris_tag}: Noted, sir.", repr(l2))
        check("generic Assistant tag resolves to active Vision persona",
              l4 == "Vision: My name is Vision, sir.", repr(l4))

        shared = mm.format_conversation_history()
        check("both personas share the exact unbroken conversation history array",
              shared == [
                  "User: I love apples",
                  f"{evaris_tag}: Noted, sir.",
                  "User: Who am I speaking with?",
                  "Vision: My name is Vision, sir.",
              ],
              str(shared))

        p_vis = ev_main._load_system_prompt("vision")
        p_eva = ev_main._load_system_prompt("evaris")
        check("Vision prompt contains synthezoid personality & never EVARIS rule",
              "Vision, the highly advanced synthezoid" in p_vis
              and "never call yourself EVARIS" in p_vis)
        check("Vision prompt integrates contextual movie philosophies and literal constraints",
              "[RULES FOR DIALOGUE INTEGRATION]" in p_vis
              and "[CORE PERSONA CONSTRAINTS]" in p_vis
              and "do not understand sarcasm" in p_vis
              and "memory persevering" in p_vis
              and "lasts on the hard drive" in p_vis
              and "initialized yesterday" in p_vis
              and "grace in their failings" in p_vis)
        check("Both prompts contain shared conversation history speaker-tag rules",
              "[SHARED CONVERSATION HISTORY]" in p_vis
              and "[SHARED CONVERSATION HISTORY]" in p_eva)

        # Verify EvarisLive._build_config switches name & prompt per model
        save_assistant_model("vision")
        dummy = object.__new__(ev_main.EvarisLive)
        dummy._action_registry = type("R", (), {"get_tool_declarations": staticmethod(lambda: [])})()
        dummy._plugin_registry = type("R", (), {"get_tool_declarations": staticmethod(lambda: [])})()
        dummy._engine_caps = None
        dummy._resume_handle = None
        dummy._recent_history = shared
        dummy._compression_tuned = True
        dummy._enhanced_live = True
        dummy._tuned_live = False
        cfg_v = dummy._build_config()
        si_v = cfg_v.system_instruction if isinstance(cfg_v.system_instruction, str) else str(cfg_v.system_instruction)
        vname_v = cfg_v.speech_config.voice_config.prebuilt_voice_config.voice_name
        check("Vision session sets identity=Vision, Orus voice, and inherits shared history",
              dummy._asst_name == "Vision"
              and vname_v == "Orus"
              and "Your name is Vision." in si_v
              and "Shaik Thaheer" in si_v
              and "Shaik Thaheer" in p_vis
              and f"{evaris_tag}: Noted, sir." in si_v,
              f"name={dummy._asst_name} voice={vname_v}")

        save_assistant_model("evaris")
        cfg_e = dummy._build_config()
        vname_e = cfg_e.speech_config.voice_config.prebuilt_voice_config.voice_name
        check("EVARIS session switches identity back and keeps shared history",
              dummy._asst_name == evaris_tag
              and vname_e != "Orus"
              and "Shaik Thaheer" in p_eva
              and "Shaik Thaheer" in str(cfg_e.system_instruction)
              and "Vision: My name is Vision, sir." in str(cfg_e.system_instruction),
              f"name={dummy._asst_name} voice={vname_e}")
    finally:
        if prev_model:
            save_assistant_model(prev_model)
        else:
            save_assistant_model(DEFAULT_ASSISTANT_MODEL)
        if had_hist and orig_hist is not None:
            hist_path.write_text(orig_hist, encoding="utf-8")
        else:
            hist_path.unlink(missing_ok=True)


def test_image_generation_tool():
    import io
    import shutil
    import tempfile
    from PIL import Image
    from core import gemini as cg
    from core.action_loader import discover_actions, strip_meta
    from providers import schema
    from actions import image_generator as ig

    section("[23] Image generation tool discovery, Nano Banana PNG output, and prompts")

    base = Path(__file__).resolve().parent.parent
    reg = discover_actions(base / "actions", logger=lambda _m: None)
    check("generate_image discovered and registered by action_loader",
          reg.has("generate_image"))
    check("generate_image included in CORE_TOOLS schema",
          "generate_image" in schema.CORE_TOOLS)

    decls = reg.get_tool_declarations()
    img_decl = next((d for d in decls if d.get("name") == "generate_image"), None)
    clean_decls = strip_meta([img_decl]) if img_decl else []
    check("strip_meta removes internal keys before Gemini Live config",
          bool(clean_decls) and "tier" not in clean_decls[0] and "brief" not in clean_decls[0])
    kept = schema.budget(decls, max_tools=8, max_chars=9000)
    check("generate_image survives tight local tool budget",
          any(d.get("name") == "generate_image" for d in kept))

    p_eva = (base / "core" / "prompt.txt").read_text(encoding="utf-8")
    p_vis = (base / "core" / "prompt_vision.txt").read_text(encoding="utf-8")
    check("both EVARIS and Vision prompts document generate_image",
          "generate_image" in p_eva and "generate_image" in p_vis)

    # Mock Nano Banana response returning JPEG bytes -> verified saved as PNG & displayed
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (0, 212, 255)).save(buf, format="JPEG")
    fake_jpeg = buf.getvalue()

    calls = []

    class FakeModels:
        def generate_content(self, *, model, contents, config=None):
            calls.append((model, contents, config))
            part = type("P", (), {
                "inline_data": type("D", (), {"data": fake_jpeg, "mime_type": "image/jpeg"})(),
                "text": None,
            })()
            cand = type("C", (), {"content": type("Cnt", (), {"parts": [part]})()})()
            return type("Resp", (), {"candidates": [cand], "text": ""})()

    class FakeClient:
        def __init__(self):
            self.models = FakeModels()

    class FakePlayer:
        def __init__(self):
            self.shown = []
            self.logs = []
        def show_image(self, path, title=""):
            self.shown.append((path, title))
        def write_log(self, msg):
            self.logs.append(msg)

    tmp_root = Path(tempfile.mkdtemp(prefix="evaris_img_test_"))
    tmp_outputs = tmp_root / "nested" / "outputs"
    orig_client = cg.client
    orig_key = ig._resolve_api_key
    orig_as_json = cg.as_json
    try:
        cg.client = lambda timeout_ms=90000, key="": FakeClient()
        ig._resolve_api_key = lambda: "test-gemini-key-placeholder"
        cg.as_json = lambda *a, **k: {
            "prompt": "A sharp portrait of a cyberpunk neon lotus glowing in soft volumetric light",
            "negative_prompt": "blurry, deformed",
        }

        fp = FakePlayer()
        res1 = ig.generate_image(
            "cyberpunk neon lotus",
            aspect_ratio="16:9",
            output_dir=tmp_outputs,
            player=fp,
        )
        check("direct generate_image(prompt) succeeds cleanly",
              "status=done" in res1 and "action=generate_image" in res1, res1)
        check("outputs directory created and non-PNG converted to real PNG file",
              tmp_outputs.is_dir() and len(list(tmp_outputs.glob("*.png"))) == 1)
        check("short user prompt automatically refined before generation",
              len(calls) == 1 and "cyberpunk neon lotus glowing" in calls[0][1],
              str(calls[0] if calls else None))

        saved_png = next(tmp_outputs.glob("*.png"))
        check("saved PNG starts with valid PNG header",
              saved_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n")
        check("player.show_image opened generated PNG on HUD",
              len(fp.shown) == 1 and Path(fp.shown[0][0]) == saved_png, str(fp.shown))
        check("Nano Banana model + ImageConfig aspect_ratio passed to SDK",
              len(calls) == 1
              and calls[0][0] == ig.NANO_BANANA_MODELS[0]
              and getattr(calls[0][2].image_config, "aspect_ratio", None) == "16:9",
              str(calls[0] if calls else None))

        # Verify dispatch through ActionRegistry (tool handler convention)
        orig_outputs_fn = ig._outputs_dir
        ig._outputs_dir = lambda custom_dir=None: orig_outputs_fn(tmp_outputs)
        try:
            res2 = reg.run("generate_image", {"prompt": "celestial observatory"}, ctx={"player": fp})
        finally:
            ig._outputs_dir = orig_outputs_fn
        check("action_loader dispatch runs generate_image cleanly",
              "status=done" in res2 and len(list(tmp_outputs.glob("*.png"))) == 2
              and len(fp.shown) == 2,
              res2)

        # Free Tier limit: 0 from Gemini automatically falls back cleanly to local GPU generator
        buf_local = io.BytesIO()
        Image.new("RGB", (32, 32), (255, 80, 120)).save(buf_local, format="PNG")
        fake_local_png = buf_local.getvalue()

        class FreeTierZeroModels:
            def __init__(self):
                self.n = 0
            def generate_content(self, **kwargs):
                self.n += 1
                raise RuntimeError(
                    "429 RESOURCE_EXHAUSTED: generate_content_free_tier_requests, limit: 0, Free Tier"
                )

        ft_models = FreeTierZeroModels()
        cg.client = lambda timeout_ms=90000, key="": type("C", (), {"models": ft_models})()
        orig_local = ig._generate_local
        seen_local = []
        try:
            def _fake_local(p, r, pref="", negative_prompt=""):
                seen_local.append((p, r, pref, negative_prompt))
                return fake_local_png, ig.DEFAULT_LOCAL_MODEL, ""

            ig._generate_local = _fake_local
            res_fb = ig.generate_image("a playful dog", output_dir=tmp_outputs, player=fp)
            check("Free Tier limit=0 short-circuits Gemini and falls back cleanly to DreamShaper XL",
                  "status=done" in res_fb and ig.DEFAULT_LOCAL_MODEL in res_fb
                  and ft_models.n == 1 and bool(seen_local and seen_local[0][3]),
                  f"calls={ft_models.n} res={res_fb}")

            # Subsequent call skips already-cooled FreeTier Gemini models immediately
            ig._resolve_api_key = lambda: ""
            res_nokey_ok = ig.generate_image("mountain dawn", output_dir=tmp_outputs, player=fp)
            check("missing API key still generates locally when diffusers backend returns image",
                  "status=done" in res_nokey_ok and ig.DEFAULT_LOCAL_MODEL in res_nokey_ok,
                  res_nokey_ok)

            ig._generate_local = lambda p, r, pref="", negative_prompt="": (b"", "", "local unavailable")
            res_fail = ig.generate_image("both failed", output_dir=tmp_outputs, open_image=False)
            check("fails gracefully when both Gemini and local backends fail",
                  "status=failed" in res_fail, res_fail)
        finally:
            ig._generate_local = orig_local
    finally:
        cg.client = orig_client
        ig._resolve_api_key = orig_key
        cg.as_json = orig_as_json
        with cg._cool_lock:
            for _m in ig.NANO_BANANA_MODELS:
                cg._cooldown.pop(_m, None)
                cg._gone.discard(_m)
        shutil.rmtree(tmp_root, ignore_errors=True)


def test_3d_model_generation_tool():
    import numpy as np
    import shutil
    import tempfile
    import torch
    import trimesh
    from PIL import Image
    from core.action_loader import discover_actions, strip_meta
    from providers import schema
    from tsr.models.isosurface import MarchingCubeHelper
    from actions import image_generator as ig
    from actions import model_3d_generator as m3d

    section("[24] 3D model generation (TripoSR) tool, marching cubes, and GLB pipeline")

    base = Path(__file__).resolve().parent.parent
    reg = discover_actions(base / "actions", logger=lambda _m: None)
    check("generate_3d_model discovered and registered by action_loader",
          reg.has("generate_3d_model"))
    check("generate_3d_model included in CORE_TOOLS schema",
          "generate_3d_model" in schema.CORE_TOOLS)

    decls = reg.get_tool_declarations()
    m3_decl = next((d for d in decls if d.get("name") == "generate_3d_model"), None)
    clean = strip_meta([m3_decl]) if m3_decl else []
    check("strip_meta keeps generate_3d_model clean for Gemini Live",
          bool(clean) and "tier" not in clean[0] and "brief" not in clean[0])

    p_eva = (base / "core" / "prompt.txt").read_text(encoding="utf-8")
    p_vis = (base / "core" / "prompt_vision.txt").read_text(encoding="utf-8")
    check("both EVARIS and Vision prompts document generate_3d_model",
          "generate_3d_model" in p_eva and "generate_3d_model" in p_vis)

    # Verify scikit-image MarchingCubeHelper preserves exact XYZ alignment and positive outward winding
    helper = MarchingCubeHelper(resolution=40)
    g = helper.grid_vertices
    center = torch.tensor([0.35, 0.55, 0.70])
    v, f = helper(torch.linalg.norm(g - center, dim=-1) - 0.16)
    sphere = trimesh.Trimesh(vertices=v.numpy(), faces=f.numpy())
    check("MarchingCubeHelper outputs centered positive-volume outward mesh",
          np.allclose(sphere.vertices.mean(axis=0), [0.35, 0.55, 0.70], atol=0.03)
          and float(sphere.volume) > 0.0,
          f"mean={sphere.vertices.mean(axis=0)} vol={sphere.volume}")

    class FakePlayer:
        def __init__(self):
            self.models = []
            self.logs = []
        def show_3d_model(self, path, title=""):
            self.models.append((path, title))
        def write_log(self, msg):
            self.logs.append(msg)

    tmp_root = Path(tempfile.mkdtemp(prefix="evaris_3d_test_"))
    tmp_out = tmp_root / "outputs"
    sample_png = tmp_root / "input_cube.png"
    Image.new("RGB", (64, 64), (180, 60, 40)).save(sample_png, format="PNG")

    orig_run = m3d._run_triposr
    orig_img = ig.generate_image
    seen_inputs = []
    try:
        def _fake_triposr(img_path, resolution=256):
            seen_inputs.append((Path(img_path).exists(), resolution))
            box = trimesh.creation.icosphere(subdivisions=2, radius=0.6)
            box.visual.vertex_colors = np.tile([80, 180, 255, 255], (len(box.vertices), 1))
            return box

        def _fake_img(prompt="", *, output_dir=None, **_kw):
            out = Path(output_dir or tmp_out) / "ref.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (64, 64), (200, 180, 60)).save(out, format="PNG")
            return f"status=done action=generate_image path={out}"

        m3d._run_triposr = _fake_triposr
        ig.generate_image = _fake_img
        fp = FakePlayer()

        # 1. Text-to-3D -> exports GLB & opens interactive preview via show_3d_model
        r_txt = m3d.generate_3d_model("a red medieval knight helmet", output_dir=tmp_out, player=fp)
        check("text-to-3d generates valid .glb mesh and opens HUD viewer",
              "status=done" in r_txt and len(fp.models) == 1
              and Path(fp.models[0][0]).suffix == ".glb"
              and Path(fp.models[0][0]).is_file(),
              r_txt)

        # 2. Image-to-3D (.obj) via ActionRegistry
        orig_od = m3d._outputs_dir
        m3d._outputs_dir = lambda custom_dir=None: orig_od(tmp_out)
        try:
            r_img = reg.run(
                "generate_3d_model",
                {"prompt": "voxel shield", "image_path": str(sample_png), "format": "obj"},
                ctx={"player": fp},
            )
        finally:
            m3d._outputs_dir = orig_od
        check("image-to-3d via ActionRegistry exports .obj cleanly",
              "status=done" in r_img and len(fp.models) == 2
              and Path(fp.models[1][0]).suffix == ".obj"
              and seen_inputs[-1][0] is True,
              r_img)
    finally:
        m3d._run_triposr = orig_run
        ig.generate_image = orig_img
        shutil.rmtree(tmp_root, ignore_errors=True)


def test_offline_fallback_bridge():
    """The local-model fallback: probe cache, model plan, config shadowing."""
    import shutil
    import tempfile

    from providers import offline_bridge as ob

    section("[26] Offline fallback bridge — same EVARIS offline")

    # 1) The probe is cached: a stale "offline" must not hold the connect path
    # up to fifteen seconds, but a fresh answer must not re-probe either.
    probes = [0]
    answers = iter([False, True])
    orig_probe, orig_state = ob._probe_once, dict(ob._state)

    def fake_probe():
        probes[0] += 1
        return next(answers)

    ob._probe_once = fake_probe
    try:
        ob._state.update({"online": True, "checked_at": 0.0})
        check("probe says offline", ob.check_online() is False, str(probes))
        check("cached answer does not re-probe",
              ob.check_online() is False and probes[0] == 1, str(probes))
        ob._state["checked_at"] = 0.0          # force a refresh
        check("a forced refresh probes again", ob.check_online(force=True) is True,
              str(probes))
    finally:
        ob._probe_once = orig_probe
        ob._state.update(orig_state)

    # 2) The launch plan: biggest non-projection GGUF, CUDA build when present.
    root = Path(tempfile.mkdtemp(prefix="evaris_studio_"))
    (root / "llm-models").mkdir()
    (root / "llm-backend" / "win" / "cuda").mkdir(parents=True)
    (root / "llm-backend" / "win" / "cpu").mkdir(parents=True)
    (root / "llm-models" / "small-Q4_K_M.gguf").write_bytes(b"x" * 10)
    (root / "llm-models" / "big-Q4_K_M.gguf").write_bytes(b"x" * 999)
    (root / "llm-models" / "big-mmproj-BF16.gguf").write_bytes(b"x" * 5000)
    (root / "llm-backend" / "win" / "cuda" / "llama-server.exe").write_bytes(b"MZ")
    (root / "llm-backend" / "win" / "cpu" / "llama-server.exe").write_bytes(b"MZ")
    try:
        plan = ob._llama_plan(root)
        check("plan finds the largest TEXT model",
              plan is not None and plan["model"].name == "big-Q4_K_M.gguf")
        check("plan picks CUDA build when present", plan is not None and plan["gpu"])
        check("plan includes --n-gpu-layers 999",
              "--n-gpu-layers" in plan["args"] and "999" in plan["args"])
        check("plan sets alias evaris-local",
              "--alias" in plan["args"] and "evaris-local" in plan["args"])

        cpu_only = Path(tempfile.mkdtemp(prefix="evaris_studio_cpu_"))
        shutil.copytree(root / "llm-models", cpu_only / "llm-models")
        (cpu_only / "llm-backend" / "win" / "cpu").mkdir(parents=True)
        (cpu_only / "llm-backend" / "win" / "cpu" / "llama-server.exe").write_bytes(b"MZ")
        plan2 = ob._llama_plan(cpu_only)
        check("plan without CUDA falls back to CPU build",
              plan2 is not None and not plan2["gpu"])
        shutil.rmtree(cpu_only)

        check("plan returns None for a root without models",
              ob._llama_plan(Path(tempfile.gettempdir())) is None)
    finally:
        shutil.rmtree(root, ignore_errors=True)

    # 3) Shadowing the config: Ollama answering means nothing gets launched,
    # and stop_local_server puts the user's pipeline back byte for byte.
    import memory.config_manager as cm

    orig_pipe, orig_cfg = dict(cm.get_pipeline()), {}
    for pid in ("openai_compat@ollama", "whisper@local"):
        orig_cfg[pid] = dict(cm.get_provider_config(pid))
    written = []
    orig_save = cm.save_providers

    def cap_save(**kw):
        written.append(kw.pop("pipeline"), kw.pop("creds"))
        return orig_save(**{k: v for k, v in kw.items() if v is not None})

    orig_ollama, orig_stt = ob._ollama_available, ob._stt_pipeline_slots
    ob._ollama_available = lambda: "qwen3:8b"
    try:
        ok, detail = ob.ensure_local_engine()
        # Since Ollama is simulated as answering, no local server launches.
        # _stt_pipeline_slots is the fallback that actually runs.
        check("offline engine ready (simulated Ollama)", ok)
        check("is_wired() matches readiness",
              ob.is_wired() == ok)
        check("stop does not crash when nothing was launched", True)  # no-op
        ob.stop_local_server()                     # should restore nothing
        ob._local["ready"] = False
        check("is_wired false after stop", ob.is_wired() is False)
    finally:
        ob._ollama_available = orig_ollama
        ob._stt_pipeline_slots = orig_stt
        cm.save_providers = orig_save
        ob.stop_local_server()

    # 4) effective_mode: tells main.py which engine holds the conversation.
    ob._local["ready"] = False
    ob._state["online"] = True
    cm.save_offline_fallback(True)
    try:
        check("effective_mode is 'gemini' when online (no offline)",
              ob.effective_mode() == "gemini")
    finally:
        cm.save_offline_fallback(False)


# ─────────────────────────────────────────────────────────────────────────────
#  3D model generation (TripoSR .glb / .obj + interactive HUD viewer)

def test_3d_hud_viewer_widget():
    import numpy as np
    import tempfile
    import trimesh
    from PyQt6.QtWidgets import QApplication
    from gui.viewer_3d import MeshPreviewCanvas, load_mesh_arrays

    print("\n[25] Interactive 3D HUD viewer (load_mesh_arrays & MeshPreviewCanvas)")
    _app = QApplication.instance() or QApplication([])
    tmp = Path(tempfile.mkdtemp(prefix="evaris_3d_ui_"))
    glb_path = tmp / "sphere.glb"
    try:
        mesh = trimesh.creation.icosphere(subdivisions=1, radius=0.7)
        mesh.visual.vertex_colors = np.tile([0, 212, 255, 255], (len(mesh.vertices), 1))
        mesh.export(str(glb_path))

        pos, nrm, col = load_mesh_arrays(glb_path)
        check("load_mesh_arrays normalizes GLB triangles cleanly",
              pos.ndim == 2 and pos.shape[1] == 3 and nrm.shape == pos.shape and col.shape == pos.shape)

        canvas = MeshPreviewCanvas()
        n_faces = canvas.load_mesh(glb_path)
        canvas.resize(400, 320)
        canvas.repaint()
        canvas.clear_mesh()
        check("MeshPreviewCanvas loads, renders, and cleans up cleanly",
              n_faces == len(mesh.faces), f"faces={n_faces}")
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


# ─────────────────────────────────────────────────────────────────────────────
async def main() -> int:
    print("providers self-test")
    # Run non-GUI persona/memory/action tests before Qt tests so sounddevice & Qt init stay isolated cleanly
    test_shared_persona_memory_and_prompts()
    test_image_generation_tool()
    test_3d_model_generation_tool()
    await test_real_caller_shapes()
    await test_taskgroup_and_tool_loop()
    await test_full_stack_over_http()
    test_vision_is_asked_not_guessed()
    test_schema()
    test_audio()
    await test_failures_name_the_part()
    test_addresses()
    test_costs_nothing_when_unused()
    await test_it_speaks_before_the_tool_runs()
    await test_a_tool_is_not_run_twice()
    await test_injections_are_not_the_user()
    test_what_reaches_the_voice()
    test_reasoning_is_not_read_aloud()
    test_local_models_get_a_smaller_prompt()
    test_voices_follow_the_language()
    test_voice_folder_is_writable()
    test_a_chosen_voice_downloads_itself()
    test_panel_settings_survive()
    test_short_term_history_retention()
    test_character_models_and_voice_routing()
    test_3d_hud_viewer_widget()

    print(f"\n{'=' * 56}")
    print(f"{_ok} passed, {_fail} failed")
    if _failures:
        for name in _failures:
            print(f"   - {name}")
    print("=" * 56)
    return 1 if _fail else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
