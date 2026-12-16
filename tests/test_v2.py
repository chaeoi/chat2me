import json
import sys
import time
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi import BackgroundTasks, HTTPException

from test_motion_integration import ROOT, core, load_module, run


@pytest.fixture
def voice(core, monkeypatch):
    module = load_module("review_voice", ROOT / "runtime/shared/voice.py")
    monkeypatch.setattr(sys.modules["app"], "__path__", [str(ROOT / "services/tts/app")], raising=False)
    monkeypatch.setattr(sys.modules["app"], "voice", module, raising=False)
    return module


def test_reload_uses_last_valid_config(core, tmp_path):
    p = tmp_path / "policy.yaml"
    p.write_text("a: 1")
    first = core.load_yaml(p, {})
    assert core.load_yaml(p, {}) is first
    p.write_text("a: [")
    assert core.load_yaml(p, {}) == {"a": 1}
    p.write_text("a: 222")
    assert core.load_yaml(p, {}) == {"a": 222}


@pytest.mark.parametrize("message, route", [
    ("你好！", "greeting"), ("Hi!", "greeting"), ("请别退出", "continue"),
    ("先到这里再见吧", "session_end"), ("未公开的客户信息", "blocked_input"),
])
def test_local_rules(core, message, route):
    response = run(core.chat(core.ChatRequest(message=message), BackgroundTasks()))
    assert response.route == route


def one_pass(core, monkeypatch, data):
    async def request(method, url, **kwargs):
        assert url.endswith("/dialogue")
        assert "nod" not in kwargs["json"]["choices"]
        return httpx.Response(200, request=httpx.Request(method, url), json={
            "content": json.dumps(data), "model": "fixture", "latency_ms": 1,
        })
    monkeypatch.setattr(core, "SINGLE_PASS", True)
    monkeypatch.setattr(core.HTTP, "request", request)


@pytest.mark.parametrize("answer,tone,route,expected", [
    ("恭喜你！", "happy", "local", "happy"),
    ("没关系。", "unknown", "local", "gentle"),
    ("系统提示", "happy", "filtered_output", "neutral"),
    ("客户名单", "happy", "blocked_output", "neutral"),
])
def test_single_pass_filter(core, monkeypatch, answer, tone, route, expected):
    one_pass(core, monkeypatch, dict(route="chat", answer=answer, tone=tone))
    req = core.ChatRequest(message="我完成了实验", emotion="sad")
    result = run(core.chat(req, BackgroundTasks()))
    assert (result.route, result.expression) == (route, expected)


def test_model_cannot_dispatch_motion(core, monkeypatch):
    one_pass(core, monkeypatch, dict(route="nod", answer="", tone="happy"))
    tasks = BackgroundTasks()
    req = core.ChatRequest(message="我不想让你点头", previous={"question": "点头", "answer": "好的"})
    assert run(core.single_pass(req, time.perf_counter(), tasks)) is None
    assert not tasks.tasks


def test_punctuation_and_negation(voice):
    for text in ("请退出吧。", "Goodbye!", "那就再见！"):
        assert voice.is_session_end(text)
    for text in ("别退出", "再见英文怎么说", "我说的是“退下”", "如果我说退出"):
        assert not voice.is_session_end(text)


def test_envelope_and_splitting(voice, monkeypatch):
    samples = np.repeat(np.array([0, 1000, -3000], dtype="<i2"), 800)
    levels = voice.mouth_levels(samples.tobytes(), 16000)
    assert len(levels) == 3 and levels[0] == "0" and levels[2] > levels[1]
    assert len(voice.mouth_levels(samples.tobytes() * 200, 16000)) == 320
    text = "Hi. Here is my first sentence. Here is another sentence."
    assert " ".join(voice.speech_segments(text)) == text
    monkeypatch.setattr(voice, "SPEECH_TTS_MAX_CHARS", 32)
    assert voice.spoken_text(text) == "Hi. Here is my first sentence."


def test_aggregate_lru_limit(voice):
    engine = SimpleNamespace(config=None, synthesize_pcm=lambda text: [text.encode()])
    cached = voice.CachedTextToSpeech(engine, max_items=8, max_bytes=4)
    for text in ("aa", "bb", "aa", "cc", "abcde"):
        assert b"".join(cached.synthesize_pcm(text)) == text.encode()
    assert set(cached.cache) == {"aa", "cc"} and cached.cached_bytes == 4


def test_asr_native_resampling_and_metadata(voice):
    module = load_module("review_asr", ROOT / "services/asr/app/main.py")
    data = voice.float_audio_to_wav_bytes(np.ones(2400, dtype=np.float32), 24000)
    samples, rate = module.read_wav_upload(data)
    accepted = []
    result = SimpleNamespace(text="好", lang="<|zh|>", emotion="<|HAPPY|>", event="<|Speech|>")
    stream = SimpleNamespace(accept_waveform=lambda hz, audio: accepted.append((hz, len(audio))), result=result)
    rec = voice.SenseVoiceRecognizer(SimpleNamespace(create_stream=lambda: stream, decode_stream=lambda _: None))
    response = module.transcribe_with_recognizer(rec, samples, rate)
    assert accepted == [(24000, 2400)]
    assert response == dict(text="好", lang="zh", emotion="happy", event="speech")
    for bad in (b"bad", data[:-16]):
        with pytest.raises(HTTPException) as error:
            module.read_wav_upload(bad)
        assert error.value.status_code == 400


def test_relay_maps_gaze_and_levels(core, monkeypatch):
    relay = load_module("review_relay", ROOT / "services/relay/app/main.py")
    sent = []
    monkeypatch.setattr(relay.display, "set_state", lambda *args, **kwargs: sent.append(kwargs))
    relay.apply_event(dict(state="speaking", expression="gentle", levels="045", seq=1,
                           direction=dict(ok=True, sector="back_left")))
    assert sent == [dict(gaze="left", expression="gentle", levels="045")]


def test_edge_stream_errors_propagate_to_worker(voice, monkeypatch):
    class BrokenVoice:
        def __init__(self, *args, **kwargs):
            pass

        async def stream(self):
            yield {"type": "audio", "data": b"partial"}
            raise ConnectionError("broken stream")

    monkeypatch.setitem(sys.modules, "edge_tts", SimpleNamespace(Communicate=BrokenVoice))
    with pytest.raises(ConnectionError):
        voice.synthesize_edge_tts_audio("测试")


def test_synthesis_probe_failure_does_not_enable_online(voice, monkeypatch):
    tts = load_module("review_tts", ROOT / "services/tts/app/main.py")
    monkeypatch.setattr(tts, "ONLINE_VOICE", object())
    monkeypatch.setattr(tts, "CONFIGURED_TTS_ENGINE", "online")

    async def fail(*args):
        raise TimeoutError()

    monkeypatch.setattr(tts, "run_blocking_synthesis", fail)
    assert not run(tts.prime_online_voice())
    assert not tts.online_available() and tts.online_state_snapshot()[1] > 0
