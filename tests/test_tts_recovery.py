import asyncio
from types import SimpleNamespace

import pytest

from test_motion_integration import ROOT, core, load_module, run
from test_v2 import voice


@pytest.fixture
def tts(voice, monkeypatch):
    module = load_module("review_tts_recovery", ROOT / "services/tts/app/main.py")
    monkeypatch.setattr(module, "CONFIGURED_TTS_ENGINE", "online")
    monkeypatch.setattr(module, "CONFIGURED_TTS_MODEL", "edge-tts")
    monkeypatch.setattr(module, "LOCAL_VOICE", object())
    monkeypatch.setattr(module, "TTS_NORMALIZE_ENABLED", False)
    return module


def test_timeout_falls_back_and_cooldown_skips_network(tts, monkeypatch):
    online = object()
    monkeypatch.setattr(tts, "ONLINE_VOICE", online)
    tts.mark_online_success()
    calls = []
    local_wav = tts.pcm_to_wav(b"\x01\x00" * 20, 16000)

    async def synth(engine, *args):
        calls.append(engine)
        if engine is online:
            raise asyncio.TimeoutError()
        return local_wav

    monkeypatch.setattr(tts, "run_blocking_synthesis", synth)
    first = run(tts.speak(tts.SpeakRequest(text="你好")))
    assert first.body == local_wav
    assert first.headers["X-Chat2Me-TTS-Route"] == "local"
    assert first.headers["X-Chat2Me-TTS-Fallback-Reason"] == "online_timeout"
    assert tts.ONLINE_RETRY.is_set()
    assert not tts.online_available() and tts.online_state_snapshot()[1] > 0

    second = run(tts.speak(tts.SpeakRequest(text="我在")))
    assert second.body == local_wav
    assert second.headers["X-Chat2Me-TTS-Fallback-Reason"] == "online_cooling_down"
    assert calls == [online, tts.LOCAL_VOICE, tts.LOCAL_VOICE]


def test_busy_request_uses_local_without_disabling_online(tts, monkeypatch):
    online = object()
    monkeypatch.setattr(tts, "ONLINE_VOICE", online)
    tts.mark_online_success()

    async def synth(engine, *args):
        if engine is online:
            raise tts.SynthesisBusy("online TTS is busy")
        return tts.pcm_to_wav(b"\x01\x00", 16000)

    monkeypatch.setattr(tts, "run_blocking_synthesis", synth)
    response = run(tts.speak(tts.SpeakRequest(text="你好")))
    assert response.headers["X-Chat2Me-TTS-Route"] == "local"
    assert response.headers["X-Chat2Me-TTS-Fallback-Reason"] == "online_busy"
    assert tts.online_available()
    assert not tts.ONLINE_RETRY.is_set()


def test_recovery_rechecks_raw_voice_and_warms_wake_cache(tts, voice, monkeypatch):
    calls = []
    pcm = b"\x05\x00" * 40
    raw = SimpleNamespace(config=SimpleNamespace(sample_rate=24000))

    def synth(text):
        calls.append(text)
        yield pcm

    raw.synthesize_pcm = synth
    monkeypatch.setattr(voice, "TTS_CACHE_ENABLED", True)
    cached = voice.wrap_tts(raw)
    cached.cache[voice.WAKE_RESPONSE] = (b"\x01\x00",)
    cached.order.append(voice.WAKE_RESPONSE)
    cached.cached_bytes = 2
    monkeypatch.setattr(tts, "ONLINE_VOICE", cached)

    assert run(tts.prime_online_voice())
    assert calls == [voice.WAKE_RESPONSE]
    assert tts.ONLINE_VOICE is not cached
    assert tts.online_available()
    response = run(tts.speak(tts.SpeakRequest(text=voice.WAKE_RESPONSE)))
    assert response.headers["X-Chat2Me-TTS-Route"] == "online"
    assert response.body == tts.pcm_to_wav(pcm, 24000)
    assert calls == [voice.WAKE_RESPONSE]


def test_background_retry_recovers_then_waits_for_actual_failure(tts, monkeypatch):
    # Use a virtual cooldown while keeping real asyncio task scheduling.
    clock = [0.0]
    monkeypatch.setattr(tts, "time", SimpleNamespace(monotonic=lambda: clock[0], time=lambda: 0.0))
    monkeypatch.setattr(tts, "ONLINE_VOICE", object())
    monkeypatch.setattr(tts, "TTS_ONLINE_FAILURE_COOLDOWN_SECONDS", 15.0)
    original_sleep = asyncio.sleep
    sleeps = []
    calls = []

    async def sleep(delay):
        sleeps.append(delay)
        clock[0] += delay
        await original_sleep(0)

    async def synth(*args):
        calls.append(args[1])
        if len(calls) == 1:
            raise ConnectionError("network unavailable")
        return tts.pcm_to_wav(b"\x01\x00", 16000)

    monkeypatch.setattr(tts.asyncio, "sleep", sleep)
    monkeypatch.setattr(tts, "run_blocking_synthesis", synth)

    async def exercise():
        task = asyncio.create_task(tts.reachability_loop())
        try:
            for _ in range(10):
                await original_sleep(0)
                if tts.online_available():
                    break
            assert tts.online_available()
            assert len(calls) == 2
            assert sum(sleeps) >= 15.0
            for _ in range(5):
                await original_sleep(0)
            assert len(calls) == 2
            tts.disable_online_temporarily("network_lost")
            for _ in range(10):
                await original_sleep(0)
                if tts.online_available():
                    break
            assert tts.online_available()
            assert len(calls) == 3
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    run(exercise())
