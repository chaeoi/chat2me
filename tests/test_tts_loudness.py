"""Signal checks at both native TTS sample rates, without an audio device."""
from io import BytesIO
from types import SimpleNamespace
import wave

import numpy as np
import pytest

from test_motion_integration import ROOT, core, load_module
from test_v2 import voice


@pytest.fixture
def tts(voice, monkeypatch):
    module = load_module("test_tts_leveling", ROOT / "services/tts/app/main.py")
    monkeypatch.setattr(module, "TTS_NORMALIZE_ENABLED", True)
    monkeypatch.setattr(module, "TTS_TARGET_LUFS", -15)
    monkeypatch.setattr(module, "TTS_PEAK_LIMIT_DBFS", -1.5)
    monkeypatch.setattr(module, "TTS_NORMALIZE_MAX_GAIN", 24)
    return module


def tone(rate, amplitude, seconds=1, frequency=1000):
    t = np.arange(round(seconds * rate)) / rate
    return (amplitude * 32767 * np.sin(2 * np.pi * t * frequency)).astype("<i2")


def output(tts, samples, rate):
    pcm = tts.normalize_pcm_loudness(samples.tobytes(), rate)
    assert len(pcm) == samples.nbytes
    return np.frombuffer(pcm, dtype="<i2").astype(float) / 32768


def rms_db(x):
    return 10 * np.log10(np.mean(x ** 2))


@pytest.mark.parametrize("rate", [24000, 44100])
def test_match_levels_without_flattening_emphasis(tts, rate):
    quiet, loud = tone(rate, .024), tone(rate, .36)
    q, l = [output(tts, segment, rate) for segment in (quiet, loud)]
    assert rms_db(q) == pytest.approx(-15, abs=.35)
    assert rms_db(l) == pytest.approx(rms_db(q), abs=.1)
    phrase = np.concatenate([quiet, tone(rate, .060), quiet])
    y = output(tts, phrase, rate)
    assert 2 < rms_db(y[rate:2*rate]) - rms_db(y[:rate]) < 6
    assert np.array_equal(output(tts, quiet, rate), q)


@pytest.mark.parametrize("rate", [24000, 44100])
def test_peak_is_local_and_pause_stays_silent(tts, rate):
    x = tone(rate, .04, seconds=2)
    x[rate//2:rate] = 0
    x[rate+48] = -32768
    y = output(tts, x, rate)
    assert not np.any(y[rate//2:rate])
    assert np.max(np.abs(y)) <= 10 ** (-1.5/20)
    assert -17 < rms_db(y[-rate//3:]) < -12


@pytest.mark.parametrize("rate", [24000, 44100])
def test_brief_reply_and_wav_format(tts, rate):
    x = tone(rate, .04, seconds=.133)
    engine = SimpleNamespace(config=SimpleNamespace(sample_rate=rate),
                             synthesize_pcm=lambda _: iter([x[:250].tobytes(), x[250:].tobytes()]))
    with wave.open(BytesIO(tts.synthesize_wav(engine, "好")), "rb") as wav:
        assert (wav.getframerate(), wav.getnframes(), wav.getsampwidth(), wav.getnchannels()) == (rate, len(x), 2, 1)
        samples = np.frombuffer(wav.readframes(len(x)), dtype="<i2").astype(float) / 32768
        assert rms_db(samples) == pytest.approx(-15, abs=.35)


def test_noise_gate_bypass_and_gain_cap(tts, monkeypatch):
    for pcm in (b"", bytes(48000), tone(24000, .001).tobytes()):
        assert tts.normalize_pcm_loudness(pcm, 24000) == pcm
    x = tone(24000, .01, seconds=.1)
    monkeypatch.setattr(tts, "TTS_NORMALIZE_MAX_GAIN", 2)
    assert np.max(np.abs(output(tts, x, 24000))) <= .02
    monkeypatch.setattr(tts, "TTS_NORMALIZE_ENABLED", False)
    assert tts.normalize_pcm_loudness(x.tobytes(), 24000) == x.tobytes()


def test_peak_protection_even_for_dc(tts):
    full_scale = np.full(24000, -32768, dtype="<i2")
    y = output(tts, full_scale, 24000)
    assert np.max(np.abs(y)) <= 10 ** (-1.5/20)
