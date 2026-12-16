import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from test_motion_integration import ROOT, core, load_module
from test_v2 import voice


def test_repeated_pcm_segments_have_distinct_playback_ids(voice, monkeypatch):
    pcm = b"\x08\x00" * 16000
    monkeypatch.setattr(voice, "synthesize_remote_wav", lambda text: b"fixture")
    monkeypatch.setattr(voice, "wav_bytes_to_pcm", lambda payload: (pcm, 16000))
    monkeypatch.setattr(voice, "run_aplay", lambda *args: None)
    sent = []

    class Display:
        def set_state(self, state, text, **fields):
            sent.append(fields)

    sentence = "我们现在测试连续播放，这是完全相同的一段。"
    voice.play_response(sentence * 3, Display(), "curious")
    assert len(sent) == 3
    assert len({event["playback_id"] for event in sent}) == 3
    assert len({event["levels"] for event in sent}) == 1
    assert all(event["expression"] == "curious" for event in sent)


def test_relay_preserves_playback_identity_for_identical_levels(core, monkeypatch):
    relay = load_module("review_animation_relay", ROOT / "services/relay/app/main.py")
    sent = []
    monkeypatch.setattr(relay.display, "set_state", lambda *args, **kwargs: sent.append(kwargs))
    for seq in (1, 2):
        relay.apply_event(dict(state="speaking", expression="curious", levels="035",
                               playback_id=str(seq), seq=seq))
    assert [event["playback_id"] for event in sent] == ["1", "2"]
    assert sent[0]["levels"] == sent[1]["levels"]


def test_ring_stays_inside_panel_and_strips_match_full_frames(tmp_path):
    if not shutil.which("g++"):
        pytest.skip("C++ compiler required for shared display renderer verification")
    binary = tmp_path / "preview"
    subprocess.run(["g++", "-std=c++11", "-O2", "-Wall", "-Wextra", "-pedantic",
                    str(ROOT / "firmware/display/tools/preview.cpp"), "-o", str(binary)], check=True)
    result = subprocess.run([str(binary)], capture_output=True, text=True, check=True)
    assert "geometry valid for 11 animations and strip rendering" in result.stderr


@pytest.mark.parametrize("angle,expected", [(0, "center"), (45, "right"), (120, "right"),
                                            (180, "center"), (251, "left"), (330, "left")])
def test_relay_reads_angle_only_speech_snapshot(core, monkeypatch, angle, expected):
    relay = load_module("review_angle_relay", ROOT / "services/relay/app/main.py")
    sent = []
    monkeypatch.setattr(relay.display, "set_state", lambda *args, **kwargs: sent.append(kwargs))
    relay.apply_event(dict(state="listening", direction=dict(ok=True, angle_degrees=angle)))
    relay.forward_state()
    assert [event["gaze"] for event in sent] == [expected, expected]
    assert relay.listening_side(dict(ok=False, angle_degrees=angle)) == "center"


def test_cleanup_holds_error_but_new_wake_preempts_timer(voice, monkeypatch):
    monkeypatch.setitem(sys.modules, "app.voice", voice)
    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "app.respeaker", SimpleNamespace(
        direction_label=None, direction_answer_from_snapshot=None, open_respeaker=None))
    speech = load_module("review_speech", ROOT / "services/speech/app/main.py")
    clock = [10.0]
    timers = []
    class Timer:
        def __init__(self, delay, callback):
            self.delay = delay
            self.callback = callback
            self.cancelled = False

        def start(self):
            timers.append(self)

        def cancel(self):
            self.cancelled = True

    monkeypatch.setattr(speech, "time", SimpleNamespace(monotonic=lambda: clock[0], time=lambda: clock[0]))
    monkeypatch.setattr(speech, "threading", SimpleNamespace(Timer=Timer, current_thread=lambda: timers[-1]))
    display = speech.SpeechState()
    for _ in range(2):
        display.set_state("error", "audio unavailable")
        display.set_state("idle")
        display.set_state("idle")
        assert speech.current_state()["state"] == "error"
        assert timers[-1].delay == 1.5
        if len(timers) == 1:
            display.set_state("listening")
            assert timers[-1].cancelled
            timers[-1].callback()
            assert speech.current_state()["state"] == "listening"
    assert len(timers) == 2
    clock[0] += 1.5
    timers[-1].callback()
    assert speech.current_state()["state"] == "idle"
