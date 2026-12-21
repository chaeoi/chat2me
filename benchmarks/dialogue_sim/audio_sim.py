#!/usr/bin/env python3
"""Real audio & acoustic environment simulator for Chat2Me.

Synthesizes speech via chat2me-tts, applies voice-profile transforms
(adult male / adult female / elderly / child), volume gain (whisper / normal / loud),
and acoustic environments (clean / office / cafe / street / reverb), then runs either:
  - diagnostics: POST /diagnostics/turn on chat2me-speech (real ASR -> Core -> LLM -> TTS)
  - asr-core:    POST /asr/transcribe -> POST /chat (real ASR -> Core -> LLM)
  - speaker:     plays transformed audio on a physical ALSA speaker (and optionally /wake)
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np


@dataclass(frozen=True)
class VoiceProfile:
    name: str
    pitch_factor: float  # >1 higher pitch, <1 lower pitch
    speed_factor: float  # >1 faster, <1 slower
    tilt: float          # positive = brighter, negative = deeper/warmer
    tremor_depth: float = 0.0
    tremor_hz: float = 4.5
    lowpass_hz: float | None = None


VOICE_PROFILES: dict[str, VoiceProfile] = {
    "standard": VoiceProfile("standard", pitch_factor=1.00, speed_factor=1.00, tilt=0.0),
    "adult_male": VoiceProfile("adult_male", pitch_factor=0.85, speed_factor=0.97, tilt=-0.28),
    "adult_female": VoiceProfile("adult_female", pitch_factor=1.13, speed_factor=1.02, tilt=0.18),
    "elderly": VoiceProfile(
        "elderly", pitch_factor=0.91, speed_factor=0.84, tilt=-0.22,
        tremor_depth=0.07, tremor_hz=4.5, lowpass_hz=3600.0,
    ),
    "child": VoiceProfile("child", pitch_factor=1.28, speed_factor=1.08, tilt=0.30),
}

VOLUME_DB: dict[str, float] = {
    "whisper": -14.0,
    "quiet": -9.0,
    "normal": 0.0,
    "loud": 8.0,
}

NOISE_ENVS: dict[str, dict[str, Any]] = {
    "clean": {"snr_db": None, "kind": "none", "reverb": False},
    "office": {"snr_db": 12.0, "kind": "babble", "reverb": False},
    "cafe": {"snr_db": 6.0, "kind": "cafe", "reverb": False},
    "street": {"snr_db": 3.0, "kind": "street", "reverb": False},
    "reverb": {"snr_db": 10.0, "kind": "hvac", "reverb": True},
}


def decode_wav_bytes(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {sw * 8}-bit")
    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        samples = samples.reshape(-1, ch).mean(axis=1)
    return samples.astype(np.float32, copy=False), int(sr)


def encode_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    clipped = np.clip(samples, -0.999, 0.999)
    pcm = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def resample_linear(samples: np.ndarray, target_len: int) -> np.ndarray:
    if target_len <= 1 or len(samples) <= 1:
        return samples.copy()
    x_old = np.linspace(0.0, 1.0, len(samples), dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, target_len, dtype=np.float64)
    return np.interp(x_new, x_old, samples).astype(np.float32)


def phase_vocoder_time_stretch(samples: np.ndarray, rate: float, n_fft: int = 1024, hop: int = 256) -> np.ndarray:
    """Stretch or compress time by `rate` (>1 faster, <1 slower) preserving pitch."""
    if abs(rate - 1.0) < 1e-3 or len(samples) < n_fft:
        return samples.astype(np.float32, copy=True)

    window = np.hanning(n_fft).astype(np.float32)
    padded = np.pad(samples, (n_fft // 2, n_fft // 2))
    n_frames = 1 + (len(padded) - n_fft) // hop
    if n_frames < 2:
        return samples.astype(np.float32, copy=True)

    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop][:n_frames]
    stft = np.fft.rfft(frames * window[None, :], axis=1)

    time_steps = np.arange(0.0, n_frames - 1, rate, dtype=np.float64)
    omega = 2.0 * np.pi * hop * np.arange(stft.shape[1], dtype=np.float64) / n_fft

    phase_acc = np.angle(stft[0]).astype(np.float64)
    out_stft = np.zeros((len(time_steps), stft.shape[1]), dtype=np.complex64)

    for idx, t in enumerate(time_steps):
        i0 = int(math.floor(t))
        i1 = min(i0 + 1, n_frames - 1)
        frac = t - i0
        mag = (1.0 - frac) * np.abs(stft[i0]) + frac * np.abs(stft[i1])
        out_stft[idx] = mag * np.exp(1j * phase_acc)

        dphi = np.angle(stft[i1]) - np.angle(stft[i0]) - omega
        dphi -= 2.0 * np.pi * np.round(dphi / (2.0 * np.pi))
        phase_acc += omega + dphi

    out_len = (len(time_steps) - 1) * hop + n_fft
    out = np.zeros(out_len, dtype=np.float32)
    win_norm = np.zeros(out_len, dtype=np.float32)
    inv_frames = np.fft.irfft(out_stft, n=n_fft, axis=1).astype(np.float32)

    for idx in range(len(time_steps)):
        start = idx * hop
        out[start:start + n_fft] += inv_frames[idx] * window
        win_norm[start:start + n_fft] += window * window

    valid = win_norm > 1e-6
    out[valid] /= win_norm[valid]
    return out[n_fft // 2:max(n_fft // 2 + 1, out_len - n_fft // 2)]


def apply_spectral_tilt_and_lowpass(
    samples: np.ndarray,
    sr: int,
    tilt: float,
    lowpass_hz: float | None = None,
) -> np.ndarray:
    if abs(tilt) < 1e-3 and lowpass_hz is None:
        return samples
    n = len(samples)
    spec = np.fft.rfft(samples)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    gain = np.ones_like(freqs, dtype=np.float32)
    if abs(tilt) >= 1e-3:
        # Pivot at 1 kHz for gentle warmth (-) or brightness (+)
        norm_f = np.maximum(freqs, 80.0) / 1000.0
        gain *= np.power(norm_f, tilt * 0.45).astype(np.float32)
        gain = np.clip(gain, 0.35, 2.5)
    if lowpass_hz is not None and lowpass_hz > 200.0:
        gain *= (1.0 / np.sqrt(1.0 + np.power(freqs / lowpass_hz, 6))).astype(np.float32)
    out = np.fft.irfft(spec * gain, n=n).astype(np.float32)
    rms_in = float(np.sqrt(np.mean(samples * samples)) + 1e-8)
    rms_out = float(np.sqrt(np.mean(out * out)) + 1e-8)
    return out * (rms_in / rms_out)


def apply_voice_profile(samples: np.ndarray, sr: int, profile: VoiceProfile) -> np.ndarray:
    out = samples.astype(np.float32, copy=True)
    # Resample by 1/pitch_factor changes pitch by pitch_factor and speed by pitch_factor.
    # Compensate speed with phase vocoder so pitch and speed vary independently.
    total_stretch = profile.speed_factor / profile.pitch_factor
    if abs(total_stretch - 1.0) > 1e-3:
        out = phase_vocoder_time_stretch(out, rate=total_stretch)
    if abs(profile.pitch_factor - 1.0) > 1e-3:
        target_len = max(160, int(round(len(out) / profile.pitch_factor)))
        out = resample_linear(out, target_len)

    out = apply_spectral_tilt_and_lowpass(out, sr, profile.tilt, profile.lowpass_hz)

    if profile.tremor_depth > 0.0:
        t = np.arange(len(out), dtype=np.float32) / float(sr)
        out *= 1.0 + profile.tremor_depth * np.sin(2.0 * np.pi * profile.tremor_hz * t)
    return out


def apply_reverb(samples: np.ndarray, sr: int) -> np.ndarray:
    taps = [(0.018, 0.32), (0.037, 0.24), (0.064, 0.17), (0.103, 0.11), (0.155, 0.06)]
    extra = int(0.18 * sr)
    out = np.pad(samples, (0, extra)).astype(np.float32)
    for delay_s, decay in taps:
        d = int(delay_s * sr)
        out[d:d + len(samples)] += samples * decay
    return out


def synthesize_noise(kind: str, length: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(length).astype(np.float32)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(length, d=1.0 / sr)
    f_safe = np.maximum(freqs, 20.0)

    if kind == "babble":
        # Speech-band weighted noise modulated at syllabic rates (2.5-5 Hz)
        shape = np.exp(-0.5 * ((np.log10(f_safe) - np.log10(650.0)) / 0.42) ** 2)
        noise = np.fft.irfft(spec * shape, n=length).astype(np.float32)
        t = np.arange(length, dtype=np.float32) / float(sr)
        env = 0.65 + 0.22 * np.sin(2 * np.pi * 3.1 * t + rng.uniform(0, 6.28)) + 0.18 * np.sin(2 * np.pi * 4.7 * t)
        noise *= env
    elif kind == "cafe":
        pink = np.fft.irfft(spec / np.sqrt(f_safe), n=length).astype(np.float32)
        speech_band = np.fft.irfft(spec * np.exp(-0.5 * ((np.log10(f_safe) - np.log10(800.0)) / 0.45) ** 2), n=length).astype(np.float32)
        noise = 0.55 * pink + 0.45 * speech_band
        # Add brief transient clinks
        n_bursts = max(1, length // max(1, int(0.8 * sr)))
        for _ in range(n_bursts):
            pos = int(rng.integers(0, max(1, length - int(0.04 * sr))))
            dur = int(0.03 * sr)
            bt = np.arange(dur, dtype=np.float32) / float(sr)
            clink = np.sin(2 * np.pi * rng.uniform(1800, 3800) * bt) * np.exp(-bt * 80.0)
            noise[pos:pos + dur] += clink * float(np.std(noise) * 1.4)
    elif kind == "street":
        rumble = np.fft.irfft(spec / np.power(f_safe / 80.0, 1.15), n=length).astype(np.float32)
        broad = np.fft.irfft(spec / np.sqrt(f_safe), n=length).astype(np.float32)
        noise = 0.70 * rumble + 0.30 * broad
    else:  # hvac
        noise = np.fft.irfft(spec / np.power(f_safe / 120.0, 0.8), n=length).astype(np.float32)

    rms = float(np.sqrt(np.mean(noise * noise)) + 1e-8)
    return noise / rms


def transform_speech_wav(
    wav_bytes: bytes,
    *,
    voice_name: str = "standard",
    volume_name: str = "normal",
    env_name: str = "clean",
    seed: int = 0,
    target_sr: int = 16000,
) -> bytes:
    samples, sr = decode_wav_bytes(wav_bytes)
    if sr != target_sr:
        target_len = max(160, int(round(len(samples) * (target_sr / float(sr)))))
        samples = resample_linear(samples, target_len)
        sr = target_sr

    profile = VOICE_PROFILES[voice_name]
    out = apply_voice_profile(samples, sr, profile)

    # Pad brief leading/trailing silence so ASR & noise gate have realistic context.
    pad = int(0.22 * sr)
    out = np.pad(out, (pad, pad))

    env = NOISE_ENVS[env_name]
    if env["reverb"]:
        out = apply_reverb(out, sr)

    # Measure active speech RMS (ignoring leading/trailing silence)
    energy = out * out
    thresh = float(np.percentile(energy, 75)) * 0.1
    active = out[energy >= thresh]
    speech_rms = float(np.sqrt(np.mean(active * active)) + 1e-8) if len(active) else float(np.sqrt(np.mean(energy)) + 1e-8)

    if env["snr_db"] is not None:
        rng = np.random.default_rng(seed)
        noise = synthesize_noise(env["kind"], len(out), sr, rng)
        noise_rms = speech_rms / (10.0 ** (float(env["snr_db"]) / 20.0))
        out = out + noise * noise_rms

    # Apply volume gain
    gain = 10.0 ** (VOLUME_DB[volume_name] / 20.0)
    out = out * gain
    if volume_name == "loud":
        # Soft saturation instead of hard digital wrap
        out = np.tanh(out * 1.15) * 0.92
    else:
        peak = float(np.max(np.abs(out)) + 1e-8)
        if peak > 0.96:
            out = out * (0.96 / peak)

    return encode_wav_bytes(out, sr)


def char_error_rate(ref: str, hyp: str) -> float:
    import re
    clean = lambda s: re.sub(r"[\s，。！？、,.!?;；:：\"'“”‘’（）()\-]", "", s.strip().lower())
    a, b = clean(ref), clean(hyp)
    if not a:
        return 0.0 if not b else 1.0
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev if ca == cb else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1] / len(a)


class AudioSimulator:
    def __init__(
        self,
        *,
        tts_url: str = "http://172.18.0.5:8093/tts/speak",
        asr_url: str = "http://172.18.0.3:8092/asr/transcribe",
        core_url: str = "http://172.18.0.4:8080/chat",
        speech_url: str = "http://172.18.0.7:8090",
        cache_dir: Path = Path("/tmp/chat2me_sim_tts_cache"),
        timeout: float = 90.0,
    ) -> None:
        self.tts_url = tts_url
        self.asr_url = asr_url
        self.core_url = core_url
        self.speech_url = speech_url.rstrip("/")
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.client = httpx.Client(timeout=timeout, trust_env=False)

    def close(self) -> None:
        self.client.close()

    def synthesize_clean(self, text: str) -> bytes:
        key = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        path = self.cache_dir / f"{key}.wav"
        if path.exists() and path.stat().st_size > 100:
            return path.read_bytes()
        resp = self.client.post(self.tts_url, json={"text": text})
        resp.raise_for_status()
        wav = resp.content
        path.write_bytes(wav)
        return wav

    def run_diagnostics_turn(
        self,
        text: str,
        *,
        voice_name: str = "standard",
        volume_name: str = "normal",
        env_name: str = "clean",
        seed: int = 0,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw_wav = self.synthesize_clean(text)
        sim_wav = transform_speech_wav(
            raw_wav,
            voice_name=voice_name,
            volume_name=volume_name,
            env_name=env_name,
            seed=seed,
        )
        resp = self.client.post(
            f"{self.speech_url}/diagnostics/turn",
            json={"audio_wav_base64": base64.b64encode(sim_wav).decode("ascii")},
        )
        wall_ms = int((time.perf_counter() - t0) * 1000)
        body = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {"raw": resp.text[:400]}
        asr_text = str((body.get("asr") or {}).get("text") or "")
        core_body = (body.get("core") or {}).get("body") or {}
        return {
            "http_status": resp.status_code,
            "ok": bool(body.get("ok")),
            "input_text": text,
            "voice": voice_name,
            "volume": volume_name,
            "env": env_name,
            "asr_text": asr_text,
            "cer": round(char_error_rate(text, asr_text), 4),
            "route": core_body.get("route"),
            "answer": core_body.get("answer", ""),
            "expression": core_body.get("expression"),
            "action": core_body.get("action"),
            "asr_ms": (body.get("asr") or {}).get("wall_ms"),
            "core_ms": (body.get("core") or {}).get("wall_ms"),
            "tts_ms": (body.get("tts") or {}).get("wall_ms"),
            "total_ms": body.get("total_latency_ms", wall_ms),
            "error": body.get("error"),
        }

    def run_asr_core_turn(
        self,
        text: str,
        *,
        voice_name: str = "standard",
        volume_name: str = "normal",
        env_name: str = "clean",
        seed: int = 0,
        previous: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw_wav = self.synthesize_clean(text)
        sim_wav = transform_speech_wav(
            raw_wav,
            voice_name=voice_name,
            volume_name=volume_name,
            env_name=env_name,
            seed=seed,
        )
        t_asr = time.perf_counter()
        asr_resp = self.client.post(
            self.asr_url,
            files={"file": ("sim.wav", sim_wav, "audio/wav")},
        )
        asr_ms = int((time.perf_counter() - t_asr) * 1000)
        asr_resp.raise_for_status()
        asr_data = asr_resp.json()
        asr_text = str(asr_data.get("text") or "").strip()

        t_core = time.perf_counter()
        payload: dict[str, Any] = {"message": asr_text or " ", "emotion": asr_data.get("emotion") or None}
        if previous:
            payload["previous"] = previous
        core_resp = self.client.post(self.core_url, json=payload)
        core_ms = int((time.perf_counter() - t_core) * 1000)
        core_resp.raise_for_status()
        core_data = core_resp.json()
        return {
            "http_status": core_resp.status_code,
            "ok": True,
            "input_text": text,
            "voice": voice_name,
            "volume": volume_name,
            "env": env_name,
            "asr_text": asr_text,
            "asr_emotion": asr_data.get("emotion"),
            "cer": round(char_error_rate(text, asr_text), 4),
            "route": core_data.get("route"),
            "answer": core_data.get("answer", ""),
            "expression": core_data.get("expression"),
            "action": core_data.get("action"),
            "asr_ms": asr_ms,
            "core_ms": core_ms,
            "total_ms": int((time.perf_counter() - t0) * 1000),
            "error": None,
        }

    def play_via_speaker(
        self,
        text: str,
        *,
        voice_name: str = "standard",
        volume_name: str = "normal",
        env_name: str = "clean",
        seed: int = 0,
        device: str = "plughw:ArrayUAC10,0",
        container: str | None = "chat2me-speech",
        trigger_wake: bool = False,
    ) -> dict[str, Any]:
        """Play transformed audio out of a real speaker (local ALSA or inside container)."""
        raw_wav = self.synthesize_clean(text)
        sim_wav = transform_speech_wav(
            raw_wav,
            voice_name=voice_name,
            volume_name=volume_name,
            env_name=env_name,
            seed=seed,
        )
        wake_status = None
        if trigger_wake:
            r = self.client.post(f"{self.speech_url}/wake")
            wake_status = r.status_code
            time.sleep(1.6)  # wait for "我在" prompt to finish

        t0 = time.perf_counter()
        if container:
            proc = subprocess.run(
                ["docker", "exec", "-i", container, "aplay", "-q", "-D", device, "-t", "wav", "-"],
                input=sim_wav,
                capture_output=True,
                check=False,
            )
            rc = proc.returncode
            stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        else:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tf.write(sim_wav)
                wav_path = tf.name
            try:
                proc = subprocess.run(
                    ["aplay", "-q", "-D", device, wav_path],
                    capture_output=True,
                    check=False,
                )
                rc = proc.returncode
                stderr = proc.stderr.decode("utf-8", errors="replace").strip()
            finally:
                Path(wav_path).unlink(missing_ok=True)

        return {
            "ok": rc == 0,
            "returncode": rc,
            "stderr": stderr,
            "device": device,
            "container": container,
            "wake_status": wake_status,
            "play_ms": int((time.perf_counter() - t0) * 1000),
            "bytes": len(sim_wav),
            "input_text": text,
            "voice": voice_name,
            "volume": volume_name,
            "env": env_name,
        }


def discover_service_urls() -> dict[str, str]:
    defaults = {
        "tts": os.getenv("CHAT2ME_TTS_URL", "http://172.18.0.5:8093/tts/speak"),
        "asr": os.getenv("CHAT2ME_ASR_URL", "http://172.18.0.3:8092/asr/transcribe"),
        "core": os.getenv("CHAT2ME_CORE_URL", "http://172.18.0.4:8080/chat"),
        "speech": os.getenv("CHAT2ME_SPEECH_URL", "http://172.18.0.7:8090"),
    }
    return defaults


def main() -> int:
    parser = argparse.ArgumentParser(description="Chat2Me real audio & acoustic simulator")
    parser.add_argument("--mode", choices=["diagnostics", "asr-core", "speaker"], default="diagnostics")
    parser.add_argument("--text", default="你好，你是谁？")
    parser.add_argument("--voice", choices=list(VOICE_PROFILES), default="standard")
    parser.add_argument("--volume", choices=list(VOLUME_DB), default="normal")
    parser.add_argument("--env", choices=list(NOISE_ENVS), default="clean")
    parser.add_argument("--device", default="plughw:ArrayUAC10,0")
    parser.add_argument("--container", default="chat2me-speech")
    parser.add_argument("--wake", action="store_true", help="Call POST /wake before speaker playback")
    args = parser.parse_args()

    urls = discover_service_urls()
    sim = AudioSimulator(
        tts_url=urls["tts"],
        asr_url=urls["asr"],
        core_url=urls["core"],
        speech_url=urls["speech"],
    )
    try:
        if args.mode == "diagnostics":
            res = sim.run_diagnostics_turn(args.text, voice_name=args.voice, volume_name=args.volume, env_name=args.env)
        elif args.mode == "asr-core":
            res = sim.run_asr_core_turn(args.text, voice_name=args.voice, volume_name=args.volume, env_name=args.env)
        else:
            res = sim.play_via_speaker(
                args.text,
                voice_name=args.voice,
                volume_name=args.volume,
                env_name=args.env,
                device=args.device,
                container=args.container or None,
                trigger_wake=args.wake,
            )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("ok") else 1
    finally:
        sim.close()


if __name__ == "__main__":
    raise SystemExit(main())
