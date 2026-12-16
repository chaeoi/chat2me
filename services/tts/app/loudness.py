"""Per-utterance leveling for mono signed 16-bit speech at the engine's native rate."""
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=8)
def _power_weights(rate: int) -> np.ndarray:
    """K-weighting for a 100 ms real FFT, including one-sided power scaling."""
    size = rate // 10
    z = np.exp(-2j * np.pi * np.fft.rfftfreq(size))
    # BS.1770 high shelf and low-frequency roll-off. Only the meter uses
    # these filters. No equalization is applied to the voice itself.
    k = np.tan(np.pi * 1681.97445 / rate)
    q = 0.70717524
    high = 10 ** (3.99984385 / 20)
    mid = high ** 0.49966677
    shelf = (high*(1-z)**2 + (mid*k/q)*(1-z*z) + k*k*(1+z)**2) / (
        (1-z)**2 + (k/q)*(1-z*z) + k*k*(1+z)**2)
    k = np.tan(np.pi * 38.13547 / rate)
    q = 0.50032704
    rolloff = (1 + k/q + k*k)*(1-z)**2 / (
        (1-z)**2 + (k/q)*(1-z*z) + k*k*(1+z)**2)
    weights = np.abs(shelf * rolloff)**2 * (2 / size**2)
    if size % 2 == 0:
        weights[-1] *= 0.5
    return weights


def _meter(samples: np.ndarray, rate: int) -> tuple[float, np.ndarray]:
    """Estimate integrated LUFS and 100 ms powers. Use shorter gates for brief replies."""
    size = rate // 10
    frames = np.pad(samples, (0, -len(samples) % size)).reshape(-1, size)
    power = np.sum(np.abs(np.fft.rfft(frames))**2 * _power_weights(rate), axis=1)
    # Complete 400 ms windows, stepped by 100 ms. Silence outside a phrase
    # must not raise the gain, even for an engine that adds trailing padding.
    if len(samples) >= 4 * size:
        blocks = np.convolve(power[:len(samples)//size], np.full(4, .25), mode="valid")
    else:
        blocks = np.array([power.sum() * size / len(samples)])
    active = blocks[blocks >= 10 ** ((-70 + .691) / 10)]
    if not active.size:
        return -np.inf, power
    gated = active[active >= active.mean() * .1]
    return float(10 * np.log10(gated.mean()) - .691), power


def _level_phrases(samples: np.ndarray, rate: int, power: np.ndarray, level: float) -> None:
    """Smooth syllable-level swings without riding each pitch cycle or lifting pauses."""
    if len(power) < 4:
        return
    nearby = np.convolve(power, [.25, .5, .25], mode="same")
    relative = 10 * np.log10(nearby + 1e-12) - .691 - level
    adjust = np.clip(-.45 * relative, -3, 2) * np.clip((relative + 18) / 8, 0, 1)
    centers = (np.arange(len(power)) + .5) * (rate // 10)
    samples *= np.interp(np.arange(len(samples)), centers, 10 ** (adjust / 20))


def _limit(samples: np.ndarray, rate: int, ceiling: float) -> None:
    """Apply a short lookahead gain envelope around peaks, with no added samples."""
    if np.max(np.abs(samples)) <= ceiling:
        return
    size = max(1, round(rate * .004))
    edges = np.arange(0, len(samples), size)
    peaks = np.maximum.reduceat(np.abs(samples), edges)
    gain = ceiling / np.maximum(peaks, ceiling)
    # Both ends of a block must respect its peak. Recover over roughly 60 ms.
    boundary = np.minimum(gain, np.r_[1., gain[:-1]])
    release = np.exp(-size / (rate * .060))
    for i in range(1, len(boundary)):
        boundary[i] = min(boundary[i], 1 - (1 - boundary[i-1]) * release)
    samples *= np.interp(np.arange(len(samples)), edges, boundary)


def level_pcm(pcm: bytes, rate: int, *, target_lufs: float, peak_dbfs: float,
              floor_dbfs: float, min_gain: float, max_gain: float) -> bytes:
    if not pcm:
        return pcm
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    if np.max(np.abs(samples)) < 10 ** (floor_dbfs / 20):
        return pcm
    level, power = _meter(samples, rate)
    if np.isfinite(level):
        _level_phrases(samples, rate, power, level)
        level, _ = _meter(samples, rate)
        if np.isfinite(level):
            gain = np.clip(10 ** ((target_lufs - level) / 20), min_gain, max_gain)
            samples *= gain
    ceiling = 10 ** (peak_dbfs / 20)
    _limit(samples, rate, ceiling)
    bound = min(32767, int(32768 * ceiling))
    return np.clip(np.rint(samples * 32768), -bound, bound).astype("<i2").tobytes()
