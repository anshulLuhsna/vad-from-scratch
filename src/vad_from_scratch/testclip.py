"""Build test audio: speech with real pauses, and noise switched on partway."""

import numpy as np

from vad_from_scratch.audio import FRAME_LEN, SAMPLE_RATE


def spaced_clip(samples, segments, gap_s: float, room):
    """Put `gap_s` seconds of room sound after every speech segment.

    A narration take is ~88% speech. A voice agent mostly hears silence between
    turns, so this makes a clip closer to that, with labels known exactly.
    Returns (samples, frame_labels).
    """
    gap = np.tile(room, int(np.ceil(gap_s * SAMPLE_RATE / len(room))))[: int(gap_s * SAMPLE_RATE)]
    parts, is_speech = [], []
    for start, end in segments:
        seg = samples[int(start * SAMPLE_RATE): int(end * SAMPLE_RATE)]
        parts += [seg, gap]
        is_speech += [np.ones(len(seg)), np.zeros(len(gap))]
    out, speech = np.concatenate(parts), np.concatenate(is_speech)
    n = len(out) // FRAME_LEN
    # A frame is speech if more than half of its samples are.
    labels = (speech[: n * FRAME_LEN].reshape(n, FRAME_LEN).mean(axis=1) > 0.5).astype(np.int8)
    return out.astype(np.float32), labels


def add_white_noise(samples, from_s: float, level_dbfs: float, seed: int = 0):
    """Add white noise at `level_dbfs` (mean-square level) from `from_s` to the end."""
    rng = np.random.default_rng(seed)  # fixed seed: the same noise every run
    out = samples.copy()
    start = int(from_s * SAMPLE_RATE)
    sigma = np.sqrt(10 ** (level_dbfs / 10))  # dB -> power -> amplitude
    out[start:] += rng.normal(0, sigma, len(out) - start).astype(np.float32)
    return out
