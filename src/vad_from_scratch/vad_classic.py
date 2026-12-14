"""The classic VAD, built up one step at a time."""

import numpy as np

from vad_from_scratch.score import runs


def fixed_threshold(energy: np.ndarray, threshold_db: float) -> np.ndarray:
    """Step 1: speech wherever a frame's energy is above one fixed line."""
    return (energy > threshold_db).astype(np.int8)


def hysteresis(energy: np.ndarray, high_db: float, low_db: float) -> np.ndarray:
    """Step 2: two lines. Start speech above `high_db`, stop only below `low_db`.

    Between the two lines the VAD keeps whatever it was already doing, so energy
    wobbling around one line can't make it chatter on and off.
    """
    out = np.zeros(len(energy), dtype=np.int8)
    in_speech = False  # the VAD's memory: one bit of state
    for i, e in enumerate(energy):
        if not in_speech and e > high_db:
            in_speech = True  # loud enough to start
        elif in_speech and e < low_db:
            in_speech = False  # quiet enough to stop
        out[i] = in_speech
    return out


def noise_floor(energy: np.ndarray, rise: float = 0.002, fall: float = 0.3) -> np.ndarray:
    """Step 2b: estimate the background level, frame by frame.

    The floor drops quickly when energy goes below it (a quiet frame is strong
    evidence of what silence sounds like now) and rises very slowly otherwise
    (speech is loud but short, so it should barely lift the floor). Each frame
    the floor moves a fraction of the way toward the current energy:
    `fall` = 0.3 of the way down, `rise` = 0.002 of the way up.
    """
    floor = np.empty_like(energy)
    current = energy[0]
    for i, e in enumerate(energy):
        step = fall if e < current else rise
        current += step * (e - current)
        floor[i] = current
    return floor


def adaptive_hysteresis(energy, floor, high_margin_db: float = 20, low_margin_db: float = 10):
    """Step 2c: hysteresis whose two lines ride on the noise floor."""
    out = np.zeros(len(energy), dtype=np.int8)
    in_speech = False
    for i, (e, f) in enumerate(zip(energy, floor)):
        if not in_speech and e > f + high_margin_db:
            in_speech = True
        elif in_speech and e < f + low_margin_db:
            in_speech = False
        out[i] = in_speech
    return out


def hangover(pred: np.ndarray, hang_frames: int) -> np.ndarray:
    """Step 3: after speech stops, keep saying speech for `hang_frames` more frames.

    A dip shorter than the hangover is bridged. A real pause lasts longer, so it
    still ends the segment, just `hang_frames` later.
    """
    out = np.zeros(len(pred), dtype=np.int8)
    left = 0  # frames of hangover still to spend
    for i, p in enumerate(pred):
        if p:
            left = hang_frames  # speech now: refill the hangover
            out[i] = 1
        elif left > 0:
            left -= 1  # silence, but still within the hangover
            out[i] = 1
    return out


def min_duration(pred: np.ndarray, min_frames: int) -> np.ndarray:
    """Step 4: drop any speech burst shorter than `min_frames` (clicks, breaths)."""
    out = pred.copy()
    for start, end in runs(pred):
        if end - start < min_frames:
            out[start:end] = 0
    return out
