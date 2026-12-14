"""Per-frame features: one number per 20 ms frame."""

import numpy as np

EPS = 1e-10  # tiny floor so log10 never sees an exact 0 (log of 0 is -infinity)


def energy_db(frames: np.ndarray) -> np.ndarray:
    """Short-time energy of each frame, in decibels relative to full scale (dBFS).

    frames: shape (n_frames, 320). Returns shape (n_frames,).
    """
    # Square every sample (negative and positive swings both count as energy),
    # then average across the 320 samples in each row (axis=1 = along the row).
    mean_square = np.mean(frames ** 2, axis=1)
    # Decibels: 10 * log10(power). A full-scale sine is about -3 dB; silence is
    # very negative. Every 10 dB down is 10 times less power.
    return 10 * np.log10(mean_square + EPS)
