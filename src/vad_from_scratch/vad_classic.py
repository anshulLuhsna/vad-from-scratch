"""The classic VAD, built up one step at a time."""

import numpy as np


def fixed_threshold(energy: np.ndarray, threshold_db: float) -> np.ndarray:
    """Step 1: speech wherever a frame's energy is above one fixed line."""
    return (energy > threshold_db).astype(np.int8)
