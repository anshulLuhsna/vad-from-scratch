"""Frames -> speech segments, and how late each segment starts and ends."""

import numpy as np

from vad_from_scratch.audio import FRAME_MS
from vad_from_scratch.score import runs


def frames_to_segments(pred: np.ndarray) -> list[tuple[float, float]]:
    """Every run of 1s as (start_s, end_s): what a voice agent actually consumes."""
    sec = FRAME_MS / 1000
    return [(s * sec, e * sec) for s, e in runs(pred)]


def latency(vad_segments, true_segments) -> dict:
    """Onset and offset latency for every real segment the VAD caught.

    For each real segment, take the VAD segments that overlap it.
      onset latency  = first VAD start - real start   (> 0: the VAD noticed late)
      offset latency = last VAD end    - real end     (> 0: the VAD let go late)
    A real segment with no overlapping VAD segment is missed entirely.
    If one VAD segment runs across the pause into the previous (or next) real
    segment, the VAD never started (or stopped) for this one: that's a merge,
    counted separately instead of a latency.
    """
    onsets, offsets, missed, merged = [], [], 0, 0
    for i, (t_start, t_end) in enumerate(true_segments):
        hits = [(s, e) for s, e in vad_segments if s < t_end and e > t_start]
        if not hits:
            missed += 1
            continue
        prev_end = true_segments[i - 1][1] if i > 0 else -np.inf
        next_start = true_segments[i + 1][0] if i + 1 < len(true_segments) else np.inf
        if hits[0][0] > prev_end:
            onsets.append(hits[0][0] - t_start)
        else:
            merged += 1  # no new start: still "on" from the previous segment
        if hits[-1][1] < next_start:
            offsets.append(hits[-1][1] - t_end)
    return {"onsets_ms": np.array(onsets) * 1000, "offsets_ms": np.array(offsets) * 1000,
            "missed": missed, "merged": merged}
