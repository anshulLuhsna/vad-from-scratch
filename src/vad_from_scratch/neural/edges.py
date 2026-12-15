"""Fix Whisper's rough segment edges using the energy, for the narrator's training takes.

Whisper's word times on these takes run 0.2-0.5 s early. This is the same method
Day 13 used to propose take 367's answer key (scripts/08_handcheck.py), which he
then accepted by ear, moved into a function so it can run on every take:
  - start: find the first frame near Whisper's start that is clearly speech
    (the pause before it + 20 dB), then walk back while the energy is still above
    pause + 6 dB, to keep the soft start of the first word
  - end: the same from the other side
  - never search into the previous segment as already fixed
Training labels only: the test set keeps its hand-checked labels.
"""

import numpy as np

from vad_from_scratch.audio import FRAME_MS

SURE_DB = 20  # "definitely speech": pause + 20 dB
MARGIN_DB = 6  # soft edge of a word: pause + 6 dB
SEARCH_BEFORE = 0.6  # seconds to look before Whisper's edge (and after it, for ends)


def fix_edges(energy: np.ndarray, segments) -> list[tuple[float, float]]:
    """energy: dB per 20 ms frame (features.energy_db). segments: Whisper's, merged."""
    sec = FRAME_MS / 1000

    def idx(t):
        return int(np.clip(round(t / sec), 0, len(energy) - 1))

    def pause_level(a, b):
        # The quiet level of a pause: its 10th percentile, so a word tail reaching
        # into the pause doesn't lift it. Short pause: use the take's quietest 10%.
        seg = energy[idx(a):idx(b)]
        return float(np.percentile(seg if len(seg) > 5 else energy, 10))

    fixed = []
    for i, (w_start, w_end) in enumerate(segments):
        prev_end = segments[i - 1][1] if i else 0.0
        next_start = segments[i + 1][0] if i + 1 < len(segments) else len(energy) * sec
        floor_before, floor_after = pause_level(prev_end, w_start), pause_level(w_end, next_start)

        lo = idx(max(prev_end, fixed[-1][1] if fixed else 0.0, w_start - SEARCH_BEFORE))
        j = next((k for k in range(lo, idx(w_end)) if energy[k] > floor_before + SURE_DB), idx(w_start))
        while j > lo and energy[j - 1] > floor_before + MARGIN_DB:
            j -= 1
        start = j * sec

        hi = idx(min(next_start, w_end + SEARCH_BEFORE))
        j = next((k for k in range(hi, idx(w_start), -1) if energy[k] > floor_after + SURE_DB), idx(w_end))
        while j < hi and energy[j + 1] > floor_after + MARGIN_DB:
            j += 1
        end = (j + 1) * sec
        if end > start:
            fixed.append((round(start, 2), round(end, 2)))
    return fixed
