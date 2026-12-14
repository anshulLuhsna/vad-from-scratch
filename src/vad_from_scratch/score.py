"""Grade a VAD's 0/1 frames against the answer key."""

import numpy as np

from vad_from_scratch.audio import FRAME_MS

FALSE_ALARM_MS = 300  # wrong "speech" or wrong "silence" longer than this counts as one event (Dec 14)


def runs(x: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) frame indices of every run of 1s, end exclusive."""
    padded = np.concatenate([[0], x.astype(np.int8), [0]])
    edges = np.flatnonzero(np.diff(padded))  # where 0->1 or 1->0 happens
    return list(zip(edges[::2], edges[1::2]))


def score(pred: np.ndarray, labels: np.ndarray) -> dict:
    """Precision, recall, F1 and false alarms per minute."""
    tp = int(np.sum((pred == 1) & (labels == 1)))  # said speech, was speech
    fp = int(np.sum((pred == 1) & (labels == 0)))  # said speech, was silence
    fn = int(np.sum((pred == 0) & (labels == 1)))  # said silence, was speech
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    # A false alarm is one stretch of "speech" on real silence lasting longer than
    # 300 ms. Shorter stretches are normal segment edges (the hangover tail is
    # 200 ms); a VAD stuck on through noise is counted once per silent gap.
    wrong = ((pred == 1) & (labels == 0)).astype(np.int8)
    false_alarms = sum(1 for s, e in runs(wrong) if (e - s) * FRAME_MS > FALSE_ALARM_MS)
    # The mirror image: one stretch of "silence" on real speech lasting longer
    # than 300 ms is one miss (a word or phrase the agent would never hear).
    missed = ((pred == 0) & (labels == 1)).astype(np.int8)
    misses = sum(1 for s, e in runs(missed) if (e - s) * FRAME_MS > FALSE_ALARM_MS)
    minutes = len(labels) * FRAME_MS / 1000 / 60
    return {"precision": precision, "recall": recall, "f1": f1,
            "false_alarms_per_min": false_alarms / minutes,
            "misses_per_min": misses / minutes,
            "tp": tp, "fp": fp, "fn": fn}
