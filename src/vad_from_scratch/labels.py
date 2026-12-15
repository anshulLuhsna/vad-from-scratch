"""The answer key: word times -> speech segments -> one 0/1 label per 20 ms frame."""

import json
import re
from pathlib import Path

import numpy as np

from vad_from_scratch.audio import FRAME_MS

MERGE_GAP_S = 0.300  # gaps between words shorter than this count as speech (agreed Dec 14)


def load_whisper_words(json_path: str, key: str) -> list[tuple[float, float, str]]:
    """Read one take's words from a whisper-raw.json: a list of (start_s, end_s, word)."""
    with open(json_path) as f:
        take = json.load(f)[key]
    return [(float(s), float(e), w.strip()) for s, e, w in take["words"]]


def load_textgrid_words(path: str) -> list[tuple[float, float, str]]:
    """Read the "words" tier of a Montreal Forced Aligner TextGrid (LibriSpeech
    timings): a list of (start_s, end_s, word). Silences are empty text; skip them."""
    text = Path(path).read_text()
    # A TextGrid lists tiers one after another: words first, then phones.
    # Keep only the words tier, then pull out every interval in it.
    words_tier = text.split('name = "words"')[1].split('name = "phones"')[0]
    intervals = re.findall(r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "([^"]*)"', words_tier)
    return [(float(s), float(e), w) for s, e, w in intervals if w]


def words_to_segments(words, merge_gap_s: float = MERGE_GAP_S) -> list[tuple[float, float]]:
    """Join words into speech segments, bridging any gap shorter than merge_gap_s."""
    segments: list[list[float]] = []
    for start, end, _ in sorted(words):
        if segments and start - segments[-1][1] < merge_gap_s:
            # Close enough to the previous segment: stretch it to cover this word.
            segments[-1][1] = max(segments[-1][1], end)
        else:
            # A real pause before this word: start a new segment.
            segments.append([start, end])
    return [(s, e) for s, e in segments]


def segments_to_frame_labels(segments, n_frames: int) -> np.ndarray:
    """1 where a frame's centre falls inside a segment, else 0. Shape (n_frames,)."""
    centres = (np.arange(n_frames) + 0.5) * FRAME_MS / 1000  # seconds
    labels = np.zeros(n_frames, dtype=np.int8)
    for start, end in segments:
        labels[(centres >= start) & (centres < end)] = 1
    return labels


def answer_segments(whisper_json: str, key: str) -> list[tuple[float, float]]:
    """The answer key's segments: hand-checked ones from labels/<take>.json if they
    exist, otherwise Whisper's word times with the 300 ms merge."""
    checked = Path(__file__).resolve().parents[2] / "labels" / f"{Path(key).stem}.json"
    if checked.exists():
        return [tuple(s) for s in json.loads(checked.read_text())["segments"]]
    return words_to_segments(load_whisper_words(whisper_json, key))
