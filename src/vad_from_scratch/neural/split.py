"""Which recordings go to train, validation and test (agreed Dec 15).

Whole days of the narrator's takes and whole LibriSpeech speakers are held out,
so the test never contains a session, room or voice the model trained on.

  train:      takes from Days 4-11   + 32 dev-clean speakers
  validation: takes from Day 13      +  4 speakers (2 F, 2 M)  -> pick the best pass and threshold
  test:       takes from Day 12      +  4 speakers (2 F, 2 M)  -> the reported numbers

The 8 held-out speakers were drawn once with random.Random(14), 2 women and
2 men per set, and are written out here so they never change.

Data layout (all under data/, not in git):
  data/takes/day-NN/NNN.m4a + segments.json  {"NNN": [[start, end], ...]}  (Whisper's edges fixed
                                              by scripts/neural/03_fix_take_edges.py)
  data/librispeech/LibriSpeech/dev-clean/SPK/CHAPTER/*.flac
  data/librispeech/alignments/dev-clean/SPK/CHAPTER/*.TextGrid
"""

import json
from pathlib import Path

from vad_from_scratch.labels import load_textgrid_words, words_to_segments

DATA = Path("data")
TAKE_DAYS = {"train": range(4, 12), "val": [13], "test": [12]}
TEST_SPEAKERS = [1919, 6319, 2428, 2803]  # F, F, M, M
VAL_SPEAKERS = [2277, 2412, 422, 5536]  # F, F, M, M
SPEAKERS = [84, 174, 251, 422, 652, 777, 1272, 1462, 1673, 1919, 1988, 1993, 2035, 2078,
            2086, 2277, 2412, 2428, 2803, 2902, 3000, 3081, 3170, 3536, 3576, 3752, 3853,
            5338, 5536, 5694, 5895, 6241, 6295, 6313, 6319, 6345, 7850, 7976, 8297, 8842]


def speakers(subset: str) -> list[int]:
    if subset == "test":
        return TEST_SPEAKERS
    if subset == "val":
        return VAL_SPEAKERS
    return [s for s in SPEAKERS if s not in TEST_SPEAKERS + VAL_SPEAKERS]


def recordings(subset: str) -> list[tuple[str, str, list[tuple[float, float]]]]:
    """Every recording in a subset as (source, audio_path, speech_segments).

    source is "takes" or "libri", so scenes can choose how often to use each.
    Takes: Whisper's segments with their edges fixed (neural/edges.py).
    LibriSpeech: aligner word times with the 300 ms merge (labels.py).
    """
    out = []
    for day in TAKE_DAYS[subset]:
        folder = DATA / "takes" / f"day-{day:02d}"
        for num, segments in json.loads((folder / "segments.json").read_text()).items():
            out.append(("takes", str(folder / f"{num}.m4a"), [tuple(s) for s in segments]))
    audio = DATA / "librispeech" / "LibriSpeech" / "dev-clean"
    timings = DATA / "librispeech" / "alignments" / "dev-clean"
    for spk in speakers(subset):
        for grid in sorted((timings / str(spk)).glob("*/*.TextGrid")):
            flac = audio / grid.relative_to(timings).with_suffix(".flac")
            out.append(("libri", str(flac), words_to_segments(load_textgrid_words(str(grid)))))
    return out
