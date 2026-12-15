"""All LibriSpeech training speech, decoded once into one file on disk.

Why: the clip builder used to decode every recording into memory first. With
train-clean-100 that's ~105 h of audio = ~24 GB as float32, more than the
laptop's 18 GB. So instead:
  1. decode every training recording once (flac -> 16 kHz numbers), in parallel
  2. write them all, back to back, into one file as 16-bit whole numbers
     (2 bytes a sample instead of 4: ~12 GB), plus an index of where each
     recording starts, how long it is, and its speech timings
  3. the clip builder opens that file "memory-mapped": the operating system
     reads only the few seconds a clip needs, straight from disk, when it's used
Decoding happens once (~10-15 min), never again on rebuilds.

Files (under data/, not in git):
  data/store/libri_train.int16       every sample, 16-bit, back to back
  data/store/libri_train.index.json  [[path, first_sample, n_samples, segments], ...]
"""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from vad_from_scratch.audio import load_audio
from vad_from_scratch.labels import load_textgrid_words, words_to_segments
from vad_from_scratch.neural.split import DATA, speakers

STORE = DATA / "store" / "libri_train"
EXTRA = "train-clean-100"  # every speaker in it trains; none are in validation or test


def training_recordings() -> list[tuple[str, list]]:
    """(flac path, speech segments) for every LibriSpeech training recording:
    the 32 dev-clean training speakers + all 251 train-clean-100 speakers."""
    root = DATA / "librispeech"
    grids = [g for spk in speakers("train")
             for g in sorted((root / "alignments" / "dev-clean" / str(spk)).glob("*/*.TextGrid"))]
    grids += sorted((root / "alignments" / EXTRA).glob("*/*/*.TextGrid"))
    out = []
    for g in grids:
        subset = g.relative_to(root / "alignments").parts[0]
        flac = root / "LibriSpeech" / subset / g.relative_to(root / "alignments" / subset).with_suffix(".flac")
        segments = words_to_segments(load_textgrid_words(str(g)))
        if segments and flac.exists():
            out.append((str(flac), segments))
    return out


def _decode(path: str) -> np.ndarray:
    return (load_audio(path) * 32768).round().clip(-32768, 32767).astype(np.int16)


def build_store() -> None:
    from vad_from_scratch.neural.scenes import progress

    recs = training_recordings()
    STORE.parent.mkdir(parents=True, exist_ok=True)
    index, offset, start = [], 0, time.time()
    # Threads, not processes: each decode is an ffmpeg program running on its own,
    # so threads keep every core busy, and macOS's process start-up (which re-runs
    # the calling script) can't get in the way.
    with open(STORE.with_suffix(".int16"), "wb") as f, ThreadPoolExecutor(os.cpu_count()) as pool:
        # map keeps the order, so each recording lands right after the previous one
        for k, ((path, segments), x) in enumerate(zip(recs, pool.map(_decode, [p for p, _ in recs],
                                                                        chunksize=16))):
            f.write(x.tobytes())
            index.append([path, offset, len(x), segments])
            offset += len(x)
            progress("decoding training speech", k + 1, len(recs), start)
    STORE.with_suffix(".index.json").write_text(json.dumps(index))
    print(f"wrote {len(index)} recordings, {offset / 16000 / 3600:.1f} h, "
          f"{offset * 2 / 1e9:.1f} GB to {STORE.with_suffix('.int16')}")


def open_store() -> list[tuple[np.ndarray, list]]:
    """(samples, segments) per recording. samples are int16 views into the file on
    disk: nothing is read until a clip slices it."""
    index = json.loads(STORE.with_suffix(".index.json").read_text())
    data = np.memmap(STORE.with_suffix(".int16"), dtype=np.int16, mode="r")
    return [(data[a:a + n], [tuple(s) for s in segs]) for _, a, n, segs in index]
