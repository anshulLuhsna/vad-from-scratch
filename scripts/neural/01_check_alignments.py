"""Day 14, step 1: spot-check the published LibriSpeech word timings by eye and ear.

The neural VAD learns its edges from these timings (Montreal Forced Aligner,
Zenodo 2619474), so check a few before training on them. Picks 4 dev-clean
clips (2 women, 2 men), each with at least one real pause (300 ms or more), and
saves:
  - plots/neural/01_alignments.png: energy per 20 ms frame, with the speech segments
    from the timings shaded green. A good edge sits where the energy rises/falls.
  - plots/neural/01_listen_starts.wav / 01_listen_ends.wav: every segment cut exactly
    at its start / end. A clipped first or last sound means a bad edge.

Run:  uv run python scripts/neural/01_check_alignments.py
"""

import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vad_from_scratch.audio import FRAME_MS, SAMPLE_RATE, frame, load_audio
from vad_from_scratch.features import energy_db
from vad_from_scratch.labels import load_textgrid_words, words_to_segments

AUDIO = Path("data/librispeech/LibriSpeech/dev-clean")
TIMINGS = Path("data/librispeech/alignments/dev-clean")
SPEAKERS = {"84": "F", "1462": "F", "174": "M", "251": "M"}  # from SPEAKERS.TXT

# For each speaker, the first clip (in name order) with 2+ speech segments,
# so we hear the edges around a pause, not just the clip's first and last word.
clips = []
for spk in SPEAKERS:
    for grid in sorted(TIMINGS.glob(f"{spk}/*/*.TextGrid")):
        segs = words_to_segments(load_textgrid_words(grid))
        if len(segs) >= 2:
            flac = AUDIO / grid.relative_to(TIMINGS).with_suffix(".flac")
            clips.append((grid.stem, load_audio(str(flac)), segs))
            break

fig, axes = plt.subplots(len(clips), 1, figsize=(12, 2.2 * len(clips)))
starts, ends = [], []
gap = np.zeros(int(0.6 * SAMPLE_RATE), np.float32)
for ax, (name, samples, segs) in zip(axes, clips):
    energy = energy_db(frame(samples))
    t = (np.arange(len(energy)) + 0.5) * FRAME_MS / 1000
    ax.plot(t, energy, lw=0.8, color="tab:blue")
    for s, e in segs:
        ax.axvspan(s, e, color="tab:green", alpha=0.2)
    ax.set_title(f"{name} ({SPEAKERS[name.split('-')[0]]}): {len(segs)} segments", fontsize=9)
    ax.set_ylabel("dB")
    print(f"{name}: " + ", ".join(f"{s:.2f}–{e:.2f}" for s, e in segs))
    for s, e in segs:
        starts += [gap, samples[int(s * SAMPLE_RATE): int((s + 1.2) * SAMPLE_RATE)]]
        ends += [samples[max(0, int((e - 1.2) * SAMPLE_RATE)): int(e * SAMPLE_RATE)], gap]
axes[-1].set_xlabel("seconds")
fig.tight_layout()
Path("plots/neural").mkdir(parents=True, exist_ok=True)
fig.savefig("plots/neural/01_alignments.png", dpi=100)
print("wrote plots/neural/01_alignments.png")

for label, parts in [("starts", starts), ("ends", ends)]:
    path = f"plots/neural/01_listen_{label}.wav"
    pcm = (np.clip(np.concatenate(parts) * 4, -1, 1) * 32767).astype(np.int16)  # +12 dB
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(SAMPLE_RATE),
                    "-ac", "1", "-i", "-", path], input=pcm.tobytes(), check=True)
    print(f"wrote {path}")
