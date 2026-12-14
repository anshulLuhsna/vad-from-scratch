"""Chunk 3: the answer key for one take, drawn under its energy.

Run:  uv run --directory ~/Desktop/p/vad-from-scratch python scripts/03_labels.py \
          AUDIO WHISPER_JSON KEY [START_S END_S]
Then: open ~/Desktop/p/vad-from-scratch/plots/03_labels.png
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vad_from_scratch.audio import FRAME_MS, frame, load_audio
from vad_from_scratch.features import energy_db
from vad_from_scratch.labels import (load_whisper_words, segments_to_frame_labels,
                                     words_to_segments)

audio_path, json_path, key = sys.argv[1:4]
start_s = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
end_s = float(sys.argv[5]) if len(sys.argv) > 5 else None

energy = energy_db(frame(load_audio(audio_path)))
words = load_whisper_words(json_path, key)
segments = words_to_segments(words)
labels = segments_to_frame_labels(segments, len(energy))

print(f"words: {len(words)}   segments after 300 ms merge: {len(segments)}")
print(f"speech frames: {labels.sum():,} of {len(labels):,} ({labels.mean():.0%})")
print("first 5 segments (s):", [(round(s, 2), round(e, 2)) for s, e in segments[:5]])
print(f"median energy: speech {np.median(energy[labels == 1]):.1f} dB, "
      f"non-speech {np.median(energy[labels == 0]):.1f} dB")

# Words Whisper placed where the audio is near silence: likely invented, check by ear.
for s, e, w in words:
    i0, i1 = int(s * 1000 // FRAME_MS), max(int(e * 1000 // FRAME_MS), int(s * 1000 // FRAME_MS) + 1)
    if energy[i0:i1].max() < -55:
        print(f"  suspect word '{w}' at {s:.2f}-{e:.2f}s (max {energy[i0:i1].max():.1f} dB)")

t = (np.arange(len(energy)) + 0.5) * FRAME_MS / 1000
end_s = end_s if end_s is not None else t[-1]
fig, (ax_e, ax_l) = plt.subplots(2, 1, figsize=(14, 5), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1]})
ax_e.plot(t, energy, lw=0.8, color="tab:blue")
for s, e, w in words:
    if start_s <= s <= end_s:
        ax_e.text(s, -18, w, fontsize=7, rotation=60, va="bottom")
ax_e.set_ylabel("energy (dBFS)")
ax_e.set_ylim(-100, 5)
ax_e.grid(alpha=0.3)
ax_l.fill_between(t, labels, step="mid", color="tab:green", alpha=0.6)
ax_l.set_yticks([0, 1], ["0", "speech"])
ax_l.set_xlabel("seconds")
ax_l.set_xlim(start_s, end_s)
fig.tight_layout()
fig.savefig("plots/03_labels.png", dpi=110)
print("saved plots/03_labels.png")
