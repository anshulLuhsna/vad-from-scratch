"""Chunk 4: a fixed energy threshold, graded by the scorer.

Run:  uv run --directory ~/Desktop/p/vad-from-scratch python scripts/04_fixed_threshold.py \
          AUDIO WHISPER_JSON KEY [THRESHOLD_DB START_S END_S]
Then: open ~/Desktop/p/vad-from-scratch/plots/04_fixed_threshold.png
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
from vad_from_scratch.score import score
from vad_from_scratch.vad_classic import fixed_threshold

audio_path, json_path, key = sys.argv[1:4]
threshold = float(sys.argv[4]) if len(sys.argv) > 4 else -50.0
start_s = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
end_s = float(sys.argv[6]) if len(sys.argv) > 6 else 20.0

energy = energy_db(frame(load_audio(audio_path)))
labels = segments_to_frame_labels(words_to_segments(load_whisper_words(json_path, key)),
                                  len(energy))

# Sweep the line from low to high and grade each position.
print(" threshold  precision  recall    F1    false alarms/min  misses/min")
for th in range(-75, -15, 5):
    r = score(fixed_threshold(energy, th), labels)
    mark = "  <-- plotted" if th == threshold else ""
    print(f"  {th:>4} dB    {r['precision']:.3f}    {r['recall']:.3f}   {r['f1']:.3f}"
          f"   {r['false_alarms_per_min']:6.1f}     {r['misses_per_min']:6.1f}{mark}")

pred = fixed_threshold(energy, threshold)
t = (np.arange(len(energy)) + 0.5) * FRAME_MS / 1000
fig, (ax_e, ax_p, ax_l) = plt.subplots(3, 1, figsize=(14, 6), sharex=True,
                                       gridspec_kw={"height_ratios": [3, 1, 1]})
ax_e.plot(t, energy, lw=0.8, color="tab:blue")
ax_e.axhline(threshold, color="tab:red", lw=1.2, label=f"threshold {threshold:.0f} dB")
ax_e.set_ylabel("energy (dBFS)")
ax_e.legend(loc="lower right")
ax_e.grid(alpha=0.3)
ax_p.fill_between(t, pred, step="mid", color="tab:red", alpha=0.6)
ax_p.set_yticks([0, 1], ["0", "VAD"])
ax_l.fill_between(t, labels, step="mid", color="tab:green", alpha=0.6)
ax_l.set_yticks([0, 1], ["0", "answer"])
ax_l.set_xlabel("seconds")
ax_l.set_xlim(start_s, end_s)
fig.tight_layout()
fig.savefig("plots/04_fixed_threshold.png", dpi=110)
print("saved plots/04_fixed_threshold.png")
