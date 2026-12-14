"""Chunk 5: fix the flicker step by step: hysteresis, hangover, minimum duration.

Run:  uv run --directory ~/Desktop/p/vad-from-scratch python scripts/05_smoothing.py \
          AUDIO WHISPER_JSON KEY [HIGH_DB LOW_DB HANG_MS MIN_MS START_S END_S]
Then: open ~/Desktop/p/vad-from-scratch/plots/05_smoothing.png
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
from vad_from_scratch.score import runs, score
from vad_from_scratch.vad_classic import fixed_threshold, hangover, hysteresis, min_duration

audio_path, json_path, key = sys.argv[1:4]
args = [float(a) for a in sys.argv[4:]]
high, low, hang_ms, min_ms, start_s, end_s = args + [-45, -60, 200, 250, 0, 20][len(args):]

energy = energy_db(frame(load_audio(audio_path)))
labels = segments_to_frame_labels(words_to_segments(load_whisper_words(json_path, key)),
                                  len(energy))

# Each step builds on the one before it.
steps = {
    "fixed -50 dB": fixed_threshold(energy, -50),
    f"hysteresis {high:.0f}/{low:.0f}": hysteresis(energy, high, low),
}
steps[f"+ hangover {hang_ms:.0f} ms"] = hangover(list(steps.values())[-1], int(hang_ms // FRAME_MS))
steps[f"+ min {min_ms:.0f} ms"] = min_duration(list(steps.values())[-1], int(min_ms // FRAME_MS))

print(f"{'step':<22} precision  recall    F1   false alarms/min  misses/min  bursts")
for name, pred in steps.items():
    r = score(pred, labels)
    print(f"{name:<22}  {r['precision']:.3f}    {r['recall']:.3f}   {r['f1']:.3f}"
          f"      {r['false_alarms_per_min']:5.1f}       {r['misses_per_min']:5.1f}       {len(runs(pred))}")
print(f"{'answer key':<22}{'':38}{len(runs(labels))}")

t = (np.arange(len(energy)) + 0.5) * FRAME_MS / 1000
rows = len(steps) + 2
fig, axes = plt.subplots(rows, 1, figsize=(14, 2 + 1.1 * rows), sharex=True,
                         gridspec_kw={"height_ratios": [3] + [1] * (rows - 1)})
axes[0].plot(t, energy, lw=0.8, color="tab:blue")
axes[0].axhline(high, color="tab:red", lw=1, label=f"high {high:.0f}")
axes[0].axhline(low, color="tab:orange", lw=1, label=f"low {low:.0f}")
axes[0].set_ylabel("energy (dB)")
axes[0].legend(loc="lower right")
for ax, (name, pred) in zip(axes[1:], steps.items()):
    ax.fill_between(t, pred, step="mid", color="tab:red", alpha=0.6)
    ax.set_yticks([])
    ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=9)
axes[-1].fill_between(t, labels, step="mid", color="tab:green", alpha=0.6)
axes[-1].set_yticks([])
axes[-1].set_ylabel("answer key", rotation=0, ha="right", va="center", fontsize=9)
axes[-1].set_xlim(start_s, end_s)
axes[-1].set_xlabel("seconds")
fig.tight_layout()
fig.savefig("plots/05_smoothing.png", dpi=110)
print("saved plots/05_smoothing.png")
