"""Chunk 6: fixed lines vs lines that ride on an adaptive noise floor.

Builds a test clip from one take (each phrase followed by 3 s of room sound),
switches white noise on halfway, and grades both VADs at several noise levels.

Run:  uv run --directory ~/Desktop/p/vad-from-scratch python scripts/06_adaptive_floor.py \
          AUDIO WHISPER_JSON KEY [PLOT_NOISE_DB]
Then: open ~/Desktop/p/vad-from-scratch/plots/06_adaptive_floor.png
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vad_from_scratch.audio import FRAME_MS, SAMPLE_RATE, frame, load_audio
from vad_from_scratch.features import energy_db
from vad_from_scratch.labels import load_whisper_words, words_to_segments
from vad_from_scratch.score import score
from vad_from_scratch.testclip import add_white_noise, spaced_clip
from vad_from_scratch.vad_classic import (adaptive_hysteresis, hangover, hysteresis,
                                          min_duration, noise_floor)

audio_path, json_path, key = sys.argv[1:4]
plot_db = float(sys.argv[4]) if len(sys.argv) > 4 else -50.0

samples = load_audio(audio_path)
segments = [s for s in words_to_segments(load_whisper_words(json_path, key)) if s[1] - s[0] > 0.5]
room = samples[int(8.6 * SAMPLE_RATE): int(9.3 * SAMPLE_RATE)]  # a pause in take 367
clip, labels = spaced_clip(samples, segments, gap_s=3.0, room=room)
half_s = len(clip) / SAMPLE_RATE / 2
print(f"test clip: {len(clip) / SAMPLE_RATE:.1f} s, {labels.mean():.0%} speech, "
      f"noise switched on at {half_s:.1f} s")


def finish(pred):  # the same clean-up for both VADs
    return min_duration(hangover(pred, 200 // FRAME_MS), 250 // FRAME_MS)


print(f"\n{'noise':>8}  {'VAD':<9} precision  recall    F1   false alarms/min  misses/min")
for level in [None, -50, -45, -40]:
    noisy = clip if level is None else add_white_noise(clip, half_s, level)
    energy = energy_db(frame(noisy))
    for name, pred in [("fixed", hysteresis(energy, -45, -60)),
                       ("adaptive", adaptive_hysteresis(energy, noise_floor(energy)))]:
        r = score(finish(pred), labels)
        tag = "none" if level is None else f"{level} dB"
        print(f"{tag:>8}  {name:<9}  {r['precision']:.3f}    {r['recall']:.3f}   {r['f1']:.3f}   {r['false_alarms_per_min']:6.1f}     {r['misses_per_min']:6.1f}")

# Plot the switch-on moment at one noise level.
energy = energy_db(frame(add_white_noise(clip, half_s, plot_db)))
floor = noise_floor(energy)
fixed = finish(hysteresis(energy, -45, -60))
adaptive = finish(adaptive_hysteresis(energy, floor))
t = (np.arange(len(energy)) + 0.5) * FRAME_MS / 1000
fig, axes = plt.subplots(4, 1, figsize=(14, 7), sharex=True,
                         gridspec_kw={"height_ratios": [3, 1, 1, 1]})
axes[0].plot(t, energy, lw=0.7, color="tab:blue", label="energy")
axes[0].axhline(-45, color="0.5", lw=1, ls="--", label="fixed lines -45 / -60")
axes[0].axhline(-60, color="0.5", lw=1, ls="--")
axes[0].plot(t, floor, color="black", lw=1.5, label="noise floor")
axes[0].plot(t, floor + 20, color="tab:red", lw=1, label="floor + 20 / + 10")
axes[0].plot(t, floor + 10, color="tab:orange", lw=1)
axes[0].axvline(half_s, color="0.3", lw=1)
axes[0].set_ylabel("dB")
axes[0].legend(loc="lower left", fontsize=8)
for ax, pred, name, colour in [(axes[1], fixed, "fixed", "tab:red"),
                               (axes[2], adaptive, "adaptive", "tab:red"),
                               (axes[3], labels, "answer key", "tab:green")]:
    ax.fill_between(t, pred, step="mid", color=colour, alpha=0.6)
    ax.set_yticks([])
    ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=9)
axes[-1].set_xlim(half_s - 25, half_s + 35)
axes[-1].set_xlabel(f"seconds  (noise at {plot_db:.0f} dB switches on at {half_s:.1f} s)")
fig.tight_layout()
fig.savefig("plots/06_adaptive_floor.png", dpi=110)
print("\nsaved plots/06_adaptive_floor.png")
