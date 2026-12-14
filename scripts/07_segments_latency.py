"""Chunk 7: segments out of the VAD, and how late it starts and stops.

Run:  uv run --directory ~/Desktop/p/vad-from-scratch python scripts/07_segments_latency.py \
          AUDIO WHISPER_JSON KEY
"""

import sys

import numpy as np

from vad_from_scratch.audio import FRAME_MS, frame, load_audio
from vad_from_scratch.features import energy_db
from vad_from_scratch.labels import (load_whisper_words, segments_to_frame_labels,
                                     words_to_segments)
from vad_from_scratch.score import score
from vad_from_scratch.segments import frames_to_segments, latency
from vad_from_scratch.vad_classic import adaptive_hysteresis, hangover, min_duration, noise_floor

audio_path, json_path, key = sys.argv[1:4]
energy = energy_db(frame(load_audio(audio_path)))
true_segments = words_to_segments(load_whisper_words(json_path, key))
labels = segments_to_frame_labels(true_segments, len(energy))
raw = adaptive_hysteresis(energy, noise_floor(energy))

vad = min_duration(hangover(raw, 200 // FRAME_MS), 250 // FRAME_MS)
print("VAD segments (first 5):  ", [(round(float(s), 2), round(float(e), 2)) for s, e in frames_to_segments(vad)[:5]])
print("answer segments (first 5):", [(round(s, 2), round(e, 2)) for s, e in true_segments[:5]])

print(f"real segments: {len(true_segments)}")
print(f"\n{'hangover':>9}  onset median  offset median  merged   F1   false alarms/min  misses/min")
for hang_ms in [0, 100, 200, 400, 800]:
    vad = min_duration(hangover(raw, hang_ms // FRAME_MS), 250 // FRAME_MS)
    lat = latency(frames_to_segments(vad), true_segments)
    r = score(vad, labels)
    print(f"{hang_ms:>6} ms   {np.median(lat['onsets_ms']):+8.0f} ms   {np.median(lat['offsets_ms']):+8.0f} ms    {lat['merged']:>3}"
          f"   {r['f1']:.3f}      {r['false_alarms_per_min']:5.1f}       {r['misses_per_min']:5.1f}")
