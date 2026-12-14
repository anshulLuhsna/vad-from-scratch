"""Chunk 9: every number the video uses, in one file: results.json.

Run:  uv run --directory ~/Desktop/p/vad-from-scratch python scripts/09_results.py \
          AUDIO WHISPER_JSON KEY
"""

import json
import sys

import numpy as np

from vad_from_scratch.audio import FRAME_MS, SAMPLE_RATE, frame, load_audio
from vad_from_scratch.features import energy_db
from vad_from_scratch.labels import (answer_segments, load_whisper_words,
                                     segments_to_frame_labels, words_to_segments)
from vad_from_scratch.score import runs, score
from vad_from_scratch.segments import frames_to_segments, latency
from vad_from_scratch.testclip import add_white_noise, spaced_clip
from vad_from_scratch.vad_classic import (adaptive_hysteresis, fixed_threshold, hangover,
                                          hysteresis, min_duration, noise_floor)

audio_path, json_path, key = sys.argv[1:4]
samples = load_audio(audio_path)
energy = energy_db(frame(samples))
segments = answer_segments(json_path, key)
labels = segments_to_frame_labels(segments, len(energy))
HANG, MIN = 200 // FRAME_MS, 250 // FRAME_MS


def metrics(pred, lab=labels):
    r = score(pred, lab)
    return {k: round(float(r[k]), 3) for k in
            ("precision", "recall", "f1", "false_alarms_per_min", "misses_per_min")}


out = {"take": key, "seconds": round(len(samples) / SAMPLE_RATE, 2),
       "frames": int(len(energy)), "frame_ms": FRAME_MS,
       "speech_fraction": round(float(labels.mean()), 3),
       "median_energy_db": {"speech": round(float(np.median(energy[labels == 1])), 1),
                            "silence": round(float(np.median(energy[labels == 0])), 1)}}

# Whisper's edges vs the hand-checked ones.
whisper = words_to_segments(load_whisper_words(json_path, key))
out["whisper_edge_shift_ms"] = {
    "start": [round((c[0] - w[0]) * 1000) for w, c in zip(whisper, segments)],
    "end": [round((c[1] - w[1]) * 1000) for w, c in zip(whisper, segments)]}
words = load_whisper_words(json_path, key)
out["whisper_invented_tail"] = {"text": " ".join(w for s, e, w in words if s >= 101.4),
                                "at_s": 101.46}

# 1. One fixed line, swept.
out["threshold_sweep"] = [dict(threshold_db=th, **metrics(fixed_threshold(energy, th)))
                          for th in range(-75, -15, 5)]

# 2. Fixing the flicker, step by step.
steps = [("fixed -50 dB", fixed_threshold(energy, -50))]
steps.append(("hysteresis -45/-60", hysteresis(energy, -45, -60)))
steps.append(("+ hangover 200 ms", hangover(steps[-1][1], HANG)))
steps.append(("+ min duration 250 ms", min_duration(steps[-1][1], MIN)))
out["smoothing_steps"] = [dict(step=n, bursts=len(runs(p)), **metrics(p)) for n, p in steps]
out["answer_bursts"] = len(runs(labels))

# 3. Hangover length vs latency.
raw = adaptive_hysteresis(energy, noise_floor(energy))
sweep = []
for ms in [0, 100, 200, 400, 800]:
    p = min_duration(hangover(raw, ms // FRAME_MS), MIN)
    lat = latency(frames_to_segments(p), segments)
    sweep.append(dict(hangover_ms=ms, onset_median_ms=round(float(np.median(lat["onsets_ms"]))),
                      offset_median_ms=round(float(np.median(lat["offsets_ms"]))),
                      merged=lat["merged"], **metrics(p)))
out["hangover_sweep"] = sweep

# 4. Noise switched on halfway: fixed lines vs adaptive floor.
room = samples[int(8.6 * SAMPLE_RATE): int(9.3 * SAMPLE_RATE)]
clip, clip_labels = spaced_clip(samples, [s for s in segments if s[1] - s[0] > 0.5], 3.0, room)
half_s = len(clip) / SAMPLE_RATE / 2
noise = []
for level in [None, -50, -45, -40]:
    e = energy_db(frame(clip if level is None else add_white_noise(clip, half_s, level)))
    floor = noise_floor(e)
    for name, p in [("fixed", hysteresis(e, -45, -60)), ("adaptive", adaptive_hysteresis(e, floor))]:
        noise.append(dict(noise_db=level, vad=name,
                          **metrics(min_duration(hangover(p, HANG), MIN), clip_labels)))
    if level == -50:
        ft = (np.arange(len(e)) + 0.5) * FRAME_MS / 1000
        caught_up = ft[(ft > half_s) & (floor > -55)]
        out["floor_catch_up_s"] = round(float(caught_up[0] - half_s), 1) if len(caught_up) else None
out["noise_test"] = {"clip_seconds": round(len(clip) / SAMPLE_RATE, 1),
                     "speech_fraction": round(float(clip_labels.mean()), 3),
                     "noise_on_at_s": round(half_s, 1), "results": noise}

with open("results.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps({k: out[k] for k in ("take", "seconds", "speech_fraction", "median_energy_db",
                                      "floor_catch_up_s", "whisper_invented_tail")}, indent=1))
print("wrote results.json")
