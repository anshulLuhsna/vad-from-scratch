"""Day 14, step 11: the VADs on the narrator's own condition recordings.

data/conditions/ holds four phone-free recordings made in his room (Dec 15):
  Whisper.m4a     the whisper script, whispered at normal distance (93 s)
  far-field.m4a   the far-field script, spoken from about 3 m away (98 s)
  Room_noise.m4a  2 min of room background, no talking
  Room_music.m4a  2 min of instrumental music from a speaker, no talking

Answer keys (labels/conditions.json) for the two talking ones: speech
energy in the 1.5-6 kHz band (whisper) or 0.3-6 kHz (far-field) above a running
floor, only where Whisper heard words, breaths and blips under 15 dB dropped,
gaps under 300 ms bridged. Checked by eye on plots/neural/11_key_*.png.

Tests:
  1. whisper and far-field as recorded
  2. room noise and room music alone: everything a VAD calls speech is wrong
  3. room noise and room music under the 12 Day 12 takes at 20 / 10 / 5 / 0 dB
No VAD is re-tuned.

Run:  uv run python scripts/neural/11_recordings.py
Writes notes/neural/11_recordings.json.
"""

import json
from pathlib import Path

import numpy as np

from vad_from_scratch.audio import FRAME_LEN, load_audio
from vad_from_scratch.labels import segments_to_frame_labels
from vad_from_scratch.score import score
from vad_from_scratch.segments import frames_to_segments, latency
from vad_from_scratch.neural.compare import NAMES, add_background, background_window, load_vads, test_takes

C = Path("data/conditions")
SNRS = (20, 10, 5, 0)
METRICS = ("precision", "recall", "f1", "false_alarms_per_min", "misses_per_min")

print("loading the VADs ...", flush=True)
vads = load_vads()
keys = json.loads(Path("labels/conditions.json").read_text())
results = {}


def scored(pairs):
    """pairs: (samples, segments). Every VAD over all of them together."""
    preds, labels = {v: [] for v in NAMES}, []
    on, off = {v: [] for v in NAMES}, {v: [] for v in NAMES}
    for x, segments in pairs:
        lab = segments_to_frame_labels(segments, len(x) // FRAME_LEN)
        labels.append(lab)
        for v in NAMES:
            p = vads[v](x)[:len(lab)]
            preds[v].append(p)
            if segments:
                lat = latency(frames_to_segments(p), segments)
                on[v] += list(lat["onsets_ms"])
                off[v] += list(lat["offsets_ms"])
    labels = np.concatenate(labels)
    rows = {}
    for v in NAMES:
        p = np.concatenate(preds[v])
        r = score(p, labels)
        rows[v] = {k: round(float(r[k]), 3) for k in METRICS}
        rows[v]["called_speech_pct"] = round(100 * float(p.mean()), 1)
        rows[v]["onset_median_ms"] = round(float(np.median(on[v]))) if on[v] else None
        rows[v]["offset_median_ms"] = round(float(np.median(off[v]))) if off[v] else None
    return rows


# 1. Whisper and far-field, as recorded.
for name, file in (("whisper", "Whisper.m4a"), ("farfield", "far-field.m4a")):
    results[name] = scored([(load_audio(str(C / file)), [tuple(s) for s in keys[name]])])
    print(f"\n{name}:  " + "  ".join(f"{v} F1 {results[name][v]['f1']:.3f} (P {results[name][v]['precision']:.2f} "
                                     f"R {results[name][v]['recall']:.2f})" for v in NAMES), flush=True)

# 2. Noise and music alone: no speech at all.
backgrounds = {"room_noise": load_audio(str(C / "Room_noise.m4a")),
               "room_music": load_audio(str(C / "Room_music.m4a"))}
for name, x in backgrounds.items():
    results[f"{name}_alone"] = scored([(x, [])])
    print(f"\n{name} alone (% of time called speech, false alarms/min):  " + "  ".join(
        f"{v} {results[f'{name}_alone'][v]['called_speech_pct']}% {results[f'{name}_alone'][v]['false_alarms_per_min']:.1f}"
        for v in NAMES), flush=True)

# 3. Under the Day 12 takes.
takes = test_takes(12)
for name, bg in backgrounds.items():
    for snr in SNRS:
        rng = np.random.default_rng(9)
        mixed = [(add_background(x, seg, background_window(bg, len(x), rng), snr), seg) for _, x, seg in takes]
        results[f"{name}_{snr}dB"] = r = scored(mixed)
        print(f"{name} {snr:2d} dB:  " + "  ".join(f"{v} {r[v]['f1']:.3f}/{r[v]['false_alarms_per_min']:.2f}"
                                              for v in NAMES), flush=True)

Path("notes/neural/11_recordings.json").write_text(json.dumps(results, indent=1))
print("\nwrote notes/neural/11_recordings.json")
