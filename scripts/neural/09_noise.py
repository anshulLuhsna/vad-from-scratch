"""Day 14, step 9: the four VADs on noisy speech. White noise and real noise (DEMAND).

Speech, one set per run, each recording run start to finish from a fresh start:
  takes: the 12 raw Day 12 takes (19 min, the narrator's voice)
  libri: LibriSpeech test-clean, 40 new speakers, 2 min each (80 min) Backgrounds, each at 20 / 10 / 5 / 0 dB SNR (0 dB = noise as loud as the
speech):
  - white noise, made in code
  - real noise from DEMAND (Thiemann, Ito & Vincent 2013, CC BY 4.0), one
    microphone each: kitchen, office, cafeteria, street, car
None of these sounds were used in training or validation. Every VAD keeps its
settings from steps 7-8: nothing is re-tuned here.

Run:  uv run python scripts/neural/09_noise.py          (takes)
      uv run python scripts/neural/09_noise.py libri    (40 new speakers)
Then: open plots/neural/09_noise.png (or 09_noise_libri.png)
Writes notes/neural/09_noise.json (or 09_noise_libri.json).
"""

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vad_from_scratch.audio import FRAME_LEN
from vad_from_scratch.labels import segments_to_frame_labels
from vad_from_scratch.score import score
from vad_from_scratch.segments import frames_to_segments, latency
from vad_from_scratch.neural.compare import (NAMES, add_background, background_window, demand_places,
                                             libri_test, load_vads, test_takes)
from vad_from_scratch.neural.scenes import progress

SNRS = (20, 10, 5, 0)

SPEECH = sys.argv[1] if len(sys.argv) > 1 else "takes"
assert SPEECH in ("takes", "libri"), "speech set must be 'takes' or 'libri'"
SUFFIX = "" if SPEECH == "takes" else "_libri"

print(f"loading the VADs and the {SPEECH} recordings ...", flush=True)
vads = load_vads()
takes = test_takes(12) if SPEECH == "takes" else libri_test()
places = demand_places()
print(f"{len(takes)} recordings, {sum(len(x) for _, x, _ in takes) / 16000 / 60:.1f} min; "
      f"DEMAND places: {', '.join(places)}")
assert len(places) == 5, "expected 5 DEMAND places in data/demand/<PLACE>/ch01.wav"

conditions = [("clean", None, None)]
conditions += [("white", None, snr) for snr in SNRS]
conditions += [(place, places[place], snr) for place in places for snr in SNRS]


def run(name, source, snr):
    """Every VAD on every take under one background; scored over all takes together."""
    rng = np.random.default_rng(9)  # same noise windows for every VAD
    preds = {v: [] for v in NAMES}
    labels, onsets, offsets, missed, merged = [], {v: [] for v in NAMES}, {v: [] for v in NAMES}, \
        {v: 0 for v in NAMES}, {v: 0 for v in NAMES}
    for num, samples, segments in takes:
        if name == "clean":
            x = samples
        else:
            bg = rng.standard_normal(len(samples)).astype(np.float32) if name == "white" \
                else background_window(source, len(samples), rng)
            x = add_background(samples, segments, bg, snr)
        lab = segments_to_frame_labels(segments, len(x) // FRAME_LEN)
        labels.append(lab)
        for v in NAMES:
            p = vads[v](x)[:len(lab)]
            preds[v].append(p)
            lat = latency(frames_to_segments(p), segments)
            onsets[v] += list(lat["onsets_ms"])
            offsets[v] += list(lat["offsets_ms"])
            missed[v] += lat["missed"]
            merged[v] += lat["merged"]
    labels = np.concatenate(labels)
    rows = {}
    for v in NAMES:
        r = score(np.concatenate(preds[v]), labels)
        rows[v] = {k: round(float(r[k]), 3) for k in
                   ("precision", "recall", "f1", "false_alarms_per_min", "misses_per_min")}
        rows[v] |= {"onset_median_ms": round(float(np.median(onsets[v]))) if onsets[v] else None,
                    "offset_median_ms": round(float(np.median(offsets[v]))) if offsets[v] else None,
                    "missed_segments": missed[v], "merged": merged[v]}
    return rows


results, start = [], time.time()
for k, (name, source, snr) in enumerate(conditions):
    results.append({"background": name, "snr_db": snr, "vads": run(name, source, snr)})
    progress("conditions", k + 1, len(conditions), start)

print(f"\n{'background':10s} {'SNR':>4s}  " + "  ".join(f"{v:>16s}" for v in NAMES))
print(f"{'':16s}" + "  ".join(f"{'F1':>6s} {'FA/min':>9s}" for _ in NAMES))
for r in results:
    snr = "-" if r["snr_db"] is None else str(r["snr_db"])
    print(f"{r['background']:10s} {snr:>4s}  " + "  ".join(
        f"{r['vads'][v]['f1']:6.3f} {r['vads'][v]['false_alarms_per_min']:9.2f}" for v in NAMES))

# Real noise averaged over the 5 places, per SNR.
avg = {snr: {v: {m: float(np.mean([r["vads"][v][m] for r in results if r["background"] in places
                                    and r["snr_db"] == snr])) for m in ("f1", "false_alarms_per_min")}
             for v in NAMES} for snr in SNRS}
print("\nreal noise, average of the 5 places:")
for snr in SNRS:
    print(f"  {snr:3d} dB  " + "  ".join(f"{v} F1 {avg[snr][v]['f1']:.3f}" for v in NAMES))

Path("notes/neural").mkdir(parents=True, exist_ok=True)
Path(f"notes/neural/09_noise{SUFFIX}.json").write_text(json.dumps(
    {"speech": "12 raw Day 12 takes" if SPEECH == "takes" else "LibriSpeech test-clean, 40 speakers x 2 min",
     "snrs_db": SNRS, "places": list(places), "results": results,
     "real_noise_average": {str(s): avg[s] for s in SNRS}}, indent=1))
print(f"wrote notes/neural/09_noise{SUFFIX}.json")

# F1 and false alarms vs SNR, for white noise and the real-noise average.
clean = results[0]["vads"]
xs = ["clean"] + [f"{s} dB" for s in SNRS]
fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
colors = {"classic": "tab:blue", "neural": "tab:orange", "neural_big": "tab:red", "neural_rules": "tab:brown",
          "neural_big_rules": "tab:pink", "silero": "tab:green", "webrtc": "tab:purple"}
for col, (title, get) in enumerate([
        ("white noise", lambda v, s, m: next(r for r in results if r["background"] == "white"
                                              and r["snr_db"] == s)["vads"][v][m]),
        ("real noise (DEMAND, average of 5 places)", lambda v, s, m: avg[s][v][m])]):
    for row, (metric, label) in enumerate([("f1", "F1"), ("false_alarms_per_min", "false alarms / min")]):
        ax = axes[row, col]
        for v in NAMES:
            ax.plot(xs, [clean[v][metric]] + [get(v, s, metric) for s in SNRS], "o-", color=colors[v], label=v)
        ax.set_ylabel(label)
        if row == 0:
            ax.set_title(title)
axes[0, 0].legend()
fig.tight_layout()
fig.suptitle(f"speech: {SPEECH}")
fig.tight_layout()
fig.savefig(f"plots/neural/09_noise{SUFFIX}.png", dpi=100)
print(f"wrote plots/neural/09_noise{SUFFIX}.png")
