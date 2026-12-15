"""Day 14, step 7: first real test. Neural vs classic on take 367, the Day 13 way.

Both VADs run on the RAW take 367 (straight from the mic) and are graded by the
same scorer against the hand-checked answer key (labels/take_367.json):
  - classic: Day 13's final design (adaptive floor + hysteresis, 200 ms
    hangover, 250 ms minimum duration), unchanged
  - neural:  the trained model, threshold only, threshold picked on validation
Take 367 is a Day 12 take: the model never trained on that day.

Run:  uv run python scripts/neural/07_take367.py
Then: open plots/neural/07_take367.png
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vad_from_scratch.audio import FRAME_MS, frame, load_audio
from vad_from_scratch.features import energy_db
from vad_from_scratch.labels import segments_to_frame_labels
from vad_from_scratch.score import score
from vad_from_scratch.segments import frames_to_segments, latency
from vad_from_scratch.neural.vad_neural import load_model, pick_threshold, probabilities
from vad_from_scratch.vad_classic import adaptive_hysteresis, hangover, min_duration, noise_floor

samples = load_audio("data/takes/day-12/367.m4a")  # raw
energy = energy_db(frame(samples))
truth = [tuple(s) for s in json.loads(Path("labels/take_367.json").read_text())["segments"]]
labels = segments_to_frame_labels(truth, len(energy))

classic = min_duration(hangover(adaptive_hysteresis(energy, noise_floor(energy)), 200 // FRAME_MS), 250 // FRAME_MS)
model = load_model()
threshold, val_f1 = pick_threshold(model)
prob = probabilities(model, samples)
neural = (prob > threshold).astype(np.int8)
print(f"threshold picked on validation: {threshold} (validation frame F1 {val_f1:.3f})")

results = {"take": "367 (raw)", "seconds": round(len(samples) / 16000, 2), "threshold": threshold}
print(f"\n{'':8s} {'prec':>6s} {'recall':>6s} {'F1':>6s} {'FA/min':>7s} {'miss/min':>8s} "
      f"{'onset ms':>9s} {'offset ms':>9s} {'merged':>6s}")
for name, pred in [("classic", classic), ("neural", neural)]:
    r = score(pred, labels)
    lat = latency(frames_to_segments(pred), truth)
    row = {k: round(float(r[k]), 3) for k in ("precision", "recall", "f1", "false_alarms_per_min", "misses_per_min")}
    row |= {"onset_median_ms": round(float(np.median(lat["onsets_ms"]))),
            "offset_median_ms": round(float(np.median(lat["offsets_ms"]))),
            "missed_segments": lat["missed"], "merged": lat["merged"]}
    results[name] = row
    print(f"{name:8s} {row['precision']:6.3f} {row['recall']:6.3f} {row['f1']:6.3f} "
          f"{row['false_alarms_per_min']:7.2f} {row['misses_per_min']:8.2f} "
          f"{row['onset_median_ms']:9d} {row['offset_median_ms']:9d} {row['merged']:6d}")

Path("notes/neural").mkdir(parents=True, exist_ok=True)
Path("notes/neural/07_take367.json").write_text(json.dumps(results, indent=1))
print("\nwrote notes/neural/07_take367.json")

# The first 30 s: energy, the neural VAD's P(speech), and the three 0/1 strips.
t = (np.arange(len(energy)) + 0.5) * FRAME_MS / 1000
fig, (ax_e, ax_p, ax_s) = plt.subplots(3, 1, figsize=(14, 7), sharex=True,
                                       gridspec_kw={"height_ratios": [2, 2, 1]})
ax_e.plot(t, energy, lw=0.7, color="tab:blue")
ax_e.set_ylabel("energy (dB)")
ax_p.plot(t, prob, lw=0.9, color="tab:orange")
ax_p.axhline(threshold, color="0.5", ls="--", lw=1)
ax_p.set_ylim(0, 1)
ax_p.set_ylabel("neural\nP(speech)")
for row, (name, x) in enumerate([("answer", labels), ("classic", classic), ("neural", neural)]):
    ax_s.fill_between(t, 2 - row, 2 - row + x * 0.8, step="mid", color=["0.3", "tab:blue", "tab:orange"][row])
ax_s.set_yticks([2.4, 1.4, 0.4], ["answer", "classic", "neural"])
ax_s.set_xlim(0, 30)
ax_s.set_xlabel("seconds")
fig.tight_layout()
fig.savefig("plots/neural/07_take367.png", dpi=100)
print("wrote plots/neural/07_take367.png")
