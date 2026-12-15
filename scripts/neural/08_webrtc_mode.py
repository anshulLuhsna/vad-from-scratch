"""Day 14, step 8: pick WebRTC's mode on the validation scenes.

The saved validation set (data/scenes/val.npz) has log-mel, not audio, and
WebRTC needs audio. So the 160 scenes are made again from the same seed (2):
the same scenes exactly, checked against the saved labels. Each mode is scored
by frame F1, the same rule that picked our neural VAD's threshold. Never tuned
on a test take.

Run:  uv run python scripts/neural/08_webrtc_mode.py
Writes notes/neural/08_webrtc_mode.json (read by the comparison later).
"""

import json
import time
from pathlib import Path

import numpy as np

from vad_from_scratch.neural.scenes import SceneMaker, progress
from vad_from_scratch.neural.vad_webrtc import MODES, decisions

saved = np.load("data/scenes/val.npz")
maker = SceneMaker("val", 2)
audio, start = [], time.time()
for k in range(len(saved["labels"])):
    mix, lab, _ = maker.make()
    assert np.array_equal(lab, saved["labels"][k]), f"scene {k} differs from the saved one"
    audio.append(mix)
    progress("val: remaking scenes", k + 1, len(saved["labels"]), start)
print("all 160 scenes match the saved validation set")

labels = saved["labels"].reshape(-1)
results, start = {}, time.time()
for i, mode in enumerate(MODES):
    pred = np.concatenate([decisions(x, mode)[:saved["labels"].shape[1]] for x in audio])
    tp = int(np.sum((pred == 1) & (labels == 1)))
    p, r = tp / max(1, pred.sum()), tp / max(1, labels.sum())
    results[mode] = {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / max(1e-9, p + r), 3)}
    progress("scoring modes", i + 1, len(MODES), start)

print(f"\n{'mode':>4s} {'prec':>6s} {'recall':>6s} {'F1':>6s}")
for mode, r in results.items():
    print(f"{mode:4d} {r['precision']:6.3f} {r['recall']:6.3f} {r['f1']:6.3f}")
best = max(results, key=lambda m: results[m]["f1"])
print(f"\npicked mode {best} (best validation F1)")
Path("notes/neural").mkdir(parents=True, exist_ok=True)
Path("notes/neural/08_webrtc_mode.json").write_text(json.dumps({"picked_mode": best, "validation": results}, indent=1))
print("wrote notes/neural/08_webrtc_mode.json")
