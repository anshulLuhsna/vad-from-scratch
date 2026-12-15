"""Day 14, step 3: fix Whisper's early edges on every take, once, and save them.

Whisper's word times on the narrator's takes run 0.2-0.5 s early. This runs
neural/edges.py (Day 13's edge method) on every take and writes
data/takes/day-NN/segments.json, which the scene builder reads.
Prints how far each day's edges moved, and checks take 367 against its
hand-checked answer key.

Run:  uv run python scripts/neural/03_fix_take_edges.py
"""

import json
from pathlib import Path

import numpy as np

from vad_from_scratch.audio import frame, load_audio
from vad_from_scratch.features import energy_db
from vad_from_scratch.labels import words_to_segments
from vad_from_scratch.neural.edges import fix_edges

for folder in sorted(Path("data/takes").glob("day-*")):
    takes = json.loads((folder / "words.json").read_text())
    out, moved_start, moved_end = {}, [], []
    for num, take in takes.items():
        whisper = words_to_segments([(float(s), float(e), w) for s, e, w in take["words"]])
        fixed = fix_edges(energy_db(frame(load_audio(str(folder / f"{num}.m4a")))), whisper)
        out[num] = fixed
        if len(fixed) == len(whisper):
            moved_start += [(f[0] - w[0]) * 1000 for f, w in zip(fixed, whisper)]
            moved_end += [(f[1] - w[1]) * 1000 for f, w in zip(fixed, whisper)]
    (folder / "segments.json").write_text(json.dumps(out))
    print(f"{folder.name}: {len(out)} takes, {sum(map(len, out.values()))} segments; "
          f"starts moved {np.median(moved_start):+.0f} ms, ends moved {np.median(moved_end):+.0f} ms (median)")

hand = json.loads(Path("labels/take_367.json").read_text())["segments"]
ours = json.loads(Path("data/takes/day-12/segments.json").read_text())["367"]
worst = max(abs(a - c) for (a, b), (c, d) in zip(ours, hand)) if len(ours) == len(hand) else None
print(f"take 367: {len(ours)} fixed segments vs {len(hand)} hand-checked; worst start difference "
      f"{'n/a' if worst is None else f'{worst * 1000:.0f} ms'}")
