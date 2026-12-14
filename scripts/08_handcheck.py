"""Chunk 8: hand-check the answer key's segment edges for one take.

1. Proposes a corrected start and end for every Whisper segment: the first and
   last frame near Whisper's edge that is clearly speech (pause + 20 dB), widened
   outward while energy stays above pause + 6 dB. That margin is far lower than
   any VAD line we use (+10/+20 dB), so soft word starts are kept.
2. Saves a contact sheet (one panel per edge) to look at, and two audio files
   to listen to: every segment cut exactly at its proposed start, and every
   segment cut exactly at its proposed end. A clipped word means a bad edge.
3. Writes the proposal to labels/<key>.json. Fix any edge by hand there.

Run:  uv run --directory ~/Desktop/p/vad-from-scratch python scripts/08_handcheck.py \
          AUDIO WHISPER_JSON KEY
"""

import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vad_from_scratch.audio import FRAME_MS, SAMPLE_RATE, frame, load_audio
from vad_from_scratch.features import energy_db
from vad_from_scratch.labels import load_whisper_words, words_to_segments

MARGIN_DB = 6  # above the neighbouring pause: the soft edge of a word
SEARCH_BEFORE, SEARCH_AFTER = 0.6, 0.8  # seconds around Whisper's edge

audio_path, json_path, key = sys.argv[1:4]
samples = load_audio(audio_path)
energy = energy_db(frame(samples))
sec = FRAME_MS / 1000
whisper = words_to_segments(load_whisper_words(json_path, key))


def idx(t):
    return int(np.clip(round(t / sec), 0, len(energy) - 1))


def pause_level(a, b):
    """Quiet level of a pause (a..b seconds): its 10th percentile, so a word tail
    reaching into the pause doesn't lift it. Falls back to the take's quietest 10%."""
    seg = energy[idx(a):idx(b)]
    return float(np.percentile(seg, 10)) if len(seg) > 5 else float(np.percentile(energy, 10))


SURE_DB = 20  # "definitely speech": pause + 20 dB


proposed = []
for i, (w_start, w_end) in enumerate(whisper):
    prev_end = whisper[i - 1][1] if i else 0.0
    next_start = whisper[i + 1][0] if i + 1 < len(whisper) else len(energy) * sec
    floor_before, floor_after = pause_level(prev_end, w_start), pause_level(w_end, next_start)
    # Start: find the first frame that is definitely speech (an anchor), then walk
    # back while the energy is still above pause + 6 dB. That walks over the soft
    # start of the first word without jumping into the previous segment's tail.
    # Never search back into the previous segment as already corrected: Whisper
    # often ends a segment early, so its own end time can sit inside real speech.
    prev_fixed_end = proposed[-1][1] if proposed else 0.0
    lo = idx(max(prev_end, prev_fixed_end, w_start - SEARCH_BEFORE))
    anchor = next((j for j in range(lo, idx(w_end)) if energy[j] > floor_before + SURE_DB), idx(w_start))
    j = anchor
    while j > lo and energy[j - 1] > floor_before + MARGIN_DB:
        j -= 1
    start = j * sec
    # End: the last definitely-speech frame, then walk forward over the soft tail.
    hi = idx(min(next_start, w_end + SEARCH_BEFORE))
    anchor = next((j for j in range(hi, idx(w_start), -1) if energy[j] > floor_after + SURE_DB), idx(w_end))
    j = anchor
    while j < hi and energy[j + 1] > floor_after + MARGIN_DB:
        j += 1
    end = (j + 1) * sec
    proposed.append((round(start, 2), round(end, 2)))

print(f"{'#':>2}  whisper start → proposed (shift)    whisper end → proposed (shift)")
for i, ((ws, we), (ps, pe)) in enumerate(zip(whisper, proposed)):
    print(f"{i:>2}  {ws:7.2f} → {ps:7.2f} ({(ps - ws) * 1000:+5.0f} ms)    "
          f"{we:7.2f} → {pe:7.2f} ({(pe - we) * 1000:+5.0f} ms)")

out = Path("labels") / f"{Path(key).stem}.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps({"source": audio_path, "key": key,
                           "method": "Whisper segments; edges found from a pause+20 dB anchor, widened while energy > pause+6 dB; checked by eye and ear",
                           "segments": proposed}, indent=1))
print(f"\nwrote {out}")

# Contact sheet: one row per segment, start edge left, end edge right.
t = (np.arange(len(energy)) + 0.5) * sec
fig, axes = plt.subplots(len(proposed), 2, figsize=(12, 1.3 * len(proposed)))
for i, ((ws, we), (ps, pe)) in enumerate(zip(whisper, proposed)):
    for ax, w_edge, p_edge in [(axes[i, 0], ws, ps), (axes[i, 1], we, pe)]:
        ax.plot(t, energy, lw=0.8, color="tab:blue")
        ax.axvline(w_edge, color="0.6", ls="--", lw=1)
        ax.axvline(p_edge, color="tab:green", lw=1.5)
        ax.set_xlim(p_edge - 0.8, p_edge + 0.8)
        ax.set_ylim(-95, -15)
        ax.set_yticks([])
        ax.tick_params(labelsize=7)
    axes[i, 0].set_ylabel(f"#{i}", rotation=0, ha="right", va="center")
axes[0, 0].set_title("start  (grey dashed = Whisper, green = proposed)", fontsize=9)
axes[0, 1].set_title("end", fontsize=9)
fig.tight_layout()
Path("plots").mkdir(exist_ok=True)
fig.savefig(f"plots/08_handcheck_{Path(key).stem}.png", dpi=100)

# Listening files: cut exactly at the proposed edges, with silence between.
gap = np.zeros(int(0.6 * SAMPLE_RATE), np.float32)
starts = np.concatenate([np.concatenate([gap, samples[int(s * SAMPLE_RATE): int((s + 1.2) * SAMPLE_RATE)]])
                         for s, _ in proposed])
ends = np.concatenate([np.concatenate([samples[int((e - 1.2) * SAMPLE_RATE): int(e * SAMPLE_RATE)], gap])
                       for _, e in proposed])
for name, sig in [("starts", starts), ("ends", ends)]:
    path = f"plots/08_listen_{name}_{Path(key).stem}.wav"
    pcm = (np.clip(sig * 4, -1, 1) * 32767).astype(np.int16)  # +12 dB so it's easy to hear
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(SAMPLE_RATE),
                    "-ac", "1", "-i", "-", path], input=pcm.tobytes(), check=True)
    print(f"wrote {path}")
