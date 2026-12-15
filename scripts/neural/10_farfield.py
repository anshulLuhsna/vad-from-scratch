"""Day 14, step 10: the VADs on far-away speech (simulated with real room echoes).

How it's made: each clean recording is played "through" a real room. We take
an impulse response, a recording of one click in that room heard from a few
metres away, and convolve the speech with it, so every word picks up that
room's echoes. The speech level is then set back to what it was, so only the
echo changes, not the loudness.

Rooms: real measured impulse responses from OpenSLR 28 (Ko et al. 2017, Apache
2.0), first microphone only, farthest position. They come from the REVERB
challenge 2014 and the Aachen impulse response database (AIR):
  small room, medium room, large room (REVERB, about 2 m away)
  lecture hall (AIR, the farthest position) and a large stone hall (AIR aula)
Each room is also tried with office noise (DEMAND OOFFICE) at 10 and 5 dB.
None of the rooms were used in training. No VAD is re-tuned here.

The answer key stays the same: an echo tail after a word counts as silence,
because a voice agent wants to know when the *person* stopped.

Run:  uv run python scripts/neural/10_farfield.py          (takes)
      uv run python scripts/neural/10_farfield.py libri    (40 new speakers)
Writes notes/neural/10_farfield{,_libri}.json and plots/neural/10_farfield{,_libri}.png.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vad_from_scratch.audio import FRAME_LEN, SAMPLE_RATE
from vad_from_scratch.labels import segments_to_frame_labels
from vad_from_scratch.score import score
from vad_from_scratch.segments import frames_to_segments, latency
from vad_from_scratch.neural.compare import (NAMES, add_background, background_window, demand_places,
                                             libri_test, load_vads, test_takes)
from vad_from_scratch.neural.scenes import progress

RIRS = Path("data/rirs/RIRS_NOISES/real_rirs_isotropic_noises")
ROOMS = {
    "small room": "RVB2014_type1_rir_smallroom1_far_angla.wav",
    "medium room": "RVB2014_type1_rir_mediumroom1_far_angla.wav",
    "large room": "RVB2014_type1_rir_largeroom1_far_angla.wav",
    "lecture hall": "air_type1_air_binaural_lecture_1_6.wav",
    "stone hall": "air_type1_air_binaural_aula_carolina_1_7_90_3.wav",
}
NOISE = (None, 10, 5)  # office noise on top: none, 10 dB, 5 dB

SPEECH = sys.argv[1] if len(sys.argv) > 1 else "takes"
assert SPEECH in ("takes", "libri"), "speech set must be 'takes' or 'libri'"
SUFFIX = "" if SPEECH == "takes" else "_libri"


def load_rir(name: str) -> np.ndarray:
    """First channel at 16 kHz, starting 1 ms before the direct sound, peak scaled to 1."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(RIRS / name), "-af", "pan=mono|c0=c0",
           "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"]
    h = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, dtype=np.float32)
    peak = int(np.argmax(np.abs(h)))
    h = h[max(0, peak - 16):]
    return (h / np.abs(h).max()).astype(np.float32)


def echo_time(h: np.ndarray) -> float:
    """RT60 in seconds: how long the echo takes to fade by 60 dB (from its -5..-25 dB slope)."""
    energy = np.cumsum((h ** 2)[::-1])[::-1]
    db = 10 * np.log10(energy / energy[0] + 1e-12)
    a, b = np.argmax(db <= -5), np.argmax(db <= -25)
    return 3 * (b - a) / SAMPLE_RATE


def in_room(samples: np.ndarray, segments, h: np.ndarray) -> np.ndarray:
    """Speech played through the room, at the same speech level as before."""
    n = len(samples) + len(h) - 1
    size = 1 << (n - 1).bit_length()
    wet = np.fft.irfft(np.fft.rfft(samples, size) * np.fft.rfft(h, size), size)[:len(samples)]
    lab = segments_to_frame_labels(segments, len(samples) // FRAME_LEN).astype(bool)
    speech = np.repeat(lab, FRAME_LEN)
    gain = np.sqrt(np.mean(samples[:len(speech)][speech] ** 2) / np.mean(wet[:len(speech)][speech] ** 2))
    wet = wet * gain
    peak = np.abs(wet).max()
    return (wet * (0.99 / peak) if peak > 0.99 else wet).astype(np.float32)


print(f"loading the VADs and the {SPEECH} recordings ...", flush=True)
vads = load_vads()
takes = test_takes(12) if SPEECH == "takes" else libri_test()
office = demand_places()["OOFFICE"]
rooms = {room: load_rir(f) for room, f in ROOMS.items()}
print(f"{len(takes)} recordings, {sum(len(x) for _, x, _ in takes) / 16000 / 60:.1f} min")
for room, h in rooms.items():
    print(f"  {room:13s} echo time (RT60) {echo_time(h):.2f} s")

conditions = [("dry", None)] + [(room, snr) for room in rooms for snr in NOISE]


def run(room, snr):
    rng = np.random.default_rng(9)
    preds = {v: [] for v in NAMES}
    labels, onsets, offsets = [], {v: [] for v in NAMES}, {v: [] for v in NAMES}
    missed, merged = {v: 0 for v in NAMES}, {v: 0 for v in NAMES}
    for num, samples, segments in takes:
        x = samples if room == "dry" else in_room(samples, segments, rooms[room])
        if snr is not None:
            x = add_background(x, segments, background_window(office, len(x), rng), snr)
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
for k, (room, snr) in enumerate(conditions):
    results.append({"room": room, "office_noise_db": snr, "vads": run(room, snr)})
    progress("conditions", k + 1, len(conditions), start)

print(f"\n{'room':13s} {'noise':>5s}  " + "  ".join(f"{v:>16s}" for v in NAMES))
print(f"{'':20s}" + "  ".join(f"{'F1':>6s} {'FA/min':>9s}" for _ in NAMES))
for r in results:
    snr = "-" if r["office_noise_db"] is None else f"{r['office_noise_db']}dB"
    print(f"{r['room']:13s} {snr:>5s}  " + "  ".join(
        f"{r['vads'][v]['f1']:6.3f} {r['vads'][v]['false_alarms_per_min']:9.2f}" for v in NAMES))
print("\noffset median (ms after the person stopped), no noise:")
for r in results:
    if r["office_noise_db"] is None:
        print(f"  {r['room']:13s} " + "  ".join(f"{v} {r['vads'][v]['offset_median_ms']}" for v in NAMES))

Path(f"notes/neural/10_farfield{SUFFIX}.json").write_text(json.dumps(
    {"speech": "12 raw Day 12 takes" if SPEECH == "takes" else "LibriSpeech test-clean, 40 speakers x 2 min",
     "rooms": {room: {"file": ROOMS[room], "rt60_s": round(echo_time(h), 2)} for room, h in rooms.items()},
     "results": results}, indent=1))
print(f"wrote notes/neural/10_farfield{SUFFIX}.json")

colors = {"classic": "tab:blue", "neural": "tab:orange", "neural_big": "tab:red", "neural_rules": "tab:brown",
          "neural_big_rules": "tab:pink", "silero": "tab:green", "webrtc": "tab:purple"}
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
xs = ["dry"] + list(rooms)
for ax, snr in zip(axes, NOISE):
    for v in NAMES:
        ys = [results[0]["vads"][v]["f1"]] + [next(r for r in results if r["room"] == room and
                                                    r["office_noise_db"] == snr)["vads"][v]["f1"] for room in rooms]
        ax.plot(xs, ys, "o-", color=colors[v], label=v)
    ax.set_title("no noise" if snr is None else f"+ office noise {snr} dB")
    ax.tick_params(axis="x", rotation=30)
axes[0].set_ylabel("F1")
axes[0].legend(fontsize=8)
fig.suptitle(f"far-field (real room echoes), speech: {SPEECH}")
fig.tight_layout()
fig.savefig(f"plots/neural/10_farfield{SUFFIX}.png", dpi=100)
print(f"wrote plots/neural/10_farfield{SUFFIX}.png")
