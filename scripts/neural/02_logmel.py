"""Day 14, step 2: what the neural VAD sees, next to what the classic VAD saw.

Three panels on one time axis: the waveform; Day 13's energy (one number per
20 ms); and the log-mel picture (40 numbers per 10 ms, low bands at the bottom).
Run it on one of your takes and on a LibriSpeech clip to compare.

Run:  uv run python scripts/neural/02_logmel.py PATH_TO_AUDIO [START_S END_S]
Then: open plots/neural/02_logmel_<name>.png
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vad_from_scratch.audio import FRAME_MS, SAMPLE_RATE, frame, load_audio
from vad_from_scratch.features import energy_db
from vad_from_scratch.neural.logmel import FILTERS, HOP, log_mel

path = sys.argv[1]
start_s = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
end_s = float(sys.argv[3]) if len(sys.argv) > 3 else None

samples = load_audio(path)
energy = energy_db(frame(samples))
mel = log_mel(samples)

print(f"audio:    {len(samples) / SAMPLE_RATE:.2f} s")
print(f"energy:   {energy.shape}  one number per 20 ms (Day 13)")
print(f"log-mel:  {mel.shape}  40 numbers per 10 ms (Day 14), "
      f"{mel.shape[0] / len(energy):.2f} rows per 20 ms frame")
print(f"log-mel range: {mel.min():.1f} to {mel.max():.1f} dB, median {np.median(mel):.1f} dB")
centres = (FILTERS * np.arange(FILTERS.shape[1]) * SAMPLE_RATE / 400).sum(1) / FILTERS.sum(1)
print("band centres (Hz):", ", ".join(f"{c:.0f}" for c in centres[[0, 1, 2, 10, 20, 30, 39]]),
      "(bands 0, 1, 2, 10, 20, 30, 39)")

end_s = end_s if end_s is not None else len(samples) / SAMPLE_RATE
fig, (ax_w, ax_e, ax_m) = plt.subplots(3, 1, figsize=(14, 8), sharex=True,
                                       gridspec_kw={"height_ratios": [1, 1, 2]})
ax_w.plot(np.arange(len(samples)) / SAMPLE_RATE, samples, lw=0.4, color="0.3")
ax_w.set_ylabel("waveform")
ax_e.plot((np.arange(len(energy)) + 0.5) * FRAME_MS / 1000, energy, lw=0.8, color="tab:blue")
ax_e.set_ylabel("energy (dB)\n1 per 20 ms")
# Row i ends at 10*i + 20 ms, so it spans 10*i - 5 .. 10*i + 20 ms; draw it as its 10 ms step.
t0 = (np.arange(mel.shape[0] + 1) * HOP) / SAMPLE_RATE
ax_m.pcolormesh(t0, np.arange(41), mel.T, cmap="magma", vmin=np.percentile(mel, 5), vmax=mel.max())
ax_m.set_ylabel("log-mel band\n(40 per 10 ms)")
ax_m.set_xlabel("seconds")
ax_m.set_xlim(start_s, end_s)
fig.tight_layout()
Path("plots/neural").mkdir(parents=True, exist_ok=True)
out = f"plots/neural/02_logmel_{Path(path).stem}.png"
fig.savefig(out, dpi=100)
print(f"wrote {out}")
