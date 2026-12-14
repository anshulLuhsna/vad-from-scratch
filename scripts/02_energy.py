"""Chunk 2: energy per frame, plotted under the waveform.

Run:  uv run python scripts/02_energy.py PATH_TO_AUDIO [START_S END_S]
Then: open plots/02_energy.png
"""

import sys

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window
import matplotlib.pyplot as plt
import numpy as np

from vad_from_scratch.audio import FRAME_MS, SAMPLE_RATE, frame, load_audio
from vad_from_scratch.features import energy_db

path = sys.argv[1]
start_s = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
end_s = float(sys.argv[3]) if len(sys.argv) > 3 else None

samples = load_audio(path)
frames = frame(samples)
energy = energy_db(frames)

print(f"frames:        {len(energy):,}")
print(f"energy range:  {energy.min():.1f} dB to {energy.max():.1f} dB")
print(f"median frame:  {np.median(energy):.1f} dB")
print("first 10 frames (dB):", np.round(energy[:10], 1))

# Time of each sample and of each frame's centre, in seconds.
t_samples = np.arange(len(samples)) / SAMPLE_RATE
t_frames = (np.arange(len(energy)) + 0.5) * FRAME_MS / 1000
end_s = end_s if end_s is not None else t_samples[-1]

fig, (ax_w, ax_e) = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
ax_w.plot(t_samples, samples, lw=0.4, color="0.3")
ax_w.set_ylabel("waveform")
ax_e.plot(t_frames, energy, lw=0.8, color="tab:blue")
ax_e.set_ylabel("energy (dBFS)")
ax_e.set_xlabel("seconds")
ax_e.set_xlim(start_s, end_s)
ax_e.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("plots/02_energy.png", dpi=110)
print("saved plots/02_energy.png")
