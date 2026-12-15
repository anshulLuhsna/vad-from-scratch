"""Day 14, step 5: the model, before any training.

Prints the weights in each layer, then pushes one validation scene through the
untrained model. Its P(speech) should sit near 0.5 everywhere: the weights are
random, so it knows nothing yet. Also checks that nothing looks ahead: changing
the sound after 4 s must not change any decision before 4 s.

Run:  uv run python scripts/neural/05_model.py
Then: open plots/neural/05_untrained.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from vad_from_scratch.neural.model import TinyVAD, band_stats

torch.manual_seed(0)
train = np.load("data/scenes/train.npz")["mel"]
mean, std = band_stats(train)
print(f"band means: {mean.min():.1f} to {mean.max():.1f} dB, spreads {std.min():.1f} to {std.max():.1f} dB")
model = TinyVAD(mean, std)

total = 0
for name, layer in [("conv 1", model.conv1), ("conv 2", model.conv2), ("GRU", model.gru), ("output", model.out)]:
    n = sum(p.numel() for p in layer.parameters())
    total += n
    print(f"{name:7s} {n:6,d} weights")
print(f"total   {total:6,d} weights  ({total * 4 / 1000:.0f} KB as 32-bit numbers)")

val = np.load("data/scenes/val.npz")
mel = torch.tensor(val["mel"][:1].astype(np.float32))  # one scene: (1, 799, 40)
labels = val["labels"][0]
with torch.no_grad():
    p = model.prob(mel)[0].numpy()
print(f"input {tuple(mel.shape)} -> output {p.shape}: one P(speech) per 20 ms")
print(f"untrained P(speech): {p.min():.3f} to {p.max():.3f}, mean {p.mean():.3f}")

# No look-ahead: scramble everything after 4.0 s (row 400 on) and compare.
changed = mel.clone()
changed[:, 400:] = torch.randn_like(changed[:, 400:]) * 30
with torch.no_grad():
    q = model.prob(changed)[0].numpy()
first_diff = int(np.flatnonzero(np.abs(p - q) > 1e-6)[0])
print(f"scrambled the sound after 4.00 s: first decision that changed is at {first_diff * 0.02:.2f} s "
      f"(frame {first_diff})")

fig, (ax_m, ax_p) = plt.subplots(2, 1, figsize=(14, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
ax_m.pcolormesh(np.arange(mel.shape[1] + 1) * 0.01, np.arange(41), mel[0].T.numpy(), cmap="magma")
ax_m.set_ylabel("log-mel band")
t = (np.arange(len(p)) + 1) * 0.02  # decision k is made at the end of frame k
ax_p.fill_between(np.arange(len(labels)) * 0.02, 0, labels, step="post", color="0.85", label="label: speech")
ax_p.plot(t, p, color="tab:orange", label="untrained P(speech)")
ax_p.set_ylim(0, 1)
ax_p.set_xlabel("seconds")
ax_p.legend(loc="upper right")
fig.tight_layout()
Path("plots/neural").mkdir(parents=True, exist_ok=True)
fig.savefig("plots/neural/05_untrained.png", dpi=100)
print("wrote plots/neural/05_untrained.png")
