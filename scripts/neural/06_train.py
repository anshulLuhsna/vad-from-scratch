"""Day 14, step 6: train the tiny VAD on the saved scenes.

15 passes over the 1,600 training scenes (30 s each), chained into 32 streams
of 25 minutes with the memory carried across scenes. After each pass it is scored
on the 160 validation scenes and on the whole Day 13 takes run straight through.
The best pass is saved to models/tiny_vad.pt, every pass's numbers to
models/tiny_vad.log.json, and the curves to a picture.

Run:  uv run python scripts/neural/06_train.py
Then: open plots/neural/06_training.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vad_from_scratch.neural.train import train

log = train(Path("data/scenes/train.npz"), Path("data/scenes/val.npz"), Path("models/tiny_vad.pt"))

epochs = [r["epoch"] for r in log]
fig, (ax_l, ax_f) = plt.subplots(1, 2, figsize=(12, 4))
ax_l.plot(epochs[1:], [r["train_loss"] for r in log[1:]], "o-", label="training scenes")
ax_l.plot(epochs, [r["val_loss"] for r in log], "o-", label="validation scenes")
ax_l.set_xlabel("pass")
ax_l.set_ylabel("cross-entropy loss")
ax_l.legend()
ax_f.plot(epochs, [r["val_f1"] for r in log], "o-", color="tab:green", label="validation scenes")
ax_f.plot(epochs, [r["long_f1"] for r in log], "o-", color="tab:purple", label="whole Day 13 takes")
ax_f.set_xlabel("pass")
ax_f.set_ylabel("F1 (threshold 0.5)")
ax_f.legend()
fig.tight_layout()
Path("plots/neural").mkdir(parents=True, exist_ok=True)
fig.savefig("plots/neural/06_training.png", dpi=100)
print("wrote plots/neural/06_training.png")
