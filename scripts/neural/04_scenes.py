"""Day 14, step 4: build a few training scenes and check them by eye and ear.

Builds 5 train scenes (30 s each) (fixed seed) and saves, for each one:
  - a picture: waveform, log-mel, and the 0/1 label strip underneath
  - plots/neural/04_scene_N.wav to listen to: the label strip should be "on"
    exactly while someone is speaking, and "off" in the gaps, even with music.

Training LibriSpeech speech comes from the decode-once store (audio_store.py):
32 dev-clean + 251 train-clean-100 speakers. Make it first with --store.

Run:  uv run python scripts/neural/04_scenes.py --store   (once: decode all training speech, ~12 GB)
      uv run python scripts/neural/04_scenes.py           (5 scenes to check)
      uv run python scripts/neural/04_scenes.py --build   (4,800 train scenes = 40 h, to data/scenes/;
                                                           validation is built only if missing,
                                                           so it stays the same set as before)
"""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vad_from_scratch.audio import SAMPLE_RATE
from vad_from_scratch.neural.logmel import log_mel
from vad_from_scratch.neural.scenes import SCENE_S, SceneMaker, build

if "--store" in sys.argv:
    from vad_from_scratch.neural.audio_store import build_store
    build_store()
    sys.exit()

if "--build" in sys.argv:
    # Different seeds for train and validation, so their scenes are different draws.
    for subset, n, seed in (("train", 4800, 1), ("val", 160, 2)):
        out = Path(f"data/scenes/{subset}.npz")
        if subset == "val" and out.exists():
            print(f"val: keeping {out} (the same validation set every model is picked on)")
            continue
        build(subset, n, seed, out)
        d = np.load(out)
        kinds = Counter(json.loads(i)["background"] for i in d["info"])
        print(f"{subset}: mel {d['mel'].shape}, labels {d['labels'].shape}, "
              f"{d['labels'].mean():.0%} of frames speech, {n * SCENE_S / 3600:.1f} h, "
              f"{out.stat().st_size / 1e6:.0f} MB; backgrounds {dict(kinds)}")
    sys.exit()

maker = SceneMaker("train", seed=0)
print(f"loaded {len(maker.recs['takes'])} takes, {len(maker.recs['libri'])} LibriSpeech clips, "
      f"{len(maker.background['noise'])} noise + {len(maker.background['music'])} music files")

Path("plots/neural").mkdir(parents=True, exist_ok=True)
fig, axes = plt.subplots(5, 1, figsize=(14, 13))
for k, ax in enumerate(axes):
    mix, labels, info = maker.make()
    print(f"scene {k}: {info}")
    mel = log_mel(mix)
    ax.pcolormesh(np.arange(mel.shape[0] + 1) * 0.01, np.arange(41), mel.T, cmap="magma",
                  vmin=np.percentile(mel, 5), vmax=mel.max())
    # Label strip just under the picture: white where the label says speech.
    ax.pcolormesh(np.arange(len(labels) + 1) * 0.02, [-4, -1], labels[None, :], cmap="gray", vmin=0, vmax=1)
    ax.set_ylim(-4, 40)
    ax.set_xlim(0, SCENE_S)
    ax.set_yticks([])
    ax.set_title(f"scene {k}: {info['background']}"
                 + (f" at {info['snr_db']} dB SNR" if info["snr_db"] is not None else "")
                 + f", speech level {info['level_db']} dB, {info['speech_share']:.0%} speech", fontsize=9)
    pcm = (mix * 32767).astype(np.int16)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1",
                    "-i", "-", f"plots/neural/04_scene_{k}.wav"], input=pcm.tobytes(), check=True)
axes[-1].set_xlabel("seconds  (strip under each scene: white = labelled speech)")
fig.tight_layout()
fig.savefig("plots/neural/04_scenes.png", dpi=100)
print("wrote plots/neural/04_scenes.png and plots/neural/04_scene_0..4.wav")
