"""The trained neural VAD as a plain function: audio in, P(speech) or 0/1 per 20 ms out.

Same frames as Day 13 (audio.py), so the same scorer grades it. No smoothing on
top (agreed Dec 15): the GRU already learned to hold through short pauses, so
the only knob is the threshold, and it's picked on validation, never on a test take.
"""

from pathlib import Path

import numpy as np
import torch

from vad_from_scratch.audio import FRAME_LEN
from vad_from_scratch.neural.logmel import N_MELS, log_mel
from vad_from_scratch.neural.model import SIZES, TinyVAD
from vad_from_scratch.neural.train import frame_f1


def load_model(path: str | Path = "models/tiny_vad.pt") -> TinyVAD:
    saved = torch.load(path, weights_only=True)
    channels, hidden = SIZES[saved.get("size", "small")]
    model = TinyVAD(np.zeros(N_MELS), np.ones(N_MELS), channels, hidden)  # mean/std get overwritten by the saved ones
    model.load_state_dict(saved["state"])
    model.eval()
    return model


def probabilities(model: TinyVAD, samples: np.ndarray) -> np.ndarray:
    """P(speech) for every 20 ms frame of a recording, one per audio.frame() row."""
    mel = torch.tensor(log_mel(samples))[None]  # (1, rows, 40)
    with torch.no_grad():
        p = model.prob(mel)[0].numpy()
    n = len(samples) // FRAME_LEN  # Day 13's frame count
    return np.pad(p, (0, max(0, n - len(p))), mode="edge")[:n]


def pick_threshold(model: TinyVAD, val_npz: str | Path = "data/scenes/val.npz") -> tuple[float, float]:
    """The threshold with the best frame F1 on the validation scenes, from 0.05 to 0.95."""
    val = np.load(val_npz)
    with torch.no_grad():
        p = np.concatenate([model.prob(torch.tensor(val["mel"][a:a + 100], dtype=torch.float32)).numpy()
                            for a in range(0, len(val["mel"]), 100)])
    grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    f1s = [frame_f1(p, val["labels"], th) for th in grid]
    best = int(np.argmax(f1s))
    return float(grid[best]), float(f1s[best])


def decisions_with_rules(prob: np.ndarray, n_samples: int, threshold: float) -> np.ndarray:
    """Our P(speech) per 20 ms through Silero's exact shipped rules (on line, off line
    0.15 lower, 100 ms wait, 30 ms pad): 0/1 per 20 ms frame. Same rules, different
    model, so a comparison with Silero is model against model."""
    from vad_from_scratch.labels import segments_to_frame_labels
    from vad_from_scratch.neural.vad_silero import shipped_rules
    segments = shipped_rules(prob, FRAME_LEN, n_samples, threshold)
    return segments_to_frame_labels(segments, n_samples // FRAME_LEN)


def pick_threshold_with_rules(model: TinyVAD, val_npz: str | Path = "data/scenes/val.npz") -> tuple[float, float]:
    """Like pick_threshold, but scoring each threshold with the shipped rules applied,
    scene by scene: the on line that works best with the rules, picked on validation."""
    val = np.load(val_npz)
    with torch.no_grad():
        p = np.concatenate([model.prob(torch.tensor(val["mel"][a:a + 100], dtype=torch.float32)).numpy()
                            for a in range(0, len(val["mel"]), 100)])
    labels = val["labels"]
    n_samples = labels.shape[1] * FRAME_LEN
    grid = np.round(np.arange(0.20, 0.96, 0.05), 2)  # the off line (on - 0.15) must stay above 0
    f1s = [frame_f1(np.stack([decisions_with_rules(q[:labels.shape[1]], n_samples, th) for q in p]),
                    labels, 0.5) for th in grid]
    best = int(np.argmax(f1s))
    return float(grid[best]), float(f1s[best])
