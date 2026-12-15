"""Training: show the model the scenes, score its guesses, nudge the weights. Repeat.

One step: 32 scenes (12,800 frame decisions) -> guesses -> cross-entropy against
the labels -> backprop -> AdamW nudges every weight. One pass ("epoch") = every
training scene once, in a new shuffled order. After each pass the validation
scenes are scored, and the best pass's weights are kept.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from vad_from_scratch.neural.model import TinyVAD, band_stats
from vad_from_scratch.neural.scenes import progress

BATCH = 32  # scenes per step
EPOCHS = 15  # passes over the training scenes
LR = 1e-3  # learning rate: how big each nudge is
WEIGHT_DECAY = 0.01  # AdamW pulls every weight slightly towards 0 each step
CLIP = 1.0  # cap on the gradient's size, so one odd batch can't throw training off
SEED = 0


def frame_f1(prob: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> float:
    """F1 over all frames: how well "P > threshold" matches the labels."""
    pred = prob > threshold
    tp = np.sum(pred & (labels == 1))
    return 2 * tp / max(1, pred.sum() + (labels == 1).sum())


def evaluate(model: TinyVAD, mel: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Average loss and frame F1 on a whole set, without changing any weights."""
    loss_fn = nn.BCEWithLogitsLoss(reduction="sum")
    total, probs = 0.0, []
    model.eval()
    with torch.no_grad():
        for a in range(0, len(mel), 100):
            x = torch.tensor(mel[a:a + 100], dtype=torch.float32)
            y = torch.tensor(labels[a:a + 100], dtype=torch.float32)
            logits = model(x)
            total += loss_fn(logits, y).item()
            probs.append(torch.sigmoid(logits).numpy())
    model.train()
    return total / labels.size, float(frame_f1(np.concatenate(probs), labels))


def train(train_npz: Path, val_npz: Path, out: Path) -> list[dict]:
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    tr, va = np.load(train_npz), np.load(val_npz)
    mel, labels = tr["mel"], tr["labels"]
    val_mel, val_labels = va["mel"], va["labels"]

    model = TinyVAD(*band_stats(mel))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.BCEWithLogitsLoss()  # sigmoid + cross-entropy in one, safer with big logits

    val_loss, val_f1 = evaluate(model, val_mel, val_labels)
    log = [{"epoch": 0, "train_loss": None, "val_loss": val_loss, "val_f1": val_f1}]
    print(f"before training: val loss {val_loss:.3f}, val F1 {val_f1:.3f}")
    best = -1.0
    out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, EPOCHS + 1):
        order = rng.permutation(len(mel))
        steps = range(0, len(order), BATCH)
        running, start = 0.0, time.time()
        for k, a in enumerate(steps):
            idx = np.sort(order[a:a + BATCH])  # sorted reads from the array are faster
            x = torch.tensor(mel[idx], dtype=torch.float32)
            y = torch.tensor(labels[idx], dtype=torch.float32)
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()
            running += loss.item()
            progress(f"pass {epoch:2d}/{EPOCHS}", k + 1, len(steps), start)
        val_loss, val_f1 = evaluate(model, val_mel, val_labels)
        row = {"epoch": epoch, "train_loss": running / len(steps), "val_loss": val_loss, "val_f1": val_f1,
               "seconds": round(time.time() - start, 1)}
        log.append(row)
        kept = val_f1 > best
        if kept:
            best = val_f1
            torch.save({"state": model.state_dict(), "epoch": epoch, "val_f1": float(val_f1)}, out)
        print(f"pass {epoch:2d}: train loss {row['train_loss']:.3f} | val loss {val_loss:.3f} | "
              f"val F1 {val_f1:.3f}{'  <- best so far, saved' if kept else ''}")
        out.with_suffix(".log.json").write_text(json.dumps(log, indent=1))
    return log
