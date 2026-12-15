"""Training: show the model the scenes, score its guesses, nudge the weights. Repeat.

One step: 32 scenes -> guesses -> cross-entropy against the labels -> backprop ->
AdamW nudges every weight.

Stateful training (fix for drift, Dec 15): the first model only ever saw its
memory 0-8 s old, so on a 102 s take its memory drifted into states it had never
seen and it missed more and more speech. Now each pass lines the scenes up into
32 streams of 50 scenes (25 minutes each), and every step feeds the NEXT scene
of each stream, starting from the memory the previous scene left. The memory is
never wiped inside a stream, so the model learns to work however long it has
been running. The learning signal (backprop) stops at each scene's start: that
keeps steps cheap, and the memory still carries over.

After each pass two checks:
  - the validation scenes, each from a fresh start (as before)
  - the whole Day 13 takes, each run straight through: catches drift
The pass with the best average of the two F1s is kept.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from vad_from_scratch.audio import FRAME_LEN, load_audio
from vad_from_scratch.labels import segments_to_frame_labels
from vad_from_scratch.neural.logmel import log_mel
from vad_from_scratch.neural.model import SIZES, TinyVAD, band_stats
from vad_from_scratch.neural.scenes import progress
from vad_from_scratch.neural.split import DATA, TAKE_DAYS

STREAMS = 32  # scenes per step = streams side by side
EPOCHS = 15  # passes over the training scenes
LR = 1e-3  # learning rate: how big each nudge is
WEIGHT_DECAY = 0.01  # AdamW pulls every weight slightly towards 0 each step
CLIP = 1.0  # cap on the gradient's size, so one odd batch can't throw training off
SEED = 0


def frame_f1(prob: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> float:
    """F1 over all frames: how well "P > threshold" matches the labels."""
    pred = prob > threshold
    tp = np.sum(pred & (labels == 1))
    return float(2 * tp / max(1, pred.sum() + (labels == 1).sum()))


def even_rows(mel: np.ndarray) -> np.ndarray:
    """Scenes have 2,999 log-mel rows (the 3,000th would need sound after the scene).
    Chained scenes need an even count so conv 2's step of 2 lines up across joins:
    repeat the last row once."""
    return np.concatenate([mel, mel[:, -1:]], axis=1) if mel.shape[1] % 2 else mel


def evaluate(model: TinyVAD, mel: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Average loss and frame F1 on the validation scenes, each from a fresh start."""
    loss_fn = nn.BCEWithLogitsLoss(reduction="sum")
    total, probs = 0.0, []
    model.eval()
    with torch.no_grad():
        for a in range(0, len(mel), 50):
            logits, _ = model(torch.tensor(mel[a:a + 50], dtype=torch.float32))
            total += loss_fn(logits, torch.tensor(labels[a:a + 50], dtype=torch.float32)).item()
            probs.append(torch.sigmoid(logits).numpy())
    model.train()
    return total / labels.size, frame_f1(np.concatenate(probs), labels)


def long_takes(subset: str = "val") -> list[tuple[np.ndarray, np.ndarray]]:
    """Every whole take of a subset's days as (log-mel, labels), for the drift check."""
    out = []
    for day in TAKE_DAYS[subset]:
        folder = DATA / "takes" / f"day-{day:02d}"
        for num, segments in json.loads((folder / "segments.json").read_text()).items():
            samples = load_audio(str(folder / f"{num}.m4a"))
            out.append((log_mel(samples), segments_to_frame_labels(segments, len(samples) // FRAME_LEN)))
    return out


def evaluate_long(model: TinyVAD, takes) -> float:
    """Frame F1 over whole takes, each run straight through from a fresh start."""
    probs, labels = [], []
    model.eval()
    with torch.no_grad():
        for mel, lab in takes:
            p = model.prob(torch.tensor(mel)[None])[0].numpy()
            n = min(len(p), len(lab))
            probs.append(p[:n])
            labels.append(lab[:n])
    model.train()
    return frame_f1(np.concatenate(probs), np.concatenate(labels))


def train(train_npz: Path, val_npz: Path, out: Path, size: str = "small") -> list[dict]:
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    tr, va = np.load(train_npz), np.load(val_npz)
    mel, labels = tr["mel"], tr["labels"]
    val_mel, val_labels = va["mel"], va["labels"]
    print("loading the whole Day 13 takes for the drift check ...", flush=True)
    takes = long_takes("val")

    channels, hidden = SIZES[size]
    model = TinyVAD(*band_stats(mel), channels, hidden)
    print(f"model '{size}': {sum(p.numel() for p in model.parameters()):,} weights", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.BCEWithLogitsLoss()  # sigmoid + cross-entropy in one, safer with big logits

    val_loss, val_f1 = evaluate(model, val_mel, val_labels)
    long_f1 = evaluate_long(model, takes)
    log = [{"epoch": 0, "train_loss": None, "val_loss": val_loss, "val_f1": val_f1, "long_f1": long_f1}]
    print(f"before training: val loss {val_loss:.3f}, val F1 {val_f1:.3f}, whole-take F1 {long_f1:.3f}")
    best = -1.0
    out.parent.mkdir(parents=True, exist_ok=True)
    per_stream = len(mel) // STREAMS
    for epoch in range(1, EPOCHS + 1):
        # A new shuffle each pass, cut into 32 streams of 50 scenes.
        streams = rng.permutation(len(mel))[: STREAMS * per_stream].reshape(STREAMS, per_stream)
        state, running, start = None, 0.0, time.time()
        for k in range(per_stream):
            idx = streams[:, k]  # the k-th scene of every stream
            x = torch.tensor(even_rows(mel[idx]), dtype=torch.float32)
            y = torch.tensor(labels[idx], dtype=torch.float32)
            logits, state = model(x, state)
            loss = loss_fn(logits, y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()
            # Keep the memory's values for the next scene, but cut the learning
            # signal here, so backprop never runs back into earlier scenes.
            state = tuple(s.detach() for s in state)
            running += loss.item()
            progress(f"pass {epoch:2d}/{EPOCHS}", k + 1, per_stream, start)
        val_loss, val_f1 = evaluate(model, val_mel, val_labels)
        long_f1 = evaluate_long(model, takes)
        row = {"epoch": epoch, "train_loss": running / per_stream, "val_loss": val_loss, "val_f1": val_f1,
               "long_f1": long_f1, "seconds": round(time.time() - start, 1)}
        log.append(row)
        score = (val_f1 + long_f1) / 2
        kept = score > best
        if kept:
            best = score
            torch.save({"state": model.state_dict(), "size": size, "epoch": epoch, "val_f1": val_f1, "long_f1": long_f1}, out)
        print(f"pass {epoch:2d}: train loss {row['train_loss']:.3f} | val loss {val_loss:.3f} | "
              f"val F1 {val_f1:.3f} | whole-take F1 {long_f1:.3f}{'  <- best so far, saved' if kept else ''}")
        out.with_suffix(".log.json").write_text(json.dumps(log, indent=1))
    return log
