"""Silero VAD (v6.3, official ONNX file) as a plain function: audio in, P(speech) per 20 ms out.

Run the way it runs live: 512-sample chunks (32 ms at 16 kHz), each with the
last 64 samples of the previous chunk in front of it, and its memory ("state")
carried from chunk to chunk, never reset. That's what Silero's own OnnxWrapper
does.

Silero decides every 32 ms; our frames are 20 ms. Each 20 ms frame takes the
P(speech) of the 32 ms chunk its last sample falls in, so the frame's sound has
been heard. That chunk can run up to 12 ms past the frame's end: a tiny peek
ahead, never more than one chunk.

"As shipped" (agreed Dec 15): on/off decisions use Silero's own live rules,
copied from its VADIterator (utils_vad.py, v6.3), with its defaults:
  - switch on when P >= 0.5; switch off only when P < 0.35
  - wait 100 ms of silence before ending a segment
  - pad each segment by 30 ms: the start is moved 30 ms (+ one chunk) back,
    never into the previous segment; the end is moved 30 ms later
VADIterator is the streaming version. The offline get_speech_timestamps also
drops segments under 250 ms, which needs to know the future, so it isn't used.

Model file: models/silero_vad.onnx, from
github.com/snakers4/silero-vad, tag v6.3, src/silero_vad/data/silero_vad.onnx (MIT).
"""

from pathlib import Path

import numpy as np
import onnxruntime as ort

from vad_from_scratch.audio import FRAME_LEN, SAMPLE_RATE
from vad_from_scratch.labels import segments_to_frame_labels

CHUNK = 512  # samples per Silero decision at 16 kHz (32 ms)
CONTEXT = 64  # samples of the previous chunk Silero gets in front of each chunk
THRESHOLD = 0.5  # Silero's defaults, as shipped
MIN_SILENCE = 100 * SAMPLE_RATE // 1000  # samples
PAD = 30 * SAMPLE_RATE // 1000  # samples


def load_model(path: str | Path = "models/silero_vad.onnx") -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = opts.intra_op_num_threads = 1  # as Silero's own wrapper sets it
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def chunk_probabilities(session: ort.InferenceSession, samples: np.ndarray) -> np.ndarray:
    """P(speech) per 32 ms chunk, one long run with the memory carried forward."""
    n = -(-len(samples) // CHUNK)  # chunks, the last one padded with silence
    x = np.zeros(n * CHUNK, dtype=np.float32)
    x[:len(samples)] = samples
    state = np.zeros((2, 1, 128), dtype=np.float32)
    context = np.zeros((1, CONTEXT), dtype=np.float32)
    sr = np.array(SAMPLE_RATE, dtype=np.int64)
    out = np.empty(n, dtype=np.float32)
    for j in range(n):
        inp = np.concatenate([context, x[None, j * CHUNK:(j + 1) * CHUNK]], axis=1)
        p, state = session.run(None, {"input": inp, "state": state, "sr": sr})
        out[j] = p[0, 0]
        context = inp[:, -CONTEXT:]
    return out


def probabilities(session: ort.InferenceSession, samples: np.ndarray) -> np.ndarray:
    """P(speech) for every 20 ms frame, one per audio.frame() row."""
    chunks = chunk_probabilities(session, samples)
    n = len(samples) // FRAME_LEN
    last_sample = (np.arange(n) + 1) * FRAME_LEN - 1
    return chunks[last_sample // CHUNK]


def shipped_rules(probs: np.ndarray, step: int, n_samples: int, threshold: float = THRESHOLD,
                  ) -> list[tuple[float, float]]:
    """Silero's VADIterator rules on any VAD's probabilities, one per `step` samples:
    (start_s, end_s) segments. Silero itself: step = CHUNK (32 ms), threshold 0.5.
    The off line is always 0.15 below the on line, as in Silero."""
    off = threshold - 0.15
    segments, triggered, temp_end, last_end, start = [], False, 0, 0, 0
    for j, p in enumerate(probs):
        current = (j + 1) * step  # samples heard so far, as VADIterator counts
        if p >= threshold and temp_end:
            temp_end = 0
        if p >= threshold and not triggered:
            triggered = True
            start = max(last_end, current - PAD - step)
            continue
        if p < off and triggered:
            if not temp_end:
                temp_end = current
            if current - temp_end >= MIN_SILENCE:
                end = temp_end + PAD - step
                segments.append((start, end))
                triggered, temp_end, last_end = False, 0, end
    if triggered:  # still talking when the audio ends
        segments.append((start, n_samples))
    return [(a / SAMPLE_RATE, b / SAMPLE_RATE) for a, b in segments]


def as_shipped(chunks: np.ndarray, n_samples: int) -> list[tuple[float, float]]:
    """Silero's VADIterator rules on its own chunk probabilities: (start_s, end_s) segments."""
    return shipped_rules(chunks, CHUNK, n_samples)


def decisions(session: ort.InferenceSession, samples: np.ndarray) -> np.ndarray:
    """Silero as shipped: 0/1 for every 20 ms frame."""
    segments = as_shipped(chunk_probabilities(session, samples), len(samples))
    return segments_to_frame_labels(segments, len(samples) // FRAME_LEN)
