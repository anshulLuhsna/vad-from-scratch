"""Silero VAD (v6.3, official ONNX file) as a plain function: audio in, P(speech) per 20 ms out.

Run the way it runs live: 512-sample chunks (32 ms at 16 kHz), each with the
last 64 samples of the previous chunk in front of it, and its memory ("state")
carried from chunk to chunk, never reset. That's what Silero's own OnnxWrapper
does.

Silero decides every 32 ms; our frames are 20 ms. Each 20 ms frame takes the
P(speech) of the 32 ms chunk its last sample falls in, so the frame's sound has
been heard. That chunk can run up to 12 ms past the frame's end: a tiny peek
ahead, never more than one chunk.

Model file: models/silero_vad.onnx, from
github.com/snakers4/silero-vad, tag v6.3, src/silero_vad/data/silero_vad.onnx (MIT).
"""

from pathlib import Path

import numpy as np
import onnxruntime as ort

from vad_from_scratch.audio import FRAME_LEN, SAMPLE_RATE

CHUNK = 512  # samples per Silero decision at 16 kHz (32 ms)
CONTEXT = 64  # samples of the previous chunk Silero gets in front of each chunk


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
