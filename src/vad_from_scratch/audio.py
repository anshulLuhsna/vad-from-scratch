"""Load audio and cut it into frames."""

import subprocess

import numpy as np

SAMPLE_RATE = 16_000  # samples per second, what speech models expect
FRAME_MS = 20  # one VAD decision per 20 ms
FRAME_LEN = SAMPLE_RATE * FRAME_MS // 1000  # 16,000 * 20 / 1000 = 320 samples


def load_audio(path: str) -> np.ndarray:
    """Decode any audio file to 16 kHz mono, as float32 numbers between -1 and 1."""
    # ffmpeg does the decoding. We ask for raw 16-bit integers on stdout:
    #   -ac 1        one channel (mono)
    #   -ar 16000    resample to 16,000 samples per second
    #   -f s16le     raw signed 16-bit little-endian, no file header
    cmd = ["ffmpeg", "-v", "error", "-i", path,
           "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    # Every 2 bytes is one sample, an integer from -32,768 to 32,767.
    ints = np.frombuffer(raw, dtype=np.int16)
    # Divide by 32,768 so the loudest possible sample is 1.0.
    return ints.astype(np.float32) / 32768.0


def frame(samples: np.ndarray) -> np.ndarray:
    """Cut samples into back-to-back 20 ms frames: shape (n_frames, 320)."""
    n_frames = len(samples) // FRAME_LEN  # whole frames only
    # Drop the leftover samples at the end that don't fill a frame,
    # then fold the 1-D list into rows of 320.
    return samples[: n_frames * FRAME_LEN].reshape(n_frames, FRAME_LEN)
