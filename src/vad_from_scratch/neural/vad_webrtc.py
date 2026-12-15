"""WebRTC VAD (Google's, from the WebRTC project, via webrtcvad-wheels) as a plain
function: audio in, 0/1 per 20 ms frame out.

It already decides every 20 ms on 16 kHz 16-bit audio, so its frames are ours
exactly. No smoothing on top: it ships without any. Its one setting is the mode
("aggressiveness", 0-3): higher = stricter about calling a frame speech. The mode
is picked on the validation scenes (agreed Dec 15), the same rule as our neural
VAD's threshold.
"""

import numpy as np
import webrtcvad

from vad_from_scratch.audio import FRAME_LEN, SAMPLE_RATE

MODES = (0, 1, 2, 3)


def decisions(samples: np.ndarray, mode: int) -> np.ndarray:
    """0/1 for every 20 ms frame, one per audio.frame() row."""
    vad = webrtcvad.Vad(mode)
    n = len(samples) // FRAME_LEN
    pcm = (np.clip(samples[:n * FRAME_LEN], -1, 1) * 32767).astype("<i2").tobytes()
    step = FRAME_LEN * 2  # bytes per frame
    return np.array([vad.is_speech(pcm[k * step:(k + 1) * step], SAMPLE_RATE) for k in range(n)], dtype=np.int8)
