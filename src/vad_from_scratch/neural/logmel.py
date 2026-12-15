"""Log-mel features: what the neural VAD looks at. 40 numbers per 10 ms.

Same recipe as Whisper's front end (Day 6), with three changes for a live VAD:
  - 40 bands instead of 80/128: "speech or not" needs less detail than "which word".
  - No centring: each frame only uses audio that has already arrived.
  - Plain dB (10 * log10), no Whisper clamp or scaling. Normalising happens later,
    with the training set's mean and spread, never the clip's own.
"""

import numpy as np

from vad_from_scratch.audio import SAMPLE_RATE

N_FFT = 400  # 25 ms window: 400 samples at 16 kHz
HOP = 160  # 10 ms step: a new column every 160 samples
N_MELS = 40  # frequency bands per column
LEAD = 80  # 5 ms of zeros in front, so 10 ms frame 2k ends exactly where 20 ms frame k ends
EPS = 1e-10  # floor so log10 never sees an exact 0


def mel_filters(n_mels: int = N_MELS) -> np.ndarray:
    """Triangle filters on the Slaney mel scale (the Day 6 demo's): shape (n_mels, 201)."""
    f_sp, min_log_hz = 200 / 3, 1000.0  # linear below 1 kHz, logarithmic above
    min_log_mel, logstep = min_log_hz / f_sp, np.log(6.4) / 27

    def to_mel(f):
        return np.where(f < min_log_hz, f / f_sp, min_log_mel + np.log(np.maximum(f, 1e-9) / min_log_hz) / logstep)

    def to_hz(m):
        return np.where(m < min_log_mel, m * f_sp, min_log_hz * np.exp(logstep * (m - min_log_mel)))

    freqs = np.arange(N_FFT // 2 + 1) * SAMPLE_RATE / N_FFT  # 201 FFT bins, 40 Hz apart
    edges = to_hz(np.linspace(0, to_mel(SAMPLE_RATE / 2), n_mels + 2))  # evenly spaced in mel
    lower = (freqs - edges[:-2, None]) / np.diff(edges)[:-1, None]  # rising side of each triangle
    upper = (edges[2:, None] - freqs) / np.diff(edges)[1:, None]  # falling side
    return np.maximum(0, np.minimum(lower, upper)) * (2 / (edges[2:] - edges[:-2]))[:, None]


FILTERS = mel_filters()


def log_mel(samples: np.ndarray) -> np.ndarray:
    """16 kHz samples -> log-mel in dB, shape (n_frames, 40), one row per 10 ms.

    Row i covers samples [160*i - 80, 160*i + 320), so it ends at 10*i + 20 ms.
    Row 2k ends at 20*k + 20 ms: exactly where 20 ms frame k ends. So the VAD's decision
    for frame k may use rows 0..2k and never hears audio from after the frame.
    """
    y = np.concatenate([np.zeros(LEAD, np.float32), samples])
    n = 1 + (len(y) - N_FFT) // HOP
    window = np.hanning(N_FFT + 1)[:-1]  # periodic Hann, as in Day 5/6
    # Every frame as a row: index matrix (n, 400), then window each row.
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    power = np.abs(np.fft.rfft(y[idx] * window, axis=1)) ** 2  # (n, 201)
    return 10 * np.log10(power @ FILTERS.T + EPS).astype(np.float32)  # (n, 40)
