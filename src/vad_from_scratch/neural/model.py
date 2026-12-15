"""The neural VAD: log-mel in, P(speech) per 20 ms out. About 18,800 weights.

    log-mel (T x 40, one row per 10 ms)
    -> normalise each band with the training set's mean and spread
    -> conv 1: 3 rows wide (30 ms), 32 patterns, ReLU
    -> conv 2: 3 wide, 32 patterns, ReLU, step 2   (10 ms rows -> 20 ms frames)
    -> GRU: 48 numbers of memory, one update per 20 ms, forward only
    -> linear: 48 -> 1 number (a logit); sigmoid of it = P(speech)

Nothing looks ahead. Both convs are padded on the left only, so output frame k
uses log-mel rows up to 2k, and row 2k ends exactly where 20 ms frame k ends
(logmel.py). The GRU only runs forward in time. So it could run live.
"""

import numpy as np
import torch
from torch import nn

from vad_from_scratch.neural.logmel import N_MELS

CHANNELS = 32  # patterns each conv layer learns
HIDDEN = 48  # GRU memory size
KERNEL = 3  # conv width, in 10 ms rows


def band_stats(mel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and spread of each of the 40 bands over a whole training set (any shape ending in 40)."""
    flat = mel.reshape(-1, mel.shape[-1]).astype(np.float32)
    return flat.mean(0), flat.std(0)


class TinyVAD(nn.Module):
    def __init__(self, mean: np.ndarray, std: np.ndarray):
        super().__init__()
        # Saved with the model, never trained: the same numbers at test time.
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))
        self.conv1 = nn.Conv1d(N_MELS, CHANNELS, KERNEL)
        self.conv2 = nn.Conv1d(CHANNELS, CHANNELS, KERNEL, stride=2)
        self.gru = nn.GRU(CHANNELS, HIDDEN, batch_first=True)
        self.out = nn.Linear(HIDDEN, 1)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """mel: (batch, rows, 40) in dB. Returns logits (batch, frames), frames = (rows + 1) // 2."""
        x = (mel - self.mean) / self.std
        x = x.transpose(1, 2)  # conv1d wants (batch, bands, time)
        # Left padding only: each output sees the current row and the 2 before it.
        x = torch.relu(self.conv1(nn.functional.pad(x, (KERNEL - 1, 0))))
        x = torch.relu(self.conv2(nn.functional.pad(x, (KERNEL - 1, 0))))
        x, _ = self.gru(x.transpose(1, 2))  # back to (batch, time, channels)
        return self.out(x).squeeze(-1)

    def prob(self, mel: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(mel))
