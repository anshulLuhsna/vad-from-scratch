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

CHANNELS = 32  # patterns each conv layer learns (default: the 19k model)
HIDDEN = 48  # GRU memory size (default: the 19k model)
SIZES = {"small": (32, 48), "big": (64, 128)}  # (channels, hidden): ~18.8k and ~94.7k weights
KERNEL = 3  # conv width, in 10 ms rows


def band_stats(mel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and spread of each of the 40 bands over a whole training set (any shape ending in 40)."""
    flat = mel.reshape(-1, mel.shape[-1]).astype(np.float32)
    return flat.mean(0), flat.std(0)


class TinyVAD(nn.Module):
    def __init__(self, mean: np.ndarray, std: np.ndarray, channels: int = CHANNELS, hidden: int = HIDDEN):
        super().__init__()
        self.channels, self.hidden = channels, hidden
        # Saved with the model, never trained: the same numbers at test time.
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))
        self.conv1 = nn.Conv1d(N_MELS, channels, KERNEL)
        self.conv2 = nn.Conv1d(channels, channels, KERNEL, stride=2)
        self.gru = nn.GRU(channels, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, mel: torch.Tensor, state=None):
        """mel: (batch, rows, 40) in dB. Returns (logits (batch, frames), state).

        frames = (rows + 1) // 2. state is everything the model remembers at the
        end of this chunk, so the next chunk can carry on as if it were one long
        recording: the last 2 input rows (conv 1 looks back 2), the last 2 conv 1
        outputs (conv 2 looks back 2), and the GRU's memory. None = a fresh start
        (zeros, the same as left padding). To chain chunks, give each an even
        number of rows, so conv 2's step of 2 stays lined up across the joins.
        """
        x = ((mel - self.mean) / self.std).transpose(1, 2)  # conv1d wants (batch, bands, time)
        if state is None:
            ctx1 = x.new_zeros(x.shape[0], x.shape[1], KERNEL - 1)
            ctx2 = x.new_zeros(x.shape[0], self.channels, KERNEL - 1)
            memory = None
        else:
            ctx1, ctx2, memory = state
        x = torch.cat([ctx1, x], dim=2)  # the 2 rows before this chunk, then this chunk
        y = torch.cat([ctx2, torch.relu(self.conv1(x))], dim=2)
        z = torch.relu(self.conv2(y))
        h, memory = self.gru(z.transpose(1, 2), memory)  # back to (batch, time, channels)
        state = (x[:, :, -(KERNEL - 1):], y[:, :, -(KERNEL - 1):], memory)
        return self.out(h).squeeze(-1), state

    def prob(self, mel: torch.Tensor) -> torch.Tensor:
        """P(speech) per 20 ms for whole recordings, starting fresh."""
        return torch.sigmoid(self.forward(mel)[0])
