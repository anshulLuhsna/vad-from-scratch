"""Chunk 1: load a take and cut it into 20 ms frames.

Run:  uv run python scripts/01_load_and_frame.py PATH_TO_AUDIO
"""

import sys

from vad_from_scratch.audio import FRAME_LEN, SAMPLE_RATE, frame, load_audio

path = sys.argv[1]
samples = load_audio(path)
frames = frame(samples)

print(f"file:            {path}")
print(f"samples:         {len(samples):,}")
print(f"seconds:         {len(samples) / SAMPLE_RATE:.2f}")
print(f"frames shape:    {frames.shape}   ({FRAME_LEN} samples = 20 ms per frame)")
print(f"dropped at end:  {len(samples) - frames.size} samples")
print(f"first 5 samples: {samples[:5]}")
print(f"loudest sample:  {abs(samples).max():.3f}   (1.0 = full scale)")
