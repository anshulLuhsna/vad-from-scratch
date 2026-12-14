# vad-from-scratch

A voice activity detector (VAD) built step by step in NumPy, and measured frame by frame against a hand-checked answer key. It's the code behind two videos in the *Fundamentals of Voice AI* series:

- **Day 13: a classic VAD** from signal processing. The code exactly as the video showed it is tagged `day-13-classic`.
- **Day 14: a small neural VAD** (log-mel features into a conv + GRU network, in PyTorch), compared with the classic VAD, Silero VAD and WebRTC VAD. It's in progress, under `neural/` folders.

Both use the same 20 ms frames, the same answer key and the same scorer, so their numbers can be compared directly.

## Day 13: the classic VAD

The classic VAD goes:

1. Cut the audio into 20 ms frames (16 kHz, 320 samples each).
2. Short-time energy per frame, in dBFS.
3. One fixed threshold.
4. Hysteresis (start line, stop line), hangover and a minimum speech duration.
5. An adaptive noise floor, with the two lines riding on it.
6. Segments, onset and offset latency.

Every step is scored the same way: precision, recall, F1, false alarms per minute and misses per minute. `notes/metrics.md` explains how each one is counted. `notes/results.md` and `results.json` hold the numbers from one 102 s recording.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync
uv run python scripts/01_load_and_frame.py PATH_TO_AUDIO
```

Scripts 03–09 also need word timestamps for the recording, as a JSON file shaped like this:

```json
{"take_367.wav": {"words": [[0.18, 0.42, " Okay"], [0.42, 0.66, " so"]]}}
```

then:

```bash
uv run python scripts/05_smoothing.py PATH_TO_AUDIO WORDS_JSON take_367.wav
```

Plots are written to `plots/`. Each script's docstring lists its arguments.

## What's not in the repo

The audio isn't included, so bring your own recording. `labels/take_367.json` is the hand-checked answer key for the take the numbers in `results.json` came from.

## Day 14: the neural VAD

In progress. Training uses [LibriSpeech](https://openslr.org/12) dev-clean (download it to `data/librispeech/`) with Montreal Forced Aligner word timings from [Zenodo record 2619474](https://zenodo.org/records/2619474) (CC-BY-4.0, by Loren Lugosch), copied to `data/librispeech/alignments/`. `data/` is not in git.

```bash
uv run python scripts/neural/01_check_alignments.py
```

## Layout

- `src/vad_from_scratch/`: shared by both days: audio loading and framing (`audio.py`), labels (`labels.py`), the scorer (`score.py`), segments and latency (`segments.py`)
  - Day 13 only: `features.py` (energy), `vad_classic.py`, `testclip.py`
  - `neural/`: Day 14 only
- `scripts/01`–`09`: Day 13, one script per step, in the order the video builds them
- `scripts/neural/`: Day 14, numbered from 01
- `notes/`: Day 13's scoring notes and results; `notes/neural/` will hold Day 14's
