# vad-from-scratch

A voice activity detector (VAD) built step by step in NumPy, and measured frame by frame against a hand-checked answer key. It's the code behind Day 13 of the *Fundamentals of Voice AI* video series.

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

## Layout

- `src/vad_from_scratch/`: the library (audio loading and framing, features, labels, scorer, segments, the classic VAD, the noisy test clip)
- `scripts/`: one script per step, in the order the video builds them
- `notes/`: how scoring works, and the results
