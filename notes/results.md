# Day 13 results: a classic VAD built from scratch

Every number here is in `results.json`, made by `scripts/09_results.py`. The
take is Day 12 take 367 (raw, 102.06 s, 5,102 frames of 20 ms). The answer key
is hand-checked (`labels/take_367.json`). How each metric is defined is in
`notes/metrics.md`.

## 0. The take and the answer key

- 88% of the take is speech. A narration take has very few pauses.
- Median energy: speech −33.3 dB, pauses −77.2 dB. On a clean take there's
  about 44 dB between them.
- **Whisper's word times ran early.** Hand-checking moved most segment starts
  later (up to +540 ms) and 15 of 16 ends later (+140 to +500 ms). Before the
  fix, every onset latency read +300 ms; after it, +0 ms. The VAD wasn't late,
  the labels were.
- **Whisper invented "…watching. Thank you." over the silent tail (101.46 s).**
  It was trained on internet video subtitles that often end that way, and its
  decoder always predicts the likeliest text. A VAD in front of the ASR stops
  silence reaching it (faster-whisper's `vad_filter`, which runs Silero).
  Plot: `plots/03_labels.png`.

## 1. One fixed line (`scripts/04_fixed_threshold.py`)

| line | precision | recall | F1 | false alarms/min | misses/min |
|---|---|---|---|---|---|
| −75 dB | 0.946 | 0.959 | 0.952 | 1.8 | 2.4 |
| −65 dB | 0.998 | 0.866 | 0.927 | 0.0 | 5.3 |
| −50 dB | 1.000 | 0.711 | 0.831 | 0.0 | 12.3 |
| −35 dB | 1.000 | 0.535 | 0.697 | 0.0 | 17.6 |
| −25 dB | 1.000 | 0.046 | 0.088 | 0.0 | 37.6 |

- Raise the line and it never fires on silence, but it misses more and more of
  the speech. Lower it and it catches speech but starts firing on the room.
- On this clean take a low line (−75 dB) already does well, but only because
  it sits just above this room's noise (−77 dB). Move to another room, or add
  noise, and that line is wrong. You'd have to know the noise in advance.
- Even where precision is perfect, the output **flickers**: at −50 dB the VAD
  turns on and off 222 times in 102 s, against 16 real phrases. Energy dips
  between words and on consonants, and a frame-by-frame decision follows every
  dip. Plot: `plots/04_fixed_threshold.png`.

## 2. Fixing the flicker (`scripts/05_smoothing.py`)

| step | bursts | precision | recall | F1 | misses/min |
|---|---|---|---|---|---|
| fixed −50 dB | 222 | 1.000 | 0.711 | 0.831 | 12.3 |
| hysteresis −45 / −60 | 126 | 1.000 | 0.779 | 0.876 | 10.0 |
| + hangover 200 ms | 37 | 0.989 | 0.917 | 0.952 | 5.3 |
| + minimum duration 250 ms | 37 | 0.989 | 0.917 | 0.952 | 5.3 |
| answer key | 16 | | | | |

- **Hysteresis**: start above −45, stop only below −60, in between keep doing
  what you were doing. It's the first step with memory. 222 → 126 bursts.
- **Hangover**: keep saying speech for 200 ms after the energy drops. Dips
  between words are shorter than that, so they're bridged. 126 → 37 bursts,
  F1 0.876 → 0.952.
- **Minimum duration** changed nothing here: a clean take has no clicks or
  blips to remove. It matters once there's noise.
- Silero (v6.2.3, `get_speech_timestamps`) wraps its neural output in the same
  three fixes: `threshold` 0.5 with `neg_threshold` 0.35 (hysteresis),
  `min_silence_duration_ms` 100 (hangover), `min_speech_duration_ms` 250
  (minimum duration). Plot: `plots/05_smoothing.png`.

## 3. Hangover costs latency (`scripts/07_segments_latency.py`)

| hangover | onset | offset | merged phrases | F1 | false alarms/min | misses/min |
|---|---|---|---|---|---|---|
| 0 ms | +0 ms | −150 ms | 0 | 0.899 | 0.0 | 12.3 |
| 100 ms | +0 ms | −50 ms | 0 | 0.950 | 0.0 | 5.9 |
| 200 ms | +0 ms | +50 ms | 0 | 0.964 | 0.6 | 2.9 |
| 400 ms | +0 ms | +220 ms | 1 | 0.967 | 2.9 | 0.6 |
| 800 ms | +0 ms | +620 ms | 6 | 0.950 | 8.2 | 0.0 |

- **Onset** = how long after you start the VAD says speech. **Offset** = how
  long after you stop it says silence. Medians over the 16 phrases.
- With no hangover the VAD lets go 150 ms *before* your last word fades, so it
  clips word tails. Around 200 ms of hangover puts the offset near zero.
- After that, every extra 100 ms of hangover is 100 ms more before an agent
  can start replying, and the VAD starts merging separate phrases (6 of 16 at
  800 ms). F1 barely moves through all of this, which is why one accuracy
  number isn't enough.
- Onset of +0 ms means the VAD reacts in the same 20 ms frame on clean speech.
  A live stream adds one frame (20 ms), since a frame has to finish before it
  can be measured. Caveat: the corrected edges were found from energy and
  confirmed by ear, so on clean audio this flatters an energy VAD a little.

## 4. Noise, and the adaptive floor (`scripts/06_adaptive_floor.py`)

Test clip: each phrase of take 367 followed by 3 s of the same room's silence
(138.2 s, 65% speech, closer to what an agent hears), with white noise
switched on from 69.1 s. Both VADs use the same hangover and minimum duration.

| noise | VAD | precision | recall | F1 | false alarms/min | misses/min |
|---|---|---|---|---|---|---|
| none | fixed | 0.989 | 0.917 | 0.952 | 0.0 | 3.9 |
| none | adaptive | 0.990 | 0.926 | 0.957 | 0.0 | 3.0 |
| −50 dB | fixed | 0.801 | 0.955 | 0.871 | 3.0 | 2.2 |
| −50 dB | adaptive | 0.931 | 0.894 | 0.912 | 0.9 | 3.9 |
| −45 dB | fixed | 0.783 | 0.955 | 0.860 | 3.5 | 2.2 |
| −45 dB | adaptive | 0.911 | 0.676 | 0.776 | 0.9 | 9.6 |
| −40 dB | fixed | 0.783 | 0.955 | 0.860 | 3.5 | 2.2 |
| −40 dB | adaptive | 0.891 | 0.542 | 0.674 | 0.9 | 3.5 |

- **Adaptive noise floor**: track the background level, falling fast when a
  frame is quieter and rising very slowly otherwise. The two hysteresis lines
  sit at floor + 20 and floor + 10 dB, so they move with the noise.
- At −50 dB noise the fixed VAD says "speech" for the whole rest of the clip:
  the noise is above its −45 line. The adaptive floor climbs to the noise and
  the VAD finds separate phrases again (F1 0.871 → 0.912, false alarms
  3.0 → 0.9 per minute).
- Adapting takes time: the floor needs about 10 s to catch up with the noise,
  and the one false alarm left is that stretch. A faster floor catches up
  sooner, but it also rises during long phrases and starts missing speech.
- At −45 and −40 dB both fail, in opposite ways. Fixed calls everything speech.
  Adaptive sets its lines so high it misses up to half the speech (recall
  0.542). Your voice is only 10–15 dB above the noise there, and **loudness
  alone can't tell speech from noise.** That's where a model that looks at the
  shape of the sound (log-mel) comes in: Day 14.
  Plot: `plots/06_adaptive_floor.png`.

## What's in the repo

`src/vad_from_scratch/`: `audio.py` (load, frames), `features.py` (energy),
`labels.py` (answer key), `score.py` (metrics), `vad_classic.py` (fixed line,
hysteresis, noise floor, adaptive hysteresis, hangover, minimum duration),
`segments.py` (segments, latency), `testclip.py` (test clip, noise).
`scripts/01`–`09` run each step.
