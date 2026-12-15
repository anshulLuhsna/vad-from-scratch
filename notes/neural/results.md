# Day 14 results: a neural VAD trained on a laptop vs Silero, WebRTC and Day 13

Chart: `plots/neural/12_summary.png` (made by `scripts/neural/12_summary.py`).
Lessons behind each result: `learnings/neural/`.

## The four VADs

| | what it is | size |
|---|---|---|
| classic | Day 13: energy, adaptive floor, smoothing | a few lines of code |
| WebRTC | Google's GMM VAD (webrtcvad-wheels), mode 1, picked on validation | tiny |
| Silero v6.3 | the standard open neural VAD, official ONNX, its own shipped rules | 2.2 MB |
| **ours** | log-mel → 2 small convs → GRU → speech probability every 20 ms, run through Silero's exact shipped rules; on line 0.70, picked on validation | **75 KB** (18,833 weights) |

Ours was trained in about 10 minutes on a laptop CPU, on 40 h of 30 s scenes:
283 LibriSpeech speakers plus the narrator's takes, over clean / white / MUSAN
noise / MUSAN music backgrounds. Nothing below was in training, and no VAD was
re-tuned on any test.

## Results (F1; higher is better)

| test | classic | WebRTC | Silero | **ours** |
|---|---|---|---|---|
| clean, 40 new voices (83 min) | 0.951 | 0.958 | 0.974 | **0.973** |
| clean, his voice (19 min) | 0.953 | 0.950 | 0.938 | **0.952** |
| real noise 10 dB, new voices (avg of 5 places) | 0.644 | 0.953 | 0.972 | 0.967 |
| real noise 0 dB, new voices | 0.143 | 0.941 | 0.963 | 0.953 |
| real noise 0 dB, his voice | 0.144 | 0.918 | 0.931 | **0.935** |
| white noise 0 dB, new voices | 0.000 | 0.927 | 0.955 | **0.960** |
| large room echo (0.6 s), new voices | 0.944 | 0.954 | **0.971** | 0.954 |
| large room echo, his voice | 0.948 | 0.952 | 0.943 | 0.944 |
| his room, 3 m away (real) | 0.852 | 0.918 | 0.968 | 0.966 |
| his room, whispered (real) | 0.465 | **0.879** | 0.817 | 0.398 |

No one talking, share of the time called speech (lower is better):

| | classic | WebRTC | Silero | **ours** |
|---|---|---|---|---|
| instrumental music from a speaker | 12% | 98% | **0%** | 42% |
| room noise | 7% | 16% | **0%** | **0%** |

Real noise = DEMAND (kitchen, office, cafeteria, street, car). New voices =
LibriSpeech test-clean, 40 speakers × 2 min. Echo = real measured rooms
(OpenSLR 28). "His room" = his own recordings, Dec 15.

## What it says

1. **Ties Silero on clean speech at 1/29th the size:** 0.973 vs 0.974.
2. **In noise it's within a point of Silero, and ahead on some:** ahead in white
   noise and on his voice; Silero leads by about 1 point in loud real noise on new voices.
   Ours raises fewer false alarms in most real noise (at 0 dB on new voices:
   office 0.02 vs 0.54 per minute, car 0.00 vs 1.21).
3. **The classic VAD collapses in noise** (0.14 at 0 dB): loudness alone can't
   tell a voice from a kitchen.
4. **Three clear losses, all from training data, not from model size:**
   - loud music on its own: called speech 42% of the time (Silero 0%)
   - whispers: catches about a quarter (Silero about 70%)
   - echoey rooms on new voices: 1.7 points behind Silero in the large room
   Training had no loud music alone, no whispers and no room echo.
5. **Five times the weights didn't help** (95k vs 19k: same answers on 85% of the
   frames where the small one is wrong). The limit was what the data taught.
6. **About two-thirds of the gap to Silero was its post-processing rules,** not
   its model. Giving ours the same rules closed it.

## How the numbers were kept fair

- Thresholds and WebRTC's mode were picked on validation scenes, never on a test.
- Silero runs exactly as shipped (VADIterator rules: on 0.5, off 0.35, 100 ms
  hold, 30 ms pad).
- Every VAD sees the same audio, with the same noise windows (fixed seed).
- Scoring is Day 13's: frame F1, false alarms per minute (wrong-speech runs over
  300 ms), and onset and offset timing.

## Caveats

- His takes' answer key comes from Whisper plus an energy edge fix; take 367 was
  hand-checked, and its key counts 14 real pauses over 300 ms as speech.
- The whisper and 3 m keys come from band energy, gated by Whisper's words and
  checked by eye. The last whispered sentence (90-93 s) is barely above the room
  hum and is counted as silence.
- One run per condition. Differences under about 0.5 points are within noise.

## Next: the open-source VAD

Same model, better data: Indian phone audio (8 kHz plus codecs), Indian noise,
Indic speech (Vaani and IndicVoices, CC-BY), loud music and TV alone, whispers,
simulated room echo for training (with real rooms kept for testing), and a
hand-checked test set. Gram Vaani (phone calls) is for testing unless they
give permission.
