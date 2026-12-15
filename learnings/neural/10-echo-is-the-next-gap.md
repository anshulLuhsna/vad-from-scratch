# Echo is the next gap (and it's a data gap again)

**Test.** Clean speech played through five real rooms (OpenSLR 28): echo times
0.20 / 0.45 / 0.61 / 0.88 / 5.4 s, alone and with office noise at 10 and 5 dB.
The answer key doesn't count the echo tail as speech.

**Numbers: 40 new voices, no noise, F1.**

| room (echo time) | ours + rules (small) | Silero | WebRTC | classic |
|---|---|---|---|---|
| dry | 0.973 | 0.974 | 0.958 | 0.951 |
| small (0.20 s) | 0.969 | 0.973 | 0.957 | 0.957 |
| medium (0.45 s) | 0.962 | 0.972 | 0.956 | 0.949 |
| large (0.61 s) | 0.954 | 0.971 | 0.954 | 0.944 |
| lecture hall (0.88 s) | 0.957 | 0.968 | 0.954 | 0.940 |
| stone hall (5.4 s) | 0.882 | 0.869 | 0.932* | 0.346 |

*WebRTC "wins" the stone hall by calling nearly everything speech: 11 false alarms per minute.

- **The gap to Silero grows with echo:** 0.1 points dry, 1.7 points in the large room.
  Silero also lets go sooner in echo (+70 ms vs our +100 ms after the person stops).
- **On the narrator's takes it's the other way:** ours + rules beats Silero in every
  normal room (e.g. large room + office noise 5 dB: 0.949 vs 0.939).
- **The stone hall + noise breaks Silero:** 0.711 at 5 dB (new voices) vs ours 0.870-0.892.
- **The classic VAD hangs on through the echo:** let-go time goes from +160 ms dry to +240 ms,
  and false alarms reach 4.6 per minute. It hears loudness, and echo is loudness.

**Why.** Our training scenes had no echo at all: every clip was close-mic'd. Like
the kitchen clatter (lesson 5), the model only knows what it has seen.

**Lesson / fix for the open-source VAD.** Add room echo to training: play training
speech through *simulated* rooms (OpenSLR 28 has 60,000 simulated ones), and keep the
real rooms here for testing only, so the test stays fair.
