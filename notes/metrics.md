# How the VAD is graded

Every VAD gives one decision per 20 ms frame (1 = speech, 0 = silence). The
answer key gives the right decision for each frame (Whisper word times, gaps
under 300 ms merged). `src/vad_from_scratch/score.py` compares the two.

## Frame counts

| | answer: speech | answer: silence |
|---|---|---|
| **VAD: speech** | true positive (tp) | false positive (fp) |
| **VAD: silence** | false negative (fn) | true negative |

- **precision** = tp / (tp + fp): when the VAD says speech, how often it's right.
- **recall** = tp / (tp + fn): of all the real speech, how much the VAD caught.
- **F1** = 2 · precision · recall / (precision + recall): high only when both are.

## Events per minute (both directions)

Frame counts say *how much* is wrong, not *how often* it goes wrong. So we also
count error events:

- **false alarm** = one unbroken stretch where the VAD says speech on real
  silence, lasting **more than 300 ms**. What the agent feels as a
  "phantom" turn.
- **miss** = one unbroken stretch where the VAD says silence on real speech,
  lasting **more than 300 ms**. A word or phrase the agent never hears.

Stretches of 300 ms or less are not counted: they're normal segment edges
(the hangover tail alone is 200 ms).

## What we got wrong first (Dec 14)

1. **The first false-alarm rule** counted a burst of "speech" only if it landed
   *entirely* inside silence. With white noise switched on, the fixed-threshold
   VAD said "speech" for the whole rest of the clip (about 70 s). That one giant
   burst touched real speech, so it scored **0 false alarms** while being wrong
   for most of a minute. Only precision showed it (0.963 → 0.785).
2. **It only counted one direction.** Wrong "speech" was counted; wrong
   "silence" (missed speech) wasn't counted as events at all, only through
   recall. Misses per minute now mirrors false alarms per minute.
3. **The new rule surfaced a real cost of hangover** that the old rule hid:
   on take 367, adding a 200 ms hangover bridged some short real pauses and went
   from 0.0 to 4.1 false alarms per minute (while F1 went 0.859 → 0.911).

## Known limit

Whisper starts some segments up to ~0.4 s early. That's longer than 300 ms, so
each early start counts as a **miss** the VAD didn't really make. Misses per
minute are inflated until the test takes are checked by hand.
