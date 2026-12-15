# Compare models, not post-processing

**What happened.** On new voices Silero led on recall (0.977 vs our 0.951) and
onset (+20 ms vs our +50 ms). But Silero "as shipped" isn't just its model: its
streaming rules add a 30 ms pre-roll before each start and hold on for 100 ms
through dips (on at 0.5, off below 0.35). Ours was a bare threshold.

**Fix.** Run our model through Silero's exact rules (`vad_silero.shipped_rules`),
with the on line picked on validation with the rules on (0.70 for both sizes;
validation F1 0.957 -> 0.963). Keep the bare-threshold rows too.

**Result (40 new voices, real-noise average F1, clean / 20 / 10 / 5 / 0 dB).**
- ours, bare threshold (small): 0.965 / 0.963 / 0.959 / 0.955 / 0.949
- ours + Silero's rules (small): 0.973 / 0.971 / 0.967 / 0.962 / 0.953
- ours + Silero's rules (big):   0.972 / 0.972 / 0.968 / 0.965 / 0.959
- Silero as shipped:             0.974 / 0.974 / 0.972 / 0.968 / 0.963

With the same rules, a 75 KB model is level with Silero on clean speech
(0.973 vs 0.974) and beats it under white noise at 0 dB (0.960-0.961 vs 0.955)
and cafeteria at 5 dB (big 0.953 vs 0.952). Silero still leads in loud real
noise by 0.4-1 point. False alarms per minute on new voices, office / street /
car at 0 dB: ours 0.02 / 0.23 / 0.00, Silero 0.54 / 0.25 / 1.21.

About two-thirds of the gap to Silero was the rules, not the model. And with
the rules on, the bigger model starts to pay off in the loudest noise (0.959
vs 0.953 at 0 dB), where the small one was level with it before.

**Lesson.** When comparing two systems, line up everything that isn't the thing
you're comparing.
