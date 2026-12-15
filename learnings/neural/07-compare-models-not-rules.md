# Compare models, not post-processing

**What happened.** On new voices Silero led on recall (0.977 vs our 0.951) and
onset (+20 ms vs our +50 ms). But Silero "as shipped" isn't just its model: its
streaming rules add a 30 ms pre-roll before each start and hold on for 100 ms
through dips (on at 0.5, off below 0.35). Ours was a bare threshold.

**Fix.** Run our model through Silero's exact rules (`vad_silero.shipped_rules`),
with the on line picked on validation with the rules on (0.70 for both sizes;
validation F1 0.957 -> 0.963). Keep the bare-threshold rows too.

**Result.** (filled in after the rerun)

**Lesson.** When comparing two systems, line up everything that isn't the thing
you're comparing.
