# Whisper's timings start early

**What happened.** The first training scenes used Whisper's word times on the
narrator's takes. Looking at the label strip under the waveform, speech labels
started 0.2-0.5 s before the voice did.

**Numbers.** Against the hand-checked take 367, Whisper's edges were off by up
to 540 ms. Starts were early by +240..+460 ms per day, ends by +100..+280 ms.

**Fix.** `neural/edges.py`: keep Whisper's segments, but move each edge to where
the energy actually rises (anchor at pause + 20 dB, widen while above
pause + 6 dB). On take 367 that reproduces the hand labels with 0 ms difference.

**Lesson.** A model learns exactly what its labels say. Check labels by eye on
a picture before training on them.
