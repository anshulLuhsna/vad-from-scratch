# On clean speech, every VAD ties

**Numbers (take 367, raw, quiet room).** Classic 0.964, WebRTC 0.962, ours
0.960, Silero 0.945.

**What it means.** In a quiet room, Day 13's energy rule is enough. Clean speech
can't tell VADs apart. Noise does: under white noise at 10 dB the classic VAD
scored 0.003, while ours stayed at 0.944.

**Lesson.** A VAD benchmark without noise isn't a benchmark.
