# The answer key can be the one that's wrong

**What happened.** Silero split take 367 into 35 segments; the answer key has 16.
Our model's "misses" clustered in quiet stretches inside labelled speech.

**Numbers.** Whisper glued 94% of words together (0 ms gap). Take 367's key
counts 14 real pauses over 300 ms as speech: the Day 13 hand check fixed only the
outer edges of each segment. Half of every model's wrong frames on the new
voices sit within 100 ms of a label edge.

**Lesson.** Once models are ~96% right, a good share of the remaining "errors"
are disagreements with imperfect labels. Report it; don't quietly fix the key
mid-comparison. Better labels (hand-checked pauses) are part of the next project.
