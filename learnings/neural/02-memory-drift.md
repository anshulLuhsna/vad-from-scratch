# A memory trained on 8 s drifts on 100 s

**What happened.** The first model (8 s training clips, memory wiped before each)
scored F1 0.826 on take 367 against the classic VAD's 0.964. Precision was 0.999,
recall 0.704: it was missing more and more speech as the take went on.

**Numbers.** Loud speech caught: 99% in the first 10 s, 69% at 80-90 s. Starting
the same model fresh at 80 s: 92%. On 19 min of Day 12 takes run straight
through: 85%, against 95% with the memory wiped every 8 s.

**Why.** The GRU had only ever seen its memory 0-8 s old. At 90 s it was in a
state it had never seen. Making clips 30 s long would only move the cliff to 30 s.

**Fix.** Stateful training: chain clips into 32 streams of 25+ minutes, carry
the memory from clip to clip and never wipe it (backprop still stops at each
clip's start). Clips also went to 30 s, so a background lasts long enough to
"get used to". After: 100% in every minute of the 19 min run, straight through
= wiped. Take 367 F1 0.826 -> 0.960.

**Lesson.** Train the way it will run. A live VAD never resets, so training
mustn't either. And validation has to include long recordings, or it can't see
the problem.
