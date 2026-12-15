# Five times the weights, same model

**What happened.** Trained on the same 40 h, 283-speaker clips: small (18,833
weights: conv 32, GRU 48) and big (94,721 weights: conv 64, GRU 128).

**Numbers.**
- Validation F1: small 0.957, big 0.958. Whole Day 13 takes: 0.962 vs 0.961.
- New voices, real noise avg at 0 dB: small 0.949, big 0.951. Silero 0.963.
- Training loss: small 0.185, big 0.167. The big one *did* fit the practice
  clips better; that just didn't carry over to new audio.

**Why: they learned the same thing.** On 83 min of new voices (clean):
- wrong frames: small 5.9%, big 6.0%, Silero 4.4%
- small and big disagree on only 2% of frames
- where small is wrong, big is wrong on the same frame **85%** of the time;
  Silero is wrong there only **45%** of the time
- about half of everyone's wrong frames are within 100 ms of a label edge

So the extra weights didn't find anything new in the data. Both models hit the
same wall; Silero's wall is somewhere else. What's limiting us is what the data
teaches (voices, noises, rooms, label precision), not the room to store it.
19k weights is already enough to hold "is someone talking" for this data.

**Lesson.** Before scaling a model, check whether it's short of room (training
loss stuck high, big gap between models) or short of examples (models agree
with each other, disagree with the labels). Ours was short of examples.
For the Indian voice-agent VAD: spend on data (phone audio, Indian noise,
more voices, better labels) before spending on size.
