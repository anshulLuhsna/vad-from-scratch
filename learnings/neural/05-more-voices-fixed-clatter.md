# More voices fixed the clatter, not more weights

**What happened.** The first model (32 LibriSpeech speakers + the narrator, 13 h)
fired on kitchen noise: dishes clattering read as the start of a word.

**Numbers (Day 12 takes, kitchen, false alarms per minute at 20/10/5/0 dB).**
- 40 speakers: 3.54 / 4.06 / 3.85 / 3.43
- 283 speakers (adding train-clean-100), same 19k model: 0.73 / 0.42 / 0.42 / 0.47
- Silero: 0.10 / 0.16 / 0.16 / 0.26

On 40 new voices at 0 dB real noise, F1 went 0.936 -> 0.949 (Silero 0.963): the
gap to Silero more than halved, from 2.7 to 1.2 points.

**Lesson.** Variety of *speech* teaches what speech is not. Seeing 283 voices
told the model clattering isn't a voice, with no extra noise added.
