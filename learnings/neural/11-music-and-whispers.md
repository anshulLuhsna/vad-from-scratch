# Music fools it, whispers slip past it

**Test.** The narrator's own room recordings (Dec 15): a whispered script, a script
read from about 3 m away, 2 min of room noise and 2 min of instrumental music
from a speaker. Keys for the two talking takes: band energy above a running floor,
only where Whisper heard words (plots/neural/11_key_*.png).

**Numbers.**

| | ours (small) | ours big + rules | Silero | WebRTC | classic |
|---|---|---|---|---|---|
| real far-field, F1 | **0.968** | 0.960 | **0.968** | 0.918 | 0.852 |
| whisper, F1 (recall) | 0.407 (0.26) | 0.642 (0.47) | 0.817 (0.69) | 0.879 (0.93) | 0.465 (0.33) |
| room noise alone, % called speech | 0% | 0% | 0% | 16.5% | 7.3% |
| **music alone, % called speech** | **48%** | 43% | **0%** | 98.5% | 12.5% |

- **Real far-field: a tie with Silero.** The simulated-echo gap (lesson 10) didn't
  show up in a normal home room.
- **Music: our worst result.** About half of loud instrumental music is called
  speech, 25 false starts per minute. It depends on loudness: 2% at -49 dBFS,
  14% at -39, 48% at -29, 64% at -19. Silero's highest probability anywhere in
  the 2 minutes was 0.18.
- **Whispers: ours hears a quarter of them.** The big model hears twice as much
  (0.47), the one place size helped, but Silero hears 0.69.

**Why.** Both are data again:
- Training music was always *under* speech (speech -40..-15 dB, music 5-20 dB
  quieter or at most 5 dB louder), never loud music on its own. So "loud and
  tonal" mostly meant "speech" in what the model saw.
- Training speech was all read-aloud audiobooks plus the narrator's takes: no
  whispers at all. A whisper has no voicing (no pitch), so to this model it's hiss.

**Fix for the open-source VAD.** Scenes of music alone at loud levels (with and
without vocals, labelled consistently), TV and ringtones alone, and whispered and
soft speech in training. Keep these four recordings as a fixed test.
