"""Training scenes: 30 s of speech clips, real gaps and background, with 0/1 labels.

The model only learns what these scenes show it (lesson 4), so every setting
here is a choice about what it learns:
  - gaps of 0.2-3 s between clips, so it sees plenty of silence (LibriSpeech is 83% speech)
  - background on 80% of scenes (white noise, MUSAN noise, MUSAN music), running
    through the gaps too and labelled 0, at -5..+20 dB SNR
  - a random volume per scene, so "loud" can't mean "speech"
  - a faint hiss under everything, so silence is never exact digital zero
    (otherwise "the recording's own room sound is there" would give speech away)
Labels come only from the word timings: background never changes them.
"""

import json
import time
import wave
from pathlib import Path

import numpy as np

from vad_from_scratch.audio import SAMPLE_RATE, load_audio
from vad_from_scratch.labels import segments_to_frame_labels, words_to_segments
from vad_from_scratch.neural.split import DATA, recordings

SCENE_S = 30.0  # 1,500 frames of 20 ms. Was 8 s: the model drifted on longer recordings,
#   and a background that lasts 30 s is closer to a real room than one that changes every 8 s
OWN_SHARE = 1 / 3  # share of clips taken from the narrator's takes
GAP_S = (0.2, 3.0)  # silence between clips
EDGE_S = (0.0, 1.0)  # silence before the first clip
MARGIN_S = 0.25  # keep up to this much of the recording's own quiet around a clip
BACKGROUND = {"clean": 0.2, "white": 0.2, "noise": 0.3, "music": 0.3}
SNR_DB = (-5.0, 20.0)  # speech level minus background level
LEVEL_DB = (-40.0, -15.0)  # speech loudness for the scene (RMS over speech, dBFS);
#   speech peaks sit ~15 dB above its RMS, so -10 would clip. His takes: ~-28, LibriSpeech: ~-20
CLIP_JITTER_DB = 3.0  # each clip a little louder or quieter than the scene level
FLOOR_DB = (-80.0, -60.0)  # the faint hiss under everything


def progress(what: str, done: int, total: int, start: float) -> None:
    """One line that rewrites itself: what, a bar, done/total, %, elapsed and time left.
    Redrawn only every 5% (and at the end), so logs that keep every redraw stay short."""
    if done != total and int(20 * done / total) == int(20 * (done - 1) / total):
        return
    elapsed = time.time() - start
    left = elapsed / done * (total - done)
    bar = "#" * int(30 * done / total)
    print(f"\r{what} [{bar:<30}] {done}/{total} {done / total:4.0%}  "
          f"{elapsed:4.0f}s gone, ~{left:4.0f}s left", end="\n" if done == total else "", flush=True)


def db_to_amp(db):
    return 10 ** (db / 20)


def rms_db(x):
    return 10 * np.log10(np.mean(x ** 2) + 1e-10)


def musan_files(kind: str, subset: str) -> list[Path]:
    """MUSAN music or noise files, split 90/10 into train/val by a fixed shuffle.
    Test never uses MUSAN: its background is the narrator's own room recordings."""
    files = sorted((DATA / "musan" / kind).rglob("*.wav"))
    np.random.default_rng(14).shuffle(files)
    cut = int(0.9 * len(files))
    return files[:cut] if subset == "train" else files[cut:]


def read_window(path: Path, n: int, rng) -> np.ndarray:
    """n samples from a random place in a 16 kHz mono wav, looping a short file."""
    with wave.open(str(path)) as w:
        assert w.getframerate() == SAMPLE_RATE and w.getnchannels() == 1, path
        total = w.getnframes()
        if total >= n:
            w.setpos(int(rng.integers(0, total - n + 1)))
            raw = w.readframes(n)
        else:
            raw = w.readframes(total)
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768
    return np.resize(x, n)  # np.resize repeats a short file to fill n


class SceneMaker:
    def __init__(self, subset: str, seed: int):
        """Training reads LibriSpeech from the decode-once store on disk (283
        speakers, too big for memory: audio_store.py). Validation and test are
        small, so their recordings are decoded into memory as before."""
        self.rng = np.random.default_rng(seed)
        self.recs = {"takes": [], "libri": []}
        recs = recordings(subset)
        if subset == "train":
            from vad_from_scratch.neural.audio_store import open_store
            recs = [r for r in recs if r[0] == "takes"]
            self.recs["libri"] = open_store()
        start = time.time()
        for k, (source, path, segments) in enumerate(recs):
            if segments:
                self.recs[source].append((load_audio(path), segments))
            progress(f"{subset}: loading recordings", k + 1, len(recs), start)
        self.background = {k: musan_files(k, subset) for k in ("noise", "music")}

    def clip(self, room_s: float):
        """A run of whole speech segments from one recording that fits in room_s,
        with a little of the recording's own quiet around it. None if nothing fits."""
        source = "takes" if self.rng.random() < OWN_SHARE else "libri"
        for _ in range(20):
            samples, segs = self.recs[source][self.rng.integers(len(self.recs[source]))]
            i = int(self.rng.integers(len(segs)))
            j = i
            while j + 1 < len(segs) and segs[j + 1][1] - segs[i][0] + 2 * MARGIN_S <= room_s:
                j += 1
            if segs[j][1] - segs[i][0] + 2 * MARGIN_S > room_s:
                continue  # even one segment is too long: try another
            start = max(segs[i][0] - MARGIN_S, segs[i - 1][1] if i else 0.0, 0.0)
            end = min(segs[j][1] + MARGIN_S, segs[j + 1][0] if j + 1 < len(segs) else 1e9,
                      len(samples) / SAMPLE_RATE)
            a, b = int(start * SAMPLE_RATE), int(end * SAMPLE_RATE)
            inside = [(s - start, e - start) for s, e in segs[i: j + 1]]
            x = samples[a:b]
            if x.dtype == np.int16:  # from the store on disk: only now read, and turned into -1..1
                x = x.astype(np.float32) / 32768
            return x, inside
        return None

    def make(self):
        """One scene: (samples, labels per 20 ms frame, info)."""
        rng, n = self.rng, int(SCENE_S * SAMPLE_RATE)
        speech = np.zeros(n, np.float32)
        segments = []
        level = rng.uniform(*LEVEL_DB)
        t = rng.uniform(*EDGE_S)
        while (got := self.clip(SCENE_S - t)) is not None:
            x, inside = got
            mask = np.zeros(len(x), bool)
            for s, e in inside:
                mask[int(s * SAMPLE_RATE): int(e * SAMPLE_RATE)] = True
            gain = db_to_amp(level + rng.uniform(-CLIP_JITTER_DB, CLIP_JITTER_DB) - rms_db(x[mask]))
            a = int(t * SAMPLE_RATE)
            speech[a: a + len(x)] = x * gain
            segments += [(t + s, t + e) for s, e in inside]
            t += len(x) / SAMPLE_RATE + rng.uniform(*GAP_S)
            if t >= SCENE_S - 0.5:
                break
        # Merge across clips too: a gap under 300 ms between two clips is still speech.
        segments = words_to_segments([(s, e, "") for s, e in segments])
        labels = segments_to_frame_labels(segments, int(SCENE_S * 50))

        kind = rng.choice(list(BACKGROUND), p=list(BACKGROUND.values()))
        snr = rng.uniform(*SNR_DB)
        speech_db = rms_db(speech[np.repeat(labels, 320).astype(bool)]) if labels.any() else level
        if kind == "white":
            bg = rng.standard_normal(n).astype(np.float32)
        elif kind in ("noise", "music"):
            files = self.background[kind]
            bg = read_window(files[rng.integers(len(files))], n, rng)
        else:
            bg = np.zeros(n, np.float32)
        if kind != "clean":
            bg *= db_to_amp(speech_db - snr - rms_db(bg))
        floor = rng.standard_normal(n).astype(np.float32) * db_to_amp(rng.uniform(*FLOOR_DB))
        mix = speech + bg + floor
        peak = np.abs(mix).max()
        if peak > 0.99:
            mix *= 0.99 / peak  # turn the whole scene down rather than clip it
        info = {"background": str(kind), "snr_db": None if kind == "clean" else round(snr, 1),
                "level_db": round(level, 1), "speech_share": round(float(labels.mean()), 2)}
        return mix, labels, info


def build(subset: str, n: int, seed: int, out: Path) -> None:
    """Make n scenes once and save what training needs: log-mel (n, 2999, 40) as
    float16, labels (n, 1500) as int8, and each scene's info. The audio itself is
    not saved: training never needs it, and it would be 6x bigger."""
    from vad_from_scratch.neural.logmel import log_mel  # here, not at the top: only build() needs it

    maker = SceneMaker(subset, seed)
    mels, labels, infos = [], [], []
    start = time.time()
    for k in range(n):
        mix, lab, info = maker.make()
        mels.append(log_mel(mix).astype(np.float16))
        labels.append(lab)
        infos.append(info)
        progress(f"{subset}: building scenes", k + 1, n, start)
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"{subset}: saving {out} ...", flush=True)
    np.savez(out, mel=np.stack(mels), labels=np.stack(labels), info=np.array([json.dumps(i) for i in infos]))
