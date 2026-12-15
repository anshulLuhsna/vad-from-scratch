"""The four VADs side by side, and the test material they're run on.

Every VAD gets audio in and gives 0/1 per 20 ms frame out, each set up the way
agreed on Dec 15, and nothing is ever tuned on test audio:
  - classic: Day 13's final design (adaptive floor + hysteresis, 200 ms
    hangover, 250 ms minimum duration)
  - neural:  ours (~19k weights), threshold picked on the validation scenes
  - neural_big: ours (~95k weights), the same, if models/vad_big.pt exists
  - neural_rules / neural_big_rules: ours through Silero's exact shipped rules
    (vad_silero.shipped_rules), on line picked on validation with the rules on
  - silero:  v6.3 as shipped (its own VADIterator rules)
  - webrtc:  mode picked on the validation scenes

Test speech, two sets:
  - "takes": the 12 Day 12 takes (raw), a day the model never trained or
    validated on. Labels: the edge-fixed Whisper timings, except take 367, which
    has hand-checked labels.
  - "libri": LibriSpeech test-clean, 40 speakers never seen in training or
    validation. Each speaker's first 2 minutes of recordings are played back to
    back as they are, each file with its own quiet at the start and end, so the
    pauses between files are real room quiet, not digital silence. Labels: the
    aligner's word times with the 300 ms merge, as in training.
"""

import json
from pathlib import Path

import numpy as np

from vad_from_scratch.audio import FRAME_LEN, FRAME_MS, SAMPLE_RATE, frame, load_audio
from vad_from_scratch.features import energy_db
from vad_from_scratch.labels import load_textgrid_words, segments_to_frame_labels, words_to_segments
from vad_from_scratch.neural import vad_neural, vad_silero, vad_webrtc
from vad_from_scratch.neural.scenes import db_to_amp, rms_db
from vad_from_scratch.neural.split import DATA
from vad_from_scratch.vad_classic import adaptive_hysteresis, hangover, min_duration, noise_floor

NAMES = ("classic", "neural", "neural_rules", "silero", "webrtc")
if Path("models/vad_big.pt").exists():
    NAMES = ("classic", "neural", "neural_big", "neural_rules", "neural_big_rules", "silero", "webrtc")


def load_vads() -> dict:
    """name -> function(samples) -> 0/1 per 20 ms frame."""
    model = vad_neural.load_model()
    threshold, _ = vad_neural.pick_threshold(model)
    big = vad_neural.load_model("models/vad_big.pt") if "neural_big" in NAMES else None
    big_threshold = vad_neural.pick_threshold(big)[0] if big else None
    rules_th = vad_neural.pick_threshold_with_rules(model)[0]
    big_rules_th = vad_neural.pick_threshold_with_rules(big)[0] if big else None
    print(f"thresholds picked on validation: neural {threshold}, neural_big {big_threshold}, "
          f"with rules: {rules_th}, {big_rules_th}", flush=True)

    def with_rules(m, th):
        return lambda x: vad_neural.decisions_with_rules(vad_neural.probabilities(m, x), len(x), th)
    session = vad_silero.load_model()
    mode = json.loads(Path("notes/neural/08_webrtc_mode.json").read_text())["picked_mode"]

    def classic(x):
        e = energy_db(frame(x))
        return min_duration(hangover(adaptive_hysteresis(e, noise_floor(e)), 200 // FRAME_MS), 250 // FRAME_MS)

    return {"classic": classic,
            "neural": lambda x: (vad_neural.probabilities(model, x) > threshold).astype(np.int8),
            "neural_big": lambda x: (vad_neural.probabilities(big, x) > big_threshold).astype(np.int8),
            "neural_rules": with_rules(model, rules_th),
            "neural_big_rules": with_rules(big, big_rules_th) if big else None,
            "silero": lambda x: vad_silero.decisions(session, x),
            "webrtc": lambda x: vad_webrtc.decisions(x, mode)}


def test_takes(day: int = 12) -> list[tuple[str, np.ndarray, list]]:
    """(take, raw samples, speech segments) for every take of a test day."""
    folder = DATA / "takes" / f"day-{day:02d}"
    out = []
    for num, segments in json.loads((folder / "segments.json").read_text()).items():
        checked = Path("labels") / f"take_{num}.json"
        if checked.exists():
            segments = json.loads(checked.read_text())["segments"]
        out.append((num, load_audio(str(folder / f"{num}.m4a")), [tuple(s) for s in segments]))
    return out


def add_background(samples: np.ndarray, segments, background: np.ndarray, snr_db: float) -> np.ndarray:
    """Mix a background under a take at a given SNR. Speech level = the RMS over
    the labelled speech only (pauses don't count), like the training scenes. The
    whole mix is turned down rather than clipped if it would peak over 0.99."""
    labels = segments_to_frame_labels(segments, len(samples) // FRAME_LEN)
    speech = samples[:len(labels) * FRAME_LEN][np.repeat(labels, FRAME_LEN).astype(bool)]
    bg = background * db_to_amp(rms_db(speech) - snr_db - rms_db(background))
    mix = samples + bg
    peak = np.abs(mix).max()
    return mix * (0.99 / peak) if peak > 0.99 else mix


def background_window(source: np.ndarray, n: int, rng) -> np.ndarray:
    """n samples from a random place in a recording, looping round if it's too short."""
    start = int(rng.integers(len(source)))
    return np.resize(np.roll(source, -start), n).astype(np.float32)


def demand_places() -> dict[str, np.ndarray]:
    """One microphone (channel 1) from each downloaded DEMAND place, 300 s each."""
    import wave
    out = {}
    for path in sorted((DATA / "demand").glob("*/ch01.wav")):
        with wave.open(str(path)) as w:
            assert w.getframerate() == SAMPLE_RATE and w.getnchannels() == 1
            out[path.parent.name] = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
    return out


def libri_test(seconds_per_speaker: float = 120.0) -> list[tuple[str, np.ndarray, list]]:
    """(speaker, samples, speech segments): one recording per test-clean speaker."""
    audio = DATA / "librispeech" / "LibriSpeech" / "test-clean"
    timings = DATA / "librispeech" / "alignments" / "test-clean"
    out = []
    for spk_dir in sorted(timings.iterdir(), key=lambda p: int(p.name)):
        parts, words, t = [], [], 0.0
        for grid in sorted(spk_dir.glob("*/*.TextGrid")):
            x = load_audio(str(audio / grid.relative_to(timings).with_suffix(".flac")))
            x = x[: len(x) // FRAME_LEN * FRAME_LEN]  # whole frames, so the joins stay on the grid
            words += [(s + t, e + t, w) for s, e, w in load_textgrid_words(str(grid))]
            parts.append(x)
            t += len(x) / SAMPLE_RATE
            if t >= seconds_per_speaker:
                break
        out.append((spk_dir.name, np.concatenate(parts), words_to_segments(words)))
    return out
