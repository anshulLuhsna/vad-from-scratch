# Fair tuning: decide on validation, never on test

Every choice that could be tuned was made on the validation clips, never on a
test recording:
- our threshold (0.40-0.50 bare; 0.70 with Silero's rules)
- WebRTC's mode: 0/1/2/3 scored 0.889/0.892/0.891/0.881, so mode 1
- which training pass to keep (mean of validation F1 and whole-take F1)

Silero and the classic VAD keep their shipped/Day 13 settings. Validation audio
was rebuilt from its seed for WebRTC (only log-mel was saved) and checked
scene by scene against the saved labels.

**Lesson.** If a setting is picked on the test, the test is now training data.
