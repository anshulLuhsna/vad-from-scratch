# Engineering: data bigger than memory, and macOS processes

**Data bigger than memory.** train-clean-100 + dev-clean = 104.9 h. As float32
in memory that's ~24 GB; the laptop has 18 GB. Fix (`neural/audio_store.py`):
decode every recording once into one file of 16-bit samples (12.1 GB, lossless
for 16-bit audio) plus an index, and memory-map it, so building a clip reads
only the seconds it needs. Decoding 30,730 files took 195 s with 12 threads.

**macOS processes.** A process pool on macOS starts each helper by re-running
the calling script, so the script launched helpers that launched helpers and
Python stopped it. Decoding is done by ffmpeg anyway, so threads keep every core
busy with none of that.

**Training speed.** CPU vs the Mac GPU (MPS) for these small models: about the
same (small 0.22 vs 0.30 s/step, big 0.36 vs 0.33). Small models are too small
to gain from the GPU.
