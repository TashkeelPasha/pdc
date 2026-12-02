"""Write a file list of .wav paths for the spectrogram engine.

Usage:
  python tools/make_filelist.py <audio_dir> <filelist.txt>
  python tools/make_filelist.py data/audio filelist_300h.txt --also data/audio_aug --repeat 35

--also DIR   add the .wav files of another directory (e.g. the speed-perturbed set
             from tools/augment_corpus.py); may be given more than once
--repeat N   repeat the whole list N times (scales the workload, as in the 300-hour run)

Paths are written as given (run everything from the repository root).
"""
import argparse
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("audio_dir")
ap.add_argument("out")
ap.add_argument("--also", action="append", default=[])
ap.add_argument("--repeat", type=int, default=1)
a = ap.parse_args()

files = []
for d in [a.audio_dir, *a.also]:
    files += [str(f) for f in sorted(Path(d).rglob("*.wav"))]
Path(a.out).write_text("\n".join(files * a.repeat) + "\n", encoding="utf-8")
print(f"{len(files)} distinct clips x{a.repeat} = {len(files) * a.repeat} entries -> {a.out}")
