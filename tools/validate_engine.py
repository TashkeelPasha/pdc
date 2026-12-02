"""Validate the C spectrogram engine against a NumPy reference, clip by clip.

For K clips spread evenly across a file list, run build/spectrogram_engine on that
single clip and compare its printed checksum (sum of log-power over every frame and
bin) with the same quantity computed in NumPy: 25 ms Hann window (400 samples),
10 ms hop (160), zero-padded to 512, one-sided power spectrum, log(p + 1e-10).

Usage: python tools/validate_engine.py <filelist.txt> [K=5]
Exit code 0 only if every clip agrees to 1e-9 relative error.
"""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
EXE = ROOT / "build" / ("spectrogram_engine.exe" if os.name == "nt" else "spectrogram_engine")
TOL = 1e-9


def reference(path: str) -> float:
    x, sr = sf.read(path, dtype="float64")
    assert sr == 16000 and x.ndim == 1
    n_fr = (len(x) - 400) // 160 + 1
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 399)
    idx = np.arange(n_fr)[:, None] * 160 + np.arange(400)[None, :]
    frames = np.zeros((n_fr, 512))
    frames[:, :400] = x[idx] * w
    p = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    return float(np.sum(np.log(p + 1e-10)))


def engine(path: str) -> float:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as t:
        t.write(path + "\n")
        name = t.name
    try:
        env = {**os.environ, "OMP_NUM_THREADS": "2"}
        out = subprocess.run([str(EXE), name], capture_output=True, text=True, env=env, check=True).stdout
    finally:
        os.unlink(name)
    return float(re.search(r"checksum ([-+0-9.eE]+)", out).group(1))


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    files = [l.strip() for l in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if l.strip()]
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    picks = [files[int(i)] for i in np.linspace(0, len(files) - 1, k)]
    ok = True
    for f in picks:
        c, r = engine(f), reference(f)
        rel = abs(c - r) / abs(r)
        ok &= rel < TOL
        print(f"{Path(f).name[:40]:40s} C={c:.10e}  numpy={r:.10e}  rel.err={rel:.1e}  {'PASS' if rel < TOL else 'FAIL'}")
    print("ALL PASS" if ok else "FAILURES")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
