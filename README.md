# Hybrid MPI + OpenMP Parallel FFT for Large Speech Signals

PDC semester project (#11 — Parallel FFT on Large Signals), applied to real Urdu speech audio.

**Group:** M Tashkeel Pasha (23k-2014) · M Kashan (23k-0043) · Hamadullah (23k-0723)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TashkeelPasha/pdc/blob/main/notebooks/PDC_FFT.ipynb)

**Report:** [`report/PDC_Project_Report.pdf`](report/PDC_Project_Report.pdf) (source: `report/REPORT.md`)

## Headline result

A batched spectrogram engine (MPI master-worker over files, OpenMP over frames) featurizes
**300.7 hours of real Urdu speech — 240,555 files — in 11.1 minutes** (1,623x realtime)
on a 10-core laptop, against about 64 minutes on one core. A companion kernel study times
single large FFTs (2^24 and 2^26 points) with the sequential, OpenMP and hybrid versions.

## What is here

| Program | File | Parallel model |
|---|---|---|
| Sequential baseline | `src/fft_seq.c` | none — iterative radix-2 Cooley–Tukey |
| OpenMP | `src/fft_omp.c` | the n/2 butterflies of each stage split across threads |
| Hybrid | `src/fft_hybrid_mpi.c` | Bailey four-step: `MPI_Alltoall` transposes between ranks, OpenMP across local row FFTs |
| Spectrogram engine | `src/spectrogram_engine.c` | batched short-time FFTs over thousands of clips: MPI master-worker over files, OpenMP over frames |

All FFT code is our own (`src/fft_kernel.h` is the shared radix-2 kernel). NumPy and FFTW are
used only to check correctness.

Data: [YODAS Urdu `ur000`](https://huggingface.co/datasets/espnet/yodas) (CC-BY-3.0) and
Mozilla Common Voice Urdu (CC0). Raw audio is **not** committed.

## Build

**Linux / Colab**
```bash
sudo apt install -y openmpi-bin libopenmpi-dev
make                                   # build/fft_seq, fft_omp, fft_hybrid, spectrogram_engine
python3 tools/check_fft.py 16          # all three FFTs vs numpy (needs: pip install numpy)
```

**Windows (mingw-w64 gcc + MS-MPI)**
```powershell
.\build_all.ps1                        # pass -MpiLib <dir containing libmsmpi.a> if not ..\mpi-setup
python tools\check_fft.py 16
```

## Reproduce the results

Run from the repository root. Download one YODAS shard first (`data/ur000/audio/00000000.tar.gz`
from the dataset page above) and extract it to `data/audio/`.

```powershell
# 1. the single-transform study (2^24 = 17.5 min of speech)
python tools\prepare_signal.py data\audio 24 data\urdu_2e24.bin
.\bench\run_laptop_matrix.ps1 -Log2N 24 -Input data\urdu_2e24.bin    # -> results\omp_laptop.csv, mpi_laptop.csv
.\bench\run_crossover.ps1                                            # -> results\crossover_laptop.csv
python bench\plot_results.py ; python bench\plot_crossover.py        # time / speedup / efficiency graphs

# 2. the spectrogram engine on the 2.8 h shard
python tools\make_filelist.py data\audio filelist.txt
python tools\validate_engine.py filelist.txt 8                       # engine vs numpy, clip by clip
mpiexec -n 8 -genv OMP_NUM_THREADS 2 .\build\spectrogram_engine.exe filelist.txt

# 3. the 300-hour run: speed-perturb the corpus (0.9x / 1.1x), repeat the list 35x
python tools\augment_corpus.py data\audio data\audio_aug
python tools\make_filelist.py data\audio filelist_300h.txt --also data\audio_aug --repeat 35
mpiexec -n 8 -genv OMP_NUM_THREADS 2 .\build\spectrogram_engine.exe filelist_300h.txt
python bench\plot_engine.py                                          # results\engine_scaling.png
```
On Linux use `OMP_NUM_THREADS=2 mpiexec -n 8 --oversubscribe ./build/spectrogram_engine ...`.
Every program prints a `RESULT,...` line; the benchmark scripts append those to `results/*.csv`.

## Measurements and hardware notes

- **Laptop (i7-13620H, 10 cores / 16 threads, 7.7 GB RAM, Windows 11):** all scaling curves.
- **Colab free tier (2 vCPUs):** Linux build, data preparation, correctness, a control run that
  shows no speedup on 2 vCPUs, and a cuFFT comparison on a T4 GPU (not part of the graded code).
- **Multi-machine MPI** was not run for this submission; `bench/run_mpi_lan.md` is the runbook
  for it. All MPI results are single-node (ranks share memory).
- The 300-hour run repeats a 8.6-hour set of distinct clips, so repeat passes are served from
  the operating system's file cache: it measures decode + compute throughput, not cold-disk reads.

## How the four-step FFT works

A length-N FFT with N = N1·N2 is viewed as an N1×N2 matrix:
transpose (`MPI_Alltoall`) → N2 FFTs of length N1 (OpenMP over rows) → twiddle multiply by
W_N^(n2·k1) → transpose back → N1 FFTs of length N2. The output C satisfies
X[k1 + N1·k2] = C[k1][k2]; the checker compares `C.T.ravel()` against `numpy.fft.fft`.
The two transposes are the only communication, and their share of runtime is printed on
every run.
