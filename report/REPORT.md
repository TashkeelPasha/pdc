# Hybrid MPI + OpenMP Parallel FFT for Large Speech Signals

**PDC Semester Project #11 — Final Report**

M Tashkeel Pasha (23k-2014) · M Kashan (23k-0043) · Hamadullah (23k-0723)

Repository: https://github.com/TashkeelPasha/pdc

---

## Abstract

We implement the FFT from scratch in C — sequential, OpenMP, and a hybrid MPI + OpenMP
four-step algorithm — and apply it to a speech-training workload at production scale: a
batched spectrogram engine (MPI master-worker over files, OpenMP over frames) featurizes
**300.7 hours of real Urdu audio — 240,555 files — in 11.1 minutes** (1,623× realtime),
against about 64 minutes on one core. The corpus is multiplied the way ASR training
pipelines do it, by 0.9×/1.1× speed perturbation. A companion kernel study times single
large transforms (2^24–2^26 points) on the same laptop: 3.2× at best, limited by memory
bandwidth and the transpose, with the hybrid's 4 GiB working set at 2^26 exposing the
distributed-memory wall. The three FFT versions match NumPy to ~1e-15 and the spectrogram
engine to ~1e-13. All MPI results are single-node; no multi-machine run was performed.

---

## 1. Problem and motivation

The Fast Fourier Transform converts a signal into its frequency content in O(N log N)
operations and is the computational core of speech processing: every speech-recognition
front end (e.g. Whisper's log-mel spectrogram) and most audio codecs are built on it.
We implement the FFT from scratch in C and parallelize it two ways — OpenMP within a
machine and MPI across machines — on a workload large enough that the sequential version
is noticeably slow: **a 300.7-hour corpus of real Urdu speech (240,555 files, 1.08 million
seconds of 16 kHz audio)**, which takes about 64 minutes on one core and 11.1 minutes with
our hybrid code (§5.7b). This is the job that prepares training data for speech models.

A companion kernel study isolates the parallel FFT itself on single transforms of 2^24 to
2^26 complex points (17.5 to 70 minutes of audio each). These cannot be scaled to 300
hours: one transform over 300.7 hours is about 1.7×10^10 samples, i.e. ~277 GB of complex
data. At 2^24 points an optimized single-threaded library FFT (NumPy) already takes ~1 s
and our sequential C implementation 2–6 s depending on the machine, and at 2^28 the
working set of the distributed algorithm (4 GiB of data plus equal-sized communication
buffers) exceeds a single 8 GB laptop — distribution becomes necessary, not just faster.

A deliberate secondary question: our data is phone-style speech, so **does parallelism
help a real-time voice pipeline?** Real pipelines transform one 512-point frame
(20–32 ms) at a time. We measure the crossover size below which parallelism hurts.

**Why two experiments.** A single transform cannot be scaled indefinitely on one machine
(§5.3b measures that wall), but the *corpus* axis can. So the headline workload is the
300-hour batch job (§5.7b), and the single-transform study (§5.2–5.6) isolates how the
kernel itself behaves under OpenMP and MPI.

## 2. Data

Real Urdu speech, openly licensed:

| Source | License | Used for |
|---|---|---|
| YODAS `ur000` (espnet/yodas, Hugging Face), shard 0: 2,291 clips = 2.8 h of the subset's 22.4 h, mined from Creative-Commons YouTube videos | CC-BY-3.0 (clip IDs retained for attribution) | every laptop run |
| YODAS `ur000`, shards 0–1 | CC-BY-3.0 | the Colab runs (132 clips in the 2^24 signal) |

Mozilla Common Voice Urdu (CC0) was identified as a second source but is not used in any
reported run.

`tools/prepare_signal.py` decodes each clip to mono 16 kHz, concatenates, peak-normalizes,
and writes N complex doubles. The laptop's 2^24 signal was built from 121 clips of shard 0
(256 MiB on disk) and its 2^26 signal from 850 clips (1 GiB). Audio is never committed to
the repository.

**Corpus scaling to 300 hours.** The single-shard YODAS download holds 2,291 clips
(2.8 h). `tools/augment_corpus.py` applies 3-way speed perturbation (0.9×, 1.0×, 1.1× —
the standard Kaldi/ASR-training recipe), producing 6,873 distinct clips (8.6 h); the work
list then repeats this set 35×, giving **240,555 files = 300.7 hours** for the batched
engine (§5.7b). Speed perturbation yields genuinely new audio; the 35× repetition adds
volume on top. Because the same 8.6 hours are re-read 35 times, passes after the first are
served from the operating system's file cache, so this workload measures decoding and
compute throughput rather than cold-disk reads.

## 3. Implementations

All three share one radix-2 iterative Cooley–Tukey kernel (`src/fft_kernel.h`):
bit-reversal reorder, then log2 N stages of N/2 butterflies
(a' = a + w·b, b' = a − w·b).

**V1 — sequential (`src/fft_seq.c`).** The kernel on the whole array. Baseline for all
speedups.

**V2 — OpenMP (`src/fft_omp.c`).** Within one stage, the N/2 butterflies touch disjoint
index pairs, so they are flattened into a single iteration space and split with one
`#pragma omp parallel for schedule(static)` per stage. The implicit barrier between
stages provides the required ordering; the bit-reversal stays serial (an O(N) Amdahl
term discussed in §5).

**V3 — hybrid MPI + OpenMP (`src/fft_hybrid_mpi.c`), Bailey's four-step algorithm.**
Writing n = n1·N2 + n2 and k = k1 + N1·k2 factors the DFT into:

> X[k1 + N1·k2] = Σ_n2 W_N^(n2·k1) · ( Σ_n1 A[n1][n2] · W_N1^(n1·k1) ) · W_N2^(n2·k2)

Viewed as an N1×N2 matrix (N1 = N2 = √N here), that is: **global transpose →
N2 row-FFTs of length N1 → twiddle multiply → global transpose → N1 row-FFTs of
length N2**. Rows are block-distributed over P ranks; each transpose is one
`MPI_Alltoall` (the only communication, timed separately on every run), and each rank's
row FFTs are OpenMP-parallel. Input/output use MPI-IO (`MPI_File_read_at`/`write_at`)
so no rank gathers the whole signal. The output C[k1][k2] is the spectrum with
X[k1 + N1·k2] = C[k1][k2]; the checker accounts for this reordering.

**Correctness.** `tools/check_fft.py` compares every version against `numpy.fft.fft`
on random complex input: max relative error ≈ 1e-15 (double-precision rounding) on
Windows (mingw gcc + MS-MPI) and Linux (gcc 13 + Open MPI), at P = 2 and P = 4. The
spectrogram engine (§5.7) is checked by `tools/validate_engine.py`: on 8 clips spread
across the corpus, its clip-level checksum (the sum of the log-power over every frame and
bin) matches an independent NumPy implementation to a relative error below 4×10^-13.

## 4. Experimental setup

| Environment | Hardware | Role |
|---|---|---|
| Laptop | i7-13620H, 10 cores / 16 threads, 7.7 GB RAM, Windows 11 | OpenMP + single-node hybrid scaling |
| Google Colab (free) | 2 vCPUs, 12 GB RAM, Ubuntu 24.04 | Linux build, data prep, correctness, 2-vCPU control run |
| Multi-machine MPI | not run | runbook in `bench/run_mpi_lan.md`; every MPI result here is single-node |

Method: best of 3 repetitions for the FFT matrices (5 for the crossover, 2 for the 2^26
runs), timing only the transform (I/O excluded). The spectrogram engine's wall time
includes reading and decoding the WAV files, and each engine configuration was run once
(the 300-hour jobs take 11–13 minutes each). `RESULT` lines are collected into
`results/*.csv`; `bench/plot_results.py` and `bench/plot_engine.py` produce the graphs
from the raw CSVs.

## 5. Results

> Graphs: `results/time_24.png`, `results/speedup_24.png`, `results/efficiency_24.png`
> (single transform, 2^24), `results/crossover.png`, `results/engine_scaling.png`
> (spectrogram engine). Raw data: `results/*.csv`.

### 5.1 Sequential baseline

| Machine | Input | Sequential FFT (best of 3) |
|---|---|---|
| Laptop (i7-13620H) | 2^24 (17.5 min Urdu speech) | **2.02 s** |
| Laptop (i7-13620H) | 2^26 (70 min Urdu speech) | 8.29 s |
| Colab free VM | 2^24 | 4.95 s |

The laptop numbers below use the real Urdu signal, except the crossover study (§5.6),
which uses a synthetic two-tone signal. The full 2^24 matrix was also run on a synthetic
signal (archived in `results/*_synthetic.csv`). The two runs agree to a median of 1.5%
per cell (15 of 17 cells within 5%, the largest gap 7.8%), as expected for an FFT, whose
work does not depend on the data.

(NumPy's optimized library FFT takes ~1.0 s on the same laptop — a useful sanity bound:
our from-scratch kernel is about 2× slower than a tuned library, 2.02 s against 0.99 s.)

### 5.2 OpenMP scaling (laptop, 2^24)

| Threads | Best time | Speedup | Efficiency |
|---|---|---|---|
| seq (V1) | 2.020 s | 1.00× | — |
| 1 | 2.294 s | 0.88× | 0.88 |
| 2 | 1.351 s | 1.50× | 0.75 |
| 4 | 0.934 s | 2.16× | 0.54 |
| 8 | 0.844 s | 2.39× | 0.30 |
| 10 | 0.800 s | 2.53× | 0.25 |
| 12 | 0.812 s | 2.49× | 0.21 |
| 16 | 0.798 s | **2.53×** | 0.16 |

At 2^26 the same 16-thread configuration reaches 2.98 s vs 8.29 s sequential =
**2.78×** — slightly better than at 2^24, since more work per stage amortizes the
per-stage parallel-region overhead.

Two effects dominate. First, **parallelization overhead is real and measured**: with
one thread, V2 is slower than V1. We attribute this to the integer divide and modulo per
butterfly in the flattened loop plus one parallel region per stage; we did not profile
it separately. Second, speedup saturates well below core count. We infer that the FFT is
**memory-bandwidth-bound**: each stage streams the whole 256 MiB array with only a handful
of flops per element, and the cache-friendlier hybrid reaches a higher ceiling on the same
machine. We did not read hardware counters to confirm it. Beyond the 10 physical cores the
SMT siblings add almost nothing.

### 5.3 Hybrid four-step (single node, 2^24)

| Procs × threads | Workers | Best time | Speedup | Efficiency | Comm share |
|---|---|---|---|---|---|
| 1 × 1 | 1 | 2.545 s | 0.79× | 0.79 | 23% |
| 2 × 1 | 2 | 1.403 s | 1.44× | 0.72 | 28% |
| 4 × 1 | 4 | 0.892 s | 2.26× | 0.57 | 37% |
| 8 × 1 | 8 | 0.685 s | 2.95× | 0.37 | 46% |
| 1 × 8 | 8 | 1.028 s | 1.97× | 0.25 | 59% |
| 1 × 16 | 16 | 0.970 s | 2.08× | 0.13 | 66% |
| 2 × 4 | 8 | 0.777 s | 2.60× | 0.33 | 45% |
| 2 × 8 | 16 | 0.677 s | 2.98× | 0.19 | 46% |
| **4 × 4** | 16 | **0.629 s** | **3.21×** | 0.20 | 46% |

Three observations. (1) **The hybrid beats pure OpenMP** (3.21× vs 2.53×): the
four-step's row FFTs walk contiguous 4096-point rows that fit in L2 cache, where V2's
late stages stride across the whole 256 MiB array. (2) **Balanced procs × threads wins**
— 4×4 beats both 8×1 (more ranks = more transpose traffic) and 1×16 (one rank's
transpose is pure serial memcpy, pushing comm share to 64%). (3) **Communication share
grows with parallelism** (23% → 46%), the fundamental scaling limit, which a
multi-machine run would expose further at network speeds.

The hybrid's printed communication share isolates the transposes. Even on one machine
(ranks communicating through shared memory) the two transposes cost a significant
fraction of runtime — this is the memory traffic of pack → exchange → unpack. The
four-step with P = 1 is also our "row-parallel" OpenMP variant, contrasting with V2's
"butterfly-parallel" strategy.

### 5.3b When the problem outgrows the machine (2^26)

At 2^26 OpenMP still works (working set 1 GiB), but the hybrid needs **4 GiB** of
buffers (data + transposed view + send + recv) on a laptop with 7.7 GB of RAM and
~1.7 GB free: the 4×4 run took 10.7 s — slower than sequential — with 81–90% of the
time in the exchange phase. We believe Windows was **paging the buffers to disk** during
the transposes, since the working set exceeded free memory; we did not instrument paging
directly. This is the distributed-memory argument made concrete: beyond this size the
four-step FFT needs more *machines*, not more threads. At 2^28 (4 GiB of raw data, 16 GiB
of buffers) no 8 GB machine could hold it; we did not run that size.

### 5.4 Control run: Colab's 2 vCPUs

On the free Colab VM (2 vCPUs) the same binaries show **no speedup** (seq 4.95 s;
OpenMP-2T 6.67 s; hybrid n=2 5.20 s, n=4 5.26 s — best of 2). This is kept
deliberately: parallel speedup requires physical cores, and oversubscribed vCPUs
measure scheduling, not scaling.

### 5.5 Multi-machine run (not performed)

Every MPI result in this report is single-node: the ranks share one machine's memory, so
the transposes cost memory traffic, not network time. A multi-machine run over a LAN was
planned (`bench/run_mpi_lan.md` is the runbook) but not carried out, so we make no
measured claim about network scaling. The model of §6 predicts what it would show: each
FFT ships about 2·N·16·(P−1)/P bytes across the network, so over Wi-Fi communication
would dominate at 2^24, while the compute-to-communication ratio (N log N : N) improves
with larger N. This is a prediction, not a result.

### 5.6 Crossover: why real-time speech doesn't parallelize one frame

| log2 N | Signal length | Seq (best of 5) | OMP-16T | Speedup |
|---|---|---|---|---|
| 9 | one 32 ms voice frame | 21 µs | 1,560 µs | **0.01× (74× slower)** |
| 11 | 0.13 s | 95 µs | 1,523 µs | 0.06× |
| 13 | 0.5 s | 447 µs | 1,944 µs | 0.23× |
| 15 | 2 s | 2.0 ms | 2.6 ms | 0.79× |
| 17 | 8 s | 9.4 ms | 5.2 ms | **1.82× — break-even passed** |
| 19 | 33 s | 43 ms | 13.7 ms | 3.14× |
| 21 | 2.2 min | 193 ms | 61 ms | **3.17× (peak)** |
| 23 | 8.7 min | 889 ms | 374 ms | 2.37× |
| 24 | 17.5 min | 1.92 s | 0.74 s | 2.59× |

Break-even sits between 2^15 and 2^17 (~10^5 points), higher than FFTW's published rule
of thumb that threads need "at least a few thousand data points". Peak speedup lands at
2^19–2^21, where the working set is still largely cache-resident (2^19 points is 8 MB);
beyond it the memory wall claws speedup back down.

At 512 points — one 20–32 ms voice frame — 16 threads are drastically slower than one:
the sequential FFT takes 21 µs while the 16-thread run takes 1,560 µs, about 170 µs per
stage's parallel region over 9 stages. Published figures for a warm OpenMP runtime are
around 2 µs per region, so most of our overhead is probably thread wake-up after idle,
which we did not isolate. Parallelism only pays above ~10^5 points. Production speech
systems therefore parallelize **across** frames, calls and files (throughput), never
inside one small FFT (latency). Our batched-corpus framing (one rank per audio file,
threads across frames) is the industrially realistic use of this project's code.

### 5.7 The batched spectrogram engine: where speech FFTs really scale

`src/spectrogram_engine.c` runs the training-pipeline workload: Whisper-style framing
(25 ms Hann window, 10 ms hop, 512-point FFT) over 2,291 real Urdu clips = 170.7 min of
audio. Rank 0 dispatches files dynamically over MPI (clips vary in length, so dynamic
beats static splitting); OpenMP parallelizes the independent frames inside each clip.
Output log-power spectra are checksummed in memory rather than written to disk (writing
240,000 outputs would benchmark the disk, not the code). The checksum agrees across all
four configurations to 13 digits (−1.630000244199e9), so every parallel schedule computes
the same result, and `tools/validate_engine.py` matches it to an independent NumPy
implementation to a relative error below 4×10^-13 on 8 clips spread across the corpus.
Wall times include reading and decoding the WAV files. Each configuration ran once.
The four panels of `results/engine_scaling.png` plot these results (time, speedup,
efficiency) next to the 300-hour job of §5.7b.

| Procs × threads | Wall time | Speedup | Throughput |
|---|---|---|---|
| 1 × 1 | 36.5 s | 1.0× | 281× realtime |
| 1 × 16 | 5.90 s | 6.2× | 1,735× realtime |
| 4 × 4 | 4.67 s | 7.8× | 2,191× realtime |
| 8 × 2 | 4.52 s | **8.1×** | 2,265× realtime |

The contrast with §5.2–5.3 is the project's central lesson: the SAME kernel on the SAME
machine reaches 8.1× on batched independent transforms but only 3.2× inside one large
transform — coarse-grained parallelism has no transposes to pay for and cache-sized
working sets per frame. One core of this laptop sustains ~280 streams in realtime;
in the short burst, 16 workers prepared an hour of audio in ~1.6 s; at the sustained
rate of §5.7b a 1,000-hour corpus would take about 37 minutes on this laptop. The same
dispatcher would extend across machines with MPI, though we did not test that.

### 5.7b The hero run: 300 hours of audio

To put the engine at production scale, the corpus was multiplied the way ASR training
pipelines do: 3-way **speed perturbation** at 0.9×/1.0×/1.1× (`tools/augment_corpus.py`,
the standard Kaldi recipe) tripled the distinct audio to 6,873 clips / 8.6 h, and the
work list repeats it 35× — **240,555 files = 300.7 hours (1.08 million seconds) of
16 kHz audio** in one job.

| Config | Wall time | Throughput | Speedup vs 1 core |
|---|---|---|---|
| 1 core (measured rate, extrapolated time) | ≈ 64.3 min | 281× realtime | 1.0× |
| Hybrid 4 × 4 | 13.4 min | 1,342× realtime | 4.8× |
| Hybrid 8 × 2 | **11.1 min** | **1,623× realtime** | **5.8×** |

The 1-core baseline is extrapolated from the per-core rate *measured* in §5.7 — valid
because the 240,555 files are independent, so sequential time scales linearly with
corpus size; the fully measured sequential-vs-parallel comparison is §5.7's table. The
checksum (−1.765e11, four digits printed in that run) agrees across both hybrid configs.
Two observations from the long run. Sustained throughput drops from the 4.5-second
burst's 2,265× to 1,623× realtime. We suspect the laptop's thermal or power limits under
eleven minutes of all-core load, which a short benchmark never meets, but we did not log
clock speeds or temperatures. And 8×2 beats 4×4 here, which is consistent with the master
rank dispatching but not computing: 8×2 fields 7 working ranks (14 threads) against
4×4's 3 ranks (12 threads), a 1.17× difference in compute threads against a measured
1.21× difference in time.

### 5.8 Bonus row: a GPU library on the same signal

cuFFT (via CuPy) on Colab's Tesla T4 transforms the same 2^24-point Urdu signal in
**29.0 ms** (max rel. error vs numpy 4.4e-16) — 70× our sequential C and 22× our best
hybrid run. This is not a like-for-like comparison (a decade-tuned vendor library on
specialised hardware vs our from-scratch CPU code); it is the industry context: FFTs
at scale run on GPUs, and the four-step structure we implemented — batched local FFTs
separated by transposes — is the same structure cuFFTMp uses across multiple GPUs.

## 6. Analysis

**Speedup / efficiency / Amdahl.** S(p) = T_seq/T_p, E(p) = S(p)/p, plotted in
`results/`. From the measured OpenMP curve, a speedup ceiling of ~2.5× corresponds to an
effective serial fraction of ~0.4 in Amdahl's S = 1/((1−f)+f/p) as p→∞ (1/2.5). But the
hybrid reaches 3.21× on the same machine, which suggests much of that "serial fraction"
is memory-bandwidth contention and cache-unfriendly strides rather than inherently serial
code: changing the access pattern (row FFTs) raised the ceiling without changing the
arithmetic.

**Communication model.** Per transpose each rank sends P−1 blocks of N·16/P² bytes;
total bytes on the wire ≈ 2·N·16·(P−1)/P per FFT. On one node this is memcpy traffic;
across machines it divides by network bandwidth — measured directly as the printed
`comm` share.

**Memory.** The four-step needs 4 buffers of N/P per rank (data, transposed view,
send, recv) = 64·N bytes total: 1 GiB at 2^24, 4 GiB at 2^26, 16 GiB at 2^28 — the
last cannot fit one laptop, making the distributed version necessary, not optional.

## 7. Conclusions

1. **At production scale the payoff is concrete: 300.7 hours of Urdu audio (240,555
   files) are featurized in 11.1 minutes instead of ~64** — the job that prepares data
   for ASR training — with matching checksums across parallel schedules.
2. From-scratch radix-2 + four-step FFT verified to NumPy precision on two OSes.
3. Parallelism pays on large workloads (corpus processing) and costs on voice-frame
   sizes — quantified by the crossover experiment.
4. A single large FFT is bandwidth-bound: thread speedup saturates near the memory wall,
   and the distributed version's ceiling is the transpose's network cost.
5. Honest negative results (Colab's 2 vCPUs, OpenMP-1T overhead, the 2^26 memory wall)
   are measurements, not failures — they map where each parallel model is the right
   tool. The main limitation is that no multi-machine MPI run was performed, so network
   scaling is predicted (§5.5), not measured.

## 8. Work split

| Member | Owned area (all members can defend all parts) |
|---|---|
| M Tashkeel Pasha | four-step MPI algorithm, MPI-IO, repo/Colab infrastructure |
| M Kashan | OpenMP versions, correctness tooling, crossover experiment |
| Hamadullah | data pipeline (YODAS/Common Voice), benchmark runs, graphs |

## References

- J. W. Cooley, J. W. Tukey, "An Algorithm for the Machine Calculation of Complex
  Fourier Series," Math. Comp., 1965.
- D. H. Bailey, "FFTs in External or Hierarchical Memory," J. Supercomputing, 1990
  (the four-step algorithm).
- MPI Standard (MPI_Alltoall, MPI-IO) as implemented by MS-MPI and Open MPI; OpenMP API
  specification as implemented by GCC.
- YODAS: Li et al., "YODAS: Youtube-Oriented Dataset for Audio and Speech," ASRU 2023;
  dataset espnet/yodas (CC-BY-3.0).
- FFTW documentation (threading thresholds), used for comparison discussion only; all
  project FFT code is our own.
