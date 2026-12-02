"""Graphs for the batched spectrogram engine: time, speedup, efficiency, 300-hour run.

Reads results/spec_laptop.csv (170.7 min corpus, four MPI x OpenMP configs) and
results/spec_300h.csv (300.7 h corpus). Line format printed by the engine:
  RESULT,spec,<files>,<procs>,<threads>,<wall_s>,<audio_s>

Writes results/engine_scaling.png (four panels). The 1-core time for the 300-hour
job is extrapolated from the measured per-core rate (files are independent, so
sequential time scales linearly) and drawn hatched.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def read(name):
    out = []
    for line in (RES / name).read_text().splitlines():
        if line.startswith("RESULT,spec,"):
            q = line.split(",")
            out.append({"files": int(q[2]), "procs": int(q[3]), "threads": int(q[4]),
                        "wall": float(q[5]), "audio": float(q[6])})
    return out


small = read("spec_laptop.csv")
big = read("spec_300h.csv")
base = next(r for r in small if r["procs"] == 1 and r["threads"] == 1)
labels = [f"{r['procs']}x{r['threads']}" for r in small]
workers = [r["procs"] * r["threads"] for r in small]
speedup = [base["wall"] / r["wall"] for r in small]
eff = [s / w for s, w in zip(speedup, workers)]
audio_min = small[0]["audio"] / 60

fig, ax = plt.subplots(1, 4, figsize=(14, 3.3))
color = "tab:blue"

ax[0].bar(labels, [r["wall"] for r in small], color=color)
ax[0].set_title(f"Time, {audio_min:.0f} min of audio")
ax[0].set_ylabel("seconds")

ax[1].bar(labels, speedup, color=color)
ax[1].axhline(16, color="k", ls="--", alpha=0.4)
ax[1].text(0.02, 16.3, "ideal for 16 workers", fontsize=8, alpha=0.6)
ax[1].set_title("Speedup vs 1 core")
ax[1].set_ylim(0, 18)

ax[2].bar(labels, eff, color=color)
ax[2].set_title("Efficiency (speedup / workers)")
ax[2].set_ylim(0, 1.05)

# 300-hour job: 1-core time from the measured per-core rate, parallel runs measured
rate = base["audio"] / base["wall"]                      # audio seconds per wall second
t1 = big[0]["audio"] / rate / 60                         # minutes
bars = [("1 core\n(extrapolated)", t1, True)] + [
    (f"{r['procs']}x{r['threads']}", r["wall"] / 60, False) for r in sorted(big, key=lambda r: -r["wall"])]
for i, (name, minutes, est) in enumerate(bars):
    ax[3].bar(name, minutes, color="tab:gray" if est else color, hatch="//" if est else None)
    ax[3].text(i, minutes + 1, f"{minutes:.1f} min", ha="center", fontsize=8)
ax[3].set_title(f"{big[0]['audio'] / 3600:.0f}-hour corpus ({big[0]['files']:,} files)")
ax[3].set_ylabel("minutes")
ax[3].set_ylim(0, t1 * 1.18)

for a in ax:
    a.grid(axis="y", alpha=0.3)
    a.set_xlabel("MPI procs x OpenMP threads", fontsize=8)
fig.tight_layout()
out = RES / "engine_scaling.png"
fig.savefig(out, dpi=130, bbox_inches="tight")
print("wrote", out, f"(1-core estimate for 300 h: {t1:.1f} min)")
