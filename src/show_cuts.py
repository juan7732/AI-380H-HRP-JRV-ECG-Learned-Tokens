"""Draw where an H-Net cut a few validation recordings, next to the heartbeats. A first look, not the final measure.

    uv run python src/show_cuts.py runs/cloud/hnet-c8-cuts.npz            the last saved step
    uv run python src/show_cuts.py runs/cloud/hnet-c8-cuts.npz 400        a given step

The file comes from train_hnet.py. Writes figures/cuts-<run>-step-<step>.png and prints a rough count
of how many cuts fall near an R peak, against how many would by chance.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ecg_data import RATE, decode, load_encoded

BLUE, ORANGE, GREY, GRID = "#2a78d6", "#eb6834", "#52514e", "#e1e0d9"
NEAR = 5        # "near a beat" means within this many samples of an R peak (50 milliseconds)
SHOWN = [0, 1, 2, 3]  # which of the saved recordings to draw

path = Path(sys.argv[1])
saved = np.load(path)
steps = sorted(name for name in saved.files if name.startswith("step_"))
step = f"step_{int(sys.argv[2]):06d}" if len(sys.argv) > 2 else steps[-1]
cuts, ids = saved[step], saved["ecg_id"]  # cuts: (recordings, 999), True where a new chunk starts
run = path.name.replace("-cuts.npz", "")

levels, all_ids, _, points = load_encoded()
row_of = {int(ecg_id): row for row, ecg_id in enumerate(all_ids)}

# A rough count over all saved recordings. Position 0 is always a cut, so it is left out.
near_beat = np.zeros_like(cuts)
for row, ecg_id in enumerate(ids):
    for peak in points[int(ecg_id)].get("R peak", []):
        near_beat[row, max(peak - NEAR, 0) : peak + NEAR + 1] = True
real_cuts = cuts.copy()
real_cuts[:, 0] = False
print(f"{run}, {step}: {len(ids)} recordings, one cut every {cuts.size / cuts.sum():.1f} samples on average")
print(f"share of all samples within {NEAR} of an R peak: {near_beat.mean() * 100:.1f}%  (what evenly spread cuts would score)")
print(f"share of cuts within {NEAR} of an R peak:        {near_beat[real_cuts].mean() * 100:.1f}%")
peaks_total = sum(len(points[int(i)].get('R peak', [])) for i in ids)
peaks_hit = sum(real_cuts[row, max(p - NEAR, 0) : p + NEAR + 1].any() for row, i in enumerate(ids) for p in points[int(i)].get("R peak", []))
print(f"R peaks with at least one cut within {NEAR}:      {peaks_hit / peaks_total * 100:.1f}%")

seconds = np.arange(cuts.shape[1]) / RATE
fig, axes = plt.subplots(len(SHOWN), 1, figsize=(13, 2.6 * len(SHOWN)))
for ax, row in zip(axes, SHOWN):
    ecg_id = int(ids[row])
    signal = decode(levels[row_of[ecg_id], : cuts.shape[1]])
    low, high = signal.min(), signal.max()
    ax.plot(seconds, signal, color=BLUE, linewidth=1.1)
    for peak in points[ecg_id].get("R peak", []):
        ax.axvline(peak / RATE, color=GREY, linewidth=0.8, alpha=0.45)
    ax.vlines(seconds[cuts[row]], low - 0.22 * (high - low), low - 0.06 * (high - low), color=ORANGE, linewidth=1.0)
    ax.set_title(f"Recording {ecg_id}: {int(cuts[row].sum())} cuts (orange ticks). Grey lines: R peaks from PTB-XL+", loc="left", fontsize=10.5)
    ax.set_ylabel("mV", color=GREY)
    ax.margins(x=0)
    ax.grid(color=GRID, linewidth=0.6)
    ax.tick_params(colors=GREY)
    for side in ax.spines.values():
        side.set_color(GRID)
axes[-1].set_xlabel("seconds", color=GREY)
fig.suptitle(f"{run}, {step.replace('_', ' ').replace(' 0', ' ').replace(' 0', ' ')}", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
Path("figures").mkdir(exist_ok=True)
out = f"figures/cuts-{run}-{step.replace('_', '-')}.png"
fig.savefig(out, dpi=140)
print("wrote", out)
