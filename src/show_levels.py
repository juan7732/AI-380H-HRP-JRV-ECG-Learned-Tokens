"""Draw both levels of cuts of a two-stage H-Net on three recordings, against the marks of each beat.

    uv run python src/show_levels.py runs/two/two-c8x10-s1-best.npz

The file comes from train_hnet.py with two numbers after --chunk. Three validation recordings are drawn:
a normal one, one with atrial fibrillation and one with early (premature ventricular) beats.
Short orange ticks: first-stage cuts. Tall dark ticks: second-stage cuts. Every second-stage cut is also a first-stage cut.
Grey lines: R peaks. Small dots on the trace: the peak of each P wave and T wave. All marks from PTB-XL+ (lead II).
Writes figures/levels-<run>.png.
"""

import ast
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ecg_data import PTBXL, RATE, decode, load_encoded

BLUE, ORANGE, DARK, GREY, GRID = "#2a78d6", "#eb6834", "#1f1e1c", "#52514e", "#e1e0d9"
WANTED = {"NORM": "normal ECG", "AFIB": "atrial fibrillation", "PVC": "early ventricular beats"}

path = Path(sys.argv[1])
saved = np.load(path)
ids, first, second = saved["val_ecg_id"], saved["val_cuts"], saved["val_cuts_stage2"]
run = path.name.replace("-best.npz", "")

levels, all_ids, _, points = load_encoded()
row_of = {int(ecg_id): row for row, ecg_id in enumerate(all_ids)}
codes = pd.read_csv(PTBXL / "ptbxl_database.csv", index_col="ecg_id").scp_codes.apply(ast.literal_eval)

seconds = np.arange(first.shape[1]) / RATE
fig, axes = plt.subplots(len(WANTED), 1, figsize=(13, 3.1 * len(WANTED)))
for ax, (code, name) in zip(axes, WANTED.items()):
    row = next(i for i, ecg_id in enumerate(ids) if code in codes[int(ecg_id)])  # the first validation recording with this statement
    ecg_id = int(ids[row])
    signal = decode(levels[row_of[ecg_id], : first.shape[1]])
    low, high = signal.min(), signal.max()
    span = high - low
    ax.plot(seconds, signal, color=BLUE, linewidth=1.1)
    for peak in points[ecg_id].get("R peak", []):
        ax.axvline(peak / RATE, color=GREY, linewidth=0.8, alpha=0.4)
    for kind, colour in [("p-wave peak", GREY), ("t-wave peak", GREY)]:
        where = [p for p in points[ecg_id].get(kind, []) if p < len(signal)]
        ax.plot(np.array(where) / RATE, signal[where], "o", color=colour, markersize=3)
    ax.vlines(seconds[first[row]], low - 0.16 * span, low - 0.05 * span, color=ORANGE, linewidth=0.9)
    ax.vlines(seconds[second[row]], low - 0.34 * span, low - 0.05 * span, color=DARK, linewidth=1.6)
    ax.set_title(f"Recording {ecg_id}, {name} ({code}): {int(first[row].sum())} first-stage cuts (orange), {int(second[row].sum())} second-stage cuts (dark). "
                 f"{len(points[ecg_id].get('R peak', []))} R peaks (grey lines)", loc="left", fontsize=10.5)
    ax.set_ylabel("mV", color=GREY)
    ax.margins(x=0)
    ax.grid(color=GRID, linewidth=0.6)
    ax.tick_params(colors=GREY)
    for side in ax.spines.values():
        side.set_color(GRID)
axes[-1].set_xlabel("seconds", color=GREY)
fig.suptitle(f"{run}, best checkpoint (step {int(saved['step'])}): where each stage cut. Dots: P wave and T wave peaks", x=0.01, ha="left", fontsize=11.5)
fig.tight_layout()
Path("figures").mkdir(exist_ok=True)
fig.savefig(f"figures/levels-{run}.png", dpi=150)
print(f"wrote figures/levels-{run}.png")
