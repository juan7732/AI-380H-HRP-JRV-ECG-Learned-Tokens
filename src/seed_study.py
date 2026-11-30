"""Read the seed study: which part of the beat does each run's second stage settle on, and what decides it?

    uv run python src/seed_study.py runs/grid

The folder holds the runs of run_seeds.sh: the two-stage H-Net on lead II, trained with every combination of
starting weights (w) and batch order (o), named grid-w<w>-o<o>, plus exact repeats of one cell (grid-w1-o1-r2, ...).

For every run the second-stage cuts on the test fold are compared with each kind of mark PTB-XL+ gives. The run's
"landmark" is the mark that the largest share of its cuts lie within 50 ms of. Marks that sit close together are
grouped: the QRS complex (its start, Q, R, S, its end), the P wave, the T wave.

Prints and writes runs/<folder>/seed-study.csv (one row per run), then:
  the grid of landmarks, one row per set of starting weights and one column per batch order
  how often each landmark wins, and whether runs with different landmarks differ in anything else
  figures/seed-study.png: the grid as a picture, with the share of R peaks reached in each cell
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from boundary_alignment import ALL_MARKS, measure

GROUP = {"p-wave onset": "P wave", "p-wave peak": "P wave", "p-wave offset": "P wave",
         "QRS onset": "QRS", "Q peak": "QRS", "R peak": "QRS", "S peak": "QRS", "QRS offset": "QRS",
         "L point (for STEMI)": "T wave", "t-wave onset": "T wave", "t-wave peak": "T wave", "t-wave offset": "T wave"}
COLOUR = {"QRS": "#2a78d6", "T wave": "#eb6834", "P wave": "#1d9a6c"}


def main():
    folder = Path(sys.argv[1])
    marks = measure(sorted(folder.glob("grid-*-best.npz")), "1024", ALL_MARKS, stage=2)

    rows = []
    for run, mine in marks.groupby("run"):
        best = mine.loc[mine.near.idxmax()]  # the mark most of this run's second-stage cuts are near
        r_peak = mine[mine.mark == "R peak"].iloc[0]
        cell = re.match(r"grid-w(\d+)-o(\d+)(?:-r(\d+))?", run)
        rows.append({"run": run, "weights": int(cell.group(1)), "order": int(cell.group(2)), "repeat": int(cell.group(3) or 1),
                     "landmark": GROUP[best.mark], "nearest mark": best.mark, "near it": best.near, "near, even": best["near, even"],
                     "near R peak": r_peak.near, "R peaks reached": r_peak.reached, "reached, jumps": r_peak["reached, jumps"],
                     "samples per cut": best["samples per cut"], "test bits": best["test bits"], "best step": best["best step"]})
    table = pd.DataFrame(rows)

    # The probe and the fine-tuning, if they have been scored for this folder.
    for name, file, column in [("probe diagnostic, stage-2 chunks", "probe-scores.csv", "chunks_stage2"), ("probe rhythm, stage-2 chunks", "probe-scores-rhythm.csv", "chunks_stage2"),
                               ("probe diagnostic, per sample", "probe-scores.csv", "samples"), ("probe rhythm, per sample", "probe-scores-rhythm.csv", "samples")]:
        if (folder / file).exists():
            scores = pd.read_csv(folder / file)
            table[name] = table.run.map(scores[scores.vector == column].set_index("model").average)
    for labels in ["diagnostic", "rhythm"]:
        if (folder / "finetune" / f"finetune-scores-{labels}.csv").exists():
            scores = pd.read_csv(folder / "finetune" / f"finetune-scores-{labels}.csv")
            table[f"fine-tuned {labels}"] = table.run.map(scores.assign(model=scores.run.str.replace(f"-{labels}", "")).set_index("model").average)
    table.to_csv(folder / "seed-study.csv", index=False)

    grid = table[table.repeat == 1]
    print(f"{len(grid)} runs in the grid, {len(table) - len(grid)} exact repeats\n")
    print("landmark of the second-stage cuts: one row per set of starting weights, one column per batch order")
    print(grid.pivot(index="weights", columns="order", values="landmark").to_string(), "\n")
    print("the exact repeats of weights 1, order 1:")
    print(table[(table.weights == 1) & (table.order == 1)][["run", "landmark", "nearest mark", "near it", "R peaks reached", "test bits"]].to_string(index=False), "\n")

    # Does a landmark follow the starting weights, or the batch order? Count how many rows and columns are all one landmark.
    same_weights = sum(grid[grid.weights == w].landmark.nunique() == 1 for w in grid.weights.unique())
    same_order = sum(grid[grid.order == o].landmark.nunique() == 1 for o in grid.order.unique())
    print(f"sets of starting weights that always give the same landmark: {same_weights} of {grid.weights.nunique()}")
    print(f"batch orders that always give the same landmark: {same_order} of {grid.order.nunique()}\n")

    numbers = [c for c in table.columns if c in ["near it", "R peaks reached", "samples per cut", "test bits", "best step"] or c.startswith(("probe", "fine-tuned"))]
    print("how many runs chose each landmark:", grid.groupby("landmark").size().to_dict())
    print("by landmark (mean and standard deviation over the runs that chose it):")
    print(grid.groupby("landmark")[numbers].agg(["mean", "std"]).round(3).T.to_string())

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for _, row in grid.iterrows():
        ax.add_patch(plt.Rectangle((row.order - 0.5, row.weights - 0.5), 1, 1, color=COLOUR[row.landmark], alpha=0.85, ec="white", lw=2))
        ax.text(row.order, row.weights, f"{row['R peaks reached']:.0f}%", ha="center", va="center", color="white", fontsize=10)
    ax.set_xlim(0.5, grid.order.max() + 0.5); ax.set_ylim(grid.weights.max() + 0.5, 0.5)
    ax.set_xticks(range(1, grid.order.max() + 1)); ax.set_yticks(range(1, grid.weights.max() + 1))
    ax.set_xlabel("batch order (seed)"); ax.set_ylabel("starting weights (seed)")
    ax.set_title("Where the second stage puts its one cut per beat, in 49 runs that differ only in their seeds\n"
                 "In each cell: the share of R peaks with a second-stage cut within 50 ms", loc="left", fontsize=10.5)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.85) for c in COLOUR.values()], labels=list(COLOUR), frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    for side in ax.spines.values():
        side.set_visible(False)
    fig.tight_layout()
    Path("figures").mkdir(exist_ok=True)
    fig.savefig("figures/seed-study.png", dpi=150)
    print("\nwrote figures/seed-study.png and", folder / "seed-study.csv")


if __name__ == "__main__":
    main()
