"""One table for all models of a batch, averaged over seeds (issues #14 and #16).

    uv run python src/results_table.py runs/batch3                    the three-seed batch on 1,024 levels
    uv run python src/results_table.py runs/batch2 --encoding 256     the batch of Nov 26, one run per model
    uv run python src/results_table.py runs/two --all-marks           two-stage runs: also each stage against every kind of mark

Reads what the training scripts and probe.py saved in that folder:
    <name>-best.npz      the cuts on the test fold (chunked models), measured with boundary_alignment.py
    <name>.log           parameters, seconds per step, and the test loss of the best checkpoint
    probe-scores.csv     the diagnosis probe, if it has been run on these models

Runs named <model>-s<seed> are grouped by model. Each cell is the average over the seeds, and after the
plus-or-minus sign the standard deviation across seeds: how much the number moves when nothing changes
but the starting weights and the order of the batches. Writes results-table.csv into the folder.
"""

import argparse
import re
from pathlib import Path

import pandas as pd

from boundary_alignment import ALL_MARKS, measure


def from_log(path):
    """Parameters, the last seconds per step, and the best checkpoint's step and losses, read from a run's log."""
    text = path.read_text()
    best = re.search(r"best step (\d+): validation ([\d.]+)(?: \(chunk [\d., ]+\))?, test ([\d.]+)", text)
    if best is None:
        return None  # the run did not finish
    return {"run": path.stem, "parameters, millions": int(re.search(r"([\d,]+) parameters", text).group(1).replace(",", "")) / 1e6,
            "seconds per step": float(re.findall(r"([\d.]+) s/step", text)[-1]),
            "best step": int(best.group(1)), "validation bits": float(best.group(2)), "test bits": float(best.group(3))}


def marks_table(folder, encoding):
    """Each stage's cuts against every kind of mark, averaged over seeds. For two-stage runs."""
    files = sorted(folder.glob("*-best.npz"))
    for stage in [1, 2]:
        rows = measure(files, encoding, ALL_MARKS, stage)
        rows["model"] = rows.run.str.replace(r"-s\d+$", "", regex=True)
        columns = ["samples per cut", "near", "near, even", "near, jumps", "reached", "reached, even", "reached, jumps"]
        table = rows.groupby(["model", "mark"], sort=False)[columns].mean().round(1)
        table.to_csv(folder / f"marks-stage{stage}.csv")
        print(f"\nstage {stage} cuts against each kind of mark, averaged over seeds (percentages; tolerance 50 ms)")
        print(table.to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--encoding", default="1024", help="the encoding the runs were trained on")
    parser.add_argument("--all-marks", action="store_true", help="for two-stage runs: also print each stage's cuts against every kind of mark")
    args = parser.parse_args()
    folder = Path(args.folder)

    runs = pd.DataFrame([row for row in map(from_log, sorted(folder.glob("*.log"))) if row]).set_index("run")
    cuts = measure(sorted(folder.glob("*-best.npz")), args.encoding)
    cuts = cuts[cuts.mark == "R peak"].set_index("run").drop(columns=["mark", "best step", "test bits"])
    runs = runs.join(cuts)
    if (folder / "probe-scores.csv").exists():
        probe = pd.read_csv(folder / "probe-scores.csv").pivot(index="model", columns="vector", values="average")
        runs = runs.join(probe.rename(columns={"chunks": "probe AUROC, chunks", "chunks_weighted": "probe AUROC, chunks by length", "samples": "probe AUROC, samples"})
                         .drop(columns=["numbers"], errors="ignore"))
    runs.to_csv(folder / "results-by-run.csv")

    runs["model"] = runs.index.str.replace(r"-s\d+$", "", regex=True)
    grouped = runs.groupby("model")
    average, spread, seeds = grouped.mean(), grouped.std(), grouped.size()
    digits = {"parameters, millions": 1, "seconds per step": 2, "best step": 0, "validation bits": 3, "test bits": 3, "samples per cut": 1}
    table = pd.DataFrame({"seeds": seeds})
    for column in average.columns:
        d = digits.get(column, 3 if "AUROC" in column else 1)
        table[column] = [("" if pd.isna(a) else f"{a:.{d}f}") + ("" if pd.isna(s) or column == "parameters, millions" else f" ± {s:.{d}f}") for a, s in zip(average[column], spread[column])]
    chunk = lambda name: int(re.search(r"-c(\d+)", name).group(1)) if re.search(r"-c(\d+)", name) else 0
    table = table.loc[sorted(table.index, key=lambda name: (not name.startswith("hnet"), not name.startswith("fixed"), chunk(name), name))]  # learned cuts, fixed cuts, plain
    table.to_csv(folder / "results-table.csv")
    print(table.T.to_string())
    if args.all_marks:
        marks_table(folder, args.encoding)


if __name__ == "__main__":
    main()
