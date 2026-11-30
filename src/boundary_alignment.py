"""Do the cuts fall on heartbeats? The project's main measure (issues #13 and #14).

    uv run python src/boundary_alignment.py runs/batch3/*-best.npz
    uv run python src/boundary_alignment.py --encoding 256 runs/batch2/*-best.npz      the runs of Nov 26
    uv run python src/boundary_alignment.py --stage 2 --all-marks runs/two/*-best.npz  the second stage of two-stage runs, against every kind of mark

Each file comes from train_hnet.py: the cuts a model made on every test recording, from the checkpoint
that was best on validation. For every run this prints and saves two numbers:

  near       of the model's cuts, the share that lie within TOLERANCE samples of a beat mark
  reached    of the beat marks, the share that have at least one cut within TOLERANCE samples

and the same two numbers for cuts placed without looking at the signal, as many per recording as the model made:

  even       equally spaced, starting at a random offset
  random     anywhere, with equal chance

and for one rule that does look at the signal but has learned nothing:

  jumps      at the largest sample-to-sample changes in that recording

The beat mark is the R peak, and separately the start of the QRS complex. Both come from PTB-XL+ (lead II).
Writes boundary-alignment.csv next to the first file given. results_table.py averages these rows over seeds.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_data import TEST_FOLD, load_encoded

TOLERANCE = 5   # samples: 50 milliseconds either side. Agreed by the author on Nov 26, 2026.
DRAWS = 20      # how many times the even and random cuts are redrawn; their numbers are averages
MARKS = ["R peak", "QRS onset"]
ALL_MARKS = ["p-wave onset", "p-wave peak", "p-wave offset", "QRS onset", "Q peak", "R peak", "S peak", "QRS offset",
             "L point (for STEMI)", "t-wave onset", "t-wave peak", "t-wave offset"]  # the twelve kinds PTB-XL+ gives, in the order they occur in a beat


def near_and_reached(cuts, marks):
    """cuts: (recordings, positions) True where a chunk starts. marks: one list of positions per recording."""
    near = np.zeros_like(cuts)
    reached, total = 0, 0
    for row, positions in enumerate(marks):
        for p in positions:
            low, high = max(p - TOLERANCE, 0), p + TOLERANCE + 1
            near[row, low:high] = True
            reached += cuts[row, low:high].any()
            total += 1
    return near[cuts].mean() * 100, reached / total * 100


def placed_blindly(counts, length, how, rng):
    """Cuts that ignore the signal: for each recording, as many as the model made there."""
    cuts = np.zeros((len(counts), length), dtype=bool)
    for row, count in enumerate(counts):
        if count == 0:
            continue
        if how == "even":
            spacing = length / count
            where = (rng.uniform(0, spacing) + np.arange(count) * spacing).astype(int)
        else:
            where = rng.choice(length, size=count, replace=False)
        cuts[row, where] = True
    return cuts


def at_largest_jumps(counts, jump):
    """For each recording, cuts at its `count` largest sample-to-sample changes. A one-line rule, no learning."""
    cuts = np.zeros(jump.shape, dtype=bool)
    order = np.argsort(-jump, axis=1)
    for row, count in enumerate(counts):
        cuts[row, order[row, :count]] = True
    return cuts


def measure(paths, encoding="1024", marks_wanted=MARKS, stage=1):
    """One row per run and kind of mark. encoding says which signal the largest-jumps rule looks at: the one the runs were trained on.

    stage 2 measures the second stage's cuts of a two-stage run. Its even, random and largest-jumps cuts are as many as that stage made.
    """
    levels, all_ids, fold, points = load_encoded(encoding)
    test_rows = np.flatnonzero(fold == TEST_FOLD)  # the test recordings, in the order train_hnet.py saved their cuts
    rng = np.random.default_rng(0)
    rows = []
    for path in sorted(paths):
        saved = np.load(path)
        cuts, ids = saved["test_cuts" if stage == 1 else "test_cuts_stage2"].copy(), saved["test_ecg_id"]
        cuts[:, 0] = False  # every recording starts with a cut by definition; it says nothing about the signal
        counts = cuts.sum(axis=1)
        assert (all_ids[test_rows] == ids).all(), "the cuts are not in the order of the test fold"
        # Marks per row. With twelve leads every row is one lead of one recording and points is a list in row order.
        marks_of = [points[row] if isinstance(points, list) else points[int(all_ids[row])] for row in test_rows]
        for kind in marks_wanted:
            marks = [[p for p in found.get(kind, []) if p < cuts.shape[1]] for found in marks_of]
            near, reached = near_and_reached(cuts, marks)
            row = {"run": Path(path).name.replace("-best.npz", ""), "best step": int(saved["step"]), "test bits": round(float(saved["test_bits"]), 3),
                   "samples per cut": round(cuts.size / cuts.sum(), 1), "mark": kind, "near": round(near, 1), "reached": round(reached, 1)}
            for how in ["even", "random"]:
                draws = [near_and_reached(placed_blindly(counts, cuts.shape[1], how, rng), marks) for _ in range(DRAWS)]
                row[f"near, {how}"], row[f"reached, {how}"] = np.round(np.mean(draws, axis=0), 1)
            signal = levels[test_rows, : cuts.shape[1]].astype(int)
            jump = np.abs(np.diff(signal, axis=1, prepend=signal[:, :1]))  # how far each sample is from the one before
            row["near, jumps"], row["reached, jumps"] = np.round(near_and_reached(at_largest_jumps(counts, jump), marks), 1)
            rows.append(row)
    return pd.DataFrame(rows)[["run", "best step", "test bits", "samples per cut", "mark", "near", "near, even", "near, random", "near, jumps", "reached", "reached, even", "reached, random", "reached, jumps"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", help="the -best.npz files written by train_hnet.py")
    parser.add_argument("--encoding", default="1024", help="the encoding the runs were trained on: 1024, 256 or curved")
    parser.add_argument("--stage", type=int, default=1, help="2: the second stage's cuts of two-stage runs")
    parser.add_argument("--all-marks", action="store_true", help="every kind of mark PTB-XL+ gives, not only the R peak and the start of the QRS")
    args = parser.parse_intermixed_args()
    per_second = 500 if args.encoding == "500hz" else 100
    TOLERANCE = TOLERANCE * per_second // 100  # the same 50 ms at either rate: 5 samples at 100 per second, 25 at 500
    table = measure(args.files, args.encoding, ALL_MARKS if args.all_marks else MARKS, args.stage)
    print(f"test fold, tolerance {TOLERANCE} samples ({TOLERANCE * 1000 // per_second} ms). All numbers except the first four columns are percentages.")
    print(table.to_string(index=False))
    name = "boundary-alignment" + ("-stage2" if args.stage == 2 else "") + ("-all-marks" if args.all_marks else "") + ".csv"
    table.to_csv(Path(args.files[0]).parent / name, index=False)
