"""The rotated profile: a beat described by its voltages, not by its moments. No model is trained here.

Juan's idea (Nov 27): turn the trace a quarter turn, so the steps along the axis are voltages, and do it once per beat.
For each beat this file builds two columns of numbers, one entry per voltage step:

    how long    the share of the beat the signal spends at that voltage
    when        where in the beat (0 = its start, 1 = its end) the signal is at that voltage, on average

A recording's vector is the average of these over its beats, and optionally how much the beats differ (the standard
deviation over beats). The vector goes to the same classifier as the probe (probe.py): logistic regression per class,
C chosen on fold 9, AUROC reported on fold 10 with a resampling interval.

What counts as a beat is the thing being tested, so four ways of cutting the recording are compared:

    whole recording       no cuts at all: one profile for the 10 seconds
    even pieces           a cut every 77 samples, the length of the model's pieces, with no knowledge of the beat
    R peak marks          from one R peak to the next, using the PTB-XL+ marks
    the model's cuts      the second-stage cuts of a two-stage H-Net, about one per beat

    python rotated_profile.py cuts checkpoints/two-c8x10-s2-best.pt      on the GPU: the cuts for every recording
    uv run python src/rotated_profile.py score runs/rotated/*.npz            on the laptop
    uv run python src/rotated_profile.py score --labels rhythm runs/rotated/*.npz

The training runs saved the cuts for folds 9 and 10 only. The classifier is fitted on folds 1 to 8, so "cuts" runs
the model once more over every recording.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_data import TEST_FOLD, TRAIN_FOLDS, VAL_FOLD, ZERO_LEVEL, load_encoded
from probe import RESAMPLES, aurocs, diagnostic_labels, fit_and_score, rhythm_labels, settings_of

OUT = Path("runs/rotated")
STEP = 4                   # one voltage step of the profile is 4 levels: 1/16 mV
LOWEST = ZERO_LEVEL - 96   # -1.5 mV. Anything lower is counted in the first step
STEPS = 64                 # so the profile runs from -1.5 mV to +2.5 mV; anything higher is counted in the last step
EVEN = 77                  # samples per piece for "even pieces": the chunk length of the fixed-cut two-stage model


def cuts(args):
    """Run each two-stage model over every recording and save where its second stage cut."""
    import torch

    from train_hnet import build_model

    levels, ecg_id, _, _ = load_encoded()
    inputs = torch.from_numpy(levels[:, :-1].astype(np.int64)).cuda()  # 999 samples, as in training
    OUT.mkdir(parents=True, exist_ok=True)
    for path in args.files:
        saved = torch.load(path, map_location="cuda", weights_only=False)
        settings = settings_of(path, saved)
        model = build_model(settings["cuts"], settings["chunk"], 1024, settings.get("scale", 1), settings.get("gaps", False))
        model.load_state_dict(saved["model"])
        model.eval()
        found = []
        for start in range(0, len(inputs), 256):
            batch = inputs[start : start + 256]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(batch, mask=torch.ones_like(batch, dtype=torch.bool))
            stage1 = output.bpred_output[0].boundary_mask
            which_chunk = stage1.long().cumsum(dim=1) - 1  # a second-stage cut, placed on the samples as train_hnet.py does
            found.append((stage1 & output.bpred_output[1].boundary_mask.gather(1, which_chunk)).cpu().numpy())
        found = np.concatenate(found)
        name = Path(path).name.replace("-best.pt", "")
        np.savez_compressed(OUT / f"{name}.npz", ecg_id=ecg_id, stage2=found)
        print(f"{name}: one second-stage cut every {found.size / found.sum():.1f} samples over {len(found)} recordings", flush=True)


def profile(steps, starts):
    """One recording's profile from its beats. steps: the voltage step of every sample. starts: the first sample of each beat.

    Returns four columns of STEPS numbers: how long (average over beats), when (average), and the spread over beats of each.
    """
    how_long, when = [], []
    for start, stop in zip(starts[:-1], starts[1:]):
        if stop - start < 2:
            continue
        beat = steps[start:stop]
        count = np.bincount(beat, minlength=STEPS)
        position = np.linspace(0, 1, len(beat))  # 0 at the beat's first sample, 1 at its last
        with np.errstate(invalid="ignore"):
            when.append(np.bincount(beat, weights=position, minlength=STEPS) / count)  # not a number where the beat never visits a step
        how_long.append(count / len(beat))
    if not how_long:
        return np.full(4 * STEPS, np.nan)
    how_long, when = np.array(how_long), np.array(when)
    seen = ~np.isnan(when)
    visits = np.maximum(seen.sum(axis=0), 1)
    when_mean = np.where(seen.any(axis=0), np.where(seen, when, 0).sum(axis=0) / visits, np.nan)  # over the beats that visit the step
    when_spread = np.sqrt(np.where(seen, (when - when_mean) ** 2, 0).sum(axis=0) / visits)
    return np.concatenate([how_long.mean(axis=0), when_mean, how_long.std(axis=0), np.where(seen.any(axis=0), when_spread, np.nan)])


def score(args):
    labels, fold = diagnostic_labels() if args.labels == "diagnostic" else rhythm_labels()
    labels = labels[labels.any(axis=1)]
    fold = fold[labels.index].to_numpy()
    classes = list(labels.columns)
    y = labels.to_numpy()
    test_y = y[fold == TEST_FOLD]
    rng = np.random.default_rng(0)
    draws = [rng.integers(len(test_y), size=len(test_y)) for _ in range(RESAMPLES)]

    levels, ecg_id, _, points = load_encoded()
    row_of = {int(e): row for row, e in enumerate(ecg_id)}
    rows_wanted = [row_of[int(e)] for e in labels.index]
    steps = np.clip((levels[:, :-1].astype(int) - LOWEST) // STEP, 0, STEPS - 1)  # the voltage step of every sample
    length = steps.shape[1]

    # Where each recording's beats start, for every way of cutting.
    ways = {
        "whole recording": [np.array([0, length])] * len(steps),
        "even pieces": [np.arange(0, length + 1, EVEN)] * len(steps),
        "R peak marks": [np.array(points[int(e)].get("R peak", []), dtype=int) for e in ecg_id],
    }
    for path in sorted(args.files):
        saved = np.load(path)
        assert (saved["ecg_id"] == ecg_id).all()
        ways[f"cuts of {Path(path).stem}"] = [np.flatnonzero(c) for c in saved["stage2"]]

    table = []
    for way, starts in ways.items():
        beats = np.mean([max(len(starts[r]) - 1, 0) for r in rows_wanted])
        full = np.array([profile(steps[r], starts[r]) for r in rows_wanted])
        how_long, when, spread = full[:, :STEPS], full[:, STEPS : 2 * STEPS], full[:, 2 * STEPS :]
        kinds = {"how long": how_long, "how long and when": np.hstack([how_long, when]), "how long, when, and how beats differ": np.hstack([how_long, when, spread])}
        if way == "whole recording":
            kinds = {"how long": how_long}  # with one piece there is no "when in the beat" and nothing to differ
        for kind, x in kinds.items():
            x = x[:, ~np.isnan(x[np.isin(fold, TRAIN_FOLDS)]).all(axis=0)]  # a voltage step no training recording visits is dropped
            c, on_validation, test_scores = fit_and_score(x, y, fold)
            a = aurocs(test_y, test_scores, draws)
            low, high = np.percentile(a[1:, -1], [2.5, 97.5])
            table.append({"beats from": way, "profile": kind, "pieces per recording": round(beats, 1), "width": x.shape[1], "C": c, "validation": round(on_validation, 4),
                          **{name: round(a[0, k], 4) for k, name in enumerate(classes)}, "average": round(a[0, -1], 4), "low": round(low, 4), "high": round(high, 4)})
            print("{0:28s} {1:38s} pieces {2:>5}  C {3:<5} | ".format(way, kind, round(beats, 1), c) + "  ".join(f"{name} {table[-1][name]:.3f}" for name in classes)
                  + f" | average {a[0, -1]:.3f} ({low:.3f} to {high:.3f})", flush=True)
    suffix = "" if args.labels == "diagnostic" else "-" + args.labels
    pd.DataFrame(table).to_csv(OUT / f"rotated-scores{suffix}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("half", choices=["cuts", "score"])
    parser.add_argument("files", nargs="*", help="cuts: two-stage checkpoints. score: the files cuts wrote")
    parser.add_argument("--labels", default="diagnostic", choices=["diagnostic", "rhythm"])
    args = parser.parse_intermixed_args()
    cuts(args) if args.half == "cuts" else score(args)
