"""The diagnosis probe (issue #15): is what a model learned from the raw signal useful for recognising heart conditions?

Two halves, because the trained models live on the rented GPU and the classifiers are fitted on the laptop.

    python probe.py vectors checkpoints/*-best.pt                    on the GPU: one file of vectors per model
    python probe.py vectors --untrained checkpoints/plain-wide-best.pt   the same network with fresh starting weights
    uv run python src/probe.py score runs/batch2/probe/*.npz            on the laptop: fit the classifiers and print the scores
    uv run python src/probe.py score --labels rhythm runs/two/probe/*.npz    the same for rhythm statements (a second probe, added Nov 27)

vectors: every recording goes through the frozen model once and becomes one vector, in up to three ways:

    samples          the last layer before the output layer, averaged over the samples. Every model has this.
    chunks           what the inner network hands back, one vector per chunk, averaged over the chunks. Chunked models only.
    chunks_weighted  the same, with each chunk counted in proportion to its length in samples.
    chunks_stage2, chunks_stage2_weighted    the same two for the second stage of a two-stage model.

For samples, chunks and chunks_stage2 two more vectors are kept beside the average: how much the vectors vary along the
recording (standard deviation) and their largest value (maximum). An average hides one odd beat among normal ones; these keep some of it.
score reports them as a third probe, "with spread": the average, the variation and the maximum side by side.

A chunked model also says something by where it cuts. For each stage five numbers are kept per recording: how many
chunks there are, and their average length, the variation of their length, the shortest and the longest, in samples.
score reports "with timing" (the average vector and these five numbers) and "timing alone" (the five numbers only).

score: for each file and each kind of vector, a logistic regression per class. The classes are the five diagnostic
    classes, or with --labels rhythm the rhythm statements that at least 30 test recordings carry.
    Fitted on folds 1 to 8. Its one setting (C) is chosen on fold 9. The numbers reported are from fold 10.
    The score is AUROC: take one recording that has the condition and one that does not, at random; AUROC is the
    chance that the classifier gives the first one the higher score. 0.5 is guessing, 1.0 is perfect.

vectors writes runs/probe/<name>.npz on the GPU machine (or into --out); copy them into a batch's folder on the laptop (runs/<batch>/probe/).
score writes probe-scores.csv and probe-pairs.csv into the batch's folder, next to the probe folder (probe-scores-rhythm.csv for rhythm).
"""

import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_data import ENCODINGS, PTBXL, RATE, TEST_FOLD, TRAIN_FOLDS, VAL_FOLD, decode, load_encoded

OUT = Path("runs/probe")
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]  # normal, heart attack, ST/T changes, conduction disturbance, hypertrophy
RHYTHM_MINIMUM = 30                            # a rhythm statement is scored only if at least this many test recordings carry it
C_VALUES = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]  # strengths of regularisation to try; smaller means a more cautious classifier
# Until Nov 27 the list started at 0.01. The author's audit found that the wide twelve-lead vectors (3,072 and 6,144 numbers)
# were choosing 0.01, the edge of the list, and the larger models were held back by it. The lead II tables were made with the
# old list, where the edge was not being chosen; the twelve-lead tables were remade with this one.
RESAMPLES = 1000                               # how many times the test recordings are redrawn for the intervals


# ---------------------------------------------------------------------------
# Half 1, on the GPU: one vector per recording from a frozen model.

def settings_of(path, saved):
    """How the model in a checkpoint was built. Checkpoints from Nov 26 did not store this, so it is read from the name."""
    if "settings" in saved:
        return saved["settings"]
    name = Path(path).name
    return {"encoding": "curved" if "curved" in name else "256", "cuts": "fixed" if name.startswith("fixed") else "learned",
            "chunk": saved.get("chunk"), "width": 384 if "wide" in name else 256, "layers": 6}


def summaries(x, real):
    """For each recording: the average, the standard deviation and the maximum of its vectors, over real positions only.

    x: (recordings, positions, width). real: (recordings, positions), 1 where the position holds a vector and 0 where it is padding.
    """
    count = real.sum(dim=1)[:, None]
    average = (x * real[:, :, None]).sum(dim=1) / count
    variation = ((x**2 * real[:, :, None]).sum(dim=1) / count - average**2).clamp(min=0).sqrt()
    largest = x.masked_fill(real[:, :, None] == 0, float("-inf")).max(dim=1).values
    return average, variation, largest


def vectors(args):
    import torch

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for path in args.files:
        saved = torch.load(path, map_location=device, weights_only=False)
        settings = settings_of(path, saved)
        encoding = settings["encoding"].replace("+more", "")  # a model trained with extra recordings is probed on PTB-XL's only
        levels, ecg_id, _, points = load_encoded(encoding)
        how_many = ENCODINGS[encoding][0]
        chunked = settings.get("chunk") is not None  # plain models have no chunk setting

        torch.manual_seed(0)
        if chunked:
            from train_hnet import build_model, flag_beats, give_cuts  # needs the H-Net code, which only the rented machine has
            if settings.get("cuts") == "marks":
                levels = flag_beats(levels, ecg_id, points)
            model = build_model(settings["cuts"], settings["chunk"], how_many, settings.get("scale", 1), settings.get("gaps", False), timed=settings.get("timed", False),
                                leads=levels.shape[2] if levels.ndim == 3 else 1)  # 12 when the leads enter the model together
        else:
            from baseline import PlainModel
            model = PlainModel(settings["width"], settings["layers"], how_many).to(device)
        if not args.untrained:
            model.load_state_dict(saved["model"])
        model.eval()

        # Neither model returns its inner vectors, so a hook keeps a copy as they pass through.
        # A hook is a function PyTorch calls every time a layer runs, with the layer's inputs and its output.
        kept = {}
        if chunked:
            output_layer, stage = model.lm_head, model.backbone
            for name in ["chunks", "chunks_stage2"]:  # the networks that run on chunks, the outer stage first
                if hasattr(stage, "routing_module"):   # only a network that cuts has another one inside it
                    stage = stage.main_network
                    stage.register_forward_hook(lambda layer, inputs, output, name=name: kept.update({name: output[0]}))
        else:
            output_layer = model.to_scores
        output_layer.register_forward_hook(lambda layer, inputs, output: kept.update(samples=inputs[0]))

        found = {}  # kind of vector -> one array per batch of recordings

        spread_too = len(levels) < 100_000  # with twelve leads there are 261,588 sequences: only the averages are kept, to keep the files small

        def keep(kind, x, real):
            for name, array in zip([kind, kind + "_std", kind + "_max"], summaries(x, real)):
                if spread_too or name == kind:
                    found.setdefault(name, []).append(array)

        with torch.no_grad():
            for start in range(0, len(levels), 256):
                batch = torch.from_numpy(levels[start : start + 256]).to(device).long()
                if settings.get("cuts") == "marks":  # the beat detector's marks travel with the samples; this hands them to the model
                    batch = give_cuts(model, batch, settings["chunk"][0])
                batch = batch[:, :-1]  # 999 samples, as in training
                if not chunked:
                    model(batch)
                else:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        output = model(batch, mask=torch.ones(batch.shape[:2], dtype=torch.bool, device=device))
                    length = torch.ones(batch.shape[:2], device=device)  # how many samples each position stands for: 1 for a sample
                    for name, router in zip(["chunks", "chunks_stage2"], output.bpred_output):
                        cuts = router.boundary_mask     # True where a chunk starts. First stage: one per sample. Second: one per first-stage chunk
                        chunks = kept[name].float()     # (recordings, most chunks in the batch, 256)
                        count = cuts.sum(dim=1)         # chunks in each recording
                        # A recording with fewer chunks than the longest one is padded with leftover vectors. Leave those out.
                        real = (torch.arange(chunks.shape[1], device=device)[None, :] < count[:, None]).float()
                        keep(name, chunks, real)
                        # Length of each chunk in samples: number the chunks along each recording, then add up the samples carrying each number.
                        which_chunk = cuts.long().cumsum(dim=1) - 1
                        length = torch.zeros_like(real).scatter_add_(1, which_chunk, length)
                        found.setdefault(name + "_weighted", []).append((chunks * length[:, :, None]).sum(dim=1) / batch.shape[1])
                        # The "when": the number of chunks and how long they are. Padding has length 0 and is left out.
                        average = length.sum(dim=1) / count
                        variation = ((length**2).sum(dim=1) / count - average**2).clamp(min=0).sqrt()
                        shortest = length.masked_fill(real == 0, float("inf")).min(dim=1).values
                        found.setdefault(name + "_time", []).append(torch.stack([count.float(), average, variation, shortest, length.max(dim=1).values], dim=1))
                keep("samples", kept["samples"].float(), torch.ones(batch.shape[:2], device=device))

        name = Path(path).name.replace("-best.pt", "").replace(".pt", "") + ("-untrained" if args.untrained else "")
        arrays = {kind: torch.cat(rows).cpu().numpy().astype(np.float32 if kind.endswith("_time") else np.float16) for kind, rows in found.items()}
        np.savez(out / f"{name}.npz", ecg_id=ecg_id, **arrays)
        print(f"{name}: {len(ecg_id)} recordings, width {arrays['samples'].shape[1]}, kinds " + " ".join(arrays), flush=True)


# ---------------------------------------------------------------------------
# Half 2, on the laptop: labels, classifiers, scores.

def diagnostic_labels():
    """One row per recording, one yes or no per class.

    A recording has a class if any of its statements belongs to that class, whatever likelihood is written next to it
    (a likelihood of 0 means none was recorded). This is how the dataset's own example script builds the five classes.
    """
    table = pd.read_csv(PTBXL / "ptbxl_database.csv", index_col="ecg_id")
    statements = pd.read_csv(PTBXL / "scp_statements.csv", index_col=0)
    class_of = statements[statements.diagnostic == 1].diagnostic_class.to_dict()  # 44 statements, each in one of 5 classes
    has = [{class_of[code] for code in ast.literal_eval(codes) if code in class_of} for codes in table.scp_codes]
    labels = pd.DataFrame([[name in found for name in CLASSES] for found in has], index=table.index, columns=CLASSES)
    return labels, table.strat_fold


def rhythm_labels():
    """One row per recording, one yes or no per rhythm statement (sinus rhythm, atrial fibrillation, and so on).

    PTB-XL has 12 rhythm statements. Some are carried by a handful of recordings, too few to score, so only those
    with at least RHYTHM_MINIMUM recordings in the test fold are kept. That rule looks at counts only, never at a score.
    """
    table = pd.read_csv(PTBXL / "ptbxl_database.csv", index_col="ecg_id")
    statements = pd.read_csv(PTBXL / "scp_statements.csv", index_col=0)
    rhythm = list(statements[statements.rhythm == 1].index)
    has = [set(ast.literal_eval(codes)) for codes in table.scp_codes]
    labels = pd.DataFrame([[name in found for name in rhythm] for found in has], index=table.index, columns=rhythm)
    enough = labels[table.strat_fold == TEST_FOLD].sum() >= RHYTHM_MINIMUM
    return labels.loc[:, enough], table.strat_fold


def plain_numbers():
    """The reference that needs no model: five numbers per recording from the beat marks and the signal."""
    levels, ecg_id, _, points = load_encoded()
    signal = decode(levels)
    rows = []
    for row, recording in enumerate(ecg_id):
        marks = points[int(recording)]
        peaks = np.array(marks.get("R peak", []))
        between = np.diff(peaks) / RATE  # seconds from each beat to the next
        starts, ends = marks.get("QRS onset", []), marks.get("QRS offset", [])
        width = (np.array(ends) - np.array(starts)) / RATE if len(starts) == len(ends) else np.array([])  # seconds, one per beat
        rows.append([
            60 / between.mean() if len(between) else np.nan,       # heart rate, beats per minute
            between.std() if len(between) else np.nan,             # how much the beat-to-beat interval varies
            signal[row, peaks].mean() if len(peaks) else np.nan,   # height of the R peak, mV
            width.mean() if len(width) else np.nan,                # width of the QRS, seconds
            signal[row].std(),                                     # spread of the whole signal, mV
        ])
    return ecg_id, np.array(rows, dtype=np.float32)


def fit_and_score(vectors, labels, fold):
    """Logistic regression per class. Returns the chosen C, and the classifier's scores for the validation and test recordings."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    train, val, test = np.isin(fold, TRAIN_FOLDS), fold == VAL_FOLD, fold == TEST_FOLD
    vectors = np.where(np.isnan(vectors), np.nanmean(vectors[train], axis=0), vectors)  # a missing number becomes the training average
    vectors = StandardScaler().fit(vectors[train]).transform(vectors)                   # every column: average 0, spread 1, measured on training
    best = None
    for c in C_VALUES:
        scores = np.zeros((len(vectors), labels.shape[1]))
        for column in range(labels.shape[1]):
            classifier = LogisticRegression(C=c, max_iter=2000).fit(vectors[train], labels[train, column])
            scores[:, column] = classifier.predict_proba(vectors)[:, 1]
        on_validation = np.mean([roc_auc_score(labels[val, k], scores[val, k]) for k in range(labels.shape[1])])
        if best is None or on_validation > best[1]:
            best = (c, on_validation, scores[test])
    return best


def aurocs(labels, scores, draws):
    """AUROC per class and their average, on the test recordings and on every redraw of them. Shape: (1 + redraws, classes + 1)."""
    from sklearn.metrics import roc_auc_score

    rows = []
    for picked in [np.arange(len(labels))] + list(draws):
        per_class = [roc_auc_score(labels[picked, k], scores[picked, k]) for k in range(labels.shape[1])]
        rows.append(per_class + [np.mean(per_class)])
    return np.array(rows)


def score(args):
    labels, fold = diagnostic_labels() if args.labels == "diagnostic" else rhythm_labels()
    labels = labels[labels.any(axis=1)]  # as the dataset's benchmark did: recordings with none of the classes are left out
    fold = fold[labels.index].to_numpy()
    classes = list(labels.columns)
    print(f"{len(labels)} recordings with a {args.labels} class: {np.isin(fold, TRAIN_FOLDS).sum()} to fit, {(fold == VAL_FOLD).sum()} to choose C, {(fold == TEST_FOLD).sum()} to report")
    print("carrying each class in the test fold: " + ", ".join(f"{name} {labels[name][fold == TEST_FOLD].sum()}" for name in classes))
    y = labels.to_numpy()
    test_y = y[fold == TEST_FOLD]

    # The same redraws of the test recordings are used for every model, so two models can be compared redraw by redraw.
    rng = np.random.default_rng(0)
    draws = [rng.integers(len(test_y), size=len(test_y)) for _ in range(RESAMPLES)]

    sets = []  # (model, kind of vector, vectors in the order of labels.index)
    ecg_id, numbers = plain_numbers()
    sets.append(("plain numbers", "numbers", pd.DataFrame(numbers, index=ecg_id).loc[labels.index].to_numpy()))
    if args.noise:  # a check of this script: vectors of pure noise must score 0.5
        sets.append(("noise", "numbers", np.random.default_rng(1).normal(size=(len(labels), 256))))
    for path in sorted(args.files):
        saved = np.load(path)
        ids = saved["ecg_id"]
        leads = len(ids) // len(np.unique(ids))  # 12 when every lead of a recording went through the model as its own sequence
        # With twelve leads a recording's vector is its twelve lead vectors side by side, in the order of the leads.
        in_order = lambda array: pd.DataFrame(array.astype(np.float32).reshape(len(ids) // leads, -1), index=ids[::leads]).loc[labels.index].to_numpy()
        for kind in ["chunks", "chunks_weighted", "chunks_stage2", "chunks_stage2_weighted", "samples"]:
            if kind in saved:
                sets.append((Path(path).stem, kind, in_order(saved[kind])))
            if kind + "_time" in saved:  # what the positions of the cuts say, with the vectors and without them
                sets.append((Path(path).stem, kind + " with timing", np.hstack([in_order(saved[kind]), in_order(saved[kind + "_time"])])))
                sets.append((Path(path).stem, kind + " timing alone", in_order(saved[kind + "_time"])))
            if kind + "_std" in saved:  # the third probe: the average, the variation and the maximum side by side
                sets.append((Path(path).stem, kind + " with spread", np.hstack([in_order(saved[kind]), in_order(saved[kind + "_std"]), in_order(saved[kind + "_max"])])))

    rows, kept = [], {}
    for model, kind, x in sets:
        c, on_validation, test_scores = fit_and_score(x, y, fold)
        a = aurocs(test_y, test_scores, draws)
        kept[model, kind] = a[:, -1]  # the average AUROC on the test fold, then on each redraw
        low, high = np.percentile(a[1:, -1], [2.5, 97.5])
        rows.append({"model": model, "vector": kind, "width": x.shape[1], "C": c, "validation": round(on_validation, 4),
                     **{name: round(a[0, k], 4) for k, name in enumerate(classes)}, "average": round(a[0, -1], 4), "low": round(low, 4), "high": round(high, 4)})
        print("{model:28s} {vector:26s} C {C:<5} validation {validation:.3f} | test: ".format(**rows[-1]) + "  ".join(f"{name} {rows[-1][name]:.3f}" for name in classes)
              + f" | average {a[0, -1]:.3f} ({low:.3f} to {high:.3f})", flush=True)
    batch_folder = Path(args.files[0]).parent.parent
    suffix = "" if args.labels == "diagnostic" else "-" + args.labels
    pd.DataFrame(rows).to_csv(batch_folder / f"probe-scores{suffix}.csv", index=False)

    # The comparison that answers the question: learned cuts against fixed cuts, same chunk length, same kind of vector.
    pairs = []
    for (model, kind), learned in kept.items():
        other = (model.replace("hnet-", "fixed-").replace("two-", "twofixed-"), kind)
        if ("hnet-" in model or model.startswith("two-")) and other in kept:
            difference = learned - kept[other]  # on the test fold, then on each redraw: the same recordings for both models
            low, high = np.percentile(difference[1:], [2.5, 97.5])
            pairs.append({"learned": model, "fixed": other[0], "vector": kind, "learned minus fixed": round(difference[0], 4), "low": round(low, 4), "high": round(high, 4)})
    if pairs:
        print("\nlearned cuts minus fixed cuts, average AUROC on the test fold, with a 95% interval from redrawing the test recordings:")
        print(pd.DataFrame(pairs).to_string(index=False))
        pd.DataFrame(pairs).to_csv(batch_folder / f"probe-pairs{suffix}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("half", choices=["vectors", "score"])
    parser.add_argument("files", nargs="*", help="vectors: checkpoints. score: files of vectors")
    parser.add_argument("--untrained", action="store_true", help="vectors: build each model as its checkpoint says but keep fresh starting weights")
    parser.add_argument("--noise", action="store_true", help="score: add vectors of pure noise, which must score 0.5")
    parser.add_argument("--labels", default="diagnostic", choices=["diagnostic", "rhythm"], help="score: which labels the classifiers learn")
    parser.add_argument("--out", default=str(OUT), help="vectors: the folder the files are written to")
    args = parser.parse_intermixed_args()  # lets --untrained come before or after the list of files
    vectors(args) if args.half == "vectors" else score(args)
