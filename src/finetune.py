"""Fine-tune a trained model on the labels: a stronger test than the frozen probe.

The probe (probe.py) freezes the model and asks what is already in its vectors. Here the whole model keeps
training, now to recognise conditions: a small layer is added on top and every weight is allowed to change.

    python finetune.py train checkpoints/hnet-c16-s1-best.pt                on the GPU: start from the trained model
    python finetune.py train --scratch checkpoints/hnet-c16-s1-best.pt      the same network from fresh starting weights
    python finetune.py train --labels rhythm checkpoints/hnet-c16-s1-best.pt
    uv run python src/finetune.py score runs/finetune/*.npz                     on the laptop: AUROC with intervals

train: the added layer reads the average of the model's vectors over the samples (the last layer before the output
    layer, the same vector the probe calls "samples") and gives one score per class. Trained on folds 1 to 8.
    After every pass over the training recordings the average AUROC on fold 9 is measured; training stops after
    PATIENCE passes without improvement and the best pass is kept. Fold 10 is touched once, at the end.
    Writes runs/finetune/<name>-<labels>[-scratch].npz: the scores for the validation and test recordings.
    With a twelve-lead model each lead goes through the model as its own sequence, as in signal training, and the
    added layer reads a recording's twelve lead vectors side by side, as the probe does. The step is then 16
    recordings (192 sequences), not 64.
    Signal training holds the chunk length near its target with a ratio loss. Fine-tuning as first written dropped
    that loss, so nothing kept the cuts where they were (found in the author's audit, Nov 27). Since then:
      every pass prints the average chunk length on fold 9, and the file keeps it from before and after;
      --ratio         adds the ratio loss back, with the weight used in signal training;
      --freeze-cuts   the layers that decide the cuts keep their trained weights, so the cuts cannot move at all;
      --fraction 0.1  the low-label test: only this share of the training recordings is used (--subset-seed picks which).
score: AUROC per class and their average with a resampling interval, like probe.py, then the average over seeds.
"""

import argparse
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_data import ENCODINGS, TEST_FOLD, TRAIN_FOLDS, VAL_FOLD, load_encoded
from probe import RESAMPLES, aurocs, diagnostic_labels, rhythm_labels, settings_of

OUT = Path("runs/finetune")
BATCH = 64             # recordings per step with one lead
BATCH_12 = 16          # recordings per step with twelve leads: 192 sequences, three times the one-lead step
LEARNING_RATE = 1e-4   # five times smaller than in signal training: the model starts from something worth keeping
MAX_PASSES = 30        # passes over the training recordings
PATIENCE = 4           # stop after this many passes without a better validation AUROC


def auroc(labels, scores):
    """AUROC from ranks: the share of (has it, has it not) pairs of recordings that the scores put in the right order."""
    order = scores.argsort().argsort() + 1.0  # the rank of each recording's score, 1 for the lowest
    positives = labels.sum()
    return (order[labels].sum() - positives * (positives + 1) / 2) / (positives * (len(labels) - positives))


def train(args):
    import torch
    import torch.nn.functional as F

    device = "cuda"
    labels, fold = diagnostic_labels() if args.labels == "diagnostic" else rhythm_labels()
    labels = labels[labels.any(axis=1)]  # recordings with none of the classes are left out, as in the probe
    OUT.mkdir(parents=True, exist_ok=True)

    for path in args.files:
        saved = torch.load(path, map_location=device, weights_only=False)
        settings = settings_of(path, saved)
        # A model trained with the extra recordings is fine-tuned on PTB-XL alone: the extra ones have no labels here.
        levels, ecg_id, _, _ = load_encoded(settings["encoding"].replace("+more", ""))
        leads = len(ecg_id) // len(np.unique(ecg_id))  # 12 when every lead of a recording is a sequence of its own, otherwise 1
        batch_size = BATCH if leads == 1 else BATCH_12
        how_many = ENCODINGS[settings["encoding"]][0]
        chunked = settings.get("chunk") is not None

        torch.manual_seed(settings.get("seed", 0))
        targets = settings.get("chunk") if isinstance(settings.get("chunk"), list) else [settings.get("chunk")]  # one target chunk length per stage
        if chunked:
            from train_hnet import RATIO_WEIGHT, build_model, ratio_loss
            model = build_model(settings["cuts"], settings["chunk"], how_many, settings.get("scale", 1), settings.get("gaps", False), timed=settings.get("timed", False))
            output_layer = model.lm_head
        else:
            from baseline import PlainModel
            model = PlainModel(settings["width"], settings["layers"], how_many).to(device)
            output_layer = model.to_scores
        if not args.scratch:
            model.load_state_dict(saved["model"])
        if args.freeze_cuts:
            # A stage's cuts are decided by its chunking step from what the layers before it produce. Freeze both, at every stage,
            # and the table that turns levels into vectors, which feeds the first of them. (The first version left that table
            # training, and the first-stage chunk length still moved by about 1%.)
            model.embeddings.requires_grad_(False)
            stage = model.backbone
            for _ in targets:
                stage.encoder.requires_grad_(False)
                stage.routing_module.requires_grad_(False)
                stage = stage.main_network

        # The vector the new layer reads: what goes into the model's own output layer, kept by a hook as it passes.
        kept = {}
        output_layer.register_forward_hook(lambda layer, inputs, output: kept.update(samples=inputs[0]))
        head = torch.nn.Linear(leads * output_layer.in_features, labels.shape[1]).to(device)  # one score per class

        def class_scores(batch):
            """Run the model on a batch of recordings (recordings, leads, samples) and return one score per recording and class."""
            sequences = batch.flatten(0, 1)  # every lead is a sequence of its own for the model
            with torch.autocast("cuda", dtype=torch.bfloat16):
                kept["output"] = model(sequences, mask=torch.ones_like(sequences, dtype=torch.bool)) if chunked else model(sequences)
            per_lead = kept["samples"].float().mean(dim=1)  # one vector per lead: the average over its samples
            return head(per_lead.view(len(batch), -1))      # a recording's leads side by side, in the order of the leads

        def chunking():
            """For the pass just run: the ratio loss as in signal training, and how many chunks each sequence has at each stage."""
            routers = kept["output"].bpred_output
            ratio, counts, real = 0.0, [], torch.ones_like(routers[0].boundary_mask)
            for router, target in zip(routers, targets):
                ratio = ratio + ratio_loss(router, target, real)
                counts.append((router.boundary_mask & real).sum(dim=1))
                real = torch.arange(int(counts[-1].max()), device=device)[None, :] < counts[-1][:, None]  # the next stage is padded to the longest
            return ratio, counts

        # Recordings and labels on the GPU, in the order of the labels table.
        by_recording = levels.reshape(-1, leads, levels.shape[1])  # rows 12 * r to 12 * r + 11 are recording r's leads
        row_of = {int(e): row for row, e in enumerate(ecg_id[::leads])}
        x = torch.from_numpy(by_recording[[row_of[int(e)] for e in labels.index]]).to(device)[:, :, :-1]  # 999 samples, as in training
        y = torch.from_numpy(labels.to_numpy()).to(device)
        in_fold = fold[labels.index].to_numpy()
        train_rows = np.flatnonzero(np.isin(in_fold, TRAIN_FOLDS))
        if args.fraction < 1:  # the low-label test: a random share of the training recordings, the same ones for every model
            train_rows = np.random.default_rng(args.subset_seed).permutation(train_rows)[: round(args.fraction * len(train_rows))]
        train_rows = torch.from_numpy(train_rows).to(device)
        val_rows, test_rows = np.flatnonzero(in_fold == VAL_FOLD), np.flatnonzero(in_fold == TEST_FOLD)

        @torch.no_grad()
        def scores_for(rows):
            """The scores for these recordings and, for a chunked model, its average chunk length on them in samples, per stage."""
            model.eval()
            at_once = 256 // leads
            found, chunks = [], [0] * len(targets)
            for start in range(0, len(rows), at_once):
                found.append(class_scores(x[rows[start : start + at_once]].long()))
                if chunked:
                    chunks = [total + count.sum().item() for total, count in zip(chunks, chunking()[1])]
            model.train()
            lengths = [len(rows) * leads * x.shape[-1] / total for total in chunks] if chunked else []
            return torch.cat(found).cpu().numpy(), lengths

        optimizer = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=LEARNING_RATE)
        steps_per_pass = math.ceil(len(train_rows) / batch_size)
        sweeps = max(1, math.ceil(100 / steps_per_pass))  # with few recordings a "pass" is several sweeps over them, so it is at least 100 steps
        best = {"auroc": 0.0, "pass": 0}
        name = (Path(path).name.replace("-best.pt", "") + f"-{args.labels}" + ("-scratch" if args.scratch else "") + ("-ratio" if args.ratio else "")
                + ("-frozencuts" if args.freeze_cuts else "") + (f"-f{round(args.fraction * 100):02d}-k{args.subset_seed}" if args.fraction < 1 else ""))
        before = scores_for(val_rows)[1]
        print(f"{name}  {len(train_rows)} training recordings; chunk length before fine-tuning " + ", ".join(f"{length:.2f}" for length in before), flush=True)
        for passes in range(1, MAX_PASSES + 1):
            for rows in torch.cat([train_rows[torch.randperm(len(train_rows), device=device)] for _ in range(sweeps)]).split(batch_size):
                loss = F.binary_cross_entropy_with_logits(class_scores(x[rows].long()), y[rows].float())  # each class is its own yes or no
                if args.ratio and chunked:
                    loss = loss + RATIO_WEIGHT * chunking()[0]  # as in signal training: keeps the chunk lengths near their targets
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            val_scores, lengths = scores_for(val_rows)
            on_validation = float(np.mean([auroc(labels.to_numpy()[val_rows, k], val_scores[:, k]) for k in range(labels.shape[1])]))
            print(f"{name}  pass {passes:>2}  training loss {loss.item():.4f}  validation AUROC {on_validation:.4f}" + ("  chunk length " + ", ".join(f"{length:.2f}" for length in lengths) if chunked else ""), flush=True)
            if on_validation > best["auroc"]:
                # The best pass so far: keep its scores for the test recordings. They are not looked at until training has stopped.
                # Written straight away, so a run that is cut short by the machine stopping still leaves its best pass behind.
                best = {"auroc": on_validation, "pass": passes, "val_scores": val_scores, "test_scores": scores_for(test_rows)[0]}
                np.savez(OUT / f"{name}.npz", val_scores=best["val_scores"], test_scores=best["test_scores"], best_pass=best["pass"], val_auroc=best["auroc"],
                         val_ecg_id=labels.index.to_numpy()[val_rows], test_ecg_id=labels.index.to_numpy()[test_rows], steps_per_pass=steps_per_pass,
                         chunk_length_before=before, chunk_length=lengths, training_recordings=len(train_rows))
            if passes - best["pass"] >= PATIENCE:
                break
        print(f"{name}  best pass {best['pass']}: validation AUROC {best['auroc']:.4f}", flush=True)


def score(args):
    wanted = "rhythm" if all("-rhythm" in Path(f).name for f in args.files) else "diagnostic"
    labels, fold = diagnostic_labels() if wanted == "diagnostic" else rhythm_labels()
    labels = labels[labels.any(axis=1)]
    classes = list(labels.columns)
    rng = np.random.default_rng(0)
    draws = None
    rows = []
    for path in sorted(args.files):
        saved = np.load(path)
        test_y = labels.loc[saved["test_ecg_id"]].to_numpy()
        if draws is None:  # the same redraws of the test recordings for every model
            draws = [rng.integers(len(test_y), size=len(test_y)) for _ in range(RESAMPLES)]
        a = aurocs(test_y, saved["test_scores"], draws)
        low, high = np.percentile(a[1:, -1], [2.5, 97.5])
        rows.append({"run": Path(path).stem, "best pass": int(saved["best_pass"]), "validation": round(float(saved["val_auroc"]), 4),
                     **{name: round(a[0, k], 4) for k, name in enumerate(classes)}, "average": round(a[0, -1], 4), "low": round(low, 4), "high": round(high, 4)})
    table = pd.DataFrame(rows)
    folder = Path(args.files[0]).parent
    table.to_csv(folder / f"finetune-scores-{wanted}.csv", index=False)
    print(table.to_string(index=False))

    table["model"] = table.run.str.replace(r"-s\d+", "", regex=True)  # the same model over its seeds
    grouped = table.groupby("model")[classes + ["average"]]
    summary = grouped.mean().round(3).join(grouped.std().round(3)["average"].rename("spread over seeds")).join(grouped.size().rename("seeds"))
    summary.to_csv(folder / f"finetune-summary-{wanted}.csv")
    print(f"\naverage over seeds, {wanted} classes, test fold")
    print(summary.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("half", choices=["train", "score"])
    parser.add_argument("files", nargs="+", help="train: checkpoints. score: the files train wrote")
    parser.add_argument("--labels", default="diagnostic", choices=["diagnostic", "rhythm"])
    parser.add_argument("--scratch", action="store_true", help="train: build the model as the checkpoint says but start from fresh weights")
    parser.add_argument("--ratio", action="store_true", help="train: keep the ratio loss of signal training, so the chunk lengths stay near their targets")
    parser.add_argument("--freeze-cuts", action="store_true", help="train: do not train the layers that decide the cuts")
    parser.add_argument("--fraction", type=float, default=1.0, help="train: use only this share of the training recordings")
    parser.add_argument("--subset-seed", type=int, default=1, help="train: which recordings --fraction keeps")
    args = parser.parse_intermixed_args()
    train(args) if args.half == "train" else score(args)
