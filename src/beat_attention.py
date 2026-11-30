"""Exploratory (Nov 27, night): let a classifier choose which beats to look at, where the probe averaged them all.

The two-stage model hands its innermost layers about one vector per beat. The probe (probe.py) averages those vectors
over the recording, so one odd beat among eleven normal ones is diluted. Here a small layer gives every beat-sized
vector a weight, the weights add up to 1, and the recording's vector is the weighted sum (attention pooling). The
weights also say which beats the classifier leaned on.

    python beat_attention.py train checkpoints/two-c8x10-s1-best.pt checkpoints/twofixed-c8x10-s1-best.pt    on the GPU
    uv run python src/beat_attention.py score runs/attention/*.npz                                                on the laptop

train: the model is frozen. Its beat-sized vectors are collected for every recording, then two small classifiers are
    trained on them for the five diagnostic classes (--labels rhythm for the rhythm labels): one on the plain average
    ("average"), one with the weights ("attention"). Same training for both, so the only difference is the weighting.
    Folds 1 to 8 train, the best pass on fold 9 is kept, fold 10 is scored once.
    Writes runs/attention/<model>-<labels>.npz: test scores for both, and for the test recordings the weights and
    where each beat-sized chunk starts.
score: AUROC with a resampling interval, as in probe.py.
One run of each setting; nothing here has been tuned.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_data import TEST_FOLD, TRAIN_FOLDS, VAL_FOLD, load_encoded
from probe import RESAMPLES, aurocs, diagnostic_labels, rhythm_labels, settings_of

OUT = Path("runs/attention")
MOST = 48        # beat-sized chunks kept per recording; a recording with more has the rest left out (counted and printed)
PASSES = 60
PATIENCE = 8


def train(args):
    import torch
    import torch.nn.functional as F
    from finetune import auroc  # AUROC from ranks; the rented machine has no scikit-learn
    from train_hnet import build_model, flag_beats, give_cuts

    labels, fold = diagnostic_labels() if args.labels == "diagnostic" else rhythm_labels()
    labels = labels[labels.any(axis=1)]
    in_fold = fold[labels.index].to_numpy()
    y = torch.from_numpy(labels.to_numpy()).cuda().float()
    has = labels.to_numpy()[in_fold == VAL_FOLD]  # yes or no per validation recording and class
    parts = {name: torch.from_numpy(np.flatnonzero(rows)).cuda() for name, rows in
             [("train", np.isin(in_fold, TRAIN_FOLDS)), ("val", in_fold == VAL_FOLD), ("test", in_fold == TEST_FOLD)]}
    OUT.mkdir(parents=True, exist_ok=True)

    for path in args.files:
        saved = torch.load(path, map_location="cuda", weights_only=False)
        settings = settings_of(path, saved)
        levels, ecg_id, _, points = load_encoded(settings["encoding"])
        if settings["cuts"] == "marks":
            levels = flag_beats(levels, ecg_id, points)
        row_of = {int(e): row for row, e in enumerate(ecg_id)}
        levels = torch.from_numpy(levels[[row_of[int(e)] for e in labels.index]].astype(np.int64)).cuda()
        model = build_model(settings["cuts"], settings["chunk"], 1024, settings.get("scale", 1), settings.get("gaps", False))
        model.load_state_dict(saved["model"])
        model.eval()

        # The beat-sized vectors: what the innermost network hands back, one per second-stage chunk, kept by a hook.
        kept = {}
        model.backbone.main_network.main_network.register_forward_hook(lambda layer, inputs, output: kept.update(chunks=output[0]))
        beats, real, starts, left_out = [], [], [], 0
        with torch.no_grad():
            for begin in range(0, len(levels), 256):
                batch = give_cuts(model, levels[begin : begin + 256], settings["chunk"][0])[:, :-1]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    output = model(batch, mask=torch.ones_like(batch, dtype=torch.bool))
                stage1 = output.bpred_output[0].boundary_mask
                count1 = stage1.sum(dim=1)
                stage2 = output.bpred_output[1].boundary_mask & (torch.arange(output.bpred_output[1].boundary_mask.shape[1], device="cuda")[None, :] < count1[:, None])
                count2 = stage2.sum(dim=1)
                left_out += int((count2 - MOST).clamp(min=0).sum())
                vectors = torch.zeros(len(batch), MOST, kept["chunks"].shape[-1], device="cuda")
                width = min(MOST, kept["chunks"].shape[1])
                vectors[:, :width] = kept["chunks"][:, :width].float()
                beats.append(vectors)
                real.append(torch.arange(MOST, device="cuda")[None, :] < count2[:, None])
                # Where each beat-sized chunk starts, in samples: a second-stage cut placed on the samples as train_hnet.py does.
                on_samples = stage1 & stage2.gather(1, stage1.long().cumsum(dim=1) - 1)
                first = torch.full((len(batch), MOST), -1, dtype=torch.long, device="cuda")
                for row in range(len(batch)):
                    where = torch.nonzero(on_samples[row])[:MOST, 0]
                    first[row, : len(where)] = where
                starts.append(first)
        beats, real, starts = torch.cat(beats), torch.cat(real), torch.cat(starts)
        average = (beats * real[:, :, None]).sum(dim=(0, 1)) / real.sum()
        spread = (((beats - average) ** 2 * real[:, :, None]).sum(dim=(0, 1)) / real.sum()).sqrt() + 1e-6
        beats = (beats - average) / spread  # every column: average 0, spread 1 (over all real chunks)
        name = Path(path).name.replace("-best.pt", "")
        print(f"{name}: {real.sum().item() / len(real):.1f} beat-sized chunks per recording; {left_out} beyond the {MOST}th left out", flush=True)

        results = {}
        for how in ["average", "attention"]:
            torch.manual_seed(0)
            width = beats.shape[-1]
            weigh = torch.nn.Sequential(torch.nn.Linear(width, 128), torch.nn.Tanh(), torch.nn.Linear(128, 1)).cuda()  # one number per chunk: how much it matters
            classify = torch.nn.Linear(width, y.shape[1]).cuda()

            def scores(rows):
                x, mask = beats[rows], real[rows]
                if how == "average":
                    weights = mask.float() / mask.sum(dim=1, keepdim=True)
                else:
                    weights = torch.softmax(weigh(x).squeeze(-1).masked_fill(~mask, float("-inf")), dim=1)  # padding gets weight 0
                return classify((x * weights[:, :, None]).sum(dim=1)), weights

            optimizer = torch.optim.AdamW(list(weigh.parameters()) + list(classify.parameters()), lr=1e-3, weight_decay=0.01)
            best = {"auroc": 0.0, "pass": 0}
            for passes in range(1, PASSES + 1):
                for rows in parts["train"][torch.randperm(len(parts["train"]), device="cuda")].split(256):
                    loss = F.binary_cross_entropy_with_logits(scores(rows)[0], y[rows])
                    optimizer.zero_grad(); loss.backward(); optimizer.step()
                with torch.no_grad():
                    on_val = scores(parts["val"])[0].cpu().numpy()
                    on_validation = float(np.mean([auroc(has[:, k], on_val[:, k]) for k in range(y.shape[1])]))
                    if on_validation > best["auroc"]:
                        test_scores, test_weights = scores(parts["test"])
                        best = {"auroc": on_validation, "pass": passes, "scores": test_scores.cpu().numpy(), "weights": test_weights.cpu().numpy()}
                if passes - best["pass"] >= PATIENCE:
                    break
            print(f"{name}  {how:9s}  best pass {best['pass']:>2}: validation AUROC {best['auroc']:.4f}", flush=True)
            results[how] = best
        np.savez_compressed(OUT / f"{name}-{args.labels}.npz", test_ecg_id=labels.index.to_numpy()[parts["test"].cpu().numpy()],
                            average_scores=results["average"]["scores"], attention_scores=results["attention"]["scores"],
                            attention_weights=results["attention"]["weights"].astype(np.float32), chunk_starts=starts[parts["test"]].cpu().numpy(),
                            validation=np.array([results["average"]["auroc"], results["attention"]["auroc"]]))


def score(args):
    wanted = "rhythm" if all("-rhythm" in Path(f).name for f in args.files) else "diagnostic"
    labels, _ = diagnostic_labels() if wanted == "diagnostic" else rhythm_labels()
    classes = list(labels.columns)
    rng = np.random.default_rng(0)
    draws, rows = None, []
    for path in sorted(args.files):
        saved = np.load(path)
        test_y = labels.loc[saved["test_ecg_id"]].to_numpy()
        if draws is None:
            draws = [rng.integers(len(test_y), size=len(test_y)) for _ in range(RESAMPLES)]
        both = {how: aurocs(test_y, saved[f"{how}_scores"], draws) for how in ["average", "attention"]}
        for how, a in both.items():
            low, high = np.percentile(a[1:, -1], [2.5, 97.5])
            rows.append({"model": Path(path).stem, "pooling": how, **{name: round(a[0, k], 4) for k, name in enumerate(classes)}, "average": round(a[0, -1], 4), "low": round(low, 4), "high": round(high, 4)})
        gain = both["attention"][:, -1] - both["average"][:, -1]
        low, high = np.percentile(gain[1:], [2.5, 97.5])
        rows.append({"model": Path(path).stem, "pooling": "attention minus average", "average": round(gain[0], 4), "low": round(low, 4), "high": round(high, 4)})
    table = pd.DataFrame(rows)
    table.to_csv(Path(args.files[0]).parent / f"attention-scores-{wanted}.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("half", choices=["train", "score"])
    parser.add_argument("files", nargs="+", help="train: two-stage checkpoints. score: the files train wrote")
    parser.add_argument("--labels", default="diagnostic", choices=["diagnostic", "rhythm"])
    args = parser.parse_intermixed_args()
    train(args) if args.half == "train" else score(args)
