"""Exploratory control (Nov 27, night): where would an H-Net cut before any training?

H-Net's chunking step compares each sample's vector with the one before it and cuts where they differ. Even with
fresh, untrained weights that is a detector of change. This asks how much of the alignment between cuts and beats
is there before training, by giving an untrained model the same number of cuts as a trained one.

    python untrained_cuts.py probabilities                               on the GPU: three untrained models, seeds 1 to 3
    uv run python src/untrained_cuts.py cuts runs/batch3/hnet-c32-s*-best.npz   on the laptop
    uv run python src/boundary_alignment.py runs/untrained/*-best.npz        the usual table, to read beside the trained runs

probabilities: for the validation and test recordings, the untrained model's "cut here" probability at every sample.
cuts: for each trained run named, the untrained model with the same seed gets as many cuts per recording as the trained
    run made there, at its highest probabilities. Written as runs/untrained/untrained-like-<run>-best.npz, in the
    format train_hnet.py saves, so boundary_alignment.py reads it unchanged.
One run of each; no claim rests on this yet.
"""

import re
import sys
from pathlib import Path

import numpy as np

from ecg_data import TEST_FOLD, VAL_FOLD, load_encoded

OUT = Path("runs/untrained")


def probabilities():
    import torch

    from train_hnet import build_model

    levels, ecg_id, fold, _ = load_encoded()
    OUT.mkdir(parents=True, exist_ok=True)
    for seed in [1, 2, 3]:
        torch.manual_seed(seed)  # the starting weights, drawn as train_hnet.py draws them
        model = build_model("learned", [16], 1024)  # one stage; the target plays no part before training
        model.eval()
        saved = {}
        for name, wanted in [("val", VAL_FOLD), ("test", TEST_FOLD)]:
            inputs = torch.from_numpy(levels[fold == wanted][:, :-1].astype(np.int64)).cuda()
            found = []
            for start in range(0, len(inputs), 256):
                batch = inputs[start : start + 256]
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    output = model(batch, mask=torch.ones_like(batch, dtype=torch.bool))
                found.append(output.bpred_output[0].boundary_prob[..., -1].float().cpu().numpy())
            saved[f"{name}_prob"], saved[f"{name}_ecg_id"] = np.concatenate(found).astype(np.float32), ecg_id[fold == wanted]
        np.savez_compressed(OUT / f"probabilities-s{seed}.npz", **saved)
        cut = saved["test_prob"] > 0.5
        print(f"seed {seed}: untrained, one cut every {cut.size / cut.sum():.1f} samples where the probability is over one half", flush=True)


def cuts(files):
    for path in files:
        trained = np.load(path)
        run = Path(path).name.replace("-best.npz", "")
        seed = re.search(r"-s(\d+)", run)
        untrained = np.load(OUT / f"probabilities-s{seed.group(1) if seed else 1}.npz")
        saved = {"step": 0, "val_bits": np.nan, "test_bits": np.nan}
        for name in ["val", "test"]:
            assert (trained[f"{name}_ecg_id"] == untrained[f"{name}_ecg_id"]).all()
            counts = trained[f"{name}_cuts"].sum(axis=1)
            order = np.argsort(-untrained[f"{name}_prob"], axis=1)  # each recording's positions, most probable cut first
            chosen = np.zeros_like(trained[f"{name}_cuts"])
            for row, count in enumerate(counts):
                chosen[row, order[row, :count]] = True
            saved[f"{name}_cuts"], saved[f"{name}_ecg_id"] = chosen, trained[f"{name}_ecg_id"]
        np.savez_compressed(OUT / f"untrained-like-{run}-best.npz", **saved)
        print(f"untrained-like-{run}: {int(saved['test_cuts'].sum())} cuts on the test fold, as many as {run}")


if __name__ == "__main__":
    probabilities() if sys.argv[1] == "probabilities" else cuts(sys.argv[2:])
