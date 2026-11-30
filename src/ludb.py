"""Check the cuts against marks made by cardiologists: the LUDB dataset (200 recordings, 12 leads, 10 seconds).

Every other measure of the cuts uses PTB-XL+, whose marks come from a program. LUDB's were placed by hand.
The models were never trained on LUDB, so this is also a test on recordings from another hospital and device.

    ./download_data.sh ludb
    uv run python src/ludb.py build                                   on the laptop: lead II, 100 samples per second, 1,024 levels, and the marks
    python ludb.py cuts checkpoints/hnet-c32-s1-best.pt ...       on the GPU: where each model cuts the LUDB recordings
    uv run python src/ludb.py score runs/ludb/*.npz                   on the laptop: near and reached against the hand-made marks

LUDB marks every wave with three points: its start, its peak and its end, for the P wave, the QRS complex and the T wave.
The first and last beat of each recording are not marked. So only the stretch from the first mark to the last is scored,
and the cuts it is compared with (evenly spaced, random, largest jumps) are placed in that stretch too.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from boundary_alignment import TOLERANCE, near_and_reached
from ecg_data import OUT, RATE, encode

LUDB = Path("data/ludb/lobachevsky-university-electrocardiography-database-1.0.1/data")
WAVES = {"p": "p-wave", "N": "QRS", "t": "t-wave"}  # the letter LUDB writes at the peak of each wave
MARKS = ["p-wave onset", "p-wave peak", "p-wave offset", "QRS onset", "QRS peak", "QRS offset", "t-wave onset", "t-wave peak", "t-wave offset"]
DRAWS = 20


def build():
    """Lead II of the 200 recordings as levels, and the cardiologists' marks for that lead."""
    import wfdb
    from scipy.signal import resample_poly

    levels, points = [], {}
    for record in range(1, 201):
        signal = wfdb.rdsamp(str(LUDB / str(record)), channels=[1])[0][:, 0]  # channel 1 is lead II; millivolts at 500 samples per second
        levels.append(encode(resample_poly(signal, 1, 5)))                    # to 100 samples per second, as PTB-XL is used, then to levels
        marks = wfdb.rdann(str(LUDB / str(record)), "ii")                     # the marks for lead II
        found = {name: [] for name in MARKS}
        for index, symbol in enumerate(marks.symbol):
            if symbol in WAVES:  # a peak, with "(" before it and ")" after it
                found[f"{WAVES[symbol]} peak"].append(round(int(marks.sample[index]) / 5))
                if index > 0 and marks.symbol[index - 1] == "(":
                    found[f"{WAVES[symbol]} onset"].append(round(int(marks.sample[index - 1]) / 5))
                if index + 1 < len(marks.symbol) and marks.symbol[index + 1] == ")":
                    found[f"{WAVES[symbol]} offset"].append(round(int(marks.sample[index + 1]) / 5))
        found["marked from"], found["marked to"] = round(int(marks.sample.min()) / 5), round(int(marks.sample.max()) / 5)
        points[record] = found
    np.savez(OUT / "ludb_lead2_100hz_1024.npz", levels=np.array(levels), ecg_id=np.arange(1, 201))
    (OUT / "ludb_points.json").write_text(json.dumps(points))
    print(f"{len(levels)} recordings, {np.array(levels).shape[1]} samples each; QRS peaks marked: {sum(len(p['QRS peak']) for p in points.values())}, "
          f"P peaks {sum(len(p['p-wave peak']) for p in points.values())}, T peaks {sum(len(p['t-wave peak']) for p in points.values())}")


def load():
    saved = np.load(OUT / "ludb_lead2_100hz_1024.npz")
    points = {int(record): p for record, p in json.loads((OUT / "ludb_points.json").read_text()).items()}
    return saved["levels"], saved["ecg_id"], points


def cuts(args):
    """Run each model on the LUDB recordings and save where it cut, and how well it predicts them."""
    import torch
    import torch.nn.functional as F

    from probe import settings_of
    from train_hnet import build_model

    levels, ecg_id, _ = load()
    batch = torch.from_numpy(levels).cuda().long()
    Path("runs/ludb").mkdir(parents=True, exist_ok=True)
    for path in args.files:
        saved = torch.load(path, map_location="cuda", weights_only=False)
        settings = settings_of(path, saved)
        model = build_model(settings["cuts"], settings["chunk"], 1024, settings.get("scale", 1), settings.get("gaps", False))
        model.load_state_dict(saved["model"])
        model.eval()
        inputs, targets = batch[:, :-1], batch[:, 1:]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(inputs, mask=torch.ones_like(inputs, dtype=torch.bool))
        bits = F.cross_entropy(output.logits.float().reshape(-1, 1024), targets.reshape(-1)).item() / math.log(2)
        found = {"stage1": output.bpred_output[0].boundary_mask}
        if len(output.bpred_output) == 2:  # a second-stage cut, placed on the samples as train_hnet.py does
            which_chunk = found["stage1"].long().cumsum(dim=1) - 1
            found["stage2"] = found["stage1"] & output.bpred_output[1].boundary_mask.gather(1, which_chunk)
        name = Path(path).name.replace("-best.pt", "")
        np.savez_compressed(f"runs/ludb/{name}.npz", ecg_id=ecg_id, bits=bits, **{stage: c.cpu().numpy() for stage, c in found.items()})
        print(f"{name}: {bits:.3f} bits per sample on LUDB; " + ", ".join(f"{stage} one cut every {c.numel() / c.sum().item():.1f} samples" for stage, c in found.items()), flush=True)


def score(args):
    levels, ecg_id, points = load()
    jump = np.abs(np.diff(levels.astype(int), axis=1, prepend=levels[:, :1].astype(int)))
    rng = np.random.default_rng(0)
    rows = []
    for path in sorted(args.files):
        saved = np.load(path)
        for stage in [s for s in ["stage1", "stage2"] if s in saved]:
            model_cuts = saved[stage].copy()
            length = model_cuts.shape[1]
            # Keep only the stretch a cardiologist marked, and build the comparison cuts inside the same stretch.
            even, random, jumps = [np.zeros((DRAWS,) + model_cuts.shape, dtype=bool) for _ in range(2)] + [np.zeros_like(model_cuts)]
            for row, record in enumerate(ecg_id):
                start, stop = max(points[int(record)]["marked from"] - TOLERANCE, 1), min(points[int(record)]["marked to"] + TOLERANCE + 1, length)
                model_cuts[row, :start], model_cuts[row, stop:] = False, False
                count = int(model_cuts[row].sum())
                if count == 0:
                    continue
                jumps[row, start + np.argsort(-jump[row, start:stop])[:count]] = True
                for draw in range(DRAWS):
                    spacing = (stop - start) / count
                    even[draw, row, (start + rng.uniform(0, spacing) + np.arange(count) * spacing).astype(int)] = True
                    random[draw, row, rng.choice(np.arange(start, stop), size=count, replace=False)] = True
            for kind in MARKS:
                marks = [[p for p in points[int(record)][kind] if p < length] for record in ecg_id]
                near, reached = near_and_reached(model_cuts, marks)
                near_even, reached_even = np.mean([near_and_reached(e, marks) for e in even], axis=0)
                near_random, reached_random = np.mean([near_and_reached(r, marks) for r in random], axis=0)
                near_jumps, reached_jumps = near_and_reached(jumps, marks)
                rows.append({"run": Path(path).stem, "stage": stage[-1], "bits on LUDB": round(float(saved["bits"]), 3), "mark": kind,
                             "near": near, "near, even": near_even, "near, random": near_random, "near, jumps": near_jumps,
                             "reached": reached, "reached, even": reached_even, "reached, random": reached_random, "reached, jumps": reached_jumps})
    table = pd.DataFrame(rows).round(1)
    table.to_csv(Path(args.files[0]).parent / "ludb-alignment.csv", index=False)
    print(f"LUDB, 200 recordings, hand-made marks on lead II, tolerance {TOLERANCE * 10} ms. Percentages.")
    print(table[table.mark.isin(["QRS peak", "p-wave peak", "t-wave onset", "t-wave peak"])].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("half", choices=["build", "cuts", "score"])
    parser.add_argument("files", nargs="*")
    args = parser.parse_args()
    {"build": lambda a: build(), "cuts": cuts, "score": score}[args.half](args)
