"""Run the trained models on ECGs recorded with an Apple Watch: a signal from a different device, never seen in training.

Not a medical tool. The watch records lead I (wrist to finger) for 30 seconds at 512 samples per second, in microvolts.
The twelve-lead models were trained on every lead as its own sequence, lead I among them, so they are the ones to use.

    uv run python src/apple_watch.py build                                   on the laptop: the watch's files to our encoding
    python apple_watch.py cuts checkpoints/leads-x1-hnet-c8x10-best.pt   on the GPU: where the model cuts, how well it predicts
    uv run python src/apple_watch.py draw data/apple-watch/runs/leads-x1-hnet-c8x10.npz: pictures and a short table

Everything stays in data/apple-watch/, which is git-ignored and apart from the training data: raw/ (the files as
exported), the encoded windows, runs/ (the models' cuts) and figures/. Nothing here is ever trained on.

build: reads data/apple-watch/raw/*.csv (the electrocardiograms folder of the Health app's "Export All Health Data"). Each recording is brought to 100 samples per second and to levels of 1/64 mV, as PTB-XL was, and
    split into three windows of 10 seconds, the length the models were trained on. The name and date of birth in the
    files are not read. Writes data/apple-watch/apple_watch_100hz_1024.npz.
cuts: writes data/apple-watch/runs/<model>.npz: both stages of cuts for every window and the bits per sample of each window.
draw: writes data/apple-watch/figures/<model>.png (four recordings with both stages of cuts) and prints, per label the watch
    gave the recording, how many windows there are, the bits per sample and the number of second-stage cuts per window.
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from ecg_data import LEVELS, RATE, decode, encode

# Personal health data. Everything read or written here stays in this one folder, which is git-ignored and is not
# among the files the training code loads (ecg_data.ENCODINGS lists those; they live in data/encoded).
HOME = Path("data/apple-watch")
FILES = HOME / "raw"
ENCODED = HOME / "apple_watch_100hz_1024.npz"
WINDOW = 1000  # samples: 10 seconds, the length of a PTB-XL recording


def build():
    from scipy.signal import resample_poly

    levels, recorded, label, window = [], [], [], []
    for path in sorted(FILES.glob("*.csv")):
        rows = list(csv.reader(open(path, encoding="utf-8-sig")))
        header = {row[0]: row[1] for row in rows[:12] if len(row) > 1 and row[0] in ("Recorded Date", "Classification", "Sample Rate", "Lead", "Unit")}
        assert header["Sample Rate"] == "512 hertz" and header["Lead"] == "Lead I" and header["Unit"] == "µV", header
        microvolts = np.array([float(row[0]) for row in rows[12:] if len(row) == 1])
        signal = resample_poly(microvolts / 1000, 25, 128)  # 512 per second times 25/128 is 100 per second; in millivolts
        for number in range(len(signal) // WINDOW):
            levels.append(encode(signal[number * WINDOW : (number + 1) * WINDOW]))
            recorded.append(header["Recorded Date"]); label.append(header["Classification"]); window.append(number)
    levels = np.array(levels, dtype=np.int16)
    np.savez_compressed(ENCODED, levels=levels, recorded=np.array(recorded), label=np.array(label), window=np.array(window))
    clipped = np.mean((levels == 0) | (levels == LEVELS - 1))
    print(f"{len(levels)} windows of 10 seconds from {len(set(recorded))} recordings; {clipped:.4%} of samples at the ends of the range")
    print("labels given by the watch:", {name: int((np.array(label) == name).sum()) for name in sorted(set(label))})


def cuts(args):
    import torch
    import torch.nn.functional as F

    from probe import settings_of
    from train_hnet import build_model

    batch = torch.from_numpy(np.load(ENCODED)["levels"]).cuda().long()
    inputs, targets = batch[:, :-1], batch[:, 1:]
    (HOME / "runs").mkdir(parents=True, exist_ok=True)
    for path in args.files:
        saved = torch.load(path, map_location="cuda", weights_only=False)
        settings = settings_of(path, saved)
        model = build_model(settings["cuts"], settings["chunk"], LEVELS, settings.get("scale", 1), settings.get("gaps", False))
        model.load_state_dict(saved["model"])
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(inputs, mask=torch.ones_like(inputs, dtype=torch.bool))
        # Bits per sample for each window: how surprised the model is by this signal. PTB-XL's test fold is about 1.7 to 1.75.
        bits = F.cross_entropy(output.logits.float().transpose(1, 2), targets, reduction="none").mean(dim=1) / math.log(2)
        stage1 = output.bpred_output[0].boundary_mask
        which_chunk = stage1.long().cumsum(dim=1) - 1  # a second-stage cut, placed on the samples as train_hnet.py does
        stage2 = stage1 & output.bpred_output[1].boundary_mask.gather(1, which_chunk)
        name = Path(path).name.replace("-best.pt", "")
        np.savez_compressed(HOME / "runs" / f"{name}.npz", stage1=stage1.cpu().numpy(), stage2=stage2.cpu().numpy(), bits=bits.cpu().numpy())
        print(f"{name}: {bits.mean().item():.3f} bits per sample on the watch's recordings; one first-stage cut every {stage1.numel() / stage1.sum().item():.1f} samples, "
              f"one second-stage cut every {stage2.numel() / stage2.sum().item():.1f}", flush=True)


def draw(args):
    import matplotlib.pyplot as plt
    import pandas as pd

    ORANGE, DARK, GREY, GRID = "#eb6834", "#1f1e1c", "#52514e", "#e1e0d9"
    data = np.load(ENCODED)
    signal, label, recorded, window = decode(data["levels"]), data["label"], data["recorded"], data["window"]
    for path in args.files:
        saved = np.load(path)
        name = Path(path).stem
        table = pd.DataFrame({"label": label, "bits per sample": saved["bits"], "second-stage cuts": saved["stage2"].sum(axis=1), "first-stage cuts": saved["stage1"].sum(axis=1)})
        summary = table.groupby("label").agg(windows=("label", "size"), bits=("bits per sample", "mean"), beat_cuts=("second-stage cuts", "mean"), small_cuts=("first-stage cuts", "mean"))
        print(name); print(summary.round(2).to_string()); print()

        # Four windows: the first one of the earliest and the latest recording with each of the two common labels.
        rows = []
        for wanted in ["Sinus Rhythm", "High Heart Rate"]:
            mine = np.flatnonzero((label == wanted) & (window == 1))  # the middle 10 seconds
            rows += [mine[0], mine[-1]] if len(mine) > 1 else list(mine)
        fig, axes = plt.subplots(len(rows), 1, figsize=(12, 2.2 * len(rows)), sharex=True)
        seconds = np.arange(WINDOW) / RATE
        for ax, row in zip(axes, rows):
            ax.plot(seconds, signal[row], color=DARK, linewidth=0.9)
            low, high = signal[row].min(), signal[row].max()
            reach = high - low
            ax.vlines(seconds[:-1][saved["stage1"][row]], low - 0.20 * reach, low - 0.08 * reach, color=ORANGE, linewidth=0.8)
            ax.vlines(seconds[:-1][saved["stage2"][row]], low - 0.20 * reach, high + 0.05 * reach, color=GREY, linewidth=1.1, alpha=0.75)
            ax.set_title(f"watch says: {label[row]}   ·   {int(saved['stage2'][row].sum())} beat-level cuts   ·   {saved['bits'][row]:.2f} bits per sample", loc="left", fontsize=10, color=GREY)
            ax.set_ylabel("mV", color=GREY); ax.margins(x=0); ax.grid(color=GRID, linewidth=0.6); ax.tick_params(colors=GREY)
            for side in ax.spines.values():
                side.set_color(GRID)
        axes[-1].set_xlabel("seconds", color=GREY)
        fig.suptitle(f"Apple Watch, lead I, through {name}: short orange ticks are first-stage cuts, tall grey lines second-stage cuts", x=0.01, ha="left", fontsize=11)
        plt.tight_layout()
        plt.savefig(HOME / "figures" / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {HOME}/figures/{name}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("half", choices=["build", "cuts", "draw"])
    parser.add_argument("files", nargs="*", help="cuts: twelve-lead two-stage checkpoints. draw: the files cuts wrote")
    args = parser.parse_args()
    build() if args.half == "build" else cuts(args) if args.half == "cuts" else draw(args)
