"""Plain baseline: a small Transformer that predicts the next ECG sample. No chunking.

    uv run python baseline.py --steps 2000             train from scratch
    uv run python baseline.py --steps 3000 --resume    continue from checkpoints/baseline.pt

Run ecg_data.py first. The loss is reported in bits per sample: how many bits the model
needs, on average, to say what the next sample is. Guessing among 256 levels blindly costs 8.
"""

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ecg_data import TRAIN_FOLDS, VAL_FOLD, load_encoded

LEVELS = 256        # vocabulary: one entry per level of the encoding
LENGTH = 1000       # samples per recording
WIDTH = 256         # size of the vector that represents one sample inside the model
LAYERS = 6
HEADS = 4
BATCH = 64
LEARNING_RATE = 5e-4
WARMUP_STEPS = 200
EVAL_EVERY = 200
CHECKPOINT = Path("checkpoints/baseline.pt")
LOG = Path("runs/baseline.csv")


class Block(nn.Module):
    """One Transformer layer: every position looks back at earlier positions, then a small network refines it."""

    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(WIDTH)
        self.to_qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.after_attention = nn.Linear(WIDTH, WIDTH)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.mlp = nn.Sequential(nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(), nn.Linear(4 * WIDTH, WIDTH))

    def forward(self, x):
        batch, length, _ = x.shape
        qkv = self.to_qkv(self.norm1(x)).view(batch, length, 3, HEADS, WIDTH // HEADS)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # each: (batch, heads, length, width per head)
        looked_back = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # is_causal: no peeking at later samples
        x = x + self.after_attention(looked_back.transpose(1, 2).reshape(batch, length, WIDTH))
        return x + self.mlp(self.norm2(x))


class PlainModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.level_vectors = nn.Embedding(LEVELS, WIDTH)      # what each level looks like to the model
        self.position_vectors = nn.Embedding(LENGTH, WIDTH)   # where in the recording a sample is
        self.blocks = nn.ModuleList([Block() for _ in range(LAYERS)])
        self.norm = nn.LayerNorm(WIDTH)
        self.to_scores = nn.Linear(WIDTH, LEVELS)             # one score per possible next level

    def forward(self, levels):
        positions = torch.arange(levels.shape[1], device=levels.device)
        x = self.level_vectors(levels) + self.position_vectors(positions)
        for block in self.blocks:
            x = block(x)
        return self.to_scores(self.norm(x))


def loss_in_bits(model, batch):
    """Next-sample prediction. Input is samples 0..998, the target at each position is the sample after it."""
    scores = model(batch[:, :-1])
    return F.cross_entropy(scores.reshape(-1, LEVELS), batch[:, 1:].reshape(-1)) / math.log(2)


@torch.no_grad()
def evaluate(model, levels, device):
    """Average bits per sample over a whole set of recordings."""
    model.eval()
    total = 0.0
    for start in range(0, len(levels), 256):
        batch = torch.from_numpy(levels[start : start + 256]).long().to(device)
        total += loss_in_bits(model, batch).item() * len(batch)
    model.train()
    return total / len(levels)


def trivial_predictors(train, val):
    """Bits per sample on validation for predictors that need no neural network. Counted on the training folds."""
    before, after = train[:, :-1].ravel().astype(int), train[:, 1:].ravel().astype(int)
    val_before, val_after = val[:, :-1].ravel().astype(int), val[:, 1:].ravel().astype(int)

    # 1. Overall frequency: ignore everything and predict each level as often as it occurs.
    frequency = np.bincount(after, minlength=LEVELS) + 1.0
    frequency /= frequency.sum()

    # 2. Same as the previous sample. Saying only "the same" would be infinitely wrong at the first
    #    change, so the fair version is: the previous level plus how much the signal usually moves.
    change = np.bincount(after - before + 255, minlength=511) + 1.0
    level = np.arange(LEVELS)
    previous = change[level[None, :] - level[:, None] + 255]  # previous[before, after]
    previous /= previous.sum(axis=1, keepdims=True)

    # 3. A table for every pair: how often each level follows each level. The best any predictor
    #    can do when it sees only one sample back.
    pairs = np.bincount(before * LEVELS + after, minlength=LEVELS * LEVELS).reshape(LEVELS, LEVELS) + 1.0
    pairs /= pairs.sum(axis=1, keepdims=True)

    return {
        "overall frequency": -np.log2(frequency[val_after]).mean(),
        "previous sample": -np.log2(previous[val_before, val_after]).mean(),
        "pair table": -np.log2(pairs[val_before, val_after]).mean(),
        "share of samples equal to the previous one": (val_before == val_after).mean(),
    }


def draw_loss(history, trivial):
    import matplotlib.pyplot as plt

    blue, orange, grey, grid = "#2a78d6", "#eb6834", "#52514e", "#e1e0d9"
    steps = [row["step"] for row in history]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(steps, [row["train_bits"] for row in history], color=orange, linewidth=2, label="training folds 1 to 8")
    ax.plot(steps, [row["val_bits"] for row in history], color=blue, linewidth=2, label="validation fold 9")
    for name in ["overall frequency", "previous sample", "pair table"]:
        ax.axhline(trivial[name], color=grey, linewidth=1, linestyle="--")
        ax.text(steps[-1], trivial[name], f"{name}: {trivial[name]:.2f} ", color=grey, ha="right", va="bottom", fontsize=9)
    ax.set_xlabel("training step", color=grey)
    ax.set_ylabel("bits per sample", color=grey)
    ax.set_ylim(bottom=0)
    ax.set_title("Plain baseline on lead II: next-sample prediction loss", loc="left", fontsize=11)
    ax.grid(color=grid, linewidth=0.6)
    ax.tick_params(colors=grey)
    for side in ax.spines.values():
        side.set_color(grid)
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.8))
    fig.tight_layout()
    Path("figures").mkdir(exist_ok=True)
    fig.savefig("figures/baseline-loss.png", dpi=150)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2000, help="train until this step")
    parser.add_argument("--resume", action="store_true", help="continue from the saved checkpoint")
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    levels, _, fold, _ = load_encoded()
    train, val = levels[np.isin(fold, TRAIN_FOLDS)], levels[fold == VAL_FOLD]
    trivial = trivial_predictors(train, val)
    for name, value in trivial.items():
        print(f"trivial, {name}: {value:.3f}")

    model = PlainModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    step, history = 0, []
    if args.resume:
        saved = torch.load(CHECKPOINT, map_location=device)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        step, history = saved["step"], saved["history"]
        print(f"resumed at step {step}: validation now {evaluate(model, val, device):.4f}, when saved {history[-1]['val_bits']:.4f}")
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters on {device}; {len(train)} training and {len(val)} validation recordings")

    torch.manual_seed(step)  # a resumed run draws different batches from the ones already seen
    recent, started = [], time.time()
    while step < args.steps:
        for group in optimizer.param_groups:
            group["lr"] = LEARNING_RATE * min(1.0, (step + 1) / WARMUP_STEPS)
        batch = torch.from_numpy(train[torch.randint(len(train), (BATCH,)).numpy()]).long().to(device)
        loss = loss_in_bits(model, batch)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        recent.append(loss.item())
        step += 1

        if step % EVAL_EVERY == 0 or step == args.steps:
            seconds_per_step = (time.time() - started) / len(recent)
            history.append({"step": step, "train_bits": float(np.mean(recent)), "val_bits": evaluate(model, val, device), "seconds_per_step": seconds_per_step})
            print("step {step:>5}  train {train_bits:.4f}  validation {val_bits:.4f}  {seconds_per_step:.3f} s/step".format(**history[-1]), flush=True)
            CHECKPOINT.parent.mkdir(exist_ok=True)
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step, "history": history}, CHECKPOINT)
            LOG.parent.mkdir(exist_ok=True)
            with LOG.open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=history[0].keys())
                writer.writeheader()
                writer.writerows(history)
            recent, started = [], time.time()

    draw_loss(history, trivial)


if __name__ == "__main__":
    main()
