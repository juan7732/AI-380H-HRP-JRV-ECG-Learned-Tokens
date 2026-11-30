"""Plain baseline: a Transformer that predicts the next ECG sample. No chunking.

    uv run python src/baseline.py --steps 2000                          the small model, from scratch
    uv run python src/baseline.py --steps 3000 --resume                 continue from checkpoints/baseline.pt
    python baseline.py --name plain-wide-s1 --width 384 --seed 1 --steps 20000 --patience 6    the size that matches H-Net

Run ecg_data.py first. The loss is reported in bits per sample: how many bits the model
needs, on average, to say what the next sample is. Guessing among 1,024 levels blindly costs 10
(among the 256 levels of the Nov 26 runs, --encoding 256, it costs 8).

Writes checkpoints/<name>.pt (the latest), checkpoints/<name>-best.pt (the best on validation) and runs/<name>.csv.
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

from ecg_data import ENCODINGS, LEVELS, TEST_FOLD, TRAIN_FOLDS, VAL_FOLD, load_encoded

LENGTH = 1000       # samples per recording
WIDTH = 256         # size of the vector that represents one sample inside the model
LAYERS = 6
HEADS = 4
BATCH = 64
LEARNING_RATE = 5e-4
WARMUP_STEPS = 200
EVAL_EVERY = 200
EVAL_BATCH = 64     # recordings per pass when measuring. Was 256 on Nov 26; with 1,024 scores per sample that needs too much GPU memory when many runs share a card


class Block(nn.Module):
    """One Transformer layer: every position looks back at earlier positions, then a small network refines it."""

    def __init__(self, width):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.to_qkv = nn.Linear(width, 3 * width)
        self.after_attention = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x):
        batch, length, width = x.shape
        qkv = self.to_qkv(self.norm1(x)).view(batch, length, 3, HEADS, width // HEADS)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # each: (batch, heads, length, width per head)
        looked_back = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # is_causal: no peeking at later samples
        x = x + self.after_attention(looked_back.transpose(1, 2).reshape(batch, length, width))
        return x + self.mlp(self.norm2(x))


class PlainModel(nn.Module):
    def __init__(self, width=WIDTH, layers=LAYERS, levels=LEVELS):
        super().__init__()
        self.level_vectors = nn.Embedding(levels, width)      # what each level looks like to the model: one row per level
        self.position_vectors = nn.Embedding(LENGTH, width)   # where in the recording a sample is
        self.blocks = nn.ModuleList([Block(width) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.to_scores = nn.Linear(width, levels)             # one score per possible next level

    def forward(self, levels):
        positions = torch.arange(levels.shape[1], device=levels.device)
        x = self.level_vectors(levels) + self.position_vectors(positions)
        for block in self.blocks:
            x = block(x)
        return self.to_scores(self.norm(x))


def loss_in_bits(model, batch):
    """Next-sample prediction. Input is samples 0..998, the target at each position is the sample after it."""
    on_nvidia = batch.device.type == "cuda"
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=on_nvidia):  # faster arithmetic on the rented card, as H-Net uses
        scores = model(batch[:, :-1])
    return F.cross_entropy(scores.float().reshape(-1, scores.shape[-1]), batch[:, 1:].reshape(-1)) / math.log(2)


@torch.no_grad()
def evaluate(model, levels):
    """Average bits per sample over a whole set of recordings."""
    model.eval()
    total = 0.0
    for start in range(0, len(levels), EVAL_BATCH):
        batch = levels[start : start + EVAL_BATCH].long()
        total += loss_in_bits(model, batch).item() * len(batch)
    model.train()
    return total / len(levels)


def trivial_predictors(train, val, levels=LEVELS):
    """Bits per sample on validation for predictors that need no neural network. Counted on the training folds."""
    before, after = train[:, :-1].ravel().astype(int), train[:, 1:].ravel().astype(int)
    val_before, val_after = val[:, :-1].ravel().astype(int), val[:, 1:].ravel().astype(int)

    # 1. Overall frequency: ignore everything and predict each level as often as it occurs.
    frequency = np.bincount(after, minlength=levels) + 1.0
    frequency /= frequency.sum()

    # 2. Same as the previous sample. Saying only "the same" would be infinitely wrong at the first
    #    change, so the fair version is: the previous level plus how much the signal usually moves.
    change = np.bincount(after - before + levels - 1, minlength=2 * levels - 1) + 1.0
    level = np.arange(levels)
    previous = change[level[None, :] - level[:, None] + levels - 1]  # previous[before, after]
    previous /= previous.sum(axis=1, keepdims=True)

    # 3. A table for every pair: how often each level follows each level. The best any predictor
    #    can do when it sees only one sample back.
    pairs = np.bincount(before * levels + after, minlength=levels * levels).reshape(levels, levels) + 1.0
    pairs /= pairs.sum(axis=1, keepdims=True)

    return {
        "overall frequency": -np.log2(frequency[val_after]).mean(),
        "previous sample": -np.log2(previous[val_before, val_after]).mean(),
        "pair table": -np.log2(pairs[val_before, val_after]).mean(),
        "share of samples equal to the previous one": (val_before == val_after).mean(),
    }


def draw_loss(history, trivial, name):
    import matplotlib.pyplot as plt

    blue, orange, grey, grid = "#2a78d6", "#eb6834", "#52514e", "#e1e0d9"
    steps = [row["step"] for row in history]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(steps, [row["train_bits"] for row in history], color=orange, linewidth=2, label="training folds 1 to 8")
    ax.plot(steps, [row["val_bits"] for row in history], color=blue, linewidth=2, label="validation fold 9")
    for kind in ["overall frequency", "previous sample", "pair table"]:
        ax.axhline(trivial[kind], color=grey, linewidth=1, linestyle="--")
        ax.text(steps[-1], trivial[kind], f"{kind}: {trivial[kind]:.2f} ", color=grey, ha="right", va="bottom", fontsize=9)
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
    fig.savefig(f"figures/{name}-loss.png", dpi=150)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="baseline", help="name of the run, used for its files")
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--layers", type=int, default=LAYERS)
    parser.add_argument("--encoding", default="1024", choices=list(ENCODINGS))
    parser.add_argument("--seed", type=int, default=0, help="sets the starting weights and the order of the batches")
    parser.add_argument("--eval-every", type=int, default=EVAL_EVERY, help="steps between evaluations. With twelve leads the validation set is twelve times larger, so evaluate less often")
    parser.add_argument("--steps", type=int, default=2000, help="train until this step")
    parser.add_argument("--patience", type=int, default=0, help="stop after this many evaluations without a better validation loss (0: never)")
    parser.add_argument("--hours", type=float, default=0, help="stop training after this many hours and finish as usual from the best checkpoint (0: no limit). For runs left unattended")
    parser.add_argument("--resume", action="store_true", help="continue from the saved checkpoint")
    args = parser.parse_args()
    checkpoint, best_checkpoint, log = Path(f"checkpoints/{args.name}.pt"), Path(f"checkpoints/{args.name}-best.pt"), Path(f"runs/{args.name}.csv")

    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    levels, _, fold, _ = load_encoded(args.encoding)
    how_many = ENCODINGS[args.encoding][0]  # how many levels this encoding has: the size of the model's vocabulary
    trivial = trivial_predictors(levels[np.isin(fold, TRAIN_FOLDS)], levels[fold == VAL_FOLD], how_many)
    for kind, value in trivial.items():
        print(f"trivial, {kind}: {value:.3f}")
    train = torch.from_numpy(levels[np.isin(fold, TRAIN_FOLDS)]).to(device)
    val = torch.from_numpy(levels[fold == VAL_FOLD]).to(device)
    test = torch.from_numpy(levels[fold == TEST_FOLD]).to(device)

    torch.manual_seed(args.seed)  # the starting weights are drawn here
    model = PlainModel(args.width, args.layers, how_many).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    step, history = 0, []
    if args.resume:
        saved = torch.load(checkpoint, map_location=device)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        step, history = saved["step"], saved["history"]
        print(f"resumed at step {step}: validation now {evaluate(model, val):.4f}, when saved {history[-1]['val_bits']:.4f}")
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters on {device}; encoding {args.encoding}, seed {args.seed}; {len(train)} training and {len(val)} validation recordings", flush=True)

    torch.manual_seed(args.seed * 1_000_000 + step)  # the order of the batches. A resumed run draws different batches from the ones already seen
    recent, started, began = [], time.time(), time.time()
    while step < args.steps:
        for group in optimizer.param_groups:
            group["lr"] = LEARNING_RATE * min(1.0, (step + 1) / WARMUP_STEPS)
        batch = train[torch.randint(len(train), (BATCH,), device=device)].long()
        loss = loss_in_bits(model, batch)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        recent.append(loss.item())
        step += 1

        if step % args.eval_every == 0 or step == args.steps:
            seconds_per_step = (time.time() - started) / len(recent)
            history.append({"step": step, "train_bits": float(np.mean(recent)), "val_bits": evaluate(model, val), "seconds_per_step": seconds_per_step})
            print("step {step:>5}  train {train_bits:.4f}  validation {val_bits:.4f}  {seconds_per_step:.3f} s/step".format(**history[-1]), flush=True)
            checkpoint.parent.mkdir(exist_ok=True)
            state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step, "history": history, "settings": vars(args)}
            torch.save(state, checkpoint)
            best = min(history, key=lambda row: row["val_bits"])
            if best["step"] == step or not best_checkpoint.exists():
                torch.save(state, best_checkpoint)  # the best so far on validation; later steps may overfit
            log.parent.mkdir(exist_ok=True)
            with log.open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=history[0].keys())
                writer.writeheader()
                writer.writerows(history)
            recent, started = [], time.time()
            if args.patience and step - best["step"] >= args.patience * args.eval_every:
                print(f"stopping: no better validation loss since step {best['step']}", flush=True)
                break
            if args.hours and time.time() - began > args.hours * 3600:
                print(f"stopping: the time limit of {args.hours} hours was reached at step {step}", flush=True)
                break

    # The model to report is the best one on validation. The test fold is touched only here.
    model.load_state_dict(torch.load(best_checkpoint, map_location=device)["model"])
    best = min(history, key=lambda row: row["val_bits"])
    print(f"best step {best['step']}: validation {evaluate(model, val):.4f}, test {evaluate(model, test):.4f}", flush=True)
    draw_loss(history, trivial, args.name)


if __name__ == "__main__":
    main()
