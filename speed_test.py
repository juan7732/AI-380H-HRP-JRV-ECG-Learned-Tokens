"""What does chunking buy in compute? Time and memory per training step, each model alone on the card (Nov 27, night).

Chunking costs a little prediction accuracy on lead II (the same network with a cut at every sample predicts better).
What it buys is that the inner layers run on fewer positions. This measures that, with nothing else on the GPU:

    python speed_test.py            on the GPU, when no other job is running. Writes runs/speed-test.csv

Each model takes 30 steps to warm up and is then timed over 100 training steps of 64 recordings of 1,000 samples
(random levels: the speed does not depend on what the signal is, except that learned cuts on noise are not where
they would be on an ECG, so the learned rows are read from a trained model's cut rate through the fixed-cut rows).
Reported: seconds per training step (median), seconds per forward pass without gradients, and the most memory used.
"""

import csv
import time

import numpy as np
import torch
import torch.nn.functional as F

from baseline import PlainModel
from train_hnet import build_model, run_model

MODELS = {
    "plain Transformer, 11.2 M": None,
    "H-Net layers, a cut at every sample (no compression)": ("fixed", [1]),
    "one stage, a cut every 4 samples": ("fixed", [4]),
    "one stage, a cut every 16 samples": ("fixed", [16]),
    "one stage, a cut every 32 samples": ("fixed", [32]),
    "two stages, a cut every 8 samples then every 10 chunks": ("fixed", [8, 10]),
    "two stages, learned cuts, targets 8 then 10 (untrained: its cut rate is not the trained one)": ("learned", [8, 10]),
}

rows = []
for name, setup in MODELS.items():
    torch.manual_seed(0)
    model = PlainModel(384, 6, 1024).cuda() if setup is None else build_model(setup[0], setup[1], 1024)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    batch = torch.randint(0, 1024, (64, 1000), device="cuda")
    torch.cuda.reset_peak_memory_stats()

    def step(train=True):
        torch.cuda.synchronize()
        began = time.perf_counter()
        if setup is None:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(batch[:, :-1])
            loss = F.cross_entropy(logits.float().reshape(-1, 1024), batch[:, 1:].reshape(-1))
        else:
            prediction, ratio, _ = run_model(model, batch, setup[1])
            loss = prediction + 0.03 * ratio
        if train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        torch.cuda.synchronize()
        return time.perf_counter() - began

    for _ in range(30):
        step()
    training = np.median([step() for _ in range(100)])
    with torch.no_grad():
        forward = np.median([step(train=False) for _ in range(50)])
    rows.append({"model": name, "parameters, millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 2), "seconds per training step": round(float(training), 4),
                 "seconds per forward pass": round(float(forward), 4), "most memory, GB": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
    print(rows[-1], flush=True)
    del model, optimizer
    torch.cuda.empty_cache()

with open("runs/speed-test.csv", "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
