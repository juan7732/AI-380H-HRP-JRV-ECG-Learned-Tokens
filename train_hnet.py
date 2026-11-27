"""H-Net on encoded ECG: the model that learns where to cut. Needs an NVIDIA GPU (see SETUP-CLOUD.md).

    python train_hnet.py --name hnet-c16-s1 --chunk 16 --seed 1 --steps 12000 --patience 6     learned cuts
    python train_hnet.py --name fixed-c16-s1 --chunk 16 --cuts fixed --seed 1 --steps 12000 --patience 6    a cut every 16 samples
    python train_hnet.py --name hnet-c16 --chunk 16 --steps 14000 --resume          continue from checkpoints/hnet-c16.pt

Writes checkpoints/<name>.pt (latest), checkpoints/<name>-best.pt (best on validation), runs/<name>.csv,
runs/<name>-cuts.npz (cuts on 64 validation recordings at every evaluation) and, at the end,
runs/<name>-best.npz (cuts on every validation and test recording, from the best checkpoint).

The model is trained on two losses added together:
  prediction loss   bits per sample for the next sample, the same measure as baseline.py
  ratio loss        pushes the share of positions where the model cuts towards 1 in every --chunk positions
"""

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from hnet.models.config_hnet import AttnConfig, HNetConfig, SSMConfig
from hnet.models.mixer_seq import HNetForCausalLM
from hnet.modules.dc import RoutingModuleOutput
from hnet.utils.train import group_params, load_balancing_loss

from ecg_data import ENCODINGS, LEVELS, TEST_FOLD, TRAIN_FOLDS, VAL_FOLD, load_encoded

BATCH = 64
LEARNING_RATE = 5e-4
LR_MULTIPLIERS = [2.0, 1.0]  # the outer layers (on samples) learn faster than the inner ones (on chunks), as in the paper
RATIO_WEIGHT = 0.03          # weight of the ratio loss; the paper uses 0.03 in all experiments
WARMUP_STEPS = 200
EVAL_EVERY = 200
KEEP_CUTS_FOR = 64           # validation recordings whose cuts are saved at every evaluation
DEVICE = "cuda"


class FixedCuts(torch.nn.Module):
    """Stands in for H-Net's chunking step: a cut every `every` samples, whatever the signal does.

    Everything else in the model stays the same, so the only difference from H-Net is who chooses the cuts.
    """

    def __init__(self, every):
        super().__init__()
        self.every = every

    def forward(self, hidden_states, cu_seqlens=None, mask=None, inference_params=None):
        batch, length, _ = hidden_states.shape
        cut = (torch.arange(length, device=hidden_states.device) % self.every == 0).expand(batch, length).contiguous()
        probability = cut.float()  # certain: 1 at a cut, 0 elsewhere
        return RoutingModuleOutput(
            boundary_prob=torch.stack((1 - probability, probability), dim=-1),
            boundary_mask=cut,
            selected_probs=torch.ones(batch, length, 1, device=hidden_states.device),
        )


def build_model(cuts, chunk, levels=LEVELS):
    """A small H-Net with one stage of chunking.

    On every sample: 2 Mamba layers, then the chunking step decides where to cut.
    On the chunks:   4 Transformer layers, at width 384.
    Back on samples: 2 Mamba layers, then a score for each level of the encoding.
    """
    config = HNetConfig(
        arch_layout=["m2", ["T4"], "m2"],
        d_model=[256, 384],
        d_intermediate=[0, 1536],
        vocab_size=levels,  # sets two things only: the rows of the lookup table for the input, and the scores at the output
        ssm_cfg=SSMConfig(chunk_size=256, d_conv=4, d_state=64, expand=2),
        attn_cfg=AttnConfig(num_heads=[4, 6], rotary_emb_dim=[32, 32], window_size=[1023, -1]),
    )
    model = HNetForCausalLM(config, device=DEVICE, dtype=torch.float32)
    model.init_weights()
    if cuts == "fixed":
        model.backbone.routing_module = FixedCuts(int(chunk))
    model.apply_lr_multiplier(LR_MULTIPLIERS)
    return model


def run_model(model, batch, chunk):
    """One pass. Returns the prediction loss in bits, the ratio loss, and where the model cut.

    cuts has one True or False per input position: True means a new chunk starts at that sample.
    """
    inputs, targets = batch[:, :-1], batch[:, 1:]
    everything_is_real = torch.ones_like(inputs, dtype=torch.bool)  # no padding: every recording has the same length
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(inputs, mask=everything_is_real)
    router = output.bpred_output[0]
    prediction = F.cross_entropy(output.logits.float().reshape(-1, output.logits.shape[-1]), targets.reshape(-1)) / math.log(2)
    ratio = load_balancing_loss(router, N=chunk)
    return prediction, ratio, router.boundary_mask


@torch.no_grad()
def evaluate(model, levels, chunk):
    """Over a whole set of recordings: average bits per sample, average chunk length, and every recording's cuts."""
    model.eval()
    total_bits, cuts = 0.0, []
    for start in range(0, len(levels), 256):
        batch = levels[start : start + 256].long()
        prediction, _, batch_cuts = run_model(model, batch, chunk)
        total_bits += prediction.item() * len(batch)
        cuts.append(batch_cuts.cpu().numpy())
    model.train()
    cuts = np.concatenate(cuts)
    return total_bits / len(levels), cuts.size / cuts.sum(), cuts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="name of the run, used for its files")
    parser.add_argument("--chunk", type=float, required=True, help="target number of samples per chunk")
    parser.add_argument("--cuts", default="learned", choices=["learned", "fixed"], help="learned: H-Net chooses. fixed: one every --chunk samples")
    parser.add_argument("--encoding", default="1024", choices=list(ENCODINGS))
    parser.add_argument("--seed", type=int, default=0, help="sets the starting weights and the order of the batches")
    parser.add_argument("--steps", type=int, default=400, help="train until this step")
    parser.add_argument("--patience", type=int, default=0, help="stop after this many evaluations without a better validation loss (0: never)")
    parser.add_argument("--resume", action="store_true", help="continue from the saved checkpoint")
    args = parser.parse_args()
    checkpoint, best_checkpoint = Path(f"checkpoints/{args.name}.pt"), Path(f"checkpoints/{args.name}-best.pt")
    log, cuts_file, best_file = Path(f"runs/{args.name}.csv"), Path(f"runs/{args.name}-cuts.npz"), Path(f"runs/{args.name}-best.npz")

    levels, ecg_id, fold, _ = load_encoded(args.encoding)
    train = torch.from_numpy(levels[np.isin(fold, TRAIN_FOLDS)]).to(DEVICE)
    val = torch.from_numpy(levels[fold == VAL_FOLD]).to(DEVICE)
    test = torch.from_numpy(levels[fold == TEST_FOLD]).to(DEVICE)

    torch.manual_seed(args.seed)  # the starting weights are drawn here
    model = build_model(args.cuts, args.chunk, ENCODINGS[args.encoding][0])
    optimizer = torch.optim.AdamW(group_params(model), lr=LEARNING_RATE)
    step, history, saved_cuts = 0, [], {"ecg_id": ecg_id[fold == VAL_FOLD][:KEEP_CUTS_FOR]}
    if args.resume:
        saved = torch.load(checkpoint, map_location=DEVICE, weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        step, history = saved["step"], saved["history"]
        saved_cuts = dict(np.load(cuts_file))
        print(f"resumed at step {step}: validation now {evaluate(model, val, args.chunk)[0]:.4f}, when saved {history[-1]['val_bits']:.4f}")
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters; {args.cuts} cuts, target chunk {args.chunk}; encoding {args.encoding}, seed {args.seed}; "
          f"{len(train)} training and {len(val)} validation recordings", flush=True)

    torch.manual_seed(args.seed * 1_000_000 + step)  # the order of the batches. A resumed run draws different batches from the ones already seen
    recent, started = [], time.time()
    while step < args.steps:
        for group in optimizer.param_groups:
            group["lr"] = LEARNING_RATE * group.get("lr_multiplier", 1.0) * min(1.0, (step + 1) / WARMUP_STEPS)
        batch = train[torch.randint(len(train), (BATCH,), device=DEVICE)].long()
        prediction, ratio, cuts = run_model(model, batch, args.chunk)
        loss = prediction + RATIO_WEIGHT * ratio
        if not torch.isfinite(loss):
            raise SystemExit(f"step {step}: the loss is not a number (prediction {prediction.item()}, ratio {ratio.item()}). Stopping.")
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        recent.append((prediction.item(), ratio.item(), cuts.numel() / cuts.sum().item()))
        step += 1

        if step % EVAL_EVERY == 0 or step == args.steps:
            seconds_per_step = (time.time() - started) / len(recent)
            train_bits, ratio_loss, train_chunk = np.mean(recent, axis=0)
            val_bits, val_chunk, cuts_now = evaluate(model, val, args.chunk)
            history.append({"step": step, "train_bits": float(train_bits), "ratio_loss": float(ratio_loss), "train_chunk": float(train_chunk),
                            "val_bits": val_bits, "val_chunk": float(val_chunk), "seconds_per_step": seconds_per_step})
            print("step {step:>6}  train {train_bits:.4f}  validation {val_bits:.4f}  ratio loss {ratio_loss:.3f}  "
                  "chunk length {val_chunk:.2f}  {seconds_per_step:.3f} s/step".format(**history[-1]), flush=True)
            checkpoint.parent.mkdir(exist_ok=True)
            state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step, "history": history, "chunk": args.chunk, "settings": vars(args)}
            torch.save(state, checkpoint)
            best = min(history, key=lambda row: row["val_bits"])
            if best["step"] == step or not best_checkpoint.exists():
                torch.save(state, best_checkpoint)  # the best so far on validation; later steps may overfit
            log.parent.mkdir(exist_ok=True)
            with log.open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=history[0].keys())
                writer.writeheader()
                writer.writerows(history)
            saved_cuts[f"step_{step:06d}"] = cuts_now[:KEEP_CUTS_FOR]  # so we can see later when, if ever, the cuts settle on beats
            np.savez_compressed(cuts_file, **saved_cuts)
            recent, started = [], time.time()
            if args.patience and step - best["step"] >= args.patience * EVAL_EVERY:
                print(f"stopping: no better validation loss since step {best['step']}", flush=True)
                break

    # The model to report is the best one on validation. The test fold is touched only here.
    best_state = torch.load(best_checkpoint, map_location=DEVICE, weights_only=False)
    model.load_state_dict(best_state["model"])
    val_bits, val_chunk, val_cuts = evaluate(model, val, args.chunk)
    test_bits, test_chunk, test_cuts = evaluate(model, test, args.chunk)
    np.savez_compressed(best_file, step=best_state["step"], val_bits=val_bits, test_bits=test_bits,
                        val_cuts=val_cuts, val_ecg_id=ecg_id[fold == VAL_FOLD], test_cuts=test_cuts, test_ecg_id=ecg_id[fold == TEST_FOLD])
    print(f"best step {best_state['step']}: validation {val_bits:.4f} (chunk {val_chunk:.2f}), test {test_bits:.4f} (chunk {test_chunk:.2f})", flush=True)


if __name__ == "__main__":
    main()
