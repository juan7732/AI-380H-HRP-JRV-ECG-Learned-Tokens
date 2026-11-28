"""H-Net on encoded ECG: the model that learns where to cut. Needs an NVIDIA GPU (see SETUP-CLOUD.md).

    python train_hnet.py --name hnet-c16-s1 --chunk 16 --seed 1 --steps 12000 --patience 6     learned cuts
    python train_hnet.py --name fixed-c16-s1 --chunk 16 --cuts fixed --seed 1 --steps 12000 --patience 6    a cut every 16 samples
    python train_hnet.py --name hnet-c16 --chunk 16 --steps 14000 --resume          continue from checkpoints/hnet-c16.pt
    python train_hnet.py --name two-c8x10-s1 --chunk 8 10 --seed 1 --steps 12000 --patience 6    two stages of cuts

Writes checkpoints/<name>.pt (latest), checkpoints/<name>-best.pt (best on validation), runs/<name>.csv,
runs/<name>-cuts.npz (cuts on 64 validation recordings at every evaluation) and, at the end,
runs/<name>-best.npz (cuts on every validation and test recording, from the best checkpoint).

The model is trained on two losses added together:
  prediction loss   bits per sample for the next sample, the same measure as baseline.py
  ratio loss        pushes the share of positions where the model cuts towards 1 in every --chunk positions

With two numbers after --chunk the model has two stages. The first stage cuts the samples into chunks, about one every
8 samples in the example. The second stage cuts that sequence of chunks again, about one every 10 chunks, so its pieces
are about 80 samples long. Each stage has its own ratio loss. A second-stage cut is always also a first-stage cut.

With --gaps the layers that run on chunks are told how many samples passed since the previous cut (GapSignal below).
Without it they see the chunks in order but not how long each one lasted, so a fast and a slow heartbeat look alike.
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
from hnet.modules.rotary import apply_rotary_emb_torch
from hnet.modules.utils import apply_optimization_params
from hnet.utils.train import group_params

from ecg_data import ENCODINGS, LEVELS, TEST_FOLD, TRAIN_FOLDS, VAL_FOLD, load_encoded

BATCH = 64
LEARNING_RATE = 5e-4
LR_MULTIPLIERS = {1: [2.0, 1.0], 2: [2.0, 1.5, 1.0]}  # by number of stages. The outer layers (on samples) learn faster than the inner ones (on chunks); values from the paper, appendix C
RATIO_WEIGHT = 0.03          # weight of the ratio loss; the paper uses 0.03 in all experiments
WARMUP_STEPS = 200
EVAL_EVERY = 200
EVAL_BATCH = 64             # recordings per pass when measuring. Was 256 on Nov 26; with 1,024 scores per sample that needs too much GPU memory when many runs share a card
KEEP_CUTS_FOR = 64           # validation recordings whose cuts are saved at every evaluation
MAX_GAP = 255                # the longest gap between two cuts that gets its own vector, in samples (2.55 seconds); longer ones share it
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
        if mask is not None:
            cut = cut & mask  # in a second stage the rows are padded to the same length; padding is never a cut
        probability = cut.float()  # certain: 1 at a cut, 0 elsewhere
        return RoutingModuleOutput(
            boundary_prob=torch.stack((1 - probability, probability), dim=-1),
            boundary_mask=cut,
            selected_probs=torch.ones(batch, length, 1, device=hidden_states.device),
        )


BEAT_FLAG = 4096  # added to a sample's level to say "an R peak mark is here". Taken off again before the model sees the sample


def flag_beats(levels, ecg_id, points):
    """For --cuts marks: a copy of the levels with BEAT_FLAG added at every R peak mark, so the marks travel with the samples."""
    flagged = levels.copy()
    for row, recording in enumerate(ecg_id):
        peaks = np.array(points[int(recording)].get("R peak", []), dtype=int)
        flagged[row, peaks[peaks < levels.shape[1]]] += BEAT_FLAG
    return flagged


class GivenCuts(torch.nn.Module):
    """Stands in for a chunking step when the cuts come from outside the model (--cuts marks): the beat detector's marks.

    give_cuts() sets `cut` before every pass. Nothing here is learned.
    """

    cut = None

    def forward(self, hidden_states, cu_seqlens=None, mask=None, inference_params=None):
        batch, length, _ = hidden_states.shape
        cut = self.cut if mask is None else self.cut & mask
        probability = cut.float()
        return RoutingModuleOutput(
            boundary_prob=torch.stack((1 - probability, probability), dim=-1),
            boundary_mask=cut,
            selected_probs=torch.ones(batch, length, 1, device=hidden_states.device),
        )


def give_cuts(model, batch, every):
    """For a model built with --cuts marks: take the beat flags off the batch and tell both chunking steps where to cut.

    First stage: a cut at every R peak mark, and every `every` samples counted from the mark (from the start of the
    recording until the first mark). Second stage: a cut at every R peak mark, so one chunk is one beat, from one
    R peak to the next. For any other model this returns the batch untouched.
    """
    first, second = model.backbone.routing_module, getattr(model.backbone.main_network, "routing_module", None)
    if not isinstance(first, GivenCuts):
        return batch
    beats = (batch >= BEAT_FLAG)[:, :-1]  # the model's inputs are all samples but the last
    batch = batch % BEAT_FLAG
    position = torch.arange(beats.shape[1], device=batch.device).expand_as(beats)
    last_mark = torch.where(beats, position, 0).cummax(dim=1).values  # the position of the latest mark so far, 0 before the first
    first.cut = (position - last_mark) % every == 0
    # The second stage answers per first-stage chunk. Number the chunks along each recording; a chunk is a beat's first if it starts on a mark.
    which_chunk = first.cut.long().cumsum(dim=1) - 1
    second.cut = torch.zeros(len(batch), int(which_chunk.max()) + 1, dtype=torch.bool, device=batch.device)
    rows, columns = torch.nonzero(beats, as_tuple=True)
    second.cut[rows, which_chunk[rows, columns]] = True
    second.cut[:, 0] = True  # a recording's first chunk always starts a chunk of the second stage
    return batch


MAX_POSITION = 5000  # the longest recording in samples, for the table of rotations below


class TimedPositions(torch.nn.Module):
    """Exploratory (Nov 27, night; --timed): the innermost layers count position in samples, not in chunks.

    A Transformer layer tells positions apart by rotating its vectors by an angle that grows with the position (rotary
    positions). In H-Net the innermost layers see chunks, numbered 0, 1, 2, ..., so two beats one second apart and two
    beats half a second apart look the same distance apart. Here the angle comes from the sample at which each chunk
    starts, so the distance between two chunks is the time between them. It wraps the released position module and
    uses its table of angles; GapSignal's bookkeeping supplies where each chunk starts. Not validated beyond "it runs".
    """

    def __init__(self, rotary):
        super().__init__()
        self.rotary, self.positions = rotary, None

    def forward(self, qkv, **named):
        # qkv: (recordings, chunks, 3, heads, width per head): the queries, keys and values of one attention layer.
        assert qkv.dim() == 5 and self.positions is not None, "timed positions need the padded layout and the chunk starts"
        self.rotary._update_cos_sin_cache(MAX_POSITION, device=qkv.device, dtype=qkv.dtype)
        when = self.positions[:, : qkv.shape[1]]  # the sample at which each chunk starts
        cos, sin = self.rotary._cos_cached[when].to(qkv.dtype), self.rotary._sin_cached[when].to(qkv.dtype)
        queries = apply_rotary_emb_torch(qkv[:, :, 0], cos, sin, self.rotary.interleaved)
        keys = apply_rotary_emb_torch(qkv[:, :, 1], cos, sin, self.rotary.interleaved)
        return torch.stack([queries, keys, qkv[:, :, 2]], dim=2)


class LeadsTogether(torch.nn.Module):
    """Exploratory (Nov 27, night): all twelve leads enter the model together, one time step at a time (--encoding 12together).

    Each lead has its own table of one vector per level. At every time step the twelve leads' vectors are added, so the
    model sees one sequence of 999 steps for the whole recording and makes one set of cuts for all the leads.
    """

    def __init__(self, leads, levels, width):
        super().__init__()
        self.table = torch.nn.Embedding(leads * levels, width)
        self.register_buffer("first_row", torch.arange(leads) * levels, persistent=False)  # where each lead's rows start in the table
        self.scale = leads**-0.5  # twelve vectors added are about 3.5 times larger than one; bring the sum back to the size of one

    def forward(self, samples):  # (recordings, time steps, leads), each a level
        return self.table(samples + self.first_row).sum(dim=2) * self.scale


class GapSignal(torch.nn.Module):
    """Tells the layers that run on chunks how much time passed between cuts (added Nov 27, 2026; not part of H-Net).

    H-Net hands its inner layers one vector per chunk, in order. Nothing says how long a chunk lasted. This adds to
    every chunk's vector a learned vector for "this many samples since the previous cut". There is one such vector
    for each gap from 0 to MAX_GAP samples; they start at zero, so at the start of training the model is exactly H-Net.

    It works through two hooks, so the H-Net code is unchanged: one remembers where the chunking step cut, the other
    adds the gap vectors to the chunks just before the inner layers receive them. Only the past is used: the gap
    of a chunk is known at the moment that chunk starts.
    """

    def __init__(self, stage, width, before=None, add=True):
        super().__init__()
        self.before = before  # the GapSignal of the stage outside this one, or None for the first stage
        self.add = add        # False with --timed alone: only keep track of where each chunk starts, add nothing
        self.timed = []       # with --timed: the inner layers' position modules, which are told where each chunk starts
        if add:
            self.vectors = torch.nn.Embedding(MAX_GAP + 1, width, device=DEVICE)
            torch.nn.init.zeros_(self.vectors.weight)
        stage.routing_module.register_forward_hook(self.remember_cuts)
        stage.main_network.register_forward_pre_hook(self.add_to_chunks, with_kwargs=True)

    def remember_cuts(self, layer, inputs, output):
        self.cuts = output.boundary_mask  # (recordings, positions): True where a chunk starts

    def add_to_chunks(self, layer, inputs, named_inputs):
        chunks = inputs[0]  # (recordings, most chunks in the batch, width)
        cuts = self.cuts
        positions = cuts.shape[1]
        # The sample at which each position of this stage starts. First stage: positions are samples. Second: they are first-stage chunks.
        starts_at = self.before.chunk_starts if self.before is not None else torch.arange(positions, device=cuts.device).expand_as(cuts)
        # The same reordering H-Net's chunking uses: the positions where a chunk starts come first, in order.
        order = torch.argsort(torch.arange(positions, device=cuts.device)[None, :] + (~cuts).long() * positions, dim=1)[:, : chunks.shape[1]]
        self.chunk_starts = starts_at.gather(1, order)  # the sample at which each chunk starts
        for positions_module in self.timed:
            positions_module.positions = self.chunk_starts
        if not self.add:
            return None  # the chunks go on unchanged
        gap = torch.diff(self.chunk_starts, dim=1, prepend=self.chunk_starts[:, :1]).clamp(0, MAX_GAP)  # samples since the previous cut; 0 for the first chunk
        return (chunks + self.vectors(gap).to(chunks.dtype),) + inputs[1:], named_inputs


def build_model(cuts, chunk, levels=LEVELS, scale=1, gaps=False, leads=1, timed=False):
    """A small H-Net. chunk is a list: one target chunk length gives one stage of chunking, two give two stages.
    scale multiplies every width: 2 gives a model with about four times the parameters.

    One stage:
      On every sample: 2 Mamba layers, then the chunking step decides where to cut.
      On the chunks:   4 Transformer layers, at width 384.
      Back on samples: 2 Mamba layers, then a score for each level of the encoding.

    Two stages: the same model with a middle level added. On the first stage's chunks: 1 Mamba layer, a second
    chunking step, the 4 Transformer layers on the second stage's chunks, and 1 Mamba layer on the way back.
    """
    chunk = chunk if isinstance(chunk, list) else [chunk]  # checkpoints of one-stage runs made before Nov 27 stored a single number
    if len(chunk) == 1:
        layout, widths, mlp, heads, window = ["m2", ["T4"], "m2"], [256, 384], [0, 1536], [4, 6], [1023, -1]
    else:
        layout, widths, mlp, heads, window = ["m2", ["m1", ["T4"], "m1"], "m2"], [256, 256, 384], [0, 0, 1536], [4, 4, 6], [1023, 1023, -1]
    widths, mlp, heads = [w * scale for w in widths], [m * scale for m in mlp], [h * scale for h in heads]
    config = HNetConfig(
        arch_layout=layout,
        d_model=widths,
        d_intermediate=mlp,
        vocab_size=levels,  # sets two things only: the rows of the lookup table for the input, and the scores at the output
        ssm_cfg=SSMConfig(chunk_size=256, d_conv=4, d_state=64, expand=2),
        attn_cfg=AttnConfig(num_heads=heads, rotary_emb_dim=[32] * len(widths), window_size=window),
    )
    model = HNetForCausalLM(config, device=DEVICE, dtype=torch.float32)
    model.init_weights()
    if leads > 1:  # exploratory: the leads enter together (LeadsTogether) and the output layer gives every lead its own set of scores
        model.embeddings = LeadsTogether(leads, levels, widths[0]).to(DEVICE)
        model.lm_head = torch.nn.Linear(widths[0], leads * levels, bias=False).to(DEVICE)
        torch.nn.init.normal_(model.lm_head.weight, std=0.02)
    if cuts == "fixed":
        stage = model.backbone
        for every in chunk:  # the outer stage first, then the one inside it
            stage.routing_module = FixedCuts(int(every))
            stage = stage.main_network
    if cuts == "marks":  # two stages only: see give_cuts
        model.backbone.routing_module, model.backbone.main_network.routing_module = GivenCuts(), GivenCuts()
    multipliers = LR_MULTIPLIERS[len(chunk)]
    model.apply_lr_multiplier(multipliers)
    if gaps or timed:
        signals, stage = [], model.backbone
        for number in range(len(chunk)):  # one per stage of chunking, the outer one first
            signals.append(GapSignal(stage, widths[number], signals[-1] if signals else None, add=gaps))
            if gaps:
                apply_optimization_params(signals[-1].vectors.weight, lr_multiplier=multipliers[number + 1])  # learns at the rate of the layers it feeds
            stage = stage.main_network
        model.gap_signals = torch.nn.ModuleList(signals)
        if timed:  # stage is now the innermost network: every attention layer in it gets timed positions
            for layer in [layer for layer in stage.modules() if isinstance(getattr(layer, "rotary_emb", None), torch.nn.Module)]:
                layer.rotary_emb = TimedPositions(layer.rotary_emb)
                signals[-1].timed.append(layer.rotary_emb)
            assert signals[-1].timed, "no position modules found in the innermost network"
    return model


def ratio_loss(router, target, real):
    """The paper's ratio loss (section 2.2.3): smallest when the model cuts at one position in every `target`.

    The same formula as load_balancing_loss in the released code, counted over real positions only. In a second
    stage the rows are padded to a common length, and the released function counts the padding as positions with
    no cut, which pushes the model to cut more often than its target. With no padding the two give the same number.
    """
    if target <= 1:  # a cut at every sample (--cuts fixed --chunk 1): there is no ratio to hold, and the formula below would divide by zero
        return torch.zeros((), device=real.device)
    cut = router.boundary_mask[real].float().mean()             # share of positions where the model cut
    wanted = router.boundary_prob[..., -1][real].float().mean()  # the average probability of a cut that it gave
    return ((1 - cut) * (1 - wanted) + cut * wanted * (target - 1)) * target / (target - 1)


def run_model(model, batch, chunk):
    """One pass. Returns the prediction loss in bits, the ratio loss, and where the model cut, one array per stage.

    Each array of cuts has one True or False per input sample: True means a new chunk of that stage starts there.
    """
    batch = give_cuts(model, batch, chunk[0])  # does something only with --cuts marks
    inputs, targets = batch[:, :-1], batch[:, 1:]
    everything_is_real = torch.ones(inputs.shape[:2], dtype=torch.bool, device=inputs.device)  # no padding: every recording has the same length
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(inputs, mask=everything_is_real)
    routers = output.bpred_output  # what each chunking step decided, the outer stage first
    levels = output.logits.shape[-1] // (inputs.shape[2] if inputs.dim() == 3 else 1)  # with the leads together, the scores of all leads sit side by side
    prediction = F.cross_entropy(output.logits.float().reshape(-1, levels), targets.reshape(-1)) / math.log(2)
    ratio, real = 0.0, everything_is_real
    for router, target in zip(routers, chunk):  # one ratio loss per stage, added
        ratio = ratio + ratio_loss(router, target, real)
        # The next stage works on this stage's chunks. A recording with fewer chunks than the longest one is padded.
        count = router.boundary_mask.sum(dim=1)
        real = torch.arange(int(count.max()), device=batch.device)[None, :] < count[:, None]
    cuts = [routers[0].boundary_mask]
    if len(routers) == 2:
        # The second stage says yes or no for each first-stage chunk, not for each sample. To place its cuts on the
        # samples: number the first-stage chunks along the recording, and look up each sample's chunk in the second stage's answer.
        which_chunk = cuts[0].long().cumsum(dim=1) - 1
        cuts.append(cuts[0] & routers[1].boundary_mask.gather(1, which_chunk))
    return prediction, ratio, cuts


@torch.no_grad()
def evaluate(model, levels, chunk):
    """Over a whole set of recordings: average bits per sample, and per stage the average chunk length in samples and every recording's cuts."""
    model.eval()
    total_bits, cuts = 0.0, [[] for _ in chunk]
    for start in range(0, len(levels), EVAL_BATCH):
        batch = levels[start : start + EVAL_BATCH].long()
        prediction, _, batch_cuts = run_model(model, batch, chunk)
        total_bits += prediction.item() * len(batch)
        for stage, stage_cuts in enumerate(batch_cuts):
            cuts[stage].append(stage_cuts.cpu().numpy())
    model.train()
    cuts = [np.concatenate(stage_cuts) for stage_cuts in cuts]
    return total_bits / len(levels), [c.size / c.sum() for c in cuts], cuts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="name of the run, used for its files")
    parser.add_argument("--chunk", type=float, nargs="+", required=True, help="target chunk length. One number: one stage, in samples. Two numbers: two stages, the second counted in first-stage chunks")
    parser.add_argument("--cuts", default="learned", choices=["learned", "fixed", "marks"], help="learned: H-Net chooses. fixed: one every --chunk samples. marks: at the R peak marks of a beat detector (two stages; see give_cuts)")
    parser.add_argument("--encoding", default="1024", choices=list(ENCODINGS))
    parser.add_argument("--seed", type=int, default=0, help="sets the starting weights and the order of the batches")
    parser.add_argument("--order-seed", type=int, default=None, help="sets the order of the batches only (default: the same as --seed). With --seed this separates the two")
    parser.add_argument("--scale", type=int, default=1, help="multiplies every width of the model. 2: about four times the parameters")
    parser.add_argument("--timed", action="store_true", help="exploratory: the innermost layers count position in samples, not in chunks (TimedPositions)")
    parser.add_argument("--gaps", action="store_true", help="tell the layers that run on chunks how many samples passed since the previous cut")
    parser.add_argument("--eval-every", type=int, default=EVAL_EVERY, help="steps between evaluations. With twelve leads the validation set is twelve times larger, so evaluate less often")
    parser.add_argument("--steps", type=int, default=400, help="train until this step")
    parser.add_argument("--patience", type=int, default=0, help="stop after this many evaluations without a better validation loss (0: never)")
    parser.add_argument("--hours", type=float, default=0, help="stop training after this many hours and finish as usual from the best checkpoint (0: no limit). For runs left unattended")
    parser.add_argument("--resume", action="store_true", help="continue from the saved checkpoint")
    parser.add_argument("--best-only", action="store_true", help="at the end, delete the latest checkpoint and keep only the best one (saves disk when there are many runs)")
    args = parser.parse_args()
    checkpoint, best_checkpoint = Path(f"checkpoints/{args.name}.pt"), Path(f"checkpoints/{args.name}-best.pt")
    log, cuts_file, best_file = Path(f"runs/{args.name}.csv"), Path(f"runs/{args.name}-cuts.npz"), Path(f"runs/{args.name}-best.npz")

    levels, ecg_id, fold, points = load_encoded(args.encoding)
    if args.cuts == "marks":
        levels = flag_beats(levels, ecg_id, points)
    train = torch.from_numpy(levels[np.isin(fold, TRAIN_FOLDS)]).to(DEVICE)
    val = torch.from_numpy(levels[fold == VAL_FOLD]).to(DEVICE)
    test = torch.from_numpy(levels[fold == TEST_FOLD]).to(DEVICE)

    torch.manual_seed(args.seed)  # the starting weights are drawn here
    model = build_model(args.cuts, args.chunk, ENCODINGS[args.encoding][0], args.scale, args.gaps, leads=levels.shape[2] if levels.ndim == 3 else 1, timed=args.timed)
    optimizer = torch.optim.AdamW(group_params(model), lr=LEARNING_RATE)
    step, history, saved_cuts = 0, [], {"ecg_id": ecg_id[fold == VAL_FOLD][:KEEP_CUTS_FOR]}
    if args.resume:
        saved = torch.load(checkpoint, map_location=DEVICE, weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        step, history = saved["step"], saved["history"]
        saved_cuts = dict(np.load(cuts_file))
        print(f"resumed at step {step}: validation now {evaluate(model, val, args.chunk)[0]:.4f}, when saved {history[-1]['val_bits']:.4f}")
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters; {args.cuts} cuts{' with gap signal' if args.gaps else ''}, target chunk {' then '.join(str(c) for c in args.chunk)}; encoding {args.encoding}, seed {args.seed}; "
          f"{len(train)} training and {len(val)} validation recordings", flush=True)

    order_seed = args.seed if args.order_seed is None else args.order_seed
    torch.manual_seed(order_seed * 1_000_000 + step)  # the order of the batches. A resumed run draws different batches from the ones already seen
    recent, started, began = [], time.time(), time.time()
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
        recent.append((prediction.item(), ratio.item(), cuts[0].numel() / cuts[0].sum().item()))
        step += 1

        if step % args.eval_every == 0 or step == args.steps:
            seconds_per_step = (time.time() - started) / len(recent)
            train_bits, ratio_loss, train_chunk = np.mean(recent, axis=0)
            val_bits, val_chunk, cuts_now = evaluate(model, val, args.chunk)
            history.append({"step": step, "train_bits": float(train_bits), "ratio_loss": float(ratio_loss), "train_chunk": float(train_chunk),
                            "val_bits": val_bits, "val_chunk": float(val_chunk[0]), "seconds_per_step": seconds_per_step})
            if len(val_chunk) == 2:
                history[-1]["val_chunk_stage2"] = float(val_chunk[1])  # in samples, like the first
            print("step {step:>6}  train {train_bits:.4f}  validation {val_bits:.4f}  ratio loss {ratio_loss:.3f}  ".format(**history[-1])
                  + "chunk length " + ", ".join(f"{c:.2f}" for c in val_chunk) + "  {seconds_per_step:.3f} s/step".format(**history[-1]), flush=True)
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
            saved_cuts[f"step_{step:06d}"] = cuts_now[0][:KEEP_CUTS_FOR]  # so we can see later when, if ever, the cuts settle on beats
            if len(cuts_now) == 2:
                saved_cuts[f"stage2_step_{step:06d}"] = cuts_now[1][:KEEP_CUTS_FOR]
            np.savez_compressed(cuts_file, **saved_cuts)
            recent, started = [], time.time()
            if args.patience and step - best["step"] >= args.patience * args.eval_every:
                print(f"stopping: no better validation loss since step {best['step']}", flush=True)
                break
            if args.hours and time.time() - began > args.hours * 3600:
                print(f"stopping: the time limit of {args.hours} hours was reached at step {step}", flush=True)
                break

    # The model to report is the best one on validation. The test fold is touched only here.
    best_state = torch.load(best_checkpoint, map_location=DEVICE, weights_only=False)
    model.load_state_dict(best_state["model"])
    val_bits, val_chunk, val_cuts = evaluate(model, val, args.chunk)
    test_bits, test_chunk, test_cuts = evaluate(model, test, args.chunk)
    second = {"val_cuts_stage2": val_cuts[1], "test_cuts_stage2": test_cuts[1]} if len(args.chunk) == 2 else {}
    np.savez_compressed(best_file, step=best_state["step"], val_bits=val_bits, test_bits=test_bits, val_cuts=val_cuts[0], val_ecg_id=ecg_id[fold == VAL_FOLD],
                        test_cuts=test_cuts[0], test_ecg_id=ecg_id[fold == TEST_FOLD], **second)
    lengths = lambda found: ", ".join(f"{c:.2f}" for c in found)
    if args.best_only:
        checkpoint.unlink()
    print(f"best step {best_state['step']}: validation {val_bits:.4f} (chunk {lengths(val_chunk)}), test {test_bits:.4f} (chunk {lengths(test_chunk)})", flush=True)


if __name__ == "__main__":
    main()
