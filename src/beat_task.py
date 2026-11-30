"""Exploratory (Nov 27, night): a task about single beats, on a dataset the models never saw (MIT-BIH Arrhythmia).

Every beat in MIT-BIH carries a cardiologist's label. Two questions, for lead II models, frozen. Any model can be
given: two stages, one stage, a cut at every sample, or the plain Transformer (which has no tokens, so only the
surprise and the per-sample vector are scored for it). The token read is always the innermost stage's.

  1. Is the model more surprised by abnormal beats? No training at all: the model's bits per sample around each beat,
     used directly as a score for "this beat is abnormal".
  2. Does the beat-sized token describe the beat? A logistic regression on one vector per beat. Three vectors compared:
       next token     the second-stage chunk vector at the first beat-level cut after the beat's R peak. The model reads
                      left to right, so the token at a cut has seen everything before that cut and nothing after it.
                      With learned cuts that cut is just before the next beat, so the token has seen exactly this beat.
       sample vector  the per-sample vector 300 ms after the R peak (the last layer before the output layer). No chunks needed.
       both           the two side by side.

    uv run python src/beat_task.py build                                   on the laptop: MIT-BIH to our encoding
    python beat_task.py vectors checkpoints/two-c8x10-s1-best.pt       on the GPU
    uv run python src/beat_task.py score runs/beats/*.npz                  on the laptop
    uv run python src/beat_task.py clock runs/beats/two-c8x10-s*.npz       on the laptop: the cuts used as a clock

clock: a beat that arrives early looks normal, so no vector above finds it. But a model that makes one cut per beat
    is also timing the beats: the gap between two cuts is the time between two beats. For each beat, six numbers are
    taken from the cuts around it (the three gaps nearest the beat, in samples and as a share of the window's usual
    gap) and a logistic regression is fitted on them. The same six numbers are taken from three other sets of cuts:
    the cardiologists' beat positions (the best a clock could do), even cuts (no clock at all), and cuts at the
    window's largest sample-to-sample changes, as many as the model made (a rule that learns nothing).

build: the MLII lead (close to lead II) of each record, brought from 360 to 100 samples per second and to levels of
    1/64 mV, cut into windows of 10 seconds. The four records with a pacemaker are left out, as is usual. Beat labels
    are grouped into the five AAMI classes (N normal, S supraventricular, V ventricular, F fusion, Q unknown).
    Records are split into the two halves used in the literature (de Chazal et al. 2004), written here from memory:
    check the lists against the paper before citing. Train on the first half, report on the second: no patient is in both.
score: AUROC on the second half for three yes-or-no questions: ventricular or not, supraventricular or not, anything
    but normal or not. The regularisation setting is chosen on five records held back from the first half.
One run of each; the models were trained on another dataset and another device, and nothing here was tuned.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_data import LEVELS, OUT, encode

MITDB = Path("data/mitdb/mit-bih-arrhythmia-database-1.0.0")
ENCODED = OUT / "mitdb_mlii_100hz_1024.npz"
WINDOW = 1000
FIRST_HALF = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
SECOND_HALF = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234]
HELD_BACK = FIRST_HALF[-5:]  # records of the first half used only to choose the regularisation setting
CLASS_OF = {**dict.fromkeys("NLRej", "N"), **dict.fromkeys("AaJS", "S"), **dict.fromkeys("VE", "V"), "F": "F", **dict.fromkeys("/fQ", "Q")}
AFTER = 30    # samples after the R peak at which the per-sample vector is read: 300 ms
AROUND = (5, 30)  # the surprise of a beat is averaged from 50 ms before its R peak to 300 ms after


def build():
    import wfdb
    from scipy.signal import resample_poly

    levels, window_record, beats = [], [], []
    for record in FIRST_HALF + SECOND_HALF:
        signal, fields = wfdb.rdsamp(str(MITDB / str(record)))
        lead = resample_poly(signal[:, fields["sig_name"].index("MLII")], 5, 18)  # 360 per second times 5/18 is 100 per second
        first_window = len(levels)
        for number in range(len(lead) // WINDOW):
            levels.append(encode(lead[number * WINDOW : (number + 1) * WINDOW]))
            window_record.append(record)
        marks = wfdb.rdann(str(MITDB / str(record)), "atr")
        for sample, symbol in zip(marks.sample, marks.symbol):
            position = round(sample * 100 / 360)
            if symbol in CLASS_OF and position // WINDOW < len(levels) - first_window:
                beats.append((first_window + position // WINDOW, position % WINDOW, CLASS_OF[symbol], record))
    beats = pd.DataFrame(beats, columns=["window", "offset", "kind", "record"])
    np.savez_compressed(ENCODED, levels=np.array(levels, dtype=np.int16), window_record=np.array(window_record),
                        beat_window=beats.window.to_numpy(), beat_offset=beats.offset.to_numpy(), beat_kind=beats.kind.to_numpy().astype(str), beat_record=beats.record.to_numpy())
    print(f"{len(levels)} windows of 10 seconds from {len(FIRST_HALF) + len(SECOND_HALF)} records; {len(beats)} labelled beats")
    print(pd.crosstab(np.where(beats.record.isin(FIRST_HALF), "first half", "second half"), beats.kind).to_string())


def vectors(args):
    import torch
    import torch.nn.functional as F

    from probe import settings_of
    from train_hnet import BEAT_FLAG, build_model, give_cuts

    data = np.load(ENCODED)
    levels = torch.from_numpy(data["levels"].astype(np.int64)).cuda()
    beat_window, beat_offset = torch.from_numpy(data["beat_window"]).cuda(), torch.from_numpy(data["beat_offset"]).cuda()
    Path("runs/beats").mkdir(parents=True, exist_ok=True)
    for path in args.files:
        saved = torch.load(path, map_location="cuda", weights_only=False)
        settings = settings_of(path, saved)
        chunked = settings.get("chunk") is not None  # the plain Transformer has no chunk setting
        stages = settings.get("chunk") if isinstance(settings.get("chunk"), list) else [settings.get("chunk")]  # one-stage runs stored a single number
        if chunked:
            model = build_model(settings["cuts"], settings["chunk"], LEVELS, settings.get("scale", 1), settings.get("gaps", False), timed=settings.get("timed", False))
        else:
            from baseline import PlainModel
            model = PlainModel(settings["width"], settings["layers"], LEVELS).cuda()
        model.load_state_dict(saved["model"])
        model.eval()
        signal = levels.clone()
        if settings.get("cuts") == "marks":  # a model whose cuts come from a beat detector: here the cardiologists' beat positions play the detector
            signal[beat_window, beat_offset] += BEAT_FLAG
        kept = {}
        if chunked:
            innermost = model.backbone
            for _ in stages:  # one step inwards per stage of chunking
                innermost = innermost.main_network
            innermost.register_forward_hook(lambda layer, inputs, output: kept.update(chunks=output[0]))
        (model.lm_head if chunked else model.to_scores).register_forward_hook(lambda layer, inputs, output: kept.update(samples=inputs[0]))

        found = {name: [] for name in ["next", "next_ok", "lag", "sample", "sample_ok", "surprise", "surprise_ok", "cuts"]}
        with torch.no_grad():
            for begin in range(0, len(signal), 256):
                batch = give_cuts(model, signal[begin : begin + 256], stages[0]) if chunked else signal[begin : begin + 256]
                inputs, targets = batch[:, :-1], batch[:, 1:]
                if chunked:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        output = model(inputs, mask=torch.ones_like(inputs, dtype=torch.bool))
                    logits = output.logits
                    stage2 = output.bpred_output[0].boundary_mask  # the innermost stage's cuts, placed on the samples
                    for router in output.bpred_output[1:]:
                        stage2 = stage2 & router.boundary_mask.gather(1, stage2.long().cumsum(dim=1) - 1)
                else:
                    logits = model(inputs)
                    stage2 = torch.zeros_like(inputs, dtype=torch.bool)  # no cuts, so no tokens
                    kept["chunks"] = torch.zeros(len(batch), 1, 1, device="cuda")
                bits = F.cross_entropy(logits.float().transpose(1, 2), targets, reduction="none") / math.log(2)  # bits[:, i] is the surprise at sample i + 1
                which2 = (stage2.long().cumsum(dim=1) - 1).clamp(min=0)  # for every sample, the number of the innermost chunk it is in
                found["cuts"].append(stage2.cpu().numpy())  # one row per window: where the innermost stage cut

                mine = (beat_window >= begin) & (beat_window < begin + len(batch))
                rows, offsets = beat_window[mine] - begin, beat_offset[mine]
                # The first beat-level cut after the R peak: the lowest position past it that is a cut.
                position = torch.arange(stage2.shape[1], device="cuda")[None, :]
                later = stage2[rows] & (position > offsets[:, None] + 2)
                ok = later.any(dim=1)
                cut_at = torch.where(ok, later.float().argmax(dim=1), 0)
                chunk = which2[rows, cut_at].clamp(max=kept["chunks"].shape[1] - 1)
                found["next"].append(kept["chunks"][rows, chunk].float().cpu().numpy().astype(np.float16))
                found["next_ok"].append(ok.cpu().numpy())
                found["lag"].append((cut_at - offsets).cpu().numpy())
                ok = offsets + AFTER < inputs.shape[1]
                found["sample"].append(kept["samples"][rows, (offsets + AFTER).clamp(max=inputs.shape[1] - 1)].float().cpu().numpy().astype(np.float16))
                found["sample_ok"].append(ok.cpu().numpy())
                ok = (offsets - AROUND[0] >= 1) & (offsets + AROUND[1] <= inputs.shape[1])
                span = (offsets[:, None] - AROUND[0] - 1 + torch.arange(sum(AROUND) + 1, device="cuda")[None, :]).clamp(0, bits.shape[1] - 1)
                found["surprise"].append(bits[rows[:, None], span].mean(dim=1).cpu().numpy())
                found["surprise_ok"].append(ok.cpu().numpy())
        name = Path(path).name.replace("-best.pt", "")
        arrays = {key: np.concatenate(parts) for key, parts in found.items()}
        np.savez_compressed(f"runs/beats/{name}.npz", **arrays)
        print(f"{name}: {len(arrays['lag'])} beats; a next token for {arrays['next_ok'].mean():.1%}" + (f", taken {np.median(arrays['lag'][arrays['next_ok']]):.0f} samples after the R peak (median)" if arrays["next_ok"].any() else ""), flush=True)


def score(args):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    data = np.load(ENCODED)
    kind, record = data["beat_kind"], data["beat_record"]
    fit_on, choose_on, report_on = np.isin(record, FIRST_HALF) & ~np.isin(record, HELD_BACK), np.isin(record, HELD_BACK), np.isin(record, SECOND_HALF)
    questions = {"ventricular": kind == "V", "supraventricular": kind == "S", "not normal": kind != "N"}
    rows = []
    for path in sorted(args.files):
        saved = np.load(path)
        usable = saved["sample_ok"] & saved["surprise_ok"]  # the same beats for every row of this model
        tried = {"surprise, no training": None, "sample vector": saved["sample"]}
        if saved["next_ok"].any():  # a model with tokens
            usable = usable & saved["next_ok"]
            tried = {"surprise, no training": None, "next token": saved["next"], "sample vector": saved["sample"], "both": np.hstack([saved["next"], saved["sample"]])}
        for how, x in tried.items():
            row = {"model": Path(path).stem, "from": how, "beats scored": int((usable & report_on).sum())}
            for question, yes in questions.items():
                if x is None:
                    row[question] = round(roc_auc_score(yes[usable & report_on], saved["surprise"][usable & report_on]), 4)
                    continue
                x32 = StandardScaler().fit(x[usable & fit_on].astype(np.float32)).transform(x.astype(np.float32))
                best = None
                for c in [0.001, 0.01, 0.1, 1.0]:
                    classifier = LogisticRegression(C=c, max_iter=1000).fit(x32[usable & fit_on], yes[usable & fit_on])
                    held = roc_auc_score(yes[usable & choose_on], classifier.predict_proba(x32[usable & choose_on])[:, 1])
                    if best is None or held > best[0]:
                        best = (held, roc_auc_score(yes[usable & report_on], classifier.predict_proba(x32[usable & report_on])[:, 1]))
                row[question] = round(best[1], 4)
            rows.append(row)
            print("  ".join(f"{key}: {value}" for key, value in row.items()), flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(Path(args.files[0]).parent / "beat-task-scores.csv", index=False)
    table["cuts"] = table.model.str.replace(r"-s\d+", "", regex=True)
    print("\naverage over seeds:")
    print(table.groupby(["cuts", "from"], sort=False)[list(questions)].mean().round(3).to_string())


def gaps_around(cut_positions, offset):
    """Six numbers about the timing of one beat, from a window's cuts: the gap that ends at the last cut before the beat,
    the gap the beat falls in and the gap after it, in samples and as a share of the window's median gap. None if a gap is missing."""
    at = np.searchsorted(cut_positions, offset, side="right") - 1  # the last cut at or before the R peak
    if at < 1 or at + 2 >= len(cut_positions):
        return None
    three = np.diff(cut_positions[at - 1 : at + 3]).astype(float)
    return np.concatenate([three, three / np.median(np.diff(cut_positions))])


def clock(args):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    data = np.load(ENCODED)
    kind, record, window, offset = data["beat_kind"], data["beat_record"], data["beat_window"], data["beat_offset"]
    levels = data["levels"].astype(int)
    fit_on, report_on = np.isin(record, FIRST_HALF), np.isin(record, SECOND_HALF)
    questions = {"supraventricular": kind == "S", "ventricular": kind == "V", "not normal": kind != "N"}
    jump = np.abs(np.diff(levels, axis=1))[:, :-1]  # the change into each sample, lined up with the cuts' positions 1 to 998
    beats_in = [np.sort(offset[window == w]) for w in range(len(levels))]  # the cardiologists' beat positions, per window

    def score(cuts_of, name, cuts_per_window=None):
        features = [gaps_around(cuts_of(w), o) for w, o in zip(window, offset)]
        usable = np.array([f is not None for f in features])
        x = np.array([f for f in features if f is not None])
        x = StandardScaler().fit(x[fit_on[usable]]).transform(x)
        row = {"cuts from": name, "beats scored": int((usable & report_on).sum())}
        for question, yes in questions.items():
            classifier = LogisticRegression(max_iter=1000).fit(x[fit_on[usable]], yes[usable & fit_on])
            row[question] = round(roc_auc_score(yes[usable & report_on], classifier.predict_proba(x[report_on[usable]])[:, 1]), 4)
        print("  ".join(f"{key}: {value}" for key, value in row.items()), flush=True)
        return row

    rows = [score(lambda w: beats_in[w], "the cardiologists' beat positions (ceiling)"),
            score(lambda w: np.arange(0, 999, 77), "even cuts every 77 samples (no clock)")]
    for path in sorted(args.files):
        cuts = np.load(path)["cuts"]
        rows.append(score(lambda w: np.flatnonzero(cuts[w]), Path(path).stem))
        counts = cuts.sum(axis=1)
        order = np.argsort(-jump, axis=1)
        rows.append(score(lambda w: np.sort(order[w, : counts[w]]) + 1, f"largest jumps, as many cuts as {Path(path).stem}"))
    pd.DataFrame(rows).to_csv(Path(args.files[0]).parent / "beat-clock-scores.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("half", choices=["build", "vectors", "score", "clock"])
    parser.add_argument("files", nargs="*")
    args = parser.parse_args()
    build() if args.half == "build" else vectors(args) if args.half == "vectors" else score(args) if args.half == "score" else clock(args)
