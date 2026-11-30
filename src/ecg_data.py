"""ECG data for the project: lead II of PTB-XL at 100 samples per second, each sample one of 1,024 levels.

    ./download_data.sh ptb-xl ptb-xl-plus      fetch the datasets (once)
    uv run python src/ecg_data.py                  build data/encoded/
    uv run python src/ecg_data.py --figures        build, then draw the check figures into figures/
    uv run python src/ecg_data.py --12leads        build, and also encode all twelve leads (for the pooled-leads runs)

Everything built here goes into data/, which is git-ignored. Other scripts import
encode, decode and load_encoded from this file.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

PTBXL = Path("data/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3")
FIDUCIALS = Path("data/ptb-xl-plus/ptb-xl-a-comprehensive-electrocardiographic-feature-dataset-1.0.1/fiducial_points/ecgdeli")
OUT = Path("data/encoded")

# The encoding (issue #4). Since Nov 27, 2026 it has 1,024 levels; the first runs (Nov 26) used 256.
LEAD = "II"
RATE = 100                 # samples per second
STEP_MV = 1 / 64           # one level is 1/64 of a millivolt (15.625 microvolts)
LEVELS = 1024              # how many levels the main encoding has: -8 mV to +7.984 mV
ZERO_LEVEL = LEVELS // 2   # the level that means 0 mV

# Every encoding a model was trained on: its name, how many levels it has, and the file build() saves it in.
ENCODINGS = {
    "1024": (1024, "lead2_100hz_1024.npz"),     # the main one
    "256": (256, "lead2_100hz.npz"),            # the Nov 26 results: same step, -2 mV to +1.984 mV
    "curved": (256, "lead2_100hz_curved.npz"),  # the curved scale tried on Nov 26
    "12leads": (1024, "leads12_100hz_1024.npz"),  # all twelve leads on the main scale, each lead its own sequence
    "12together": (1024, "leads12_100hz_1024.npz"),  # exploratory: the twelve leads side by side at every time step, one sequence per recording
    "500hz": (1024, "lead2_500hz_1024.npz"),    # exploratory (Nov 27, night): lead II at 500 samples per second, 5,000 samples a recording
    "12leads+more": (1024, "leads12_100hz_1024.npz"),  # the same, with the recordings of more_data.py added to the training folds
}

# The split recommended by the dataset paper (Wagner et al. 2020).
TRAIN_FOLDS = [0, 1, 2, 3, 4, 5, 6, 7, 8]  # fold 0 is not PTB-XL's: it marks recordings from other datasets (more_data.py), used for training only
VAL_FOLD = 9
TEST_FOLD = 10


def encode(mv, levels=LEVELS):
    """Millivolts to whole numbers from 0 to levels - 1. The middle level is 0 mV; anything beyond the ends is clipped.

    The step is the same whatever the number of levels, so more levels means a wider range, not finer steps.
    """
    codes = np.round(np.asarray(mv) / STEP_MV) + levels // 2
    return np.clip(codes, 0, levels - 1).astype(np.uint8 if levels <= 256 else np.int16)  # 1,024 levels do not fit in one byte


def decode(codes, levels=LEVELS):
    """Levels back to millivolts."""
    return (np.asarray(codes).astype(np.float32) - levels // 2) * STEP_MV


# A second encoding, tried as an experiment next to the first: a curved scale (mu-law, as used for audio).
# Levels are close together near 0 mV and far apart at the peaks, and the range reaches 4 mV either side.
CURVED_TOP_MV = 4.0
CURVED_MU = 255


def encode_curved(mv):
    """Millivolts to levels 0..255 on the curved scale. Anything beyond 4 mV either side is clipped."""
    x = np.clip(np.asarray(mv) / CURVED_TOP_MV, -1, 1)
    curved = np.sign(x) * np.log1p(CURVED_MU * np.abs(x)) / np.log1p(CURVED_MU)  # stretches small values, squeezes large ones
    return np.round((curved + 1) / 2 * 255).astype(np.uint8)


def decode_curved(levels):
    """Levels 0..255 on the curved scale back to millivolts."""
    curved = np.asarray(levels).astype(np.float32) / 255 * 2 - 1
    return np.sign(curved) * np.expm1(np.abs(curved) * np.log1p(CURVED_MU)) / CURVED_MU * CURVED_TOP_MV


def load_signals(table):
    """Lead II of every recording in the table, in millivolts. Shape: (recordings, 1000)."""
    lead = wfdb.rdheader(str(PTBXL / table.filename_lr.iloc[0])).sig_name.index(LEAD)
    signals = np.empty((len(table), 10 * RATE), dtype=np.float32)
    for row, name in enumerate(table.filename_lr):
        signals[row] = wfdb.rdsamp(str(PTBXL / name), channels=[lead])[0][:, 0]
    return signals


def load_all_leads(table):
    """All twelve leads of every recording in the table, in millivolts. Shape: (recordings, 12, 1000). About a minute."""
    signals = np.empty((len(table), 12, 10 * RATE), dtype=np.float32)
    for row, name in enumerate(table.filename_lr):
        signals[row] = wfdb.rdsamp(str(PTBXL / name))[0].T  # the file has samples down and leads across
    return signals


def fiducial_points(ecg_id, lead=LEAD, rate=RATE):
    """The marks PTB-XL+ gives for one recording on one lead (lead II unless told otherwise), found by the ECGdeli software.

    Returns {kind: [positions]} with positions in samples at `rate` per second (100 unless told otherwise), for example
    {"R peak": [23, 116, ...], "QRS onset": [17, 110, ...], ...}. Empty if PTB-XL+ has no file.
    """
    path = FIDUCIALS / f"{ecg_id // 1000 * 1000:05d}" / f"{ecg_id:05d}_points_lead_{lead}"
    if not Path(f"{path}.atr").exists():
        return {}
    marks = wfdb.rdann(str(path), "atr")  # positions are at 500 samples per second
    points = {}
    for sample, kind in zip(marks.sample, marks.aux_note):
        points.setdefault(kind, []).append(min(round(int(sample) * rate / 500), 10 * rate - 1))
    return points


def build_500():
    """Exploratory: lead II at 500 samples per second, from PTB-XL's high-rate files, on the same 1,024 levels. About five minutes."""
    table = pd.read_csv(PTBXL / "ptbxl_database.csv")
    lead = wfdb.rdheader(str(PTBXL / table.filename_hr.iloc[0])).sig_name.index(LEAD)
    signals = np.empty((len(table), 5000), dtype=np.float32)
    for row, name in enumerate(table.filename_hr):
        signals[row] = wfdb.rdsamp(str(PTBXL / name), channels=[lead])[0][:, 0]
    np.savez_compressed(OUT / ENCODINGS["500hz"][1], levels=encode(signals), ecg_id=table.ecg_id.to_numpy(), fold=table.strat_fold.to_numpy())
    points = {int(ecg_id): fiducial_points(int(ecg_id), rate=500) for ecg_id in table.ecg_id}
    (OUT / "fiducial_points_500hz.json").write_text(json.dumps(points))
    clipped = (signals < decode(0)) | (signals > decode(LEVELS - 1))
    jumps = np.abs(np.diff(encode(signals).astype(int), axis=1))
    print(f"{len(table)} recordings of {signals.shape[1]} samples; {clipped.mean():.4%} of samples clipped; "
          f"the average change from one sample to the next is {jumps.mean():.2f} levels (compare the 100 per second file)")


def build():
    """Encode every recording in each encoding and collect its marks. Writes four files into data/encoded/."""
    table = pd.read_csv(PTBXL / "ptbxl_database.csv")
    signals = load_signals(table)
    ids = {"ecg_id": table.ecg_id.to_numpy(), "fold": table.strat_fold.to_numpy()}

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / ENCODINGS["1024"][1], levels=encode(signals, 1024), **ids)
    np.savez(OUT / ENCODINGS["256"][1], levels=encode(signals, 256), **ids)
    np.savez(OUT / ENCODINGS["curved"][1], levels=encode_curved(signals), **ids)
    points = {int(ecg_id): fiducial_points(int(ecg_id)) for ecg_id in table.ecg_id}
    (OUT / "fiducial_points.json").write_text(json.dumps(points))

    without_marks = [ecg_id for ecg_id, p in points.items() if "R peak" not in p]
    print(f"recordings {len(table)}, patients {table.patient_id.nunique()}")
    print(f"train {table.strat_fold.isin(TRAIN_FOLDS).sum()}, validation {(table.strat_fold == VAL_FOLD).sum()}, test {(table.strat_fold == TEST_FOLD).sum()}")
    if "--12leads" in sys.argv:
        leads = load_all_leads(table)
        clipped = (leads < decode(0)) | (leads > decode(LEVELS - 1))
        np.savez_compressed(OUT / ENCODINGS["12leads"][1], levels=encode(leads), lead_names=wfdb.rdheader(str(PTBXL / table.filename_lr.iloc[0])).sig_name, **ids)
        lead_names = wfdb.rdheader(str(PTBXL / table.filename_lr.iloc[0])).sig_name
        marks = {int(ecg_id): [fiducial_points(int(ecg_id), lead) for lead in lead_names] for ecg_id in table.ecg_id}  # one set of marks per lead, in the order of the leads
        (OUT / "fiducial_points_12leads.json").write_text(json.dumps(marks))
        print(f"twelve leads: marks for {sum(1 for m in marks.values() for lead in m if 'R peak' in lead)} of {12 * len(marks)} lead recordings")
        print(f"twelve leads, {LEVELS} levels: clipped {clipped.mean() * 100:.5f}% of samples, in {clipped.any(axis=(1, 2)).sum()} recordings ({clipped.any(axis=(1, 2)).mean() * 100:.2f}%)")
    for levels in [1024, 256]:
        error = np.abs(decode(encode(signals, levels), levels) - signals)
        clipped = (signals < decode(0, levels)) | (signals > decode(levels - 1, levels))
        print(f"{levels} levels, {decode(0, levels):.0f} to {decode(levels - 1, levels):.3f} mV:")
        print(f"  round trip, all samples:       average error {error.mean() * 1000:.2f} uV, worst {error.max():.3f} mV")
        print(f"  round trip, unclipped samples: average error {error[~clipped].mean() * 1000:.2f} uV, worst {error[~clipped].max() * 1000:.2f} uV")
        print(f"  clipped: {clipped.mean() * 100:.4f}% of samples ({clipped.sum()}), in {clipped.any(axis=1).sum()} recordings")
    print(f"R peaks: {sum(len(p.get('R peak', [])) for p in points.values())} in all; recordings without marks: {without_marks}")
    return table, signals


def load_encoded(encoding="1024"):
    """What build() saved: levels (recordings, 1000), ecg_id, fold, and the marks keyed by ecg_id.

    encoding is one of the names in ENCODINGS: "1024" (the main one), "256" (the Nov 26 results) or "curved".
    """
    saved = np.load(OUT / ENCODINGS[encoding][1])
    marks_file = "fiducial_points_500hz.json" if encoding == "500hz" else "fiducial_points.json"
    points = {int(ecg_id): p for ecg_id, p in json.loads((OUT / marks_file).read_text()).items()}
    levels, ecg_id, fold = saved["levels"], saved["ecg_id"], saved["fold"]
    if encoding == "12together":
        # Saved as (recordings, 12, 1000); the model wants (recordings, 1000, 12). The marks are lead II's.
        return levels.transpose(0, 2, 1), ecg_id, fold, points
    if levels.ndim == 3:
        # Twelve leads, saved as (recordings, 12, 1000). Each lead becomes a sequence of its own: row 12 * r + k is
        # lead k of recording r, and the recording's id and fold are repeated for its twelve rows.
        leads = levels.shape[1]
        levels, ecg_id, fold = levels.reshape(-1, levels.shape[2]), np.repeat(ecg_id, leads), np.repeat(fold, leads)
        if (OUT / "fiducial_points_12leads.json").exists():
            # The marks, one entry per row in the same order, so row r has its own lead's marks: a list here, not a dictionary by id.
            by_recording = json.loads((OUT / "fiducial_points_12leads.json").read_text())
            points = [lead_marks for recording in saved["ecg_id"] for lead_marks in by_recording[str(int(recording))]]
    if encoding == "12leads+more":
        # Recordings from other datasets, for training only: fold 0, and negative ids so they cannot be taken for PTB-XL's.
        more = np.load(OUT / "more12_100hz_1024.npz")["levels"]  # (recordings, 12, 1000)
        leads = more.shape[1]
        levels = np.concatenate([levels, more.reshape(-1, more.shape[2])])
        ecg_id = np.concatenate([ecg_id, np.repeat(-np.arange(1, len(more) + 1), leads)])
        fold = np.concatenate([fold, np.zeros(len(more) * leads, dtype=fold.dtype)])
    return levels, ecg_id, fold, points


# ---------------------------------------------------------------------------
# Check figures. Nothing below is needed for training.

BLUE, ORANGE, GREY, GRID = "#2a78d6", "#eb6834", "#52514e", "#e1e0d9"


def style(ax, ylabel):
    ax.set_ylabel(ylabel, color=GREY)
    ax.grid(color=GRID, linewidth=0.6)
    ax.tick_params(colors=GREY)
    ax.margins(x=0)
    for side in ax.spines.values():
        side.set_color(GRID)


def draw_round_trip(table, signals):
    """One ordinary recording and the most clipped one, before and after encode then decode."""
    import matplotlib.pyplot as plt

    seconds = np.arange(10 * RATE) / RATE
    clipped = ((signals < decode(0)) | (signals > decode(LEVELS - 1))).sum(axis=1)
    rows = [0, int(clipped.argmax())]
    notes = ["an ordinary recording", f"the most clipped recording ({clipped.max()} of 1,000 samples outside the range)"]
    fig, axes = plt.subplots(4, 1, figsize=(12, 9.5), height_ratios=[3, 1.2, 3, 1.2])
    for (top, bottom), row, note in zip([axes[:2], axes[2:]], rows, notes):
        back = decode(encode(signals[row]))
        top.plot(seconds, signals[row], color=BLUE, linewidth=2.6, label="original")
        top.plot(seconds, back, color=ORANGE, linewidth=1.0, label="after encode and decode")
        top.set_title(f"Recording {table.ecg_id.iloc[row]}, lead II: {note}", loc="left", fontsize=11)
        style(top, "mV")
        bottom.plot(seconds, (back - signals[row]) * 1000, color=GREY, linewidth=0.8)
        style(bottom, "error, uV")
    axes[0].legend(loc="lower right", bbox_to_anchor=(1, 1), frameon=False, ncols=2)
    axes[-1].set_xlabel("seconds", color=GREY)
    fig.tight_layout()
    fig.savefig("figures/round-trip.png", dpi=150)


def draw_beat_positions(table, signals):
    """Three validation recordings of different kinds, with the PTB-XL+ R peaks drawn on them."""
    import matplotlib.pyplot as plt

    seconds = np.arange(10 * RATE) / RATE
    wanted = {"NORM": "normal ECG", "AFIB": "atrial fibrillation", "PVC": "premature ventricular beats"}
    validation = table[table.strat_fold == VAL_FOLD]
    fig, axes = plt.subplots(3, 1, figsize=(12, 9))
    for ax, (code, name) in zip(axes, wanted.items()):
        row = validation.index[validation.scp_codes.str.contains(f"'{code}'")][0]
        ecg_id = int(table.ecg_id[row])
        peaks = fiducial_points(ecg_id)["R peak"]
        ax.plot(seconds, decode(encode(signals[row])), color=BLUE, linewidth=1.2)
        for peak in peaks:
            ax.axvline(peak / RATE, color=ORANGE, linewidth=1.0, alpha=0.9)
        ax.set_title(f"Recording {ecg_id}, {name} ({code}): {len(peaks)} R peaks from PTB-XL+ (orange lines)", loc="left", fontsize=11)
        style(ax, "mV")
    axes[-1].set_xlabel("seconds", color=GREY)
    fig.tight_layout()
    fig.savefig("figures/beat-positions.png", dpi=150)


if __name__ == "__main__":
    if "--500hz" in sys.argv:
        build_500()
        sys.exit()
    table, signals = build()
    if "--figures" in sys.argv:
        Path("figures").mkdir(exist_ok=True)
        draw_round_trip(table, signals)
        draw_beat_positions(table, signals)
        print("figures written to figures/")
