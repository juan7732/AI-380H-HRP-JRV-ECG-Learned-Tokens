"""More 12-lead recordings for training (issue #19): five sources of the PhysioNet Challenge 2021 collection.

    python more_data.py /root/challenge/training data/encoded/more12_100hz_1024.npz      on the rented machine

The collection is public (Creative Commons Attribution 4.0) and is downloaded straight onto the rented machine:
    wget -r -N -c -np https://physionet.org/files/challenge-2021/1.0.3/training/<source>/
for the sources chapman_shaoxing, cpsc_2018, cpsc_2018_extra, georgia and ningbo. Its copy of PTB-XL is left out on
purpose: it contains the recordings this project tests on. Two small sources with other lengths and rates are left out too.

Every recording is brought to the form the project uses for PTB-XL: twelve leads in the same order, 100 samples per
second, the first 10 seconds, 1,024 levels of 1/64 mV. Recordings shorter than 10 seconds, with a lead missing or with
missing values are skipped and counted. These recordings carry no fold: they are for training only.
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import resample_poly

from ecg_data import LEVELS, RATE, decode, encode

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]  # the order PTB-XL uses


def convert(header):
    """One recording: (source, name, levels of shape (12, 1000)), or (source, name, why it was skipped)."""
    source, name = header.parts[-3], header.stem
    try:
        signal, about = wfdb.rdsamp(str(header.with_suffix("")))  # millivolts, shape (samples, leads)
    except Exception as error:
        return source, name, f"unreadable: {type(error).__name__}"
    if [lead.upper() for lead in about["sig_name"]] != LEADS:
        return source, name, "leads missing or in another order"
    if not np.isfinite(signal).all():
        return source, name, "missing values"
    at_100 = resample_poly(signal, RATE, int(about["fs"]), axis=0)  # to 100 samples per second
    if len(at_100) < 10 * RATE:
        return source, name, "shorter than 10 seconds"
    return source, name, encode(at_100[: 10 * RATE].T)


def main():
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    headers = sorted(folder.glob("*/*/*.hea"))
    with Pool(64) as pool:
        results = pool.map(convert, headers, chunksize=200)
    kept = [(source, name, levels) for source, name, levels in results if not isinstance(levels, str)]
    skipped = [(source, why) for source, _, why in results if isinstance(why, str)]
    levels = np.stack([levels for _, _, levels in kept])
    sources = np.array([source for source, _, _ in kept])
    np.savez_compressed(out, levels=levels, source=sources, name=np.array([name for _, name, _ in kept]), lead_names=np.array(LEADS))

    print(f"{len(headers)} recordings found, {len(kept)} kept, {len(skipped)} skipped")
    for source in sorted(set(s for s, _, _ in results)):
        mine = levels[sources == source]
        reasons = {why: sum(1 for s, w in skipped if s == source and w == why) for why in sorted(set(w for s, w in skipped if s == source))}
        line = f"  {source}: kept {len(mine)}"
        if len(mine):
            mv = decode(mine)
            line += (f"; spread of the signal {mv.std():.3f} mV, 99.9% of samples within {np.percentile(np.abs(mv[::20]), 99.9):.2f} mV; "
                     f"recordings touching the ends of the scale {((mine == 0) | (mine == LEVELS - 1)).any(axis=(1, 2)).mean() * 100:.2f}%")
        print(line + (f"; skipped {reasons}" if reasons else ""))


if __name__ == "__main__":
    main()
