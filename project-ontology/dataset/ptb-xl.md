# PTB-XL

**Path:** dataset > PTB-XL (the dataset used)

**In one sentence:** a public set of 21,799 clinical 12-lead ECG recordings from 18,869 patients, each 10 seconds long, with cardiologists' labels.

## What it means

From the dataset's own page, read on Nov 25, 2026:

- 21,799 recordings from 18,869 patients, 10 seconds each.
- Stored at 16-bit precision, at 500 samples per second, with a second copy at 100 samples per second.
- 71 different statements following the SCP-ECG standard, covering diagnosis, form and rhythm.
- A recommended split into 10 folds (`strat_fold`) that keeps each patient's recordings together.
- Open access. Total size 3.0 GB uncompressed. The page shows a Creative Commons Attribution 4.0 license.

## In this project

The only training data. The fold split is followed as recommended, so that no patient appears in both training and testing and so that scores can be compared with published ones.

The dataset paper says (Usage Notes): "We propose to use the tenth fold, which is ensured to contain only ECGs that have certainly be validated by at least one human cardiologist and are therefore presumably of highest label quality, to separate a test set that is only used for the final performance evaluation of a proposed algorithm." and "As the ninth and the tenth fold satisfy the same quality criteria, we recommend to use the ninth fold as validation set."

So, counted from `ptbxl_database.csv` on Nov 26, 2026:

| Use | Folds | Recordings |
|---|---|---|
| Training | 1 to 8 | 17,418 |
| Validation | 9 | 2,183 |
| Test | 10 | 2,198 |

Each fold holds between 2,173 and 2,198 recordings, and no patient appears in more than one fold.

## Not to be confused with

- **PTB**, an older and much smaller dataset from the same institution.
- **MIMIC-IV-ECG** and other larger collections, which need an access agreement.

## Related

- Kind of: [dataset](README.md)
- Companion: [PTB-XL+](ptb-xl-plus.md)

## References

- PTB-XL v1.0.3 on PhysioNet, https://physionet.org/content/ptb-xl/1.0.3/. **[read]**
- Wagner P, Strodthoff N, Bousseljot R-D, Kreiseler D, et al. "PTB-XL, a large publicly available electrocardiography dataset." Scientific Data 2020;7:154. doi:10.1038/s41597-020-0495-6. **[read]** for the fold split (Usage Notes) only; the rest is **[checked]**.
- Goldberger AL, Amaral LAN, Glass L, Hausdorff JM, et al. "PhysioBank, PhysioToolkit, and PhysioNet." Circulation 2000;101(23):e215. doi:10.1161/01.CIR.101.23.e215. **[checked]** The standard citation for PhysioNet.
