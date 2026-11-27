# Diagnostic label

**Path:** ECG > diagnostic label (what was written about a recording)

**In one sentence:** the statements cardiologists attached to each recording, describing what the ECG shows.

## What it means

The dataset's page describes 71 different statements that follow a standard called SCP-ECG and cover diagnosis, the form of the waves, and rhythm. One recording can carry several statements. 44 of them are diagnostic, and the dataset's file `scp_statements.csv` puts each of those in one of five **diagnostic classes** (counted from the file, Nov 27, 2026):

| Class | Meaning | Statements | Recordings |
|---|---|---|---|
| NORM | Normal ECG | 1 | 9,514 |
| MI | Myocardial infarction (heart attack) | 14 | 5,469 |
| STTC | ST/T change | 13 | 5,235 |
| CD | Conduction disturbance | 11 | 4,898 |
| HYP | Hypertrophy | 5 | 2,649 |

A recording can be in more than one class (4,068 are in two, 919 in three, 157 in four). 411 recordings have no diagnostic statement and so no class.

Each diagnostic statement carries a **likelihood** from 0 to 100, taken from words in the report such as "cannot rule out" (15) or "consistent with" (100). The dataset paper says 0 means no likelihood information was available. **[read]**

## In this project

Labels are used only after the models are trained on the raw signal, to test whether what a model learned is useful for recognising conditions. They are never shown to the model during signal training.

**Decided Nov 27, 2026:** the five diagnostic classes, one yes or no each per recording. A recording has a class if any of its statements belongs to that class, whatever the likelihood, which is how the dataset's own example script builds them. Recordings with no class are left out, as the benchmark paper did ("we select only samples with at least one label"). **[read]**

## Not to be confused with

- **A diagnosis of the patient.** A label describes one recording.
- **Beat positions.** Labels say what is wrong, not where each beat is.

## Related

- Describes: [ECG](README.md)
- Provided by: [PTB-XL](../dataset/ptb-xl.md)
- Used in: [diagnosis probe](../experiment/diagnosis-probe.md)

## References

- PTB-XL dataset page, https://physionet.org/content/ptb-xl/1.0.3/. **[read]** for the 71 statements.
- Strodthoff, Wagner, Schaeffter, Samek. "Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL." arXiv:2004.13701. **[read]** on Nov 27, 2026 for the selection of recordings and Table II; the rest **[checked]**.
