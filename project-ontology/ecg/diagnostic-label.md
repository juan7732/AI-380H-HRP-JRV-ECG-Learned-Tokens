# Diagnostic label

**Path:** ECG > diagnostic label (what was written about a recording)

**In one sentence:** the statements cardiologists attached to each recording, describing what the ECG shows.

## What it means

The dataset's page describes 71 different statements that follow a standard called SCP-ECG and cover diagnosis, the form of the waves, and rhythm. One recording can carry several statements. The dataset's benchmark paper groups the diagnostic statements into a handful of broad classes (normal, heart attack, and others); the exact grouping is to be taken from that paper. **[lead]** for the grouping.

## In this project

Labels are used only after the models are trained on the raw signal, to test whether what a model learned is useful for recognising conditions. They are never shown to the model during signal training. Which grouping of labels is used is to be decided, following the benchmark paper so that scores can be compared with published ones.

## Not to be confused with

- **A diagnosis of the patient.** A label describes one recording.
- **Beat positions.** Labels say what is wrong, not where each beat is.

## Related

- Describes: [ECG](README.md)
- Provided by: [PTB-XL](../dataset/ptb-xl.md)
- Used in: [diagnosis probe](../experiment/diagnosis-probe.md)

## References

- PTB-XL dataset page, https://physionet.org/content/ptb-xl/1.0.3/. **[read]** for the 71 statements.
- Strodthoff, Wagner, Schaeffter, Samek. "Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL." arXiv:2004.13701. **[checked]**; the label grouping and scores are a **[lead]** until read.
