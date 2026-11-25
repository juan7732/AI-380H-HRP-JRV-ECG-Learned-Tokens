# Experiment

**Path:** experiment

**In one sentence:** what is measured, on which models, to answer the project's two questions.

## What it means

The questions:

1. When a model learns its own cuts on raw ECG, do the cuts line up with heartbeats?
2. Does learning the cuts make the model better, at predicting the signal or at recognising conditions, than cutting evenly or not cutting?

| Measure | Page | Answers |
|---|---|---|
| Boundary alignment | [boundary-alignment.md](boundary-alignment.md) | Question 1 |
| Signal modelling | [signal-modelling.md](signal-modelling.md) | Question 2 |
| Diagnosis probe | [diagnosis-probe.md](diagnosis-probe.md) | Question 2 |

Every measure is reported for every model, on recordings held out from training, with the cost of training alongside.

## In this project

The definitions on these pages are proposals written before any code. They are fixed, and marked as fixed, before the final runs, so that the measures are not chosen after seeing results.

## Related

- Models: [architecture](../architecture/README.md)
- Data: [PTB-XL](../dataset/ptb-xl.md)
