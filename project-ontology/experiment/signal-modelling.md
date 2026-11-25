# Signal modelling

**Path:** experiment > signal modelling

**In one sentence:** how well a model predicts the next value of an ECG it has not seen.

## What it means

Every model is trained to predict the next value from the ones before it. The score is the average surprise on held-out recordings, reported as bits per value: lower is better. The H-Net paper reports the equivalent measure for its text and DNA models.

## In this project

Reported for each model, with model size and training cost, because a larger or longer-trained model would be expected to score better regardless of how it cuts.

## Related

- Part of: [experiment](README.md)

## References

- Hwang, Wang, Gu. arXiv:2507.07955. **[checked]**
