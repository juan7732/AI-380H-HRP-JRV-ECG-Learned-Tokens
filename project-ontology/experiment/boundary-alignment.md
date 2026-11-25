# Boundary alignment

**Path:** experiment > boundary alignment

**In one sentence:** how closely the model's cuts coincide with the heartbeats in a recording.

## What it means

Proposed definition, to be fixed before the final runs. For each held-out recording there are two lists of positions: where the model placed boundaries, and where the heartbeats are. Three things are reported:

- **Hit rate:** the share of heartbeats that have a boundary within a small tolerance, such as a few hundredths of a second.
- **Precision:** the share of boundaries that fall near a heartbeat.
- **Against chance:** the same two numbers for boundaries placed evenly and placed at random at the same rate, so that a high number cannot come from cutting often.

Pictures of single recordings with the boundaries drawn on them are shown alongside the numbers.

## In this project

The main result. It needs a reference for beat positions; see [heartbeat](../ecg/heartbeat.md) for the two candidate sources.

## Not to be confused with

- **Beat detection accuracy.** The model is not trained to find beats and is not being graded as a beat detector.

## Related

- Part of: [experiment](README.md)
- Judges: [learned chunking](../tokenization/learned-chunking.md)
