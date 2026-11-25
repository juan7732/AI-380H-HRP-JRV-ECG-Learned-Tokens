# Heartbeat

**Path:** ECG > heartbeat (a part of an ECG)

**In one sentence:** one cycle of the heart, which leaves a repeating shape in the ECG.

## What it means

In a typical lead one beat shows as a small bump (the P wave), a sharp spike (the QRS complex, whose peak is called the R peak), and a broader bump (the T wave). The time from one R peak to the next is the RR interval; it sets the heart rate. At rest a beat lasts roughly a second, so a 10-second recording holds on the order of ten beats. (General knowledge, not yet checked against a source for this project.)

## In this project

The heartbeat is the natural unit we are asking the model to discover. Positions of beats are needed as a reference to compare the model's cuts against. Two ways to get them, to be decided: the companion dataset [PTB-XL+](../dataset/ptb-xl-plus.md), which is reported to include beat landmarks, or a standard beat-detection program run on the signals.

## Not to be confused with

- **A token or chunk.** A chunk is whatever the model decides to group. Whether chunks coincide with beats is the question, not an assumption.
- **A fixed window.** A window of fixed length does not follow the beat, which speeds up and slows down.

## Related

- Part of: [ECG](README.md)
- Compared with the model's cuts in: [boundary alignment](../experiment/boundary-alignment.md)

## References

- Strodthoff et al., "PTB-XL+, a comprehensive electrocardiographic feature dataset", Scientific Data 2023. **[checked]**; what it contains is a **[lead]** until read.
