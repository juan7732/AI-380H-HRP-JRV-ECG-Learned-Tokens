# ECG

**Path:** ECG

**In one sentence:** a recording of the heart's electrical activity over time, taken through electrodes on the skin.

## What it means

A standard clinical recording has 12 **leads**. A lead is one view of the same heartbeats from a particular direction, so the 12 lines rise and fall together but with different shapes. Each lead is a sequence of voltage values sampled many times per second. (General knowledge; confirm wording against the dataset paper.)

## In this project

The ECG is the raw input. The recordings are 10 seconds long. Two things are still to be decided and are recorded here when they are: which leads are used (one, several, or all 12), and at which sampling rate (the dataset offers 100 and 500 samples per second).

## Not to be confused with

- **An echocardiogram**, which is an ultrasound picture of the heart.
- **Heart rate alone.** An ECG contains the shape of every beat, not only how fast they come.

## Related

- Part: [heartbeat](heartbeat.md)
- Described by: [diagnostic label](diagnostic-label.md)
- Collected in: [PTB-XL](../dataset/ptb-xl.md)
- Cut into pieces by: [tokenization](../tokenization/README.md)

## References

- Wagner et al., "PTB-XL, a large publicly available electrocardiography dataset", Scientific Data 2020. **[checked]** See [references](../source/references.md).
