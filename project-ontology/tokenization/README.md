# Tokenization

**Path:** tokenization

**In one sentence:** turning a long raw sequence into a shorter sequence of pieces that a model processes.

## What it means

A sequence model does most of its work on pieces, called **tokens** or **chunks**. Fewer, more meaningful pieces mean less computation and an easier job. The **compression ratio** is how many raw units go into one piece on average.

Two kinds matter here:

| Kind | Page | Who decides the cuts |
|---|---|---|
| Fixed window | [fixed-window.md](fixed-window.md) | A person, in advance, the same everywhere |
| Learned chunking | [learned-chunking.md](learned-chunking.md) | The model, during training, depending on the content |

For text there is a third, widely used kind: a vocabulary of word fragments built by a fixed recipe before training. One ECG model in the literature applies that recipe to a quantized heart signal. **[lead]**

## In this project

Before any cutting, the signal has to become a sequence of small discrete values, the equivalent of bytes for text. This step is called the **encoding**.

**Decided Nov 26, 2026 (the author, issue #4), as the starting point:**

- One lead, lead II, at 100 samples per second. A recording is 1,000 values.
- Each value becomes one of 256 **levels**, stored as one byte. One level is 1/64 of a millivolt (15.625 microvolts). Level 128 is 0 mV.
- The range is -2 mV to +1.984 mV. Anything outside is clipped to the nearest end.
- The same scale is used for every recording, so the size of a wave is kept.

Measured on all 21,799 recordings: going to levels and back changes a sample by 3.95 microvolts on average and by at most 7.75 microvolts inside the range. 0.0124% of samples are clipped, in 311 recordings; the largest clipped error is 3.86 mV. The range was chosen from the data: 99.99% of lead II samples lie below 1.94 mV, and a range of 1 mV either side would have clipped tall peaks in 27% of recordings.

Known weakness: the signal is near zero most of the time, so 90% of samples use about 25 of the 256 levels. A curved scale would spend the levels more evenly. The straight scale was kept because it is simple to explain and to undo.

Later steps may widen this to more leads or to 500 samples per second. The code is `encode` and `decode` in `ecg_data.py`.

**Changed Nov 27, 2026 (the author): 1,024 levels from here on.** The step stays at 1/64 mV and the sampling rate at 100 per second. The number of levels goes from 256 to 1,024, so the range becomes 8 mV either side.

- Why: the 256-level range was measured on lead II. On the chest leads the waves are about twice as tall, and over all twelve leads 41% of recordings would have something clipped. With 1,024 levels it is 0.3%.
- Why not coarser steps: that rounds every sample harder to rescue the tall ones. Adding levels fixes the range and leaves the resolution alone.
- What it costs: a level no longer fits in one byte; the models gain about 0.4 million parameters; "blind guessing" becomes 10 bits per sample, not 8. For lead II the levels in use are the same as before.
- A curved scale was tried on Nov 26 (mu-law with 255, range 4 mV) and set aside: the cuts fell on beats about half as often. Its steps near zero are finer than the recording's own, so noise looks like content. One curve was tried, so this says little about gentler curves.
- All results dated Nov 26 use the 256-level scale. The code change for 1,024 levels is not yet made.

## Related

- Applied to: [ECG](../ecg/README.md)
- Built into: [H-Net](../architecture/h-net.md)

## References

- Tahery, Akhlaghi, Amirsoleimani. "HeartBERT: A Self-Supervised ECG Embedding Model for Efficient and Effective Medical Signal Analysis." arXiv:2411.11896. **[checked]**; its tokenizer is a **[lead]** until read.
