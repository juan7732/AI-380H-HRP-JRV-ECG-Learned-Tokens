# Learned chunking

**Path:** tokenization > learned chunking (a kind of tokenization)

**In one sentence:** letting the model decide, position by position, where one piece ends and the next begins.

## What it means

A part of the network gives each position a score for "a piece ends here". Training shapes those scores along with everything else, with one extra term in the loss that pushes the average piece length toward a chosen target. The H-Net paper calls this dynamic chunking and describes the choice as coming from a similarity score between neighbouring positions. **[checked]** from a summary of the paper; the details are to be confirmed by reading it.

A **boundary** is a position where a piece ends. The **target compression ratio** is the average piece length the extra loss term aims for.

## In this project

The thing under test. The model's boundaries on each recording are saved and compared with the positions of heartbeats. The target compression ratio is a setting to choose; a natural first value is one that would allow about one piece per beat, and others are tried around it.

## Not to be confused with

- **Beat detection.** Nothing tells the model where beats are. If boundaries land on beats, the model found them through prediction alone.
- **Attention.** Attention weighs positions; chunking removes most of them from the main computation.

## Related

- Kind of: [tokenization](README.md)
- Implemented in: [H-Net](../architecture/h-net.md)
- Judged by: [boundary alignment](../experiment/boundary-alignment.md)

## References

- Hwang S, Wang B, Gu A. "Dynamic Chunking for End-to-End Hierarchical Sequence Modeling." arXiv:2507.07955. **[checked]**
