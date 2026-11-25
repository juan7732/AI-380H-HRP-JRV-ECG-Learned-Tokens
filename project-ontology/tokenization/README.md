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

Before any cutting, the signal has to become a sequence of small discrete values, the equivalent of bytes for text. How that is done (how many levels, which scaling) is a decision still to be made and recorded here.

## Related

- Applied to: [ECG](../ecg/README.md)
- Built into: [H-Net](../architecture/h-net.md)

## References

- Tahery, Akhlaghi, Amirsoleimani. "HeartBERT: A Self-Supervised ECG Embedding Model for Efficient and Effective Medical Signal Analysis." arXiv:2411.11896. **[checked]**; its tokenizer is a **[lead]** until read.
