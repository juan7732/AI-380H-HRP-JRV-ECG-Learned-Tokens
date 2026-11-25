# Fixed window

**Path:** tokenization > fixed window (a kind of tokenization)

**In one sentence:** cutting a signal into pieces of equal length chosen in advance.

## What it means

Every piece covers the same number of samples, for example a tenth of a second. It is simple and it is the common choice for signals. The cuts ignore the content, so a heartbeat can be split across two pieces, and a fast heart and a slow heart are cut the same way.

## In this project

The comparison point for learned chunking. A fixed-window model is trained with a window length chosen to give about the same number of pieces as the learned model produces, so that the two differ in where they cut and not in how much they compress.

## Related

- Kind of: [tokenization](README.md)
- Compared with: [learned chunking](learned-chunking.md)
