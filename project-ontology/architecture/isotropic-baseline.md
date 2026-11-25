# Plain baseline

**Path:** architecture > plain baseline (the model H-Net is compared with)

**In one sentence:** a sequence model of about the same size that processes every sample at full length, with no chunking.

## What it means

The H-Net paper calls such models **isotropic**: the same kind of layer applied at the same resolution all the way through. It is the simplest fair comparison, because it sees the same raw input and is trained on the same task.

## In this project

Trained first. It is needed for the comparison, and it also proves the data pipeline and the training loop before the more delicate model is attempted. It may run on the author's laptop if built from standard layers, which is to be checked.

## Related

- Kind of: [architecture](README.md)
- Compared with: [H-Net](h-net.md)

## References

- Hwang, Wang, Gu. arXiv:2507.07955. **[checked]** Source of the term.
