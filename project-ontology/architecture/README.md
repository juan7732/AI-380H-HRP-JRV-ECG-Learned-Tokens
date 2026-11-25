# Architecture

**Path:** architecture

**In one sentence:** the models that are trained on the same data and compared.

## What it means

| Model | Page | How it cuts the input |
|---|---|---|
| H-Net | [h-net.md](h-net.md) | Learns the cuts |
| Plain baseline | [isotropic-baseline.md](isotropic-baseline.md) | Does not cut; processes every sample |
| Fixed-window model | [fixed window](../tokenization/fixed-window.md) | Equal cuts chosen in advance |

All are trained on the same task, predicting the next value of the signal, and are matched as far as possible in size and in compute.

## In this project

Sizes, layer types and training settings are decisions still to be made. They are recorded on these pages when they are.

## Related

- Trained on: [PTB-XL](../dataset/ptb-xl.md)
- Compared in: [experiment](../experiment/README.md)
