# Dataset

**Path:** dataset

**In one sentence:** the published recordings the project trains and tests on.

## What it means

The course requires a published dataset, real or synthetic, not one made up for the project. This project uses one real, public, labelled ECG dataset and may use its published companion.

| Dataset | Page | Role |
|---|---|---|
| PTB-XL | [ptb-xl.md](ptb-xl.md) | The recordings and the cardiologists' labels |
| PTB-XL+ | [ptb-xl-plus.md](ptb-xl-plus.md) | Reported to add beat landmarks and measurements; a possible reference for where beats are |

## In this project

The data is downloaded into a `data/` folder that git ignores. It is not copied into this repository. It is open access, so it can be used on a rented cloud machine.

## Related

- Contains: [ECG](../ecg/README.md) recordings with [diagnostic labels](../ecg/diagnostic-label.md)
- Papers: `resources/data-papers/` at the repository root

## References

- See [references](../source/references.md).
