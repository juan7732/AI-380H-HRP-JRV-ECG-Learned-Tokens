# Resources

The papers behind the project. The full list, with what each is for and how far it has been checked, is in [`project-ontology/source/references.md`](../project-ontology/source/references.md).

- [`data-papers/`](data-papers/): the papers that describe the dataset.
- [`relevant-research/`](relevant-research/): the architecture and the related ECG work.

## What is stored where

- **In each folder:** PDFs whose license allows keeping a copy in a public repository (Creative Commons licenses). These are committed.
- **In each folder's `local-only/`:** PDFs with no stated license or one that does not allow redistribution. Git ignores them.

Each paper remains under its own license and belongs to its authors.

## Getting the papers

```sh
python3 resources/fetch_papers.py
```

The script downloads each paper, reads its license, and puts it in the right place. It skips files that are already there. File names are `firstauthorYEAR-short-title.pdf`.
