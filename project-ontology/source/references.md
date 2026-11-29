# References

Every source the project relies on, in one list. Last updated Nov 29, 2026.

**Marks.** **[read]** opened and read for this project. **[checked]** title, authors and venue confirmed against arXiv, Crossref or the source's own page; content not read in full. **[lead]** known only from a summary or general knowledge.

**Files.** Papers are under `resources/` at the repository root. Those with a license that allows redistribution are committed; the rest are in git-ignored `local-only/` folders and can be re-downloaded with `resources/fetch_papers.py`.

## The dataset (`resources/data-papers/`)

| Source | Mark |
|---|---|
| Wagner P, Strodthoff N, Bousseljot R-D, Kreiseler D, et al. "PTB-XL, a large publicly available electrocardiography dataset." Scientific Data 2020;7:154. doi:10.1038/s41597-020-0495-6 | [read] |
| PTB-XL v1.0.3 on PhysioNet, https://physionet.org/content/ptb-xl/1.0.3/ | [read] |
| Strodthoff N, Mehari T, Nagel C, Aston PJ, et al. "PTB-XL+, a comprehensive electrocardiographic feature dataset." Scientific Data 2023;10:279. doi:10.1038/s41597-023-02153-8 | [read] |
| Goldberger AL, Amaral LAN, Glass L, Hausdorff JM, et al. "PhysioBank, PhysioToolkit, and PhysioNet." Circulation 2000;101(23):e215. doi:10.1161/01.CIR.101.23.e215 | [checked] |

## The architecture (`resources/relevant-research/`)

| Source | Mark |
|---|---|
| Hwang S, Wang B, Gu A. "Dynamic Chunking for End-to-End Hierarchical Sequence Modeling." arXiv:2507.07955 (2025). The H-Net paper. | [read] |
| H-Net code, https://github.com/goombalab/hnet (MIT license) | [read] for license, contents and dependencies |
| bycloud. "The Beginning of the End for AI Tokenization?" YouTube video, 2026. https://www.youtube.com/watch?v=6RYD6yZVcUY&t=1078s (introduced the author to Cartesia's H-Net models) | [read] |
| Cartesia Research. "From Tokens to Bytes I: Scaling Hierarchical Networks" and "II: Learning from Raw Data." Oct 28, 2026. https://www.cartesia.ai/blog/from-tokens-to-bytes-part-1 and part-2 | [lead] |
| Shah A, Li J, Idehpour P, Fallahpour A, et al. "dnaHNet: A Scalable and Hierarchical Foundation Model for Genomic Sequence Learning." arXiv:2602.10603 (2026) | [read] |
| Ledneva D, Kuznetsov D. "LDARNet: DNA Adaptive Representation Network with Learnable Tokenization for Genomic Modeling." arXiv:2606.04552 (2026) | [checked] |
| Pagnoni A, Pasunuru R, Rodriguez P, Nguyen J, et al. "Byte Latent Transformer: Patches Scale Better Than Tokens." arXiv:2412.09871 (2024) | [checked] |
| Slagle K. "SpaceByte: Towards Deleting Tokenization from Large Language Modeling." arXiv:2404.14408 (2024) | [checked] |
| Wang J, Gangavarapu T, Yan JN, Rush AM. "MambaByte: Token-free Selective State Space Model." arXiv:2401.13660 (2024) | [checked] |
| Gu A, Dao T. "Mamba: Linear-Time Sequence Modeling with Selective State Spaces." arXiv:2312.00752 (2023) | [checked] |

## ECG models (`resources/relevant-research/`)

| Source | Mark |
|---|---|
| Strodthoff N, Wagner P, Schaeffter T, Samek W. "Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL." arXiv:2004.13701 (2020). The benchmark for the dataset. | [read] (arXiv non-exclusive licence, so the PDF is kept in `local-only/`) |
| Tahery S, Akhlaghi FH, Amirsoleimani T. "HeartBERT: A Self-Supervised ECG Embedding Model for Efficient and Effective Medical Signal Analysis." arXiv:2411.11896 (2024) | [read] |
| McKeen K, Masood S, Toma A, Rubin B, et al. "ECG-FM: An Open Electrocardiogram Foundation Model." arXiv:2408.05178 (2024) | [checked] |

## Still to find

- Any existing work applying learned chunking to ECG or other signals from the body. One search on Nov 25, 2026 found none; a proper search is owed before the report claims it.
- A standard beat-detection method and its citation, if PTB-XL+ does not supply beat positions.
