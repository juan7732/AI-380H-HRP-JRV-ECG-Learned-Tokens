# Relevant research

The H-Net paper and its relatives, the earlier work on models without tokenizers, and existing ECG models. Details and marks are in [`project-ontology/source/references.md`](../../project-ontology/source/references.md); how the files are fetched and stored is in [`../README.md`](../README.md).

## Reading order

1. Hwang, Wang, Gu: the H-Net paper. The method this project tests.
2. Wagner et al.: the PTB-XL dataset paper (in `data-papers/`). What the data is and how to split it.
3. Strodthoff et al. 2020: the PTB-XL benchmark. How others score models on it.
4. The Cartesia posts "From Tokens to Bytes" I and II (web pages). What the authors learned since the paper.
5. HeartBERT and ECG-FM: how ECG models tokenize today.
6. dnaHNet: the same idea on DNA, by the same group. The closest parallel to this project.
7. Byte Latent Transformer, SpaceByte, MambaByte, Mamba: background on models that read raw units.
