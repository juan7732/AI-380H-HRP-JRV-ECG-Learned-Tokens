# H-Net

**Path:** architecture > H-Net (the model with learned chunking)

**In one sentence:** a sequence model, published in 2025, that reads raw units and learns inside the network how to group them into pieces.

## What it means

As described in a summary of the paper, to be confirmed by reading it: the model has an outer part that reads the raw sequence, a chunking step that picks boundaries, a main network that works on the resulting shorter sequence, and an outer part that expands the result back to full length. The whole thing is trained together. The paper reports results on English, Chinese, code and DNA, and says the approach avoids hand-made rules for cutting.

Facts confirmed from the code repository on Nov 25, 2026:

- The code is public under the MIT license at https://github.com/goombalab/hnet.
- It contains the model, configurations for the released text models, and a text-generation script.
- It contains a function for the loss term that controls how often the model cuts.
- It does **not** contain a training script.
- It depends on libraries that require an NVIDIA graphics card (`mamba_ssm`, `flash_attn`, `causal_conv1d`), so it does not run on Apple hardware.

Limits the authors state, from the summary: training may be up to about twice as slow as a plain model, and stability at larger scale has not been studied.

## In this project

The model under test, trained from scratch on ECG. The released checkpoints are for text and code and are not used. A training loop has to be written around the released model code.

## Not to be confused with

- **U-Net.** The shape is similar (shrink, process, expand), but U-Net shrinks by a fixed factor.
- **dnaHNet and LDARNet**, later models that apply the same idea to DNA.

## Related

- Kind of: [architecture](README.md)
- Uses: [learned chunking](../tokenization/learned-chunking.md)
- Compared with: [plain baseline](isotropic-baseline.md)

## References

- Hwang S, Wang B, Gu A. "Dynamic Chunking for End-to-End Hierarchical Sequence Modeling." arXiv:2507.07955 (July 2025). **[checked]**
- H-Net code repository, https://github.com/goombalab/hnet. **[read]** for the points listed above.
- Cartesia, "From Tokens to Bytes" parts I and II, Oct 28, 2026. **[lead]**: read through a summary.
- Shah A, Li J, Idehpour P, Fallahpour A, et al. "dnaHNet: A Scalable and Hierarchical Foundation Model for Genomic Sequence Learning." arXiv:2602.10603. **[checked]**
