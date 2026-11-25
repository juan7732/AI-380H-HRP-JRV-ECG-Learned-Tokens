# Lab log

Dated record of what was tried, what failed and what changed. Newest first.

## 2026-11-25 · A new topic, and how the project got here

**Decision.** The project is now: apply H-Net, an architecture that learns its own tokens, to raw ECG signals from the public PTB-XL dataset, and find out whether its learned cuts match heartbeats and whether that helps recognise heart conditions.

**What came before.** From Nov 22 to Nov 25 the project was something else: having AI models write clinical score calculators in the Lean proof language and proving them correct. That work is kept in its own repository. What happened to it is part of this project's story:

- A first working version was built in one night: a local model wrote a calculator, Lean checked proofs about it, and every input was tested.
- Then it turned out that for this kind of calculator the proofs are nearly automatic. One fixed three-step script, with no model involved, proved every statement. The part expected to be hard was easy.
- That left a method that worked and a question that had mostly answered itself. Two real discrepancies in published calculator code were found with it, which showed the method had some use, but the author judged it no longer a high-risk project and no longer much about AI.
- Several other directions were examined and set aside over the same night: detecting patient information in text sent to language models; reading clinical trial eligibility rules with a model and testing them on real myeloma patients; a hybrid mathematical and neural model of myeloma; learned tokenization for DNA, which the method's own authors had already done.

**Why this topic.** The author's strongest interest is model architecture, and specifically combining new architectures with data they have not been tried on. A search found no application of learned chunking to ECG, to other signals from the body, or to patient record timelines. The dataset is public and labelled, and the outcome can be shown in pictures whether it succeeds or fails.

**Known at the start.**

- The H-Net code is public under the MIT license. It contains the model and a text-generation script, and a function for the loss that controls how often the model cuts. It does not contain a training script, so the training loop has to be written.
- The code depends on libraries that need an NVIDIA graphics card. It will not run on the author's laptop. Training happens on a rented cloud machine.
- The authors report that training can be up to twice as slow as a plain model of the same size and that stability at larger scale has not been studied.
- PTB-XL has 21,799 ten-second recordings at 500 samples per second (and a 100 per second version), 71 kinds of diagnostic statement, and a recommended split into ten folds.

**Not known.** Whether the model trains stably on a signal instead of text. Whether it cuts at heartbeats. How best to turn a 12-lead recording into one sequence. How large a model the data supports.

**Hard deadline.** Nov 30, 10:59 PM Austin time.
