# Lab log

Dated record of what was tried, what failed and what changed. Newest first.

## 2026-11-26 · First code: data, encoding, beat positions, and a plain baseline that trains

**Goal of the session.** Get a thin slice running before polishing anything: the data as bytes, the positions of the heartbeats, and a plain model whose loss falls. The cloud half (H-Net itself) follows.

**The data.** PTB-XL 1.0.3: 21,799 recordings from 18,869 patients. The ten folds hold between 2,173 and 2,198 recordings each and no patient is in two folds. Following the dataset paper, folds 1 to 8 are for training (17,418 recordings), fold 9 for validation (2,183) and fold 10 for testing (2,198).

**The encoding (decided by the author, issue #4).** Lead II at 100 samples per second, each sample one of 256 levels, one byte per sample, 1,000 bytes per recording. One level is 1/64 of a millivolt and level 128 is 0 mV, so the range is -2 to +1.984 mV.

- The range was chosen after measuring the voltages. The signal is small most of the time (standard deviation 0.165 mV) with rare tall peaks (99.99% of samples below 1.94 mV, extremes near 6 mV).
- Going to levels and back changes a sample by 3.95 microvolts on average, 7.75 at most inside the range.
- 0.0124% of samples fall outside the range and are clipped, in 311 recordings. The worst is off by 3.86 mV. `figures/round-trip.png` shows an ordinary recording and the worst one.
- Considered and not chosen: a range of 1 mV either side (finer steps, but it would flatten tall peaks in 27% of recordings).
- Known weakness: 90% of samples use about 25 of the 256 levels. A curved scale would use the levels more evenly. Kept straight for simplicity.

**Beat positions (issue #5).** PTB-XL+ already provides them, so no detector had to be run. It has one file of marks per recording and lead, made by the ECGdeli software (version 1.1). For lead II: 21,795 of 21,799 recordings have marks, 265,011 R peaks in all. The four without are pacemaker recordings. The author looked at the marks on a normal recording, one with atrial fibrillation and one with early beats (`figures/beat-positions.png`) and judged them accurate. All twelve kinds of mark per beat are saved, not only the R peak.

**The plain baseline (issue #6).** A Transformer with 5.1 million parameters (6 layers, width 256) that predicts the next sample from the ones before it, trained on the laptop's GPU. The loss is in bits per sample: 8 would be blind guessing among 256 levels.

| Predictor | Bits per sample on validation |
|---|---|
| Overall frequency of each level | 4.972 |
| Previous sample plus its usual change | 3.178 |
| Table of every pair of levels | 3.022 |
| Plain baseline, 200 steps | 3.017 |
| Plain baseline, 1,000 steps | 2.389 |
| Plain baseline, 2,000 steps | 2.163 |
| Plain baseline, 2,400 steps (after resuming) | 2.134 |

- The first three need no neural network. The pair table is the best possible prediction from one sample back, so the model falling below it shows it uses more of the past.
- Training loss (2.087) and validation loss (2.134) are close at the end, and both are still falling. No sign of overfitting yet at this size and length. `figures/baseline-loss.png`.
- Resuming works: stopped at step 2,000, loaded the checkpoint, measured the same validation loss (2.1634) and continued.
- Speed on the laptop: about 1.2 seconds per step with 64 recordings per step. 17,418 training recordings is 272 steps per pass over the data, so 2,400 steps is about 9 passes.

**Errors and dead ends.**

- The first count of R peaks was zero for every recording. The code looked for the label `R` and the files say `R peak`.
- "The same as the previous sample" cannot be scored as written: a predictor that says only "the same" is infinitely wrong the first time the signal moves. It was scored as the previous level plus how much the signal usually moves.
- The baseline is slower on the laptop than hoped. Attention over 999 positions is the cost.
- The search tool on this machine silently returned nothing on the text of the H-Net paper; the system one worked.

**Not known yet.** Whether the H-Net code builds and runs on the rented machine. How low the baseline goes with longer training. Whether 1/64 mV steps make the model spend its effort on noise in the last digit.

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
