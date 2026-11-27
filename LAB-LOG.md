# Lab log

Dated record of what was tried, what failed and what changed. Newest first.

## 2026-11-26, evening · H-Net trains on ECG, and its cuts lean towards the heartbeats

**What was built.** `train_hnet.py`, a training loop around the released H-Net model code (issue #8). It is `baseline.py` with three differences: the model is a small one-stage H-Net (11.5 million parameters), a second loss term steers how often the model cuts (weight 0.03, as in the paper), and the cuts made on 64 validation recordings are saved at every evaluation. Also `show_cuts.py`, which draws those cuts on the recordings next to the R peaks, and the main notebook, `ecg_learned_tokens.ipynb`.

**Smoke run (issue #9).** 400 steps, target of 8 samples per chunk.

| Step | Validation, bits per sample | Ratio loss | Average chunk length |
|---|---|---|---|
| untrained | 8.08 | 1.36 | 2.6 |
| 200 | 2.420 | 1.013 | 8.39 |
| 400 | 2.256 | 1.006 | 8.02 |

The loss fell, nothing diverged, and the chunk length went to its target. The open question from the start of the project, whether H-Net trains at all on a signal, is answered for this size: it does, with no changes to the model code.

**Four runs side by side**, targets of 4, 8, 16 and 32 samples per chunk, 2,400 steps each, nine minutes on one H100.

| Target chunk | Validation, bits per sample | Chunk length reached | Cuts within 5 samples of an R peak | R peaks with a cut within 5 samples |
|---|---|---|---|---|
| 4 | 2.007 | 3.91 | 24.8% | 100.0% |
| 8 | 1.995 | 7.73 | 32.1% | 99.5% |
| 16 | 2.016 | 14.28 | 51.4% | 99.6% |
| 32 | 2.016 | 30.03 | 51.1% | 77.5% |

The last two columns are a rough first count on 64 validation recordings, not the project's final measure.

- 14.0% of all samples lie within 5 samples of an R peak. Cuts spread evenly would score 14.0% in the third column. All four models score above it, and the two that cut least score highest.
- The fourth column needs care. With a cut every 4 or 8 samples, almost every R peak has a cut nearby whatever the model does. Only at a target of 32 does it mean something: even cuts every 29 samples would reach about 38% of R peaks, and the model reaches 77.5%.
- The cuts are not evenly spaced. They come in bursts with long gaps between, and the number per recording varies several-fold.
- In the pictures (`figures/cuts-hnet-c32-step-002400.png`), the model with the fewest cuts puts a group of them at most beats of a normal recording and of one with atrial fibrillation.

**Not a fair comparison yet.** The plain baseline reached 2.134 bits at the same number of steps, and all four H-Nets are near 2.00. But the H-Net has more than twice the parameters, different layers on the outside (Mamba), and a higher learning rate there. A plain model of matching size is still to be trained.

**Something to explain.** The loss is almost the same whether the model keeps one position in 4 or one in 32 for its inner layers. Either the inner layers add little on ten-second recordings, or the outer layers do most of the predicting. A model with only the outer layers would tell which.

**Errors and dead ends.**

- The stopped machine could not be started again: its host had no free GPU. The provider's automatic migration also failed ("no instances available"). A new machine in the same data center, an H100 this time, attached the same volume and the environment worked without rebuilding. This is what the volume was for.
- Progress lines did not show while the first four runs trained. The command that adds a prefix to each line held them back until the end. Fixed for later runs.
- The notebook could not be run with the usual tools, which are not installed; a small helper ran its cells.

**Running now.** The four H-Nets continued to 12,000 steps and a plain baseline for the same length, to see where each levels off and whether the cuts change with more training.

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

**The rented GPU (issues #1 and #2).** The author chose RunPod. The H-Net code now runs there: one forward and one backward pass of a small H-Net (11.5 million parameters) on 8 encoded recordings. Every command and version is in `SETUP-CLOUD.md`, and `setup_cloud.sh` rebuilds the environment.

- Untrained, the model predicts at 8.08 bits per sample, which is blind guessing, and cuts recording 0 into 377 pieces of 2.6 samples on average. These cuts mean nothing yet. What matters is that the chunking step reports where it cut, one yes or no per sample, which is what the boundary measure needs.
- The plain baseline runs at 0.10 seconds per step on the rented card, 12 times the laptop, and gives the same loss at the same step (3.018 at step 200 on both).
- Building took 27 minutes, nearly all compiling. It is saved on a network volume and does not have to be repeated.
- The machine was on for 44 minutes: about $3.90.

How the choice of card went, since it did not go as planned:

1. Plan: one H100 at $2.89 an hour. That version was not on offer. The other H100 version was, at $4.39.
2. The session recommended a cheaper A100. The author kept the H100.
3. A network volume was added so that a stop would not erase the environment. A volume fixes the data center. The session picked one whose H100 badge said "Low"; once the volume was attached, the H100 there was out of capacity.
4. The author took the H200 in that data center, at $5.29 an hour.

Lesson: the availability shown for a card is summed over all data centers. Check it inside the data center before making the volume.

**Errors and dead ends.**

- The rented machine refused the laptop's SSH key. It had started before the key was saved in the account, and its key file held the word "null". Fixed by writing the key in through the provider's relay.
- The first import of the H-Net code failed: a 2025 dependency (`mamba_ssm`) asks the `transformers` package for names its newest version has removed. Fixed by installing a 2025 version of `transformers`.
- The first count of R peaks was zero for every recording. The code looked for the label `R` and the files say `R peak`.
- "The same as the previous sample" cannot be scored as written: a predictor that says only "the same" is infinitely wrong the first time the signal moves. It was scored as the previous level plus how much the signal usually moves.
- The baseline is slower on the laptop than hoped. Attention over 999 positions is the cost.
- The search tool on this machine silently returned nothing on the text of the H-Net paper; the system one worked.

**Not known yet.** Whether H-Net trains stably on this signal: only one untrained pass has run. How low the baseline goes with longer training. Whether 1/64 mV steps make the model spend its effort on noise in the last digit. Whether the saved compiled packages install cleanly on a different machine.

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
