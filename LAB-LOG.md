# Lab log

Dated record of what was tried, what failed and what changed. Newest first.

## 2026-11-27 · The diagnosis probe: the models learned something about conditions, and learned cuts add nothing to it

**What this entry covers.** Step 1 of the order of work agreed on Nov 27: the diagnosis probe (issue #15) on the ten models trained on Nov 26 (256 levels, lead II, one run each). Steps 2 and 3 follow below as they finish.

**The design, as the author approved it.** Each trained model is frozen. Every recording goes through it once and becomes one vector. A logistic regression per class learns the five diagnostic classes from those vectors. Code: `probe.py`.

| Choice | What was done |
|---|---|
| Labels | The five diagnostic classes of PTB-XL: NORM, MI, STTC, CD, HYP. A recording has a class if any of its statements belongs to it, whatever likelihood is written next to it (in the dataset paper a likelihood of 0 means none was recorded). This is how the dataset's example script builds them |
| Recordings | The 411 with no diagnostic class are left out, as the benchmark paper did ("we select only samples with at least one label"). 17,084 to fit, 2,146 to choose, 2,158 to report |
| Vector per sample | The last layer before the output layer, averaged over the 999 samples. Every model has it |
| Vector per chunk | Chunked models only: what the inner network hands back to the outer layers, one vector per chunk, averaged over the chunks. Also computed with each chunk counted by its length |
| Classifier | Logistic regression on standardised vectors; one strength of regularisation per model, chosen from 0.01, 0.1, 1, 10 on fold 9 |
| Score | AUROC per class and their average on fold 10. Intervals from redrawing the test recordings 1,000 times. Learned against fixed is compared on the same redraws, so the interval is on the difference |
| References | Each network with fresh starting weights; a classifier on five plain numbers per recording (heart rate, variation of the beat-to-beat interval, R peak height, QRS width, spread of the signal); vectors of pure noise as a check of the script |

**What the author changed or decided.**

- He asked for the design in plainer terms before agreeing; the explanation given is in the session's turn log.
- **He chose not to fix beforehand what size of difference counts as "learning the cuts helps".** His words: see the output first and understand if there is any relative gain. So the reading below is a first look, with eight comparisons made at once; the three seeds of step 2 are what would confirm or undo it.
- Weighting by chunk length: both versions computed, as proposed.

**Corrections the session made to the proposal it was handed.** The interval is on the paired difference, not on each model. The inner network is 384 wide but hands back only its first 256 numbers (`hnet.py`, `hidden_states[..., :D]`), and those are what is averaged. Recordings with fewer chunks are padded with leftover vectors, which are left out. "Starting weights" are fresh ones: the Nov 26 runs were not seeded, so their own are gone.

**Result: yardsticks.** Average AUROC over the five classes, test fold.

| What | Average AUROC |
|---|---|
| Pure noise | 0.503 |
| Five plain numbers, no model | 0.680 |
| Untrained plain models | 0.695 and 0.698 |
| Untrained fixed-cut models (4, 8, 16, 32) | 0.709, 0.695, 0.687, 0.670 |
| Untrained H-Net | 0.728 per chunk, 0.739 per sample |
| Trained models, vector per sample | 0.832 to 0.840 |
| Benchmark paper's best single model (twelve leads, trained on the labels; not comparable) | 0.930 |

**Result: learned cuts against fixed cuts.** Average AUROC; the difference is learned minus fixed with its 95% interval.

| Chunk length | Per chunk: learned | fixed | difference | Per sample: learned | fixed | difference |
|---|---|---|---|---|---|---|
| 4 | 0.834 | 0.835 | -0.002 (-0.008 to +0.005) | 0.832 | 0.839 | -0.007 (-0.012 to -0.001) |
| 8 | 0.826 | 0.823 | +0.003 (-0.004 to +0.011) | 0.840 | 0.839 | +0.001 (-0.004 to +0.006) |
| 16 | 0.787 | 0.814 | -0.027 (-0.038 to -0.016) | 0.837 | 0.836 | +0.001 (-0.004 to +0.007) |
| 32 | 0.791 | 0.781 | +0.010 (-0.002 to +0.023) | 0.834 | 0.839 | -0.004 (-0.010 to +0.001) |

Plain models, vector per sample: 0.836 (small) and 0.839 (H-Net's size). Per class, for the plain model at H-Net's size: NORM 0.889, MI 0.799, STTC 0.867, CD 0.846, HYP 0.793. Every row is in `runs/batch2/probe-scores.csv` and `probe-pairs.csv`.

- **Training on the signal alone teaches the models something about conditions.** Trained models score about 0.14 above their untrained twins and 0.16 above the five plain numbers, without having seen a label.
- **Learning the cuts adds nothing to it in these runs.** Per sample, all ten models are between 0.832 and 0.840. Per chunk, learned cuts are ahead at 32 (by 0.010, the interval reaches zero), behind at 16 (by 0.027, the interval does not), and level at 4 and 8.
- **Weighting chunks by length changes nothing:** within 0.001 of the plain average in every row.
- **The vector per chunk is weaker than the vector per sample at long chunks** (0.78 to 0.81 at 16 and 32 against 0.83 to 0.84). Not tested why. One candidate: the average is over about 30 or 60 vectors, each taken at a single position, against 999.
- The untrained H-Net scores higher than the untrained fixed-cut models. Untrained, it cuts about every 2.6 samples, so its nearest fixed twin would be a chunk length of 3, which was not run. Not a finding about learned cuts.

**What this does to the four outcomes written down before any code.** The evidence so far is for "the cuts fall on heartbeats and that does not help": not for prediction (Nov 26) and not for recognising conditions (today). Both rest on one run per model on one lead.

**Checks.** A reloaded checkpoint reproduces the cuts saved on Nov 26: 1 position of 511,488 differs for the target-32 model, none for fixed cuts every 16. The chosen regularisation was often the smallest of the four, so smaller ones were tried on fold 9 for four of the vector sets: 0.001 and 0.0001 are worse in each, so the range was not too short.

**Limits.** One run per model: the intervals cover the draw of test recordings, not what a different seed would give. Lead II only. A linear classifier on an average over time; a probe that looked at beats one at a time might see what an average hides. The plain-numbers reference uses marks made by software.

**Errors and dead ends.**

- `probe.py vectors --untrained <files>` failed: with the option before the list of files, the argument parser rejected the files. Fixed by parsing options and files in any order.
- Copying the 44 MB data file to the rented machine stalled at 1 MB (the upload ran at about 150 KB a second). A compressed copy (12 MB) went through.
- The design message was too technical for the author on first reading, and mixed up "average" and "weighted" in a way that made vector (b) sound weighted. It is not.

**Steps 2, 3 and 4: what was launched during the night (written at 2:35 AM, before any of it had finished).** Results are added below as they arrive.

- **The author widened the plan for the night.** The order of work stays the same, but he asked for step 4 (all twelve leads, a larger model) to train overnight on a second card, and allowed each card to bill for up to 12 hours. He started the H200 himself. The session's hand-off had covered steps 1 to 3 only.
- **Step 2, on the H100, started 1:28 AM:** 30 runs on 1,024 levels, lead II. Learned and fixed cuts at 4, 8, 16, 32 and both plain models, seeds 1, 2, 3, the stopping rule of Nov 26, eight runs at a time (`run_batch.sh`).
- **Step 3, on the H200, started 2:09 AM:** a two-stage H-Net on lead II, seeds 1, 2, 3, with learned cuts at both stages and with fixed cuts at both (`run_two.sh`). The author asked which option the session thought better and it went ahead with its recommendation: the one-stage model with a middle level added (one Mamba layer either side, 12.95 million parameters against 11.89), a cut about every 8 samples at the first stage and every 10 chunks at the second, so about 80 samples, roughly one beat.
- **Step 4, large models, on the H200, started 2:18 AM:** all twelve leads, each lead of each recording its own 10-second sequence (209,016 training sequences, 26,196 for validation, 26,376 for testing), 1,024 levels. Five runs with every width doubled: learned and fixed cuts at 16 and 32 (46.2 and 45.7 million parameters) and a plain model (44.9 million). One seed. Measured on fold 9 every 1,000 steps; stops after 6 measurements without improvement, or at 150,000 steps, or after 11 hours (`run_leads.sh`).
- **Step 4, small models:** the same five at the usual size, to start on the H100 when step 2 ends.
- Twelve leads on 1,024 levels: 0.0011% of samples are clipped, in 57 recordings (0.26%).

**First reading of step 2, eight runs finished: the new encoding changes nothing that matters.** Test bits per sample 1.942 to 1.980 for learned and fixed cuts at 16 and 32 (Nov 26, 256 levels: 1.956 to 1.964); plain model at H-Net's size 2.006 (2.001). Two seeds of the same model differ by about 0.012 bits, which is as large as any gap between learned and fixed cuts seen on Nov 26.

**A fault found in the released ratio loss, for two stages.** In the first two-stage smoke run the first stage went to 6.8 samples per chunk (target 8) and the second stayed at 21 samples (target 80). Cause: in a second stage, recordings with fewer chunks are padded to a common length, and the released `load_balancing_loss` averages over the padding too. Padding counts as "no cut", so the loss reads the model as cutting too rarely and pushes it to cut more. `train_hnet.py` now has its own `ratio_loss`: the same formula over real positions only, identical when nothing is padded (one stage). With it, the second stage was at 76 samples by step 200 and 78 by step 600. Every two-stage run reported here uses the corrected loss. The released code may never meet this case: it has no training script, and its authors may train without padding.

**Errors and dead ends of the night.**

- **Fifteen runs at once ran out of memory on the H100.** Thirteen had fitted on the H200 on Nov 26; this card has 80 GB against 141, and with 1,024 levels each run holds more. Five runs died. The batch was stopped after 6 minutes (about $0.45) and restarted eight at a time, with a pass at the end that reruns anything unfinished. The scripts now measure 64 recordings per pass, not 256, which changes memory and not the numbers.
- The H200 came back as a migrated pod and refused the SSH key, as on Nov 26. It sat idle for about 10 minutes (about $0.90) until the author added the key from its web terminal.
- The first sizing runs on the H200 failed at import: sourcing the pod's environment file had reset `PATH` to the system Python.
- The 144 MB twelve-lead file took 23 minutes to upload from the laptop, and the copy tool ended with an error about file ownership although the file was complete (checksums compared).
- The session's estimate for the end of step 2 was 2:55 AM; the runs at chunk lengths 4 and 8 are slower than assumed and the real end is nearer 4 AM.

## 2026-11-26, night · Stage 1 results on the test fold: the cuts fall on the heartbeats, and that does not improve prediction

**What ran.** Thirteen models side by side on one H200, each trained until its validation loss had not improved for 1,200 steps, keeping the checkpoint that was best on validation (`run_batch.sh`). The test fold was used once per model, from that checkpoint. One run per model.

- H-Net choosing its own cuts, at target chunk lengths 4, 8, 16 and 32.
- The same network with a cut forced every 4, 8, 16 and 32 samples (`--cuts fixed`): the fixed-window comparison, issue #10. Everything is identical except who chooses the cuts.
- H-Net on the curved encoding, at 16 and 32.
- Plain models with no chunking: the small one (5.1 million parameters), one at H-Net's size (11.2 million), and that one on the curved encoding.

**The measure, fixed by the author before these results were read (issue #13).** Tolerance 50 ms. *Near*: of a model's cuts, the share within 50 ms of a beat mark. *Reached*: of the beat marks, the share with a cut within 50 ms. Each compared with cuts placed without looking at the signal, as many per recording as the model made: evenly spaced, and random. Beat marks from PTB-XL+ on lead II; R peak, and separately the start of the QRS. Code: `boundary_alignment.py`. Test fold, 2,198 recordings.

**Result 1: where the cuts fall (R peak).**

| Model | Samples per cut | Near | Near, even | Near, random | Reached | Reached, even | Reached, random |
|---|---|---|---|---|---|---|---|
| H-Net, target 4 | 3.9 | 25.3% | 13.3% | 13.3% | 100.0% | 100.0% | 94.7% |
| H-Net, target 8 | 7.4 | 27.2% | 13.5% | 13.5% | 96.3% | 99.4% | 77.9% |
| H-Net, target 16 | 15.7 | 55.5% | 13.7% | 13.7% | 99.3% | 64.1% | 48.9% |
| H-Net, target 32 | 30.9 | **72.3%** | 14.1% | 14.1% | **98.2%** | 36.2% | 30.1% |
| Fixed, every 16 | 16.1 | 13.4% | 13.4% | 13.4% | 68.3% | 68.1% | 50.8% |
| Fixed, every 32 | 32.2 | 13.0% | 13.4% | 13.5% | 33.1% | 34.1% | 29.5% |
| H-Net, curved, target 16 | 15.4 | 25.9% | 13.2% | 13.1% | 94.3% | 67.3% | 49.9% |
| H-Net, curved, target 32 | 25.8 | 32.8% | 13.5% | 13.4% | 68.7% | 42.0% | 34.0% |

- **With a budget of one cut every 31 samples, H-Net puts 72% of its cuts within 50 ms of an R peak and reaches 98% of all R peaks.** Cuts that ignore the signal score 14% and 36%. Nobody told the model what a heartbeat is.
- The fixed-cut models score exactly what evenly spaced cuts score, as they must. That is a check on the measure.
- The fewer cuts the model is allowed, the more of them go to the beats. At a target of 4 or 8 it has cuts to spare and spends them elsewhere too.
- The alignment is there almost from the start of training. On the 64 validation recordings saved at every evaluation, the target-32 model is at 59% near and 93% reached by step 200, and stays between 60% and 71% near for the rest of training.
- **Which part of the beat.** Against the start of the QRS the target-32 model scores 17.8% near and 32.0% reached, no better than even cuts. So the cuts sit at the spike or just after it, not before it. The model reads left to right and cannot know a beat is coming until it has begun.
- **The encoding matters.** On the curved scale the cuts still lean towards the beats but far less (32.8% near and 68.7% reached at target 32).
  - A likely reason, not tested: this particular curve is too steep. Its steps near zero are 0.7 microvolts, finer than the recording was stored at, so ordinary noise moves the signal across many levels. Measured: neighbouring samples differ by 8.8 levels on average on the curved scale against 2.3 on the straight one (90th percentile 21 against 4). To the model the quiet baseline looks busy.
  - What the run does not show: that curved scales in general are worse. Only one curve was tried (mu-law with 255, the audio default). A gentler curve with steps of about 8 microvolts near zero was not tried.
  - Candidates for a scale that also fits the chest leads, none tested: the straight scale with the same 1/64 mV step and 512 levels (range 4 mV either side; clips in 3.6% of recordings over all twelve leads, 1.4% for the worst single lead), or with 1,024 levels (0.3%); or a gentle curve in 256 levels (8 microvolts near zero, 26 at 1 mV, 78 near 4 mV).

**A control added after the first reading, and it changes what Result 1 means.** The master session asked whether the model finds beats or just jumps. Checked the same night with a rule that looks at the signal but has learned nothing: in each recording, cut at the largest sample-to-sample changes, as many as the model made there.

| Budget | H-Net: near / reached | Largest jumps: near / reached |
|---|---|---|
| Target 32 | 72.3% / 98.2% | 93.1% / 98.3% |
| Target 16 | 55.5% / 99.3% | 84.1% / 99.8% |
| Target 8 | 27.2% / 96.3% | 60.1% / 100.0% |
| Target 4 | 25.3% / 100.0% | 37.2% / 100.0% |

- **The one-line rule does as well as H-Net at reaching the beats and better at spending its cuts on them.** At 100 samples per second the R spike is simply the largest jump in the signal, so anything that reacts to large changes finds it.
- So the earlier comparison, 72% against 14%, was against cuts that ignore the signal. It shows that H-Net's cuts are not arbitrary. It does not show that H-Net found something a trivial rule could not.
- H-Net is not literally that rule: only 22% of its target-32 cuts fall exactly on one of the largest jumps, and the typical jump at one of its cuts is 6 levels. It cuts near the spike, often a few samples away.
- What still stands: nothing told the model where to cut, and it chose the beats. What does not stand: any suggestion that this is hard to do, or that it is better than the obvious rule at it. The control is now part of `boundary_alignment.py`.
- This was a gap in the measure as the session proposed it and the author approved it: it had only blind comparisons. It was found by a second session reviewing the first.

**Result 2: prediction, bits per sample on the test fold.**

| Chunk length | H-Net, learned cuts | Fixed cuts |
|---|---|---|
| 4 | 1.949 | 1.936 |
| 8 | 1.960 | 1.939 |
| 16 | 1.960 | 1.956 |
| 32 | 1.961 | 1.964 |

Plain, small: 1.997. Plain, H-Net's size: 2.001. On the curved encoding: H-Net 3.589 (target 16) and 3.559 (target 32), plain at H-Net's size 3.676.

- **Chunking helps prediction a little, and the size of the model is not the reason.** Every chunked model beats both plain models by 0.04 to 0.06 bits, and the plain model at H-Net's size is no better than the small one.
- **Learned cuts do not predict better than fixed cuts.** At 4 and 8 the fixed cuts are slightly ahead; at 16 and 32 the two are level. With one run per model, differences of a few thousandths of a bit mean nothing.
- Losses on the curved encoding are a different scale and compare only with each other. The same pattern holds there: H-Net ahead of plain.

**What this adds up to, so far.** Of the four outcomes written down before any code: the cuts fall on heartbeats, and that does not improve prediction of the signal over cutting evenly. The cuts are no better placed than a rule that cuts at the largest jumps. Whether the learned pieces help recognise conditions, which is the project's second question, is the diagnosis probe, not yet run. Nothing so far speaks to it.

**Decisions by the author after reading these results (Nov 27, about 12:30 AM).**

- **Encoding from here on: 1,024 levels of 1/64 mV, still 100 samples per second.** The step stays where it is, at about the noise level; the range grows to 8 mV either side, which clips something in 0.3% of recordings over all twelve leads (the 256-level scale: 41%). Everything above this line was trained on 256 levels. The limit of 256 was never real: the session took it from the analogy with bytes of text and did not question it, and the author did. Considered and set aside: coarser steps (rounds every sample harder), a curve with more levels (with 1,024 levels at a noise-level step a curve has nothing left to fix), and no levels at all (below about 10 microvolts the values are noise, and real-valued output would mean changing the H-Net code at both ends).
- **Order of work,** each step changing one thing: (1) the diagnosis probe on the models already trained; (2) re-encode and repeat stage 1 with three seeds, with the largest-jumps control in the table; (3) a two-stage H-Net on lead II; (4) all twelve leads pooled as separate sequences at 100 samples per second, with the small model and one about four times larger; (5) 500 samples per second last, one run of the best configuration.
- The author's first instinct was to go straight to 1,024 levels, 500 samples per second, all leads and a larger model. He chose the staged order after seeing the cost: about 60 times the samples but far less than 60 times the information (the same beats drawn more finely, eight independent leads, the same 15,000 patients), half a day per attempt, and no way to tell which change caused what.
- Bits per sample is the training signal and a side measure. The project's second question is diagnosis, and the probe comes first.

**Limits.** One run per model, so no measure of run-to-run variation. One lead. The beat marks come from a program. The plain models may have been stopped early by the stopping rule (the small one stopped at step 7,200 with 2.013 on validation; the night before, run longer, it reached 2.001).

**Errors and dead ends.**

- Thirteen jobs on one card ran at about 0.32 seconds per step each, five times slower than one alone, and the first 200 steps took nearly ten minutes while every job compiled its GPU code at once. The batch took 47 minutes; the estimate was 50 to 60.
- The pod created before the SSH key was saved (`hissing_pink_koala`) refused the key again after being resumed, and needed the same fix through the relay.
- The machine stopping itself worked: it stopped 40 seconds after the results were copied off.

**Cost.** One H200 at $5.29 an hour for about 62 minutes: about $5.50. Total so far across three sessions: about $16.40.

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

**Longer runs: where each model levels off.** The four H-Nets were continued to 12,000 steps and a plain baseline (5.1 million parameters) was trained for the same length on the same machine.

| Model | Best validation, bits per sample | At step | Training loss there | Validation at step 12,000 |
|---|---|---|---|---|
| H-Net, target 4 | 1.963 | 4,600 | 1.875 | 2.392 |
| H-Net, target 8 | 1.963 | 4,600 | 1.871 | 2.403 |
| H-Net, target 16 | 1.967 | 5,400 | 1.879 | 2.142 |
| H-Net, target 32 | 1.969 | 5,200 | 1.886 | 2.046 |
| Plain baseline | 2.001 | 10,000 | 1.900 | 2.005 |

- **The H-Nets overfit.** After about 5,000 steps (18 passes over the training recordings) validation loss turns upward while training loss keeps falling. The models that cut most often overfit worst. One lead of PTB-XL at 100 samples per second is 17 million values, and an 11.5 million parameter model uses it up quickly.
- **The plain model barely overfits** at less than half the size, and is still within 0.04 bits of the H-Nets' best.
- **The chunk lengths held** at their targets all the way through.
- **Only the last checkpoint of each run was kept**, which is the overfitted one. The cuts on 64 validation recordings were saved every 200 steps, so the cuts at the best step can still be looked at. For the full measure the runs have to be repeated up to their best step, a few minutes each.

What this suggests for the next runs: stop at the best validation step; compare against a plain model of the same size; and give the models more data per recording (more leads, or 500 samples per second) before making them larger.

**The other eleven leads (author's question).** The encoding's range was chosen by measuring lead II. Measured on all twelve leads of every recording:

- Limb leads (I, II, III, aVR, aVL, aVF): the range of -2 to +2 mV clips something in 0.3% to 2.4% of recordings. The choice holds.
- Chest leads (V1 to V6): their spikes are about twice as tall. V2 to V5 would be clipped in 17% to 21% of recordings.
- All twelve leads together: 41% of recordings would lose something. With twice the range (one level = 1/32 mV) it is 3.6%.

So the encoding fits what is trained today and has to change before chest leads are used. Candidates: the wider straight scale, or the curved scale (notebook section 1.7), which has a smaller average error (1.19 against 3.95 microvolts) and reaches 4 mV, but rounds tall peaks about three times more coarsely and has steps near zero finer than the recording itself. The author wants to try the curved scale. Not yet run.

**Does the baseline draw heartbeats by itself (author's question).** He asked how we know the model is not just predicting "stay near the baseline". Two answers. That strategy has a measured score, 3.02 bits, and the models are near 2.0. And given the first 3 seconds of a validation recording, the 2,400-step baseline wrote the next 7 seconds one sample at a time: the result has spikes at a steady pace of about 0.8 seconds on a slowly drifting baseline (notebook section 2.3). One recording, one draw: an illustration, not a measurement.

**Explain-back (issue #7).** The author explained the encoding, the model's task and the loss in his own words. Right: the mapping to 256 levels and the top of the range at 1.98 mV; that seeing later samples would leak the answer; surprise as -log2 of the probability, 0 bits when certain, and 3.02 bits as the floor from one sample back. Open points, corrected in the session:

- What the model outputs. He said "the actual value". It is a probability for each of the 256 levels, at every position.
- Which model cuts. He attributed the cuts to the model in general and placed them "where the peak is". Only H-Net cuts, and nothing tells it to cut at peaks; whether it does is the experiment.
- Why bits. He was unsure whether these are the same bits as in bytes. They are: a model that gives the true value probability p lets it be stored in -log2(p) bits.
- He was unsure why a spike is clipped: whether the steps run along time. They run along voltage. He worked this out himself in the same message.
- Still open, his question: how much of the timing of an ECG the architecture captures. H-Net's inner layers count positions in chunks, not in milliseconds. Not tested.

**Two explainer pages** were made at his request and are in `docs/`: `ecg-leads.html` (where the electrodes go, what each lead looks at, where the waves come from, on a real recording) and `hnet-shape.html` (both models drawn to scale, with the real cuts of the four runs at their best checkpoints).

**The cuts at each run's best checkpoint** (64 validation recordings, rough count):

| Target chunk | Best step | Cuts within 50 ms of an R peak | R peaks with a cut within 50 ms | Same, evenly spaced cuts |
|---|---|---|---|---|
| 4 | 4,600 | 23.0% | 100.0% | 100% |
| 8 | 4,600 | 34.5% | 100.0% | 100% |
| 16 | 5,400 | 56.6% | 99.8% | about 87% |
| 32 | 5,200 | 58.8% | 88.4% | about 40% |

14.0% of samples lie within 50 ms of an R peak, so that is what evenly spread cuts would score in the third column.

**Cost of the evening.** One H100 at $4.39 an hour from 6:23 PM to 7:58 PM, 1 hour 35 minutes: about $7. About 35 minutes of that was the machine idle after the runs ended, because the command that was meant to notice the end never did (it was checking for running training programs by name and kept finding itself).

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
