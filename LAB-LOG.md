# Lab log

Dated record of what was tried, what failed and what changed. Newest first.

## 2026-11-29 · The code sorted into folders

No result changed. The Python files moved to `src/`, and the rented-GPU files (`SETUP-CLOUD.md`, `setup_cloud.sh`, the `run_*.sh` lists of runs) to `cloud/`. The entries below name files and commands as they were when everything sat in the repository root, which is the state tagged `v1.0-freeze`. From now a laptop command reads `uv run python src/probe.py ...`, run from the repository root. On the rented machine everything sat in one folder and still would.

- **Check after the move.** `boundary_alignment.py`, imported from `src/`, gives the same numbers as the tables in `results/` for batch3 (24 runs) and two (6 runs), every column.
- **A mistake while checking.** The session ran every script with `--help` to see that it starts. `ecg_data.py` does not read `--help`: it ran its build, twice, and rewrote `fiducial_points.json` and the three lead II files (256 levels, curved, 1,024 levels) in the git-ignored `data/encoded/`. The rebuilt files were compared with what was there before: the 1,024-level file is equal, sample for sample, to the copy of Nov 27 that was uploaded to the rented machine (`data/scratch/lead2_100hz_1024_small.npz`); all three equal the raw signal saved on Nov 26 encoded again; the 256-level file gives the simple predictors of the Nov 25 log (4.972, 3.178, 3.022, 0.372); and the marks file gives the boundary tables above unchanged. Nothing else in `data/`, `runs/`, `checkpoints/`, `figures/` or `results/` was written.

## 2026-11-28 · The twelve-lead probe tables remade with a wider regularisation grid

`probe.py` now tries 0.0001, 0.001, 0.01, 0.1, 1 and 10 (it started at 0.01). The twelve models of the night of Nov 26 to 27 were refitted on the laptop, diagnostic and rhythm labels (`runs/leads/probe-score-wide.log`, `probe-score-rhythm-wide.log`; tables in `results/leads--probe-scores*.csv`, the old ones beside them as `...-grid-from-0.01.csv`). Notebook figures 3.3 and 3.4 were redrawn from the new tables.

- **Which setting is chosen now.** Diagnostic: 0.001 in 30 of 37 fits and 0.0001 in none, so the choice is no longer at the edge. Rhythm: 0.001 in 29 and 0.0001 in 2.
- **Per-sample vectors, diagnostic, average over models.** Large: 0.9105 before, 0.9156 now. Small: 0.9107 before, 0.9131 now. So the large models are ahead of the small ones by about 0.003. **Correction:** the evening entry below says "about 0.004", from the quicker check; the full refit gives 0.003. Intervals on single models are about 0.007.
- **Beat-sized vectors of the large two-stage pair.** Learned cuts: 0.854 before, 0.877 now. Fixed cuts: 0.812, unchanged. The gap in favour of learned cuts on this vector grows from 0.042 to 0.065. On rhythm: learned 0.940 before, 0.949 now; fixed 0.844 unchanged.
- **Not refitted:** the lead II tables (the edge was not being chosen there), and the twelve-lead seed and more-data models, whose vectors are on the rented volumes.

## 2026-11-27, evening · The author's audit, its controls, and the afternoon's results

Written at 10:50 PM from the result files. Numbers are on the test fold unless said. The afternoon entry below describes how each experiment was set up.

**The author's audit of the method (about 5 PM), and what each finding led to.**

| Finding | Checked | Outcome |
|---|---|---|
| Fine-tuning dropped the ratio loss and never re-measured the cuts | `finetune.py` now prints the chunk length before and after; `--ratio` keeps the loss; `--freeze-cuts` freezes the layers that decide the cuts. Lead II two-stage model, three seeds each | The cuts do move without the loss: first stage from 7.1 to 8.0 samples up to 9.3 to 12.0, second stage from 77 to 79 to between 65 and 80. The score does not: 0.848 as before, 0.848 with the ratio loss, 0.846 with frozen cuts |
| The "from scratch" row was not a chunk-16 model | Fresh weights with the ratio loss kept, target 16, three seeds | A fresh model starts at one cut every 3.3 to 3.8 samples. With the loss it settles at 21 to 25 and scores 0.793 (spread 0.003). The earlier row, 0.799, was a model cutting far more often than 16. The fixed-cut row was 0.783 |
| The probe's regularisation grid sits at its floor on twelve leads | The twelve-lead probes refitted with C = 0.001 and 0.0001 (`agent/scratch/ecg-probe/wider_c.py`) | Confirmed. Every large model does better at 0.001 on validation: 0.907 to 0.914 becomes 0.912 to 0.919. Small models barely move (0.908 to 0.915 becomes 0.909 to 0.913). **Correction:** the lines below that say the large models gained nothing on the frozen probe are partly an artefact of the grid; large is ahead of small by about 0.004 once it is widened. The tables in `results/` still use the old grid and are to be redone |
| The ratio weight is not the paper's | Read in the code | True and not redone: the prediction loss is scaled to bits before the ratio loss is added, so 0.03 acts as about 0.021. To be stated in the report |
| Plain against H-Net mixes chunking with different layers and learning rates | The same network with a cut at every sample (`--cuts fixed --chunk 1`), lead II, three seeds | 1.891, 1.898, 1.896 bits. The chunked models are at 1.94 to 1.96 and the plain Transformer at 2.00. **So on lead II the gain over the plain model comes from the layers, not from chunking, and chunking costs about 0.055 bits.** This overturns the reading in the Nov 26 entries that chunking helped prediction |
| The more-data runs shared their card | Not rerun | They stopped at steps 70,000 to 80,000 on the time limit. Stated as a limit |

**The beat-detector tokenizer (the author's question at 4:45 PM).** `train_hnet.py --cuts marks`: both stages cut where the PTB-XL+ R peak marks say (first stage every 8 samples counted from each mark, second stage one chunk per beat), nothing learned about where to cut. Lead II, three seeds: 1.952, 1.944, 1.961 bits. Learned cuts and even cuts are in the same place (1.94 to 1.96). Its probe is being scored.

**Does an untrained H-Net already cut at beats?** (`untrained_cuts.py`, exploratory.) An untrained model given as many cuts as a trained one, at its highest probabilities: 19% to 26% of cuts within 50 ms of an R peak and 34% to 54% of R peaks reached. Evenly spaced cuts score 14% and 35% to 57%; the trained model at target 32, seed 3, scores 56% and 83%. So the alignment is learned in training and is not there at the start. The largest-jumps rule is still ahead of the trained model (91% and 94% for that run).

**Twelve leads, fine-tuned on the labels (the author's aim: how accurate can a learned-cut model be).** `runs/leads-finetune/`, 18 models.

| Model | Frozen probe | Fine-tuned |
|---|---|---|
| Small plain | 0.915 | 0.932 |
| Small one-stage, learned, target 16 | 0.910 | 0.930 |
| Large two-stage, learned | 0.907 | 0.930 |
| Large two-stage, fixed | 0.910 | 0.929 |
| Small two-stage, learned, seeds 1 to 3 | | 0.927, 0.928, 0.929 |
| Small two-stage, fixed, seeds 1 to 3 | | 0.928, 0.930, 0.929 |
| Small one-stage at 32, learned; fixed | 0.911; 0.908 | 0.928; 0.926 |
| Large one-stage, learned, target 16 | 0.911 | 0.927 |
| With more data: small learned; small fixed; large learned; large fixed | | 0.928; 0.927; 0.930; 0.929 |
| Small one-stage at 32, learned, from fresh weights | | 0.898 |

Intervals are about 0.007 either side. Reading: every trained model lands between 0.926 and 0.932; learned and fixed cuts are level with three seeds each (0.928 against 0.929); the extra recordings change nothing; size changes nothing; training on the signal first is worth 0.03 over fresh weights. The published benchmark figure on file is 0.930. Each model peaks after 2 to 4 passes over the labels and then gets worse, which points at the number of labelled recordings as the limit. The frozen column uses the old regularisation grid.

**More data, prediction.** Large: fixed 1.717, learned 1.723 (PTB-XL alone: 1.716, 1.724). Small: 1.741 and 1.742 (PTB-XL alone, three seeds of the fixed model: 1.742, 1.742, 1.745). No gain and no loss, from runs that were cut short.

**The seed study, complete (52 runs).** Landmark of the second-stage cuts over 49 combinations of starting weights and batch order: QRS 30, T wave 12, P wave 7. No set of starting weights and only one batch order gives the same landmark every time. The four exact repeats of one cell gave QRS, T wave, QRS, T wave. **So neither seed decides the landmark; runs that are identical on paper diverge.** The session had told the author that afternoon that the starting weights "lean" a run; with identical runs splitting two and two that is not supported. Prediction is the same whichever landmark is chosen (1.94 to 1.96 bits). `figures/seed-study.png`.

**Low-label curve (lead II, three model seeds, the same recordings for every model).**

| Share of labels | Learned two-stage | Fixed two-stage | Plain |
|---|---|---|---|
| 1% (171 recordings) | 0.726 | 0.738 (spread 0.036) | 0.743 |
| 5% | 0.793 | 0.799 | 0.800 |
| 10% | 0.815 | 0.820 | 0.812 |
| 25% | 0.826 | 0.835 | 0.824 |
| 100% | 0.848 | 0.851 (from last night) | 0.844 (from last night) |

Learned cuts give no advantage when labels are scarce.

**The author's own watch recordings (inference on a device never seen).** `apple_watch.py`; all data in `data/apple-watch/`, git-ignored, never trained on, removed from the rented volume. 159 recordings of lead I, 477 windows. The small twelve-lead two-stage model places one beat-level cut just before each QRS. It makes about 15 such cuts per 10 seconds on recordings the watch labelled sinus rhythm and 20 on those labelled high heart rate; the fixed-cut model makes 13 on everything. Bits per sample: 1.72 on sinus rhythm (PTB-XL's test fold: 1.74), 2.04 on high heart rate, 2.48 on recordings the watch marked poor. Not a diagnosis of anything.

**Exploratory, started 10:36 PM on a B200 (results to follow, one attempt each):** lead II at 500 samples per second; time-aware positions for the innermost layers (`--timed`, three seeds); all twelve leads entering together (`--encoding 12together`); attention pooling over the beat-sized vectors (`beat_attention.py`); and the fine-tuning router check on the large twelve-lead model. `run_explore.sh`.

**First exploratory results (11:10 PM). One attempt each; none of this is tuned or repeated beyond the seeds named.**

- **The probe on the two controls (lead II, diagnostic classes).** No compression, per-sample vector: 0.844, 0.842, 0.835. Beat-detector cuts, per-sample vector: 0.841, 0.838, 0.840. Both level with every other model (0.83 to 0.84). The beat-sized vectors are where they differ:

  | Who places the beat-level cut | Beat-sized vectors, average AUROC |
  |---|---|
  | A beat detector (R peak marks) | 0.832, 0.840, 0.839 |
  | The model (learned) | 0.804, 0.816, 0.796 |
  | Nobody (even) | 0.776, 0.791, 0.779 |

  With cuts exactly on the beat, a beat-sized vector holds as much as the per-sample vector. Learned cuts get about half of that gain over even cuts. This is the clearest ordering in the project, and it says the learned tokenizer behaves like an imperfect beat detector.
- **How fast each learns** (validation bits, lead II, three seeds; steps to reach 2.00): learned cuts 3,333; even cuts 2,067; beat-detector cuts 2,200; no compression 867; the plain Transformer never. A model that has to find its cuts starts slower than one that is given them and ends in the same place. Per step only; the cost of a step differs and is measured by `speed_test.py`.
- **A task about single beats (`beat_task.py`, MIT-BIH, 100,415 beats, a dataset and device the models never saw; train on 22 records, report on 22 others).** AUROC on the second half, average of three seeds:

  | Cuts | Score from | Ventricular | Supraventricular | Anything not normal |
  |---|---|---|---|---|
  | Learned | the model's surprise, no training on labels | 0.872 | 0.440 | 0.739 |
  | Learned | beat token | 0.746 | 0.370 | 0.614 |
  | Learned | per-sample vector | 0.895 | 0.528 | 0.679 |
  | Even | surprise | 0.868 | 0.428 | 0.736 |
  | Even | beat token | 0.713 | 0.506 | 0.607 |
  | Even | per-sample vector | 0.917 | 0.573 | 0.769 |
  | Beat detector | surprise | 0.882 | 0.448 | 0.753 |
  | Beat detector | beat token | 0.906 | 0.604 | 0.726 |
  | Beat detector | per-sample vector | 0.933 | 0.623 | 0.782 |

  Two things. A model trained only to predict the next sample of PTB-XL recordings is more surprised by ventricular beats in another dataset, strongly enough to score 0.87 with no label ever shown to it. And the learned beat token does not beat the per-sample vector; only the detector's token comes close. Supraventricular beats are near chance for everything, including below 0.5 for surprise: those beats have a normal shape and arrive early, and nothing here measures timing. For the beat-detector rows the cardiologists' own beat positions stood in for the detector, which flatters them. The record split is written from memory of the usual one; the class counts match the published ones closely.
- **Attention pooling over the beat-sized vectors (`beat_attention.py`).** Validation AUROC, learned cuts: average pooling 0.815, 0.820, 0.812; attention pooling 0.799, 0.813, 0.784. Attention overfits within 14 to 18 passes and does not help. The plain-average head was still improving when its 60 passes ran out, so both are under-trained in different ways.
- **Fine-tuning the large twelve-lead model, cuts watched (first pass only so far).** Without the ratio loss the first-stage chunk length goes from 7.3 to 13.6 samples and the second from 74.5 to 62.5 in one pass (validation 0.931). With the ratio loss: 8.7 and 83.8 (0.932). With the cut-deciding layers frozen: 7.2 and 74.2 (0.928). The frozen run still moved by 1% because the table that turns levels into vectors was left training; fixed, and the frozen runs restarted (the lead II frozen-cuts figure above, 0.846, has the same flaw).
- **Still running at 11:10 PM:** 500 samples per second (step 1,800: 1.04 bits per sample, chunks of 16 and 295 samples); time-aware positions (three seeds, step 4,000: 1.971, 1.982, 1.977 validation); twelve leads together (not started); `speed_test.py` when the card is empty.

**The beat task widened to every kind of lead II model (11:30 PM, at the author's request; 27 models, three seeds of each kind).**

| Model | Surprise, no labels: ventricular | Token + classifier: ventricular | Token + classifier: anything not normal | Token read this long after the R peak (median) |
|---|---|---|---|---|
| Plain Transformer | 0.885 | no tokens (per-sample vector at 300 ms: 0.915) | (0.730) | |
| A cut at every sample | 0.884 | 0.979 | 0.881 | 30 ms |
| One stage, even cuts every 16 | 0.870 | 0.893 | 0.812 | 100 ms |
| One stage, learned, target 16 | 0.874 | 0.872 | 0.667 | 40 to 50 ms |
| One stage, even cuts every 32 | 0.877 | 0.806 | 0.700 | 180 ms |
| One stage, learned, target 32 | 0.870 | 0.794 | 0.664 | 50 to 100 ms |
| Two stages, beat-detector cuts | 0.882 | 0.906 | 0.726 | 740 ms |
| Two stages, learned | 0.872 | 0.746 | 0.614 | 310 to 700 ms |
| Two stages, even | 0.868 | 0.713 | 0.607 | 420 ms |

- **Surprise does not depend on chunking.** Every kind of model scores 0.87 to 0.89 on ventricular beats, the plain Transformer included. Around a normal beat the models spend 3.6 to 3.9 bits per sample, around a ventricular beat 5.1 to 5.6. It is a property of predicting the signal.
- **For labelling a beat, finer tokens are better.** The model with no compression, read 30 ms after the R peak, scores 0.979; the score falls as the tokens get coarser. At the same token size learned cuts are not ahead of even cuts on one stage (0.872 against 0.893; 0.794 against 0.806) and a little ahead on two (0.746 against 0.713). So the session's guess that this was "the setting where beat-sized tokens should matter most" was wrong: a beat-sized token is too coarse for a question about one beat's shape.
- The per-sample reference at 300 ms after the R peak, used in the first table, was a poor choice of moment; the vector just after the spike holds far more.

**Time-aware positions (`--timed`), prediction.** Test bits 1.937, 1.953, 1.946 over three seeds, against about 1.957 for the same model with ordinary positions (the seed study's QRS and T-wave groups: 1.957 and 1.956). A small gain, about the size of the spread between seeds. Its probes, the point of the change, are being extracted.

**Frozen cuts, corrected.** With the input table frozen as well, the lead II runs reach 0.852, 0.858 and 0.858 on validation; the unfrozen runs reached 0.858, 0.855 and 0.858. No difference.

**The cuts as a clock for early beats (11:50 PM; the session's recommendation, and it failed).** `beat_task.py clock`. A supraventricular beat looks normal and arrives early, so no vector finds it. The idea: a model that cuts once per beat is also timing the beats, so the gaps between its cuts should show an early beat. Six numbers per beat from the cuts around it, a logistic regression fitted on the first half of the patients, AUROC on the second half:

| Cuts from | Supraventricular | Ventricular | Anything not normal |
|---|---|---|---|
| The cardiologists' beat positions (the most a clock could give) | 0.661 | 0.962 | 0.913 |
| Even cuts (no clock) | 0.500 | 0.500 | 0.500 |
| Learned beat-level cuts, six two-stage models | 0.37 to 0.63 | 0.44 to 0.66 | 0.46 to 0.62 |
| Cuts at the largest jumps, as many as each model made | 0.41 to 0.55 | 0.57 to 0.77 | 0.59 to 0.67 |

On this dataset the learned cuts are not a usable clock: they sit around chance, some below it, and the one-line rule that learns nothing times the beats better. Even perfect timing only reaches 0.66 on supraventricular beats with these six numbers. The models were trained on PTB-XL; on MIT-BIH between 7% and 22% of beats have no beat-level cut after them inside the window. On the author's watch recordings the cuts had looked regular, so this is about how well the cuts carry over to a harder dataset, not a claim about PTB-XL.

**Time-aware positions (`--timed`): the rhythm probe (midnight). The one exploratory change that moved a score.** The innermost layers count position in samples, not in chunks. Lead II, two-stage, learned cuts, three seeds; the comparison rows are last night's models with ordinary positions. Average AUROC on the five rhythm labels, test fold:

| Model | Per-sample vector | Beat-sized vectors |
|---|---|---|
| Learned cuts, ordinary positions | 0.901, 0.904, 0.905 | 0.847, 0.844, 0.847 |
| Learned cuts, time-aware positions | 0.929, 0.926, 0.917 | 0.910, 0.906, 0.859 |
| Even cuts, ordinary positions | 0.931, 0.940, 0.924 | 0.833, 0.880, 0.854 |
| Five plain numbers (no model) | 0.917 | |

Intervals are about 0.014 either side of each number. On rhythm, learned cuts had been behind even cuts by about 0.03 on the per-sample vector. With time-aware positions about two thirds of that gap closes (0.903 to 0.924 on average, against 0.932), and the beat-sized vectors go from 0.846 to 0.892, above the even-cut model's 0.856. The diagnostic classes do not move (per-sample 0.838, 0.835, 0.836; beat-sized 0.795, 0.816, 0.773). Prediction improves slightly (above). This supports the reading that learned cuts lost rhythm because the inner layers could not tell how much time lay between two chunks. Limits: three seeds, one configuration, no fixed-cut model with time-aware positions for comparison (with even cuts the two ways of counting are the same up to a scale), and the change was checked only as far as "it runs, the timed path is taken, the loss falls". The gap signal tried last night, a weaker form of the same idea, had moved rhythm by 0.008.

**Lead II at 500 samples per second (finished 12:45 AM; one run, targets 20 then 20). At this rate the beat-level cuts do not fall on the beat.** `--encoding 500hz`, 5,000 samples a recording, same model. Best step 10,400; 0.972 bits per sample on the test fold (not comparable with 100 per second: neighbouring samples are much closer together). Chunk lengths reached: 16.3 samples and 342 samples (0.68 s). Against the PTB-XL+ marks with the same 50 ms tolerance (`boundary_alignment.py` now scales it: 25 samples):

| | Near an R peak | R peaks reached | Even cuts | Largest-jumps rule |
|---|---|---|---|---|
| Second stage (one cut per 0.73 s) | 10.3% | 9.2% | 12.7%, 14.2% | 92.0% near |
| First stage (one cut per 16 samples) | 23.4% | 99.9% | 12.6%, 100% | 76.0% near |

No kind of mark does better than even spacing at the second stage except the end of the T wave, slightly (17.6% against 11.7%). So the project's main positive finding, that the second stage settles on about one cut per beat at a landmark of the beat, was not reproduced at 500 samples per second in this one run. At 100 per second the R spike is one or two samples wide and a large jump; at 500 it is a smooth curve over many samples, and the first stage's chunks (32 ms) are shorter than the spike. One seed, one pair of targets, a time limit on nothing; the seed study showed how much one run can differ from the next. The audit's guess that the largest-jumps rule would stop working at this rate was also wrong: it still puts 92% of its cuts near an R peak.

**Twelve leads entering together (`--encoding 12together`), prediction.** Even cuts: 1.851 bits per lead and sample (best step 9,000). Learned cuts: 1.84 on validation at step 10,800, still running. The models that read each lead as its own sequence reach 1.72 to 1.75, with several times as many training steps. Adding twelve leads into one vector per time step costs prediction here; probes to follow.

**The last exploratory results (1:40 AM, Nov 28). The B200 stopped itself after these.**

- **What does chunking buy in compute? (`speed_test.py`, each model alone on the B200, 64 recordings of 1,000 samples.)**

  | Model | Seconds per training step | Most memory |
  |---|---|---|
  | Plain Transformer, 11.8 M | 0.032 | 6.6 GB |
  | H-Net layers, a cut at every sample | 0.125 | 7.1 GB |
  | One stage, a cut every 4, 16, 32 samples | 0.125, 0.125, 0.124 | 3.6, 2.8, 2.6 GB |
  | Two stages, even cuts | 0.159 | 2.7 GB |
  | Two stages, learned cuts (untrained) | 0.213 | 4.9 GB |

  At this length chunking buys memory and no time. The step takes the same 0.125 seconds whether the inner layers see 999 positions or 31, so the cost is in the outer layers, which run on every sample whatever the cuts are. The plain Transformer is four times faster than any of them. The session had told the author that compute was "the one clear benefit" of chunking; for recordings of 1,000 samples and a model this small that is true of memory only (2.7 times less at a cut every 32). Longer inputs or a larger inner network would change the balance; not measured.
- **Twelve leads entering together, with and without time-aware positions.** Prediction, bits per lead and sample: even cuts 1.851; learned cuts 1.827; learned with time-aware positions 1.831, 1.851, 1.833. Probes (one vector of 256 numbers for all twelve leads, where the other twelve-lead models have 3,072):

  | Model | Rhythm, per sample | Rhythm, beat-sized | Diagnosis, per sample | Diagnosis, beat-sized |
  |---|---|---|---|---|
  | Even cuts | 0.901 | 0.848 | 0.870 | 0.802 |
  | Learned cuts | 0.873 | 0.792 | 0.850 | 0.740 |
  | Learned, time-aware, seeds 1 to 3 | 0.858, 0.871, 0.874 | 0.771, 0.808, 0.852 | 0.857, 0.858, 0.876 | 0.771, 0.772, 0.828 |

  The gain from time-aware positions seen on lead II does not show on the rhythm labels here (0.868 on average against 0.873 for the one ordinary run). The beat-sized vectors and the diagnostic classes are a little higher on average, inside a spread between seeds of 0.02 to 0.08. Even cuts are ahead of learned cuts on every column. And the whole family is well below the models that read each lead separately (0.91 frozen), which is what one vector for twelve leads costs. So the lead II result for time-aware positions stands on three seeds of one model and was not reproduced on a second model.
- **The cut check on the large twelve-lead model, final.** Test AUROC: 0.929 as before (cuts drift from 7.3 and 74.5 samples to 14.2 and 63.7); 0.928 with the ratio loss (7.9 and 77.5); 0.926 with the cuts frozen (7.3 and 74.5, unchanged). Intervals about 0.007. The fine-tuned score does not depend on the cuts moving, so "a learned-cut model reaches 0.93" holds with the cuts it was trained to make.

**Machine: the B200.** Started about 10:20 PM, stopped itself about 1:45 AM: about 3.4 hours at $8.99, about $31.

**Errors and dead ends this evening.** Twice the session ended its own connection with a process pattern that matched the command carrying it; one queue had to be restarted. The audit runs were first started beside the seed study and 18 of 22 died for lack of memory. The first fine-tuning queue left the H200 idle for half an hour waiting on one model. `beat_attention.py` first failed on the pod for want of scikit-learn. The lead II low-label curve was run where the author's list said twelve leads.

## 2026-11-27, afternoon · A seed study and more data, started at the author's direction

**What the author made of the night's results, on reading them (about noon).**

- It is hard to tell which seed will lead a run to which part of the beat, and it is notable that the model settles on the beat at all, as a tokenizer for text settles on words.
- The second stage pays for its budget of about one cut per beat when the heart is fast or irregular: there are not enough cuts to mark every beat.
- He corrected the session's line that four times the parameters "bought nothing" on twelve leads: the large models did reach lower bits per sample in places. On checking, that is true for the fixed-cut models (by 0.017 and 0.028 bits) and not for learned cuts or the plain model. The line in the entry below is rewritten. His reading: size buys better compression, and that does not carry over to this probe.
- His questions: is there a starting weight that sends a run to one particular landmark; do runs that settle on different landmarks differ in anything else; what does the spread look like over many seeds.
- A further idea of his, for future work only: whether a model like this, with other signals, could detect something like a patent foramen ovale. No dataset here labels it and the session knows of no validated way to see it on an ECG.
- He chose to do one large explain-back at the end, while he writes the report.

**What the session checked before proposing runs.** In the three gap-signal runs, the second-stage cuts were on the R peak early in training (35% to 58% of cuts at step 200 to 400) and two of the three moved to the T wave between steps 1,200 and 4,000. So the landmark is not set at the start, and a short run would report the wrong one. The seed study runs to the end.

**Started at 12:28 PM and 12:32 PM, results below when they finish.** The author allowed six hours on up to three cards; two were started, and the third experiment proposed (two more seeds of the small twelve-lead models) was dropped for lack of a card. He was offered a paid upgrade for pods with several GPUs and did not need it: single-GPU pods sharing the volume do the same.

- **More data, two sizes (issue #19), on an H200.** The two-stage model, learned cuts and fixed cuts, at 12.95 and 50.3 million parameters, trained on PTB-XL's twelve leads plus the 62,920 recordings converted last night: 964,056 training sequences, of which 755,040 are new. Validation and test are PTB-XL's folds 9 and 10, unchanged, so the numbers compare with last night's large two-stage pair (1.724 learned, 1.716 fixed). Same stopping rule; a limit of 5.5 hours per run. `run_leads.sh 1 2 5.5 12leads+more 1 8x10` and the same with scale 2.
- **The seed study, on an H100.** The two-stage model on lead II, to the end, 52 times: every combination of 7 sets of starting weights and 7 batch orders, and three exact repeats of one cell. `--seed` now sets the starting weights and `--order-seed` the batch order. Then the probe and fine-tuning on every run. `run_seeds.sh 8 7 7`; read with `seed_study.py`.
  - What each outcome would mean: if every row of the grid has one landmark, the starting weights decide it; if every column does, the order of the data does; if the exact repeats disagree with each other, neither does and it is the arithmetic of the GPU.
- **Twelve-lead seeds, on a second H100, started at 12:48 PM.** Correction to the paragraph above: the third experiment was not dropped. A third card became available twenty minutes later and it was started there: the small two-stage model on twelve leads, learned and fixed cuts, seeds 1, 2 and 3, and the one-stage pair at target 16 with seed 2. `run_leads.sh 1 2 4.8 12leads <seed> 8x10`.

**The rotated profile: the author's idea, tested with no model (2:45 PM, on the laptop).** His question at about 2 PM: what if the trace were turned a quarter turn, so the steps along the axis are voltages, once per beat, with the beats taken from the two-stage model's cuts. The session's version of it, in `rotated_profile.py`: for every beat, and every voltage step of 1/16 mV from -1.5 to +2.5 mV (64 steps), two numbers. *How long*: the share of the beat spent at that voltage. *When*: where in the beat, from 0 to 1, the signal is at that voltage on average. A recording's vector is the average over its beats, and optionally how much the beats differ (standard deviation over beats). Same classifier, folds and intervals as the probe. Four ways of deciding what a beat is, because that is the part his idea turns on. The model's cuts were saved for folds 9 and 10 only, so the three two-stage lead II models were run once more over all 21,799 recordings (`rotated_profile.py cuts`, seconds on the GPU).

Average AUROC over the five diagnostic classes, test fold, lead II:

| Beats from | How long | How long and when | And how beats differ |
|---|---|---|---|
| No beats: the whole recording as one piece | 0.691 | | |
| Even pieces of 77 samples | 0.691 | 0.691 | 0.739 |
| R peak marks (PTB-XL+) | 0.697 | 0.751 | 0.788 |
| Two-stage model's cuts, seed 1 (cuts on the T wave) | 0.658 | 0.723 | 0.740 |
| Two-stage model's cuts, seed 2 (cuts on the spike) | 0.683 | 0.768 | 0.781 |
| Two-stage model's cuts, seed 3 (cuts on the spike) | 0.672 | 0.741 | 0.771 |

Intervals are 0.013 to 0.015 either side of each number. For reference, from the entry below: the five plain numbers score 0.680, the frozen two-stage models 0.831 to 0.835 per sample and 0.796 to 0.816 on their beat-sized vectors.

- **"How long" alone is worth 0.69 with or without beats.** That is arithmetic, not a finding: the average of the beats' profiles is nearly the whole recording's profile.
- **"When" is where the beats matter.** It adds nothing on even pieces (0.691 to 0.691) and 0.05 to 0.085 when the pieces are beats. A piece has to start at the same point of every beat for "where in the piece" to mean anything.
- **The model's cuts serve as beats about as well as the marks do.** Seed 2: 0.768 and 0.781, against 0.751 and 0.788 for the R peak marks. The seed whose cuts sit on the T wave is lower (0.723, 0.740). One recipe, three seeds; the difference between seeds 2 and 3 (both on the spike) is as large as the difference between seed 3 and the marks, so no ordering among them is claimed.
- **It does not reach the model.** The best row is 0.788; the frozen model is 0.83 on the same lead. The profile holds part of what the model's vectors hold.
- **Rhythm is lost, as expected when time is taken out.** On the five rhythm labels the profiles score 0.62 to 0.74 (best 0.739, seed 2 with the spread), against 0.917 for the five plain numbers and 0.90 to 0.94 for the models.
- Limits: the classifier's regularisation setting came out at the smallest value offered (0.01) in 31 of the 32 fits, the edge of the probe's grid; the grid was not widened after seeing that, so a stronger setting might score slightly higher. Samples before the first cut and after the last are not used. No correction for a drifting baseline. `runs/rotated/score.log`, `score-rhythm.log`; tables in `results/rotated--rotated-scores*.csv`.
- The session had said the profile "should help with what kind of beat this is and hurt rhythm". The second half held. The first is half right: beat-aligned shape carries real signal (0.69 to 0.79), and less of it than the model.


**Fine-tuning the twelve-lead models on the labels (started 2:33 PM; results below when they finish).** The author's stated aim at about 2 PM: to see how accurate a learned-cut model can be made at diagnosis. Until now only lead II models had been fine-tuned. `finetune.py` was changed to take twelve-lead models: every lead goes through the model as its own sequence, as in signal training, and the added layer reads a recording's twelve lead vectors side by side, which is what the frozen probe does, so frozen and fine-tuned are compared like for like. A step is 16 recordings (192 sequences). Everything else is as on lead II: learning rate 1e-4, stop after 4 passes without a better validation AUROC, fold 10 scored once from the best pass.

- The session had first told the author it would train on each lead separately and average the twelve scores. It built the side-by-side version instead and told him in the same turn.
- The changed script was checked on a lead II model against last night's log: validation AUROC 0.8494 and 0.8577 after passes 1 and 2, against 0.8495 and 0.8574.
- Run on the H200 beside the more-data runs. Two costs of that. The more-data runs slowed from about 0.185 to 0.21 to 0.245 seconds per step, and they have a time limit, so they end with fewer steps than they would have. And the card ran out of memory twice for the small learned-cut model (once because the session ran the rotated profile's cut extraction on the same card); the more-data runs were not hit.
- At about 3:10 PM the author extended the machines so that this afternoon's models can be fine-tuned too: the H200 may run until 9:30 PM and the seed-study H100 until 8:45 PM. Each still stops itself when its work is done. `run_finetune_queue.sh` starts each run when its model has finished training and the card has room: last night's small pair at target 32 and large learned model at 16, the small two-stage pair with three seeds, the more-data pair at both sizes, then the small learned model from fresh weights and at target 16.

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

**Step 3 result: a two-stage H-Net on lead II. Its second stage makes one cut per beat.** Six runs: learned cuts at both stages and fixed cuts at both stages (every 8 samples, then every 10 chunks), seeds 1, 2, 3, 1,024 levels, the stopping rule of Nov 26. Test fold. Code: `run_two.sh`, `results_table.py runs/two --all-marks`, `show_levels.py`.

| | Learned cuts | Fixed cuts at both stages |
|---|---|---|
| Parameters | 12.95 million | 12.69 million |
| Chunk length reached, stage 1 (target 8 samples) | 7.4 ± 0.4 | 8.0 |
| Chunk length reached, stage 2 (target 80 samples) | 84.1 (83.4, 82.9, 86.0) | 83.2 |
| Bits per sample, test (side measure) | 1.954 ± 0.003 | 1.940 ± 0.012 |

Both stages hold their targets and nothing diverged.

*Stage 2, against the R peak, one row per seed* (tolerance 50 ms; "jumps" is the rule that cuts at the largest sample-to-sample changes, with as many cuts as that stage made):

| Seed | Near | Near, even | Near, jumps | Reached | Reached, even | Reached, jumps | Where the cuts sit |
|---|---|---|---|---|---|---|---|
| 1 | 4.5% | 13.3% | 96.9% | 3.8% | 13.0% | 68.7% | About 200 ms after the R peak: 63.7% of them within 50 ms of a T-wave onset |
| 2 | 94.0% | 13.9% | 97.5% | 90.6% | 13.7% | 79.2% | 20 ms after the R peak; 89% of beats get exactly one |
| 3 | 94.6% | 13.9% | 97.5% | 79.9% | 13.3% | 74.3% | 10 ms after the R peak; 70% of beats get exactly one |

- **In all three seeds the second stage spends about one cut per beat:** 11.6 to 12.0 cuts per recording against 12.2 R peaks. Two seeds anchor the cut on the spike and one on the start of the T wave. The average over seeds (64.4% near, 58.1% reached) describes none of them, so the seeds are reported one by one.
- **In seeds 2 and 3 the second stage reaches more R peaks than the largest-jumps rule** (90.6% and 79.9% against 79.2% and 74.3%), and has slightly fewer of its cuts near one (94% against 97.5%). The rule puts two cuts on tall beats and none on small ones. This is the first comparison in the project where H-Net is ahead of that rule on anything. Not claimed: that it beats a beat detector. A rule that forbids two cuts close together was not tried.
- **Stage 1 does not pick out waves.** With a cut about every 7 samples, 23% to 36% of its cuts are within 50 ms of an R peak (even cuts 13.5%, jumps rule 57% to 62%). They come in bursts, and P-wave peaks get 10% to 17%, at or below what even cuts give. So the two stages do different things, bursts of fine pieces and beats, but not waves and beats.
- In the picture of one atrial fibrillation recording (25 beats in ten seconds) the second stage falls behind: its budget is about 12 cuts.
- Pictures: `figures/levels-two-c8x10-s1.png`, `-s2.png`, `-s3.png`. Every mark and both stages: `runs/two/marks-stage1.csv`, `marks-stage2.csv`.

*The probe on these six runs* (average AUROC over the five classes, mean ± standard deviation over seeds; then learned minus fixed for seeds 1, 2, 3, each on the same redraws of the test fold):

| Vector | Learned | Fixed | Learned minus fixed, per seed |
|---|---|---|---|
| Per sample | 0.833 ± 0.002 | 0.836 ± 0.004 | -0.010, +0.002, -0.002 |
| Per stage-1 chunk | 0.818 ± 0.005 | 0.821 ± 0.007 | -0.014, +0.005, -0.002 |
| Per stage-2 chunk | 0.805 ± 0.010 | 0.782 ± 0.008 | +0.027, +0.025, +0.017 |

- **With one vector per beat-sized chunk, learned cuts classify better than fixed cuts in every seed,** and each seed's 95% interval is above zero (lowest end +0.006). The lowest learned seed (0.796) is above the highest fixed seed (0.791). This is the first result in the project where learning the cuts helps recognise conditions.
- **It does not make the best classifier.** The vector per sample scores highest (0.83) and there learned and fixed are level, as in step 1.
- Seed 1, whose cuts sit on the T wave, scores 0.804 on this vector, between the two seeds whose cuts sit on the spike (0.816 and 0.796). So the gain does not seem to depend on which part of the beat the cut is anchored to. Three runs; not tested further.
- No margin was fixed before this was read (the author's decision at the start of the night), and this is one comparison of five made on these runs.

**Step 2 result: stage 1 again on 1,024 levels with three seeds. Whether the cuts land on the R peak depends on the seed.** Thirty runs, lead II, test fold, mean ± standard deviation over seeds 1, 2, 3. Code: `run_batch.sh`, `results_table.py runs/batch3`.

| Model | Samples per cut | Near | Near, even | Near, jumps | Reached | Reached, even | Reached, jumps | Bits per sample (side measure) |
|---|---|---|---|---|---|---|---|---|
| H-Net, target 4 | 3.9 ± 0.2 | 22.8 ± 3.3 | 13.3 | 37.7 ± 1.7 | 99.9 ± 0.1 | 100.0 | 100.0 | 1.945 ± 0.002 |
| H-Net, target 8 | 7.7 ± 0.3 | 29.1 ± 9.4 | 13.4 | 61.3 ± 1.8 | 99.4 ± 0.6 | 99.4 | 100.0 | 1.948 ± 0.005 |
| H-Net, target 16 | 15.7 ± 1.3 | 33.6 ± 17.5 | 13.5 | 84.3 ± 2.6 | 81.1 ± 28.1 | 65.8 | 99.7 | 1.951 ± 0.006 |
| H-Net, target 32 | 30.1 ± 2.0 | 45.6 ± 25.4 | 14.0 | 90.4 ± 2.2 | 71.8 ± 33.7 | 36.7 | 95.7 | 1.950 ± 0.007 |
| Fixed, every 4 | 4.0 | 13.4 | 13.4 | 38.3 | 100.0 | 100.0 | 100.0 | 1.924 ± 0.002 |
| Fixed, every 8 | 8.1 | 13.5 | 13.4 | 64.5 | 99.8 | 100.0 | 100.0 | 1.946 ± 0.006 |
| Fixed, every 16 | 16.1 | 13.4 | 13.4 | 91.6 | 68.3 | 68.2 | 99.8 | 1.962 ± 0.008 |
| Fixed, every 32 | 32.2 | 13.0 | 13.4 | 97.4 | 33.1 | 34.1 | 98.6 | 1.971 ± 0.009 |
| Plain, small (5.5 million) | | | | | | | | 1.990 ± 0.004 |
| Plain, H-Net's size (11.8 million) | | | | | | | | 2.007 ± 0.003 |

Near and reached are percentages against the R peak, tolerance 50 ms; "jumps" is the largest-jumps rule with the model's number of cuts.

*The spread at targets 16 and 32 is not noise around one behaviour. It is two behaviours.* One row per seed:

| Model | Seed | Near R peak | Reached R peak | Near T-wave onset | Reached T-wave onset | Reached P-wave peak |
|---|---|---|---|---|---|---|
| Target 32 | 1 | 64.0% | 98.5% | 4.8% | 8.1% | 14.8% |
| Target 32 | 2 | 16.6% | 34.0% | 39.3% | 50.7% | 12.8% |
| Target 32 | 3 | 56.2% | 83.0% | 5.8% | 10.3% | 17.1% |
| Target 16 | 1 | 43.4% | 99.4% | 4.1% | 10.5% | 48.5% |
| Target 16 | 2 | 44.0% | 95.2% | 15.4% | 41.3% | 22.2% |
| Target 16 | 3 | 13.4% | 48.7% | 19.3% | 76.7% | 79.3% |

- **Two seeds in three put their cuts on the spike. The third puts them elsewhere in the beat:** the start of the T wave at target 32, the P wave and T wave at target 16. In that seed the cuts are no nearer an R peak than evenly spaced cuts.
- **Correction to the entry of Nov 26, night.** Its sentence "With a budget of one cut every 31 samples, H-Net puts 72% of its cuts within 50 ms of an R peak and reaches 98% of all R peaks" described one run. On three seeds of the same setup the numbers are 64% and 98.5%, 16.6% and 34.0%, 56.2% and 83.0%. The Nov 26 run was like the better two. "The cuts fall on the heartbeats" should read: in most runs the cuts fall on the R peak; in some they fall on another part of the beat. The same entry's "The fewer cuts the model is allowed, the more of them go to the beats" holds on average (22.8%, 29.1%, 33.6%, 45.6% near) and not in every seed.
- **Against the largest-jumps rule nothing changed:** it puts 84% to 90% of its cuts near an R peak at these budgets and reaches 96% to 100%, more than any one-stage H-Net seed.
- **Prediction, with seeds, is not simply "level".** Fixed cuts get worse as the chunks get longer (1.924, 1.946, 1.962, 1.971) and learned cuts barely do (1.945, 1.948, 1.951, 1.950). Fixed is ahead at 4 by 0.021, the two are level at 8, and learned is ahead at 16 by 0.011 and at 32 by 0.021, about two standard deviations across seeds with three seeds each. This sharpens the Nov 26 sentence "Learned cuts do not predict better than fixed cuts": true at 4 and 8, not at 16 and 32. The best model in the table is still fixed cuts every 4 samples.
- **Chunking against no chunking:** every chunked model is ahead of both plain models by 0.02 to 0.08 bits, as on Nov 26.
- **The check that costs nothing passed.** On 1,024 levels every model is within the seed-to-seed spread of its Nov 26 number on 256 levels (for example target 16: 1.951 ± 0.006 against 1.960; plain at H-Net's size: 2.007 ± 0.003 against 2.001).
- Seconds per step, eight runs sharing an H100: 0.17 to 0.30.

**A second probe, added during the night at the author's word: rhythm statements.** Same vectors, same classifier, same folds; the labels are the rhythm statements of PTB-XL that at least 30 test recordings carry (a rule on counts, fixed before any score was read): sinus rhythm (1,674 in the test fold), atrial fibrillation (152), sinus tachycardia (82), sinus arrhythmia (77), sinus bradycardia (64). 20,492 recordings carry at least one. `probe.py score --labels rhythm`. The session proposed it expecting beat-sized pieces to help with rhythm. The result is the opposite.

| Average AUROC over the five rhythm statements | Learned cuts | Fixed cuts |
|---|---|---|
| Two-stage, per sample (3 seeds) | 0.903 ± 0.002 | 0.932 ± 0.008 |
| Two-stage, per stage-1 chunk | 0.873 ± 0.007 | 0.922 ± 0.014 |
| Two-stage, per stage-2 chunk | 0.846 ± 0.002 | 0.856 ± 0.023 |
| One stage (Nov 26 runs, one seed), per sample, chunk 4, 8, 16, 32 | 0.921, 0.911, 0.902, 0.899 | 0.947, 0.938, 0.929, 0.908 |
| Plain models (Nov 26), per sample | 0.900 and 0.906 | |
| Five plain numbers per recording, no model | 0.917 | |
| Untrained networks | 0.63 to 0.73 | |

- **Fixed cuts are ahead of learned cuts in every pairing but one,** by 0.01 to 0.08, and the intervals on the paired differences exclude zero for the per-sample and stage-1 vectors in all three two-stage seeds. The exception is seed 1 at the second stage (+0.014, interval reaching below zero).
- **Fixed-cut models are also ahead of the plain models** (0.93 to 0.95 against 0.90), and the five plain numbers (0.917) are ahead of every learned-cut model. Heart rate and its variation are two of those five numbers, and rhythm is mostly that.
- The largest gap is on sinus arrhythmia, an irregular beat-to-beat interval: learned 0.73 and fixed 0.82 per sample in the two-stage runs, the plain numbers 0.875.
- **A likely reason, not tested:** rhythm is timing. With fixed cuts every chunk covers the same stretch of time, so the layers that run on chunks can count time. Cuts that follow the beat remove that: a fast heart and a slow one both become "one chunk per beat". This is the question the author left open on Nov 26: how much of the timing of an ECG the architecture captures.

**The author's reading of the rhythm result, and his decisions (about 3:45 AM).**

- His reading: with learned cuts the time dimension is lost, so the pieces say more about what kind of beat each one is, in contrast to the others, than about how the beats are spaced in time. He asked whether the time dimension can be restored, or whether to lean into the pieces as a compressed description of beat types.
- The session's answer, as a hypothesis: the timing is not gone, it has moved. A learned-cut model splits a recording into what each chunk is (its vector) and when the cuts fall (their positions). Every probe so far read only the vectors. Two tests follow from that, cheapest first: give the classifier the chunk lengths next to the vectors (`probe.py`, "with timing" and "timing alone"); and tell the model's inner layers how many samples passed since the previous cut (`train_hnet.py --gaps`, the class `GapSignal`, which leaves the H-Net code unchanged and starts from zero so the model begins as plain H-Net). Neither has a result yet.
- **Goal for the large run: test learned cuts at scale.** The model to grow is the learned-cut one, with its fixed-cut twin. Not the most accurate classifier, which today would be fixed cuts at a short chunk length.
- **Order of work from here: fine-tune on the labels, then LUDB, then the large model.**
- Other inner architectures (a looped Transformer, a mixture of experts, recurrent connections): deferred. The session's reasons: nothing measured so far points at the inner layers as the limit, and each would be a second new thing in a run that gets one attempt.
- **Fine-tuning, as started at 3:48 AM** (`finetune.py`): from each run's best checkpoint, one added layer reads the average of the per-sample vectors and scores the classes; every weight trains; folds 1 to 8 to train, fold 9 to stop, fold 10 once. All 36 lead II runs on 1,024 levels, both label sets, and five networks from fresh weights as the reference.

**The probes on three seeds, with spread and with cut timing (scored about 4:15 AM).** All 36 lead II runs on 1,024 levels; average AUROC, mean over seeds 1, 2, 3. A typical standard deviation across seeds is 0.006 for the diagnostic classes and 0.011 for rhythm. Files: `runs/batch3/probe-scores.csv`, `probe-scores-rhythm.csv`, and the same in `runs/two/`.

| Model | Diagnostic, per sample | Diagnostic, per chunk | Rhythm, per sample | Rhythm, per chunk | Rhythm, cut timing alone |
|---|---|---|---|---|---|
| H-Net, target 4 | 0.838 | 0.828 | 0.922 | 0.928 | 0.739 |
| Fixed, every 4 | 0.841 | 0.834 | 0.936 | 0.941 | 0.500 |
| H-Net, target 8 | 0.838 | 0.824 | 0.922 | 0.920 | 0.735 |
| Fixed, every 8 | 0.840 | 0.825 | 0.939 | 0.941 | 0.500 |
| H-Net, target 16 | 0.837 | 0.803 | 0.911 | 0.875 | 0.734 |
| Fixed, every 16 | 0.837 | 0.810 | 0.935 | 0.936 | 0.500 |
| H-Net, target 32 | 0.838 | 0.788 | 0.916 | 0.831 | 0.714 |
| Fixed, every 32 | 0.836 | 0.784 | 0.912 | 0.874 | 0.500 |
| Two-stage, learned (stage 2 chunks) | 0.833 | 0.805 | 0.903 | 0.846 | 0.702 |
| Two-stage, fixed (stage 2 chunks) | 0.836 | 0.782 | 0.932 | 0.855 | 0.500 |
| Plain, small | 0.836 | | 0.908 | | |
| Plain, H-Net's size | 0.836 | | 0.908 | | |

Five plain numbers per recording: 0.680 (diagnostic), 0.917 (rhythm).

- **Diagnostic classes, one stage: learned and fixed cuts are level, now on three seeds.** Per sample every model is between 0.833 and 0.841, and learned minus fixed is within 0.009 of zero in all twelve pairs. Per chunk the sign changes from seed to seed.
- **Correction to step 1 above.** Its one clear gap, target 16 per chunk at -0.027, did not repeat: on three seeds it is -0.015, -0.014 and +0.007. The caution written next to it stands; the number should not be quoted as a finding.
- **Rhythm, one stage: fixed cuts are ahead in every seed at chunk lengths 4, 8 and 16** (per sample by 0.007 to 0.028) and level at 32 (+0.006, 0.000, +0.004). Per chunk learned cuts are behind in all twelve pairs, by up to 0.081.
- **Keeping the spread of the vectors changes nothing:** the average, the variation and the maximum side by side score within 0.008 of the average alone, in both label sets, sometimes below it.
- **Cut timing at the readout does not restore rhythm.** This was the session's first test of its own hypothesis, that the timing has moved into the positions of the cuts.
  - Five numbers about the cuts alone (how many chunks, their average length, its variation, the shortest, the longest) score 0.70 to 0.74 on rhythm. That is well above guessing, so the cut positions do carry rhythm, and well below the five plain numbers (0.917).
  - In the one two-stage seed whose second stage puts exactly one cut on 89% of beats (seed 2), those five numbers recognise a fast heart at 0.921 and a slow one at 0.936 (the plain numbers: 0.980 and 0.962), and an irregular one poorly (sinus arrhythmia 0.549). So the rate is in the cuts; the regularity, as five summary numbers, is not.
  - Added to the chunk vectors, they raise rhythm by 0.001 to 0.009 and leave learned cuts behind fixed cuts.
  - What this does not test: telling the model itself about the gaps during training (`--gaps`), which is a different thing from telling the classifier afterwards. Not run yet.

**LUDB: the same cuts against marks placed by cardiologists (about 5 AM).** Until now every statement about the cuts used PTB-XL+, whose marks come from a program. LUDB has 200 ten-second recordings from another hospital, with every P wave, QRS complex and T wave marked by hand. The models never saw it. Lead II, brought to 100 samples per second and 1,024 levels. Only the stretch each cardiologist marked is scored (the first and last beat are left unmarked in LUDB), and the comparison cuts are placed in the same stretch. 1,831 QRS peaks. Code: `ludb.py`. Fifteen learned-cut models and one fixed-cut model as a check.

| Model | Seed | Near a QRS peak | Near, even | Near, jumps | Reached | Reached, even | Reached, jumps |
|---|---|---|---|---|---|---|---|
| Two-stage, stage 2 | 1 | 3.6% | 12.6% | 77.7% | 3.8% | 13.9% | 67.8% |
| Two-stage, stage 2 | 2 | 97.9% | 13.9% | 99.3% | 91.8% | 13.2% | 78.8% |
| Two-stage, stage 2 | 3 | 99.4% | 13.9% | 99.5% | 85.2% | 13.4% | 77.2% |
| One stage, target 32 | 1 | 81.7% | 13.8% | 96.1% | 98.6% | 29.0% | 98.1% |
| One stage, target 32 | 2 | 11.2% | 13.8% | 93.1% | 16.3% | 23.6% | 78.3% |
| One stage, target 32 | 3 | 60.9% | 14.1% | 89.4% | 78.8% | 29.2% | 90.1% |
| One stage, target 16 | 1 | 46.6% | 13.4% | 87.8% | 99.1% | 56.9% | 99.9% |
| One stage, target 16 | 2 | 50.7% | 13.5% | 86.3% | 97.7% | 65.3% | 100.0% |
| One stage, target 16 | 3 | 15.7% | 13.6% | 92.9% | 48.7% | 63.4% | 100.0% |
| Fixed, every 32 (check) | 1 | 13.5% | 13.5% | 97.6% | 34.4% | 34.3% | 99.2% |

- **The picture from PTB-XL+ holds on hand-made marks and on recordings from elsewhere.** Seed by seed the pattern is the same: the seeds that cut on the spike in PTB-XL do so here, and the seeds that cut elsewhere (seed 2 at target 32, seed 3 at target 16, seed 1 of the two-stage model) do so here too. So "the marks come from software" does not explain any of it.
- **The two-stage seeds that anchor on the spike are sharper here than on PTB-XL:** 97.9% and 99.4% of their second-stage cuts lie within 50 ms of a marked QRS peak, and they reach 91.8% and 85.2% of the peaks. The largest-jumps rule with the same number of cuts reaches 78.8% and 77.2%.
- Two-stage seed 1 puts its second-stage cuts on the T wave here as well: 50.4% within 50 ms of a marked T-wave peak and 55.0% of T-wave peaks reached (evenly spaced: 11.2% and 14.0%).
- The fixed-cut model scores what evenly spaced cuts score, as it must.
- Bits per sample on LUDB, a dataset the models were not trained on: 1.74 to 1.79 for all sixteen. Not comparable with the PTB-XL test fold number; it shows only that the models carry over.
- Limits: 200 recordings; lead II; LUDB was recorded at 500 samples per second and brought down to 100 with a standard resampling filter, which may not be what PTB-XL's authors used.

**Fine-tuning on the labels (finished about 6 AM).** The frozen probe asks what is already in a model's vectors. Here every weight keeps training, now on the labels, from each run's best checkpoint: one added layer reads the average of the per-sample vectors. Folds 1 to 8 to train, fold 9 to choose the pass, fold 10 once. All 36 lead II runs on 1,024 levels, three seeds; five networks trained on the labels from fresh weights as the reference (one seed each). Average AUROC on the test fold, mean ± standard deviation over seeds. Code: `finetune.py`. Files: `runs/finetune/finetune-summary-diagnostic.csv`, `-rhythm.csv`.

| Model | Diagnostic, learned | Diagnostic, fixed | Rhythm, learned | Rhythm, fixed |
|---|---|---|---|---|
| One stage, chunk 4 | 0.849 ± 0.001 | 0.855 ± 0.003 | 0.944 ± 0.002 | 0.960 ± 0.003 |
| One stage, chunk 8 | 0.850 ± 0.003 | 0.853 ± 0.003 | 0.937 ± 0.007 | 0.961 ± 0.003 |
| One stage, chunk 16 | 0.850 ± 0.003 | 0.850 ± 0.001 | 0.936 ± 0.004 | 0.956 ± 0.004 |
| One stage, chunk 32 | 0.851 ± 0.001 | 0.848 ± 0.001 | 0.933 ± 0.005 | 0.931 ± 0.008 |
| Two stages, 8 then 10 | 0.848 ± 0.004 | 0.852 ± 0.002 | 0.928 ± 0.013 | 0.941 ± 0.011 |
| Plain, small and H-Net's size | 0.844 ± 0.002 and 0.844 ± 0.002 | | 0.932 ± 0.003 and 0.929 ± 0.006 | |

From fresh weights, never trained on the signal (one seed): diagnostic 0.764 (plain), 0.783 (fixed, 16), 0.799 (learned, 16), 0.790 (two-stage fixed), 0.794 (two-stage learned); rhythm 0.698, 0.822, 0.814, 0.837, 0.835.

- **Training on the signal first is worth 0.05 to 0.08 AUROC on the diagnostic classes and 0.10 to 0.23 on rhythm** against the same network trained on the labels alone. This is the clearest gain in the project, and every kind of model gets it.
- **Fine-tuning adds about 0.012 over the frozen probe on the diagnostic classes** (0.838 to 0.850) and about 0.02 on rhythm. The best pass is the second or third; after that the models overfit the 17,084 labelled recordings.
- **Diagnostic classes: learned and fixed cuts are within 0.006 of each other everywhere.** The small differences have a pattern that repeats in all three seeds: fixed ahead at chunk 4 (0.855 against 0.849), learned ahead at chunk 32 (0.851 against 0.848). It is the same crossover as in prediction of the signal: fixed cuts lose ground as chunks get longer and learned cuts do not. The size of it, a few thousandths, is too small to matter for a classifier.
- **Chunked models are ahead of plain models in every seed** (0.848 to 0.855 against 0.844).
- **Rhythm: fixed cuts stay ahead even when the whole model can adapt,** by 0.016 at chunk 4, 0.024 at 8 and 0.020 at 16; level at 32; and by 0.013 for two stages, where the seed spread is as large as the gap. Learned-cut models end level with the plain models (0.93 to 0.94). So the timing lost with learned cuts is not something a classifier can simply be trained to find again in the model as it is.
- From fresh weights the order is different: learned cuts are level with or ahead of fixed cuts (0.799 against 0.783 on diagnosis). One seed each; not a finding.
- Limits: one head (the average over samples); one learning rate, not tuned; lead II.

**The gap signal: telling the model how much time passed between cuts (finished about 7:40 AM).** Two-stage model on lead II, targets 8 then 10, seeds 1, 2, 3, with `--gaps`: every chunk's vector gets a learned addition for "this many samples since the previous cut". Compared with the same model without it (step 3 above) and with fixed cuts.

| Measure (mean ± standard deviation over three seeds) | Learned cuts with the gap signal | Learned cuts without | Fixed cuts |
|---|---|---|---|
| Bits per sample, test (side measure) | 1.954 ± 0.005 | 1.954 ± 0.003 | 1.940 ± 0.012 |
| Probe, rhythm, per sample | 0.911 ± 0.001 | 0.903 ± 0.002 | 0.932 ± 0.008 |
| Probe, rhythm, per stage-1 chunk | 0.887 ± 0.016 | 0.873 ± 0.007 | 0.922 ± 0.014 |
| Probe, rhythm, per stage-2 chunk | 0.853 ± 0.017 | 0.846 ± 0.002 | 0.856 ± 0.023 |
| Probe, diagnostic, per sample | 0.832 ± 0.002 | 0.833 ± 0.002 | 0.836 ± 0.004 |
| Probe, diagnostic, per stage-2 chunk | 0.802 ± 0.012 | 0.805 ± 0.010 | 0.782 ± 0.008 |
| Fine-tuned, rhythm | 0.930 ± 0.006 | 0.928 ± 0.013 | 0.941 ± 0.011 |
| Fine-tuned, diagnostic | 0.850 ± 0.003 | 0.848 ± 0.004 | 0.852 ± 0.002 |

- **The gap signal recovers a little rhythm and not the gap to fixed cuts.** In the frozen probe rhythm rises by 0.008 per sample and 0.014 per stage-1 chunk; fixed cuts are still 0.02 to 0.04 ahead. After fine-tuning the three are within their seed spreads of each other.
- It changes nothing for prediction or for the diagnostic classes.
- **Where the second stage cuts moved again:** with the gap signal, seeds 1 and 2 put their second-stage cuts at the start of the T wave (58.5% and 49.6% of cuts within 50 ms of one) and seed 3 splits between the R peak (38.5%) and the T wave. Without it, two seeds of three were on the R peak. Three runs each; this may be seed-to-seed variation and not an effect of the signal.
- So the author's question, whether the time dimension can be restored, has this answer so far: not by telling the classifier where the cuts are, and only slightly by telling the inner layers how long each chunk lasted. Not tried: a signal for absolute time instead of the gap; rotary positions counted in samples instead of chunks.

**Step 4 result: all twelve leads, pooled, two sizes of model (finished 8:55 AM).** Each lead of each recording is its own sequence: 209,016 for training, 26,196 for validation, 26,376 for testing. One seed per model. Every run stopped by the stopping rule (6 measurements, 6,000 steps, without a better validation loss), none by the time limit. Bits per sample here are on the twelve-lead test fold and do not compare with the lead II numbers above. Code: `run_leads.sh`, `results_table.py runs/leads --encoding 12leads`.

| Model | Parameters | Best step | Bits per sample, test | Samples per cut | Near R peak | Near, jumps | Reached | Reached, even | Reached, jumps |
|---|---|---|---|---|---|---|---|---|---|
| Small, learned, target 16 | 11.9 M | 53,000 | 1.731 | 13.1 | 80.1% | 87.7% | 99.9% | 79.8% | 99.9% |
| Small, fixed, every 16 | 11.8 M | 44,000 | 1.743 | 16.1 | 13.4% | 93.3% | 68.2% | 68.2% | 99.8% |
| Small, learned, target 32 | 11.9 M | 64,000 | 1.736 | 28.8 | 41.0% | 92.4% | 72.4% | 38.7% | 99.2% |
| Small, fixed, every 32 | 11.8 M | 52,000 | 1.755 | 32.2 | 13.0% | 97.3% | 33.1% | 34.1% | 98.7% |
| Small, plain | 11.8 M | 82,000 | 1.717 | | | | | | |
| Large, learned, target 16 | 46.2 M | 51,000 | 1.735 | 17.4 | 38.4% | 87.8% | 95.8% | 60.3% | 99.7% |
| Large, fixed, every 16 | 45.7 M | 52,000 | 1.726 | 16.1 | 13.4% | 93.3% | 68.2% | 68.2% | 99.8% |
| Large, learned, target 32 | 46.2 M | 46,000 | 1.737 | 31.8 | 45.3% | 93.9% | 74.9% | 35.3% | 97.0% |
| Large, fixed, every 32 | 45.7 M | 82,000 | 1.727 | 32.2 | 13.0% | 97.3% | 33.1% | 34.1% | 98.7% |
| Large, plain | 44.9 M | 29,000 | 1.725 | | | | | | |
| Large, two stages, learned (stage 1) | 50.3 M | 49,000 | 1.724 | 7.3 | 40.1% | 63.5% | 99.7% | 98.7% | 100.0% |
| Large, two stages, fixed | 49.3 M | 69,000 | 1.716 | 8.1 | 13.5% | 69.1% | 99.8% | 100.0% | 100.0% |

Marks are each lead's own, from PTB-XL+. The largest-jumps rule and the even cuts use the model's number of cuts.

- **Four times the parameters helped the fixed-cut models and nothing else.** With fixed cuts the large model is ahead of the small one by 0.017 bits at 16 and by 0.028 at 32. With learned cuts the two sizes are level (1.731 and 1.735 at 16; 1.736 and 1.737 at 32), and the plain model is slightly worse when large (1.725 against 1.717). The best of each size tie: the small plain model (1.717) and the large two-stage model with fixed cuts (1.716). All twelve are between 1.716 and 1.755 bits. One seed each, with a seed-to-seed spread of 0.003 to 0.009 on lead II, so only the two fixed-cut gaps stand clear of that. (An earlier wording of this line, "bought nothing", was too strong; the author pointed it out on reading the table.) Better prediction did not carry over to the probe: the large fixed-cut models score the same on diagnosis as the small ones.
- **Learned against fixed on twelve leads has no consistent sign.** Small models: learned ahead at 16 (by 0.012) and at 32 (by 0.019). Large models: fixed ahead at 16 (by 0.009), at 32 (by 0.010) and for two stages (by 0.008). One seed.
- **Unlike on lead II, chunking does not beat the plain model here:** the small plain model is ahead of every small chunked model. It also trained longest (82,000 steps).
- **The cuts fall on the R peak on every lead, including the chest leads.** The small model with target 16 puts 80.1% of its cuts within 50 ms of an R peak and reaches 99.9% of them; by lead that is 71% to 86% near and 100% reached on all twelve. It does so with a cut every 13.1 samples, more often than its target. The largest-jumps rule with the same budget: 87.7% and 99.9%.
- The large model with target 32 does it better on the chest leads (V2 to V6: 53% to 63% near, 89% to 95% reached) than on the limb leads (27% to 43%, 51% to 75%).
- **The large two-stage model again spends about one second-stage cut per beat (one every 79.6 samples), this time anchored on the P wave:** 46.5% of second-stage cuts within 50 ms of a P-wave peak and 44.6% of P-wave peaks reached (evenly spaced: 13.4% and 13.8%); R peak 17.6% and 13.1%. With the lead II runs that makes three landmarks seen across seeds: the R peak, the start of the T wave, and the P wave.
- **The probe on twelve leads** (frozen models; a recording's vector is its twelve lead vectors side by side, so 3,072 numbers for the small models and 6,144 for the large; same classifier, folds and labels as before; one seed per model):

  | Model | Diagnostic, per sample | Diagnostic, per chunk | Rhythm, per sample | Rhythm, per chunk |
  |---|---|---|---|---|
  | Small, learned 16 / fixed 16 | 0.910 / 0.914 | 0.906 / 0.901 | 0.959 / 0.959 | 0.961 / 0.966 |
  | Small, learned 32 / fixed 32 | 0.911 / 0.908 | 0.911 / 0.894 | 0.958 / 0.959 | 0.960 / 0.966 |
  | Large, learned 16 / fixed 16 | 0.911 / 0.911 | 0.886 / 0.891 | 0.961 / 0.958 | 0.966 / 0.967 |
  | Large, learned 32 / fixed 32 | 0.911 / 0.914 | 0.893 / 0.800 | 0.953 / 0.958 | 0.888 / 0.795 |
  | Large, two stages, learned / fixed (chunks of stage 2) | 0.907 / 0.910 | 0.854 / 0.812 | 0.953 / 0.958 | 0.940 / 0.844 |
  | Plain, small / large | 0.915 / 0.911 | | 0.952 / 0.953 | |

  - **With twelve leads a frozen model reaches 0.91 on the diagnostic classes,** against 0.84 on lead II. The benchmark paper's best single model, trained on the labels with twelve leads, reports 0.930. Still not a like-for-like comparison (their model is trained end to end; this is a linear classifier on a frozen model), but the gap is now 0.02, not 0.09.
  - **Per sample, learned and fixed cuts are level on both label sets** (within 0.005 everywhere). The rhythm gap seen on lead II (fixed ahead by about 0.02) is not there on twelve leads. One seed; and the vectors are twelve times wider here, which gives the classifier more to work with.
  - **At the beat-sized level learned cuts are ahead again, by more:** stage-2 chunks of the two-stage model score 0.854 against 0.812 on diagnosis and 0.940 against 0.844 on rhythm. Same direction as the three lead II seeds (+0.02 on diagnosis); one seed here.
  - The large fixed-cut model at 32 has an odd weak chunk vector (0.800 and 0.795). Not looked into.
- Limits: one seed per model. The pooled model does not know which lead it is reading. Seconds per step are not reported for this batch: the logged values are from the last stretch, when few runs were left on the card.

**More recordings, prepared and not yet used (issue #19).** Five sources of the PhysioNet Challenge 2021 collection (Creative Commons Attribution 4.0) were downloaded straight onto the H200 and converted with `more_data.py` to the project's form: twelve leads, 100 samples per second, the first 10 seconds, 1,024 levels. 62,920 recordings kept of 63,837 found: Ningbo 32,165, Chapman-Shaoxing 10,246, Georgia 10,238, CPSC 2018 6,842, CPSC 2018 extra 3,429. Skipped: 739 whose signal file had not arrived, and 178 with missing values, shorter than 10 seconds or unreadable. The collection lists about 65,800 recordings for these sources, so about 2,000 were not fetched at all. The spread of the signal is 0.20 to 0.27 mV per source (PTB-XL lead II: 0.165), and 0.1% to 1.6% of recordings touch the ends of the scale. The file is on the volume (`data/encoded/more12_100hz_1024.npz`, 438 MB). The collection's own copy of PTB-XL was left out, because it contains this project's test recordings. No model has been trained on it; a loader that adds it to training is not written.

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
