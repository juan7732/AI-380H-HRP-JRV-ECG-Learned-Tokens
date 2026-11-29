# Results

Small summary tables, copied from the git-ignored `runs/` folder by `collect_results.sh` so that the figures in
`ecg_learned_tokens.ipynb` (section 3) can be redrawn from the repository alone. The models, their cuts and the
probe vectors themselves are not here: they are several gigabytes.

File names are `<batch>--<table>.csv`.

| Batch | What it is |
|---|---|
| `batch2` | Nov 26: lead II, 256 levels, one run per model. Also the untrained networks and the five plain numbers of the probe |
| `batch3` | Nov 27: lead II, 1,024 levels, three seeds per model |
| `two` | Nov 27: the two-stage model on lead II, learned and fixed cuts, three seeds |
| `gaps` | Nov 27: the two-stage model with the gap signal, three seeds |
| `leads` | Nov 27: all twelve leads pooled, two sizes of model, one seed |
| `finetune` | Nov 27: every lead II model fine-tuned on the labels |
| `ludb` | Nov 27: cuts against marks placed by cardiologists |
| `leads-finetune` | Nov 27: the twelve-lead models fine-tuned on the labels (three seeds of the small two-stage pair, the more-data models, one from fresh weights) |
| `grid` | Nov 27: the seed study, 52 runs of the two-stage lead II model |
| `more`, `leads-seeds` | Nov 27: twelve-lead models with more data, and seeds of the small ones |
| `audit` | Nov 27, evening: controls from the author's audit (a cut at every sample, beat-detector cuts, fine-tuning variants, fewer labels) |
| `rotated`, `beats`, `timed`, `together`, `explore` | Nov 27, night: exploratory, one attempt each (the rotated profile, single beats in MIT-BIH, time-aware positions, twelve leads together, the speed test) |

The twelve-lead probe tables (`leads--probe-scores*.csv`) were remade on Nov 28 with a wider list of regularisation settings; the earlier ones are kept as `leads--probe-scores-grid-from-0.01.csv` and `leads--probe-scores-rhythm-grid-from-0.01.csv`. The lead II probe tables use the earlier list.

| Table | Made by | One row per |
|---|---|---|
| `results-by-run.csv` | `results_table.py` | run: parameters, best step, bits per sample, boundary alignment, probe scores |
| `probe-scores.csv`, `probe-scores-rhythm.csv` | `probe.py score` | model and kind of vector: AUROC per class, their average and its interval |
| `probe-pairs.csv`, `probe-pairs-rhythm.csv` | `probe.py score` | pair of learned and fixed cuts: the difference and its interval |
| `finetune-scores-*.csv` | `finetune.py score` | fine-tuned run |
| `boundary-alignment-stage2-all-marks.csv` | `boundary_alignment.py --stage 2 --all-marks` | run and kind of mark, second stage |
| `ludb-alignment.csv` | `ludb.py score` | run, stage and kind of mark |
| `rotated-scores.csv`, `rotated-scores-rhythm.csv` | `rotated_profile.py score` | way of finding the beats and kind of profile |

`LAB-LOG.md` records which command produced each batch and what the numbers mean.
