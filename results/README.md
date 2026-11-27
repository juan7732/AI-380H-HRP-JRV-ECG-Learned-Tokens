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
