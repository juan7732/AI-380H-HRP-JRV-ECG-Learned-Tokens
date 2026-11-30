# ECG Learned Tokens

High-risk Project for AI 380H, AI in Healthcare (UT Austin, Fall 2026). Author: Juan Ruiz Valencia.

Models that read sequences usually need a hand-made tokenizer that cuts the input into pieces. A recent architecture, H-Net, learns where to cut as part of training. It has been tried on text, code and DNA. This project takes it to the raw electrical signal of the heart and asks two questions: does the model discover heartbeats on its own, and does that help it recognise heart conditions?

- `EXPLAINER.md`: the project in plain English. Start here.
- `docs/project-plan.html`: the project plan as one self-contained page: question, workflow figure, stages and outcomes, schedule.
- `project-ontology/`: one page per term the project uses, arranged as a folder tree, with sources.
- `resources/relevant-research/`: the papers the project builds on.
- `resources/data-papers/`: the papers that describe the dataset.
- `LAB-LOG.md`: dated record of what was tried, what failed and what changed, including how the project got here.
- `ai-usage.md`: what AI tools were used for, with model and version.

Where the code is:

- `src/`: every Python file. They import each other by name, so they sit together in one folder. Run them from the repository root, for example `uv run python src/probe.py score runs/two/probe/*.npz`.
- `cloud/`: what ran on the rented GPU: the setup and the lists of runs. On the rented machine these files and the files of `src/` sat together in one folder.
- `download_data.sh`, `collect_results.sh`: run on the laptop, from the repository root.
- `ecg_learned_tokens.ipynb`, `docs/`, `results/`, `figures/`: the notebook, the explainer pages, the result tables and the figures.

Data and models (`src/`, and `download_data.sh` in the root):

- `download_data.sh`: fetches the public datasets into `data/`.
- `ecg_data.py`: turns lead II of every recording into levels (1,024 of them since Nov 27; 256 before), and reads the heartbeat positions.
- `baseline.py`: the plain model with no chunking, trained to predict the next sample.
- `train_hnet.py`: trains H-Net on the encoded ECG and saves where it cuts. One or two stages of cuts, learned or fixed.
- `more_data.py`: brings five sources of the PhysioNet Challenge 2021 collection into the project's form, for training on more data.

Measures (`src/`):

- `boundary_alignment.py`: measures how often the cuts fall near a heartbeat, against cuts that ignore the signal and against a rule that cuts at the largest jumps.
- `probe.py`: the diagnosis probe. Turns each recording into one vector with a frozen model, then fits a small classifier on the five diagnostic classes.
- `finetune.py`: keeps training a model on the labels, a stronger test than the frozen probe. Works on one-lead and twelve-lead models.
- `results_table.py`: one table for all models of a batch, averaged over seeds.
- `ludb.py`: checks the cuts against marks placed by cardiologists, on the LUDB dataset.
- `rotated_profile.py`: a probe with no model in it. Each beat is described by how long, and when, the signal sits at each voltage; the beats come from marks, from even pieces or from a model's cuts.
- `seed_study.py`: many runs of one model that differ only in their seeds, and where each one's cuts settle.

Drawing (`src/`):

- `show_cuts.py`: draws where an H-Net cut a few recordings, next to the heartbeats.
- `show_levels.py`: draws both levels of cuts of a two-stage model on three recordings.

Exploratory, one attempt each (`src/`; Nov 27, night):

- `untrained_cuts.py` (where an untrained model would cut), `beat_attention.py` (attention pooling over beat-sized vectors), `beat_task.py` (single beats in MIT-BIH: surprise, beat tokens, the cuts as a clock), `speed_test.py` (time and memory per step), and in `train_hnet.py` the options `--cuts marks`, `--timed`, `--encoding 12together` and `--encoding 500hz`.
- `apple_watch.py`: runs the models on the author's own watch recordings. Its data lives only in `data/apple-watch/`, which is git-ignored and never trained on.

The rented GPU (`cloud/`):

- `SETUP-CLOUD.md`, `setup_cloud.sh`, and `hnet_forward.py` in `src/`: the H-Net code running on a rented GPU.
- `run_batch.sh`: the list of training runs for a batch, several seeds each, a few at a time on one rented GPU.
- `run_two.sh`, `run_leads.sh`: the lists of runs for the two-stage model and for all twelve leads.
- `run_seeds.sh`: the runs behind `seed_study.py`.
- `run_finetune_queue.sh`: fine-tunes the twelve-lead models one after another as the card has room.
- `run_audit_lead2.sh`: the controls from the author's audit of Nov 27 (fine-tuning with the ratio loss and with frozen cuts, the low-label curve, a cut at every sample).
- `run_explore.sh`: starts the exploratory runs.

Notebook, pages, results:

- `ecg_learned_tokens.ipynb`: the main notebook. Section 1 looks at the data and why the encoding was chosen; section 2 shows what the baseline predicts and what the loss number means. Section 3 draws the results figures from the tables in `results/`.
- `docs/ecg-leads.html`: a page on where the ECG electrodes go, what each of the twelve leads looks at, and where the waves come from.
- `docs/hnet-shape.html`: a page that draws the plain baseline and H-Net to scale, with the cuts the trained models made.
- `docs/probe.html`: a page that follows one real recording through the diagnosis probe: the model's summary, the classifier's scores, what AUROC measures, and what the score is compared with.
- `docs/cuts.html`: a page that shows the cuts trained models made on real recordings, by model and seed, counted against the beat marks and against two simpler ways of cutting.
- `docs/stages.html`: a page on the two-stage model: chunks of chunks on a real recording, the ratio loss, and the padding fault found in the released code.
- `results/`: the small summary tables the notebook's figures are drawn from; `collect_results.sh` copies them out of the training runs.
- `figures/`: check figures made by the scripts above.

To rebuild the data: `./download_data.sh ptb-xl ptb-xl-plus && uv run python src/ecg_data.py --figures`.

Status: Nov 27, 2026. H-Net trains on lead II. Its cuts fall near heartbeats, though no nearer than a rule that cuts at the largest jumps. Learned cuts do not predict the signal better than fixed cuts, and in a first diagnosis probe they do not recognise conditions better either. The numbers and their limits are in `LAB-LOG.md`.
