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

Code so far:

- `download_data.sh`: fetches the public datasets into `data/`.
- `ecg_data.py`: turns lead II of every recording into bytes, and reads the heartbeat positions.
- `baseline.py`: the plain model with no chunking, trained to predict the next sample.
- `hnet_forward.py`, `setup_cloud.sh`, `SETUP-CLOUD.md`: the H-Net code running on a rented GPU.
- `train_hnet.py`: trains H-Net on the encoded ECG and saves where it cuts.
- `ecg_learned_tokens.ipynb`: the main notebook. Section 1 looks at the data and why the encoding was chosen; section 2 shows what the baseline predicts and what the loss number means.
- `show_cuts.py`: draws where an H-Net cut a few recordings, next to the heartbeats.
- `docs/ecg-leads.html`: a page on where the ECG electrodes go, what each of the twelve leads looks at, and where the waves come from.
- `docs/hnet-shape.html`: a page that draws the plain baseline and H-Net to scale, with the cuts the trained models made.
- `figures/`: check figures made by the scripts above.

To rebuild the data: `./download_data.sh ptb-xl ptb-xl-plus && uv run python ecg_data.py --figures`.

Status: Nov 26, 2026. The data is encoded, the plain baseline trains, and the H-Net code runs a forward and backward pass on a rented GPU. H-Net has not been trained yet.
