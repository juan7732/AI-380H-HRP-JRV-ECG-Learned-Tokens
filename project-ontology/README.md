# Project ontology

The project's vocabulary as a small graph. Each concept has one page. The folder a page sits in tells you what it belongs to, and the "Related" links tell you what else it touches. The aim is that everyone on the project, and later the report, uses each word the same way and can trace it to a source.

The plain-English story is in [`EXPLAINER.md`](../EXPLAINER.md).

## How to read the folders

A folder is a concept. Its `README.md` is that concept's page. Anything inside is narrower: a kind of it, a part of it, or a specific instance.

| Folder | The question it answers |
|---|---|
| [`ecg/`](ecg/README.md) | What is the signal, and what is in it? |
| [`dataset/`](dataset/README.md) | Which recordings are used, and what comes with them? |
| [`tokenization/`](tokenization/README.md) | How is a signal cut into pieces a model can read? |
| [`architecture/`](architecture/README.md) | Which models are compared? |
| [`experiment/`](experiment/README.md) | What is measured, and how? |
| [`source/`](source/references.md) | Where does each fact come from? |

## The tree

```
project-ontology/
├── ecg/                        the heart's electrical signal
│   ├── heartbeat.md            part: one beat and its landmarks
│   └── diagnostic-label.md     what cardiologists wrote about each recording
├── dataset/                    the recordings
│   ├── ptb-xl.md               instance: the dataset used
│   └── ptb-xl-plus.md          instance: its companion with beat positions
├── tokenization/               cutting a sequence into pieces
│   ├── fixed-window.md         kind: equal cuts chosen in advance
│   └── learned-chunking.md     kind: cuts chosen by the model
├── architecture/               the models
│   ├── h-net.md                instance: the model with learned chunking
│   └── isotropic-baseline.md   instance: the plain model it is compared with
├── experiment/                 what is measured
│   ├── boundary-alignment.md   do the cuts match heartbeats?
│   ├── signal-modelling.md     how well is the signal predicted?
│   └── diagnosis-probe.md      how well are conditions recognised?
└── source/
    └── references.md           every paper and page, with how far it has been checked
```

## How sources are marked

- **[read]** The source itself was opened and read for this project.
- **[checked]** Title, authors and venue were confirmed against arXiv, Crossref or the source's own page. The content has not been read in full.
- **[lead]** Known only through a summary, a search result, or general knowledge. Do not cite until someone reads the source.

Many statements on these pages are marked as general knowledge or as proposals. They are there to be corrected as the papers are read and as decisions are made. Before a source goes into the report it should be at **[read]**, by the author.

## Adding or changing a page

Keep the same headings: In one sentence, What it means, In this project, Not to be confused with, Related, References. Add links in both directions. If the project changes how it uses a word, change the page and note it in [`LAB-LOG.md`](../LAB-LOG.md).

These pages were drafted by an AI assistant at the author's request (see [`ai-usage.md`](../ai-usage.md)). They are a shared reference, not report text.
