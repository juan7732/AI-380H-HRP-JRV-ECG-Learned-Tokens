# ECG Learned Tokens, explained simply

This page explains the project for someone who has not worked with heart recordings or with sequence models. It was written on Nov 25, 2026, before any code existed, so it describes the plan and the open questions, not results.

## The one-paragraph version

A computer model cannot read a long signal all at once. It first has to be cut into pieces, called tokens. Until now people have decided how to cut: every so many samples, or by a fixed recipe. A new kind of model learns where to cut while it learns everything else. We give such a model the raw electrical signal of the heart and see what it does. If it starts cutting the signal at heartbeats without ever being told what a heartbeat is, that is interesting. If its own pieces also make it better at recognising heart conditions, that is useful. If neither happens, we will have shown where the idea breaks on a kind of data it was never tried on.

## What an ECG is

An electrocardiogram (ECG) records the heart's electrical activity through electrodes on the skin. A standard recording has 12 views of the heart, called leads, taken at the same time. Each lead is a line that wiggles up and down: a list of numbers, hundreds per second.

A healthy heartbeat leaves a recognisable shape in that line: a small bump, a sharp tall spike, and a wider bump. The spike is the easiest part to see, and the gap between spikes is one heartbeat. Doctors read rhythm problems, heart attacks and many other conditions from changes in these shapes and their timing.

Full definitions: `project-ontology/ecg/`.

## What a token is, and why the cutting matters

Sequence models work on a list of pieces. For text the pieces are usually word fragments chosen by a fixed recipe before training starts. For signals such as an ECG the usual choice is cruder: cut the signal into equal windows, say every tenth of a second, whether or not a heartbeat happens to straddle the cut.

How the input is cut decides what the model can easily see. Cut in the middle of every heartbeat and the model has to reassemble each beat from fragments.

Full definitions: `project-ontology/tokenization/`.

## The new idea: let the model choose the cuts

H-Net is an architecture published in 2025. It reads the raw input one small unit at a time. A part of the network, trained together with the rest, decides at each position whether a piece ends there. The pieces are then processed by the main part of the network and expanded back to full detail at the end. Nothing tells it where pieces should end. It finds cuts that help it predict what comes next.

Its authors tested it on English, Chinese, computer code and DNA. We found no one who has tried it on heart signals or any other signal from the body.

Full definitions: `project-ontology/architecture/`.

## What this project does

1. Take a large public set of real ECG recordings, PTB-XL: 21,799 recordings from 18,869 patients, each 10 seconds long, each labelled by cardiologists.
2. Turn each recording into a plain sequence of small numbers, the way text becomes a sequence of bytes.
3. Train three kinds of model to predict the next value of the signal: a plain model with no cutting, a model with fixed equal cuts, and H-Net with learned cuts.
4. Look at where the learned cuts fall, and compare them with where the heartbeats are.
5. Use each trained model to recognise heart conditions, and compare.

## What we will measure

- **Do the learned cuts line up with heartbeats?** We know where the beats are, so this can be counted and also shown in pictures.
- **How well does each model predict the signal?** A model that predicts better has understood more of its structure.
- **How well does each model recognise conditions?** Using the cardiologists' labels and a standard score.
- **What does it cost?** Training time and compute for each.

## What each outcome would mean

| Outcome | What it means |
|---|---|
| Cuts fall on heartbeats, and diagnosis improves | The model found the natural unit of the data by itself, and that unit is useful. The strongest result. |
| Cuts fall on heartbeats, diagnosis does not improve | The model rediscovers known structure, but fixed windows were already good enough for this task. |
| Cuts are regular or look arbitrary | Learned cutting does not find physiology on its own in this kind of signal; we report what it does find and why that might be. |
| Training is unstable or will not converge | The architecture does not transfer to this data without changes. We document what was tried. Its authors say stability at scale is not yet understood. |

All four are reportable. The assignment grades the attempt and what was learned from it.

## What this project is not

- It is not a diagnostic tool. Nothing here should be used on a patient.
- It does not claim a better heart model than existing ones built for the purpose. It asks whether one architectural idea carries over to a new kind of data.

## Words used on this page

Each has its own page in `project-ontology/`, with sources: ECG, lead, heartbeat, token, fixed window, learned chunking, H-Net, PTB-XL.

This page was written by an AI assistant at the author's request; see `ai-usage.md`.
