# Setting up the rented GPU

How the H-Net code was made to run on a rented NVIDIA machine, written down on Nov 26, 2026 from what actually worked. The H-Net code cannot run on the laptop: three of its dependencies are compiled against CUDA.

## The machine

| | |
|---|---|
| Provider | RunPod, Secure Cloud, on-demand |
| Card | NVIDIA H200 SXM, 141 GB ($5.29 an hour on Nov 26, billed by the millisecond) |
| Template | PyTorch 2.7.1, tag "CUDA 12.8.1, Ubuntu 24.04" |
| Storage | Network volume, 50 GB, data center US-CA-2, mounted at `/workspace` ($0.07 per GB per month) |
| Container disk | 50 GB. Erased at every stop. Nothing is kept there. |

Why these choices:

- **PyTorch 2.7.1 and CUDA 12.8, not the newest.** The H-Net code pins its compiled dependencies to versions from mid-2025. Building them against the PyTorch of that time worked on the first try.
- **A network volume.** Everything is installed onto it, so a stop loses nothing. It ties the machine to one data center. Any card in that data center can use the same environment.
- **The H200 was not the plan.** The plan was an H100. On the night, the H100 was out of capacity in the volume's data center and the H200 was the Hopper-generation card available there.

## Rebuilding from nothing

1. Deploy a pod with the template and volume above. SSH terminal access on, TCP port 22 exposed. The account needs the laptop's public SSH key **before** the pod starts (see "What went wrong").
2. From the laptop, in the project folder, with the address and port from the pod's Connect panel ("SSH over exposed TCP"):

   ```sh
   ssh -p PORT root@ADDRESS 'mkdir -p /workspace/ecg/data/encoded'
   scp -P PORT cloud/setup_cloud.sh cloud/run_batch.sh cloud/run_two.sh cloud/run_leads.sh src/ecg_data.py src/baseline.py src/train_hnet.py src/probe.py src/hnet_forward.py root@ADDRESS:/workspace/ecg/
   scp -P PORT data/encoded/*.npz data/encoded/fiducial_points.json root@ADDRESS:/workspace/ecg/data/encoded/
   ```

   On the rented machine the scripts of `cloud/` and the Python files of `src/` sit together in one folder, `/workspace/ecg/`. That is how every run was made, and it is why the `run_*.sh` files call `python train_hnet.py` with no folder in front. (In the repository they were in one folder too until Nov 29, when they were sorted into `cloud/` and `src/`.)

   The project repository is private, so files are copied over SSH and no GitHub credential is placed on the rented machine.
3. On the machine:

   ```sh
   bash /workspace/ecg/setup_cloud.sh
   ```

   It ends with `SETUP OK` and the versions. It took 27 minutes, nearly all of it compiling: about 8 minutes for `causal_conv1d`, about 9 for `mamba_ssm`, about 9 for `flash_attn`.

`setup_cloud.sh` holds every command. In short: clone the H-Net code at the commit this project read, make a Python environment on the volume that reuses the image's PyTorch, install the plain packages, compile the three pinned packages with `--no-build-isolation`, install the H-Net package without its dependencies, and check that everything imports.

## Coming back after a stop

Nothing needs to be built again. Start a pod with the same template and the same volume, then:

```sh
source /workspace/venv/bin/activate
cd /workspace/ecg
python hnet_forward.py
```

The address and port change at every start. Take them from the Connect panel.

If the volume's data center has no suitable card, the compiled packages are also kept as installable files in `/workspace/wheels/` and on the laptop in `data/cloud-wheels/` (git-ignored, 750 MB). On a new machine with the same template, `pip install` those three files in place of step 4 of the script. This shortcut has not been tried yet.

## Versions that worked

| Package | Version |
|---|---|
| Python | 3.12.3 |
| torch | 2.7.1+cu128 (from the image) |
| CUDA compiler (`nvcc`) | 12.8.93 |
| gcc | 13.3.0 |
| triton | 3.3.1 (from the image) |
| H-Net code | commit `3673fe1217ebeb0d1438c7c71d58d32bdd190ec2` of github.com/goombalab/hnet |
| mamba_ssm | 2.2.4, commit `a6a1dae6efbf804c9944a0c2282b437deb4886d8` |
| flash_attn | 2.8.0.post2, compiled from source (no ready-made build was used) |
| causal_conv1d | 1.5.0.post8, commit `e940ead2fd962c56854455017541384909ca669f` |
| transformers | 4.53.2 (pinned, see below) |
| einops, optree, omegaconf, regex | 0.8.2, 0.20.0, 2.4.0, 2026.11.25 |
| numpy, pandas, wfdb, matplotlib | 2.5.4, 3.1.1, 5.3.0, 3.11.2 |

## What went wrong, and the fix

- **SSH refused the laptop's key.** The pod was started before the public key was saved in the account, so the machine's `~/.ssh/authorized_keys` contained the word `null`. RunPod's relay address (`ssh.runpod.io`) still let the account in, and the key was written into that file by hand from there. Saving the key before deploying avoids this.
- **The relay address cannot copy files or run a command directly** ("Your SSH client doesn't support PTY"). Use the "SSH over exposed TCP" address.
- **`ImportError: cannot import name 'GreedySearchDecoderOnlyOutput' from 'transformers.generation'`.** `mamba_ssm` pulled in the newest `transformers` (5.24.1), which no longer has names the 2025 code imports. Fixed by pinning `transformers==4.53.2`. The script now installs that version first.
- **H100 out of capacity** once the volume fixed the data center. Availability shown for a card is summed over all data centers; inside one data center it can be zero.

## Seeing progress from the RunPod page

A program started over SSH does not show in the pod's Logs tab by itself. Sending its output to the first process's output does:

```sh
python hnet_forward.py 2>&1 | sed "s/^/[ecg] /" | tee /proc/1/fd/1
```

The lines then appear under Logs, Container, with the prefix `[ecg]`.

## What the first run showed (Nov 26, 2026)

`hnet_forward.py` builds a small one-stage H-Net (2 Mamba layers, a chunking step, 4 Transformer layers on the chunks, 2 Mamba layers; widths 256 and 384; vocabulary 256; 11,497,312 parameters) and runs one forward and one backward pass on 8 encoded recordings:

```
11,497,312 parameters
input (8, 999) scores (8, 999, 256)
prediction loss 8.081 bits per sample (8.000 would be blind guessing)
ratio loss 1.357
cut probability (8, 999, 2) cut yes or no (8, 999)
recording 0: 377 cuts in 999 samples, one every 2.6 samples on average
first cut positions: [0, 1, 7, 17, 18, 20, 21, 22, 26, 27, 28, 31, 32, 34, 36, 46, 48, 49, 50, 53, 55, 58, 59, 60, 62, 63, 67, 71, 72, 73]
backward pass done, gradient size 2.901
```

The model is untrained, so the loss is that of blind guessing and the cuts mean nothing yet. The weights start from random values each time, so the cut positions differ from run to run.

The plain baseline (`baseline.py`, unchanged) trains at 0.10 seconds per step on this card, against about 1.2 on the laptop.

## Cost

| Date | What | Machine on | Cost |
|---|---|---|---|
| Nov 26 | Build, forward pass, baseline timing (H200, $5.29 an hour) | 1:47 AM to 2:31 AM, 44 minutes | about $3.90 |
| Nov 26 | H-Net smoke run, four chunk targets to 12,000 steps, plain baseline to 12,000 (H100, $4.39 an hour) | 6:23 PM to 7:58 PM, 1 hour 35 minutes, about 35 of them idle | about $7.00 |
| Nov 26 | Stage 1 batch: 13 runs side by side (H200, $5.29 an hour) | about 10:00 PM to 11:01 PM, 62 minutes | about $5.50 |

| Nov 27 | Probe vectors, step 2 batch of 30 runs, LUDB, then seven twelve-lead runs (H100, $4.39 an hour) | 1:09 AM to about 8:30 AM, 7 hours 20 minutes; stopped itself | about $32 |
| Nov 27 | Two-stage runs, sizing, five large twelve-lead runs, fine-tuning, the gap-signal test, the data download (H200, $5.29 an hour) | 1:58 AM to 9:07 AM, 7 hours 10 minutes; idle until 2:08 AM while the SSH key was fixed | about $38 |

Amounts above are worked out from the times. The rows stop on the morning of Nov 27; the afternoon, evening and night of Nov 27 were not added by session.

### What was billed (RunPod billing explorer, read Nov 28)

Screenshots: `figures/cost-figure.png` and `figures/cost-figure-detailed.png`. The bill's days are in UTC, so each starts at 6 PM Austin time the day before, and the rows do not line up one for one with the sessions above.

| Day (UTC) | Total | H200 SXM | H100 SXM | B200 | Storage |
|---|---|---|---|---|---|
| Nov 26 | $4.47 | $4.31 | $0 | $0 | $0.16 |
| Nov 27 | $157.95 | $73.15 | $84.24 | $0 | $0.56 |
| Nov 28 | $44.36 | $6.86 | $7.35 | $29.40 | $0.74 |
| **All** | **$206.77** | **$84.31** | **$91.59** | **$29.40** | **$1.47** |

The bill splits by kind of card, not by pod, so the two H100 pods are one column. Storage keeps billing while the two network volumes exist.

### The pods (RunPod pod detail pages, read Nov 28)

Screenshots: `figures/* Pod Details *.png`. All are Secure Cloud in US-CA-2, image `runpod/pytorch:2.2.0-cu1281-torch271-ubuntu2404`, 50 GB container disk.

| Pod | Card | vCPU | Memory | Volumes |
|---|---|---|---|---|
| `hissing_pink_koala` | H200 SXM, $5.29 an hour | 24, Xeon Platinum 8558 | 251 GB | `thick_white_lungfish` at `/workspace` |
| `hissing_pink_koala-migration` | H200 SXM | 27, Xeon Platinum 8558 | 287 GB | the same |
| `tender_copper_donkey` | H100 SXM, $4.39 an hour | 16, Xeon Platinum 8462Y+ | 251 GB | the same |
| `tender_copper_donkey-migration` | H100 SXM | 16, Xeon Platinum 8462Y+ | 251 GB | the same |
| `dual_black_cicada` | H100 SXM | 16, Xeon Platinum 8462Y+ | 251 GB | `thick_white_lungfish` at `/workspace`, `busy_indigo_octopus` at `/workspace-2` |
| `funny_teal_mackerel` | B200, $8.99 an hour | 24, Xeon Platinum 8568Y+ | 251 GB | both, as above |

## Fourth session, Nov 27: two machines on one volume, and running out of memory

- **Two pods can use the same network volume at once**, if both are in the volume's data center (RunPod's storage documentation, read Nov 27). The H100 and the H200 both mounted `/workspace` and ran different lists of runs. Each run writes its own files; two pods should not write the same file.
- **Fifteen runs at once ran out of memory on the H100 (80 GB).** Thirteen at once had worked on the H200 (141 GB) with 256 levels. With 1,024 levels the output is four times as wide, and the plain model at H-Net's size was holding 12.3 GB. Five runs died with `torch.OutOfMemoryError`. What changed: the scripts measure 64 recordings per pass, not 256 (`EVAL_BATCH`), and `run_batch.sh` keeps eight runs going at a time and reruns anything that did not finish. Memory per run after that: about 6 to 7 GB for the small H-Net, about 10 GB for the one with doubled widths.
- **A second working folder, `/workspace/ecg2`,** holds the later version of the code with a link to the same `data` folder (`ln -s /workspace/ecg/data /workspace/ecg2/data`). The batch already running in `/workspace/ecg` starts each new run from the files on disk, so replacing those files in the middle would have changed the code between runs of the same batch.
- **`source /etc/rp_environment` resets `PATH`.** After it, `python` is the system one, without the H-Net packages. Either call `/workspace/venv/bin/python` by its full path or source the environment file before activating the virtual environment.
- **The first 200 steps of a run take about 6 minutes when eight runs start together,** on either card: each run compiles its GPU code, and the compiled code is kept on the container disk, which is new at every start.
- **A migrated pod kept the old problem with the SSH key.** `hissing_pink_koala` came back as `hissing_pink_koala-migration` and refused the key. Fix used: the laptop's public key was copied onto the volume from the other pod, and one line in the new pod's web terminal added it: `mkdir -p ~/.ssh && cat /workspace/laptop_key.pub >> ~/.ssh/authorized_keys`.
- **Uploads from the laptop ran at about 150 KB a second.** A 44 MB file stalled; `np.savez_compressed` made it 12 MB. The 144 MB twelve-lead file took 23 minutes with `rsync --partial --inplace`. `rsync -a` ends with an error about `chown` on the volume; the file is complete (the checksums matched).
- **Machines that must not stop early:** a 30-minute self-stop timer set while the machine waited was removed by hand once training started. The batch scripts carry their own stop, 15 minutes after their done file.

## Third session, Nov 26 night: the batch, and the machine stopping itself

- `run_batch.sh` launches every run in the background, waits for all of them, and writes `runs/BATCH-DONE`. Wait for that file. Do not wait by looking for running programs by name: a command that searches for a name finds itself.
- The machine can stop itself. The stop tool is installed, and its credentials are in `/etc/rp_environment`:

  ```sh
  source /etc/rp_environment
  runpodctl stop pod "$RUNPOD_POD_ID"
  ```

  It prints a warning about a missing config file and then stops the pod. `run_batch.sh` does this 15 minutes after the last run ends, as a backstop; copy the results off before then.
- Thirteen small runs on one card each ran at about 0.32 seconds per step, against 0.066 for one alone. Total work done per minute still went up, but not thirteen-fold.
- A stopped pod can be resumed if its own host has a free card. `hissing_pink_koala` resumed at the third session after failing at the second.
- `hissing_pink_koala` was created before the SSH key was saved in the account, so it rebuilds a key file without the key at every start. Fix each time through the relay address (see "What went wrong"). Pods created after the key was saved do not need this.

## Second session, Nov 26 evening: what changed

- The stopped pod could not be resumed: "There are not enough free GPUs on the host machine." A stopped pod stays tied to its physical server. RunPod's automatic migration also failed ("no instances available").
- What worked: deploying a **new** pod in the same data center with the same template and the same network volume. It got a different card (H100 SXM) and a new address. The environment on the volume ran with no rebuild: `source /workspace/venv/bin/activate` and go.
- With the SSH key already saved in the account, the new pod accepted it at once.
- To watch runs from the pod's Logs tab, use `python -u` and `sed -u`, or the lines are held back until the run ends:

  ```sh
  python -u train_hnet.py --name hnet-c8 --chunk 8 --steps 2400 2>&1 | sed -u "s/^/[ecg c8] /" | tee runs/hnet-c8.log > /proc/1/fd/1
  ```
- Several small runs share one card without trouble: four H-Nets and a plain baseline together used under 10 GB.
