#!/bin/bash
# Stage 1 again on the 1,024-level encoding, with seeds (step 2 of the order of work agreed on Nov 27, 2026).
# Every model is trained until validation stops improving, and its best checkpoint is kept: the same stopping rule as Nov 26.
# The batch of Nov 26 (256 levels, one run each) is this file at commit 234a948.
# Run on the rented machine (see SETUP-CLOUD.md), from anywhere, with the seeds to run:
#
#   nohup bash /workspace/ecg/run_batch.sh 1 2 3 > /workspace/ecg/runs/batch.log 2>&1 &
#
# Each run's lines show in the pod's Logs tab with its name in front, and are saved in runs/<name>.log.
# When every run has finished and the probe's vectors are written, the file runs/BATCH-DONE appears.

source /workspace/venv/bin/activate
cd /workspace/ecg
mkdir -p runs checkpoints
rm -f runs/BATCH-DONE

launch() {  # launch <name> <command and its arguments>
  name="$1"
  shift
  ( "$@" 2>&1 | sed -u "s/^/[ecg $name] /" | tee "runs/$name.log" > /proc/1/fd/1 ) &
}

chunked() {  # chunked <chunk length> <seed>: H-Net with learned cuts, and the same model with a cut every N samples
  launch "hnet-c$1-s$2"  python -u train_hnet.py --name "hnet-c$1-s$2"  --chunk "$1" --seed "$2" --steps 12000 --patience 6
  launch "fixed-c$1-s$2" python -u train_hnet.py --name "fixed-c$1-s$2" --chunk "$1" --cuts fixed --seed "$2" --steps 12000 --patience 6
}

# First the runs that matter most: chunk lengths 16 and 32, and the plain model at H-Net's size. Five runs per seed.
for seed in "$@"; do
  chunked 16 "$seed"
  chunked 32 "$seed"
  launch "plain-wide-s$seed" python -u baseline.py --name "plain-wide-s$seed" --width 384 --seed "$seed" --steps 20000 --patience 6
done
wait

# Then chunk lengths 4 and 8, and the small plain model. Five runs per seed.
for seed in "$@"; do
  chunked 4 "$seed"
  chunked 8 "$seed"
  launch "plain-small-s$seed" python -u baseline.py --name "plain-small-s$seed" --seed "$seed" --steps 20000 --patience 6
done
wait

# The probe's vectors for every model of this batch, while the machine is still on (probe.py, first half).
python -u probe.py vectors checkpoints/*-s[0-9]-best.pt 2>&1 | sed -u "s/^/[ecg probe] /" | tee runs/probe-vectors.log > /proc/1/fd/1
date -u > runs/BATCH-DONE

# Stop the machine so it does not bill while idle. Everything is on the volume, which survives a stop.
# The 15 minutes are for copying results off first; whoever copies them can stop the machine sooner.
sleep 900
source /etc/rp_environment 2>/dev/null
runpodctl stop pod "$RUNPOD_POD_ID"
