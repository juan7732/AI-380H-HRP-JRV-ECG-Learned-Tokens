#!/bin/bash
# The stage 1 batch: every model trained until validation stops improving, best checkpoint kept.
# Run on the rented machine (see SETUP-CLOUD.md), from anywhere:
#
#   nohup bash /workspace/ecg/run_batch.sh > /workspace/ecg/runs/batch.log 2>&1 &
#
# Each run's lines show in the pod's Logs tab with its name in front, and are saved in runs/<name>.log.
# When every run has finished, the file runs/BATCH-DONE appears.

source /workspace/venv/bin/activate
cd /workspace/ecg
mkdir -p runs checkpoints
rm -f runs/BATCH-DONE

launch() {  # launch <name> <command and its arguments>
  name="$1"
  shift
  ( "$@" 2>&1 | sed -u "s/^/[ecg $name] /" | tee "runs/$name.log" > /proc/1/fd/1 ) &
}

# H-Net with learned cuts, and the same model with a cut every N samples, at four chunk lengths.
for c in 4 8 16 32; do
  launch "hnet-c$c"  python -u train_hnet.py --name "hnet-c$c"  --chunk "$c" --steps 12000 --patience 6
  launch "fixed-c$c" python -u train_hnet.py --name "fixed-c$c" --chunk "$c" --cuts fixed --steps 12000 --patience 6
done

# The curved encoding, at the two chunk lengths where the cuts were clearest.
for c in 16 32; do
  launch "curved-c$c" python -u train_hnet.py --name "curved-c$c" --chunk "$c" --encoding curved --steps 12000 --patience 6
done

# Plain models with no chunking: the small one, one the size of the H-Net, and that one on the curved encoding.
launch plain-small       python -u baseline.py --name plain-small --steps 20000 --patience 6
launch plain-wide        python -u baseline.py --name plain-wide --width 384 --steps 20000 --patience 6
launch plain-wide-curved python -u baseline.py --name plain-wide-curved --width 384 --encoding curved --steps 20000 --patience 6

wait
date -u > runs/BATCH-DONE

# Stop the machine so it does not bill while idle. Everything is on the volume, which survives a stop.
# The 15 minutes are for copying results off first; whoever copies them can stop the machine sooner.
sleep 900
source /etc/rp_environment 2>/dev/null
runpodctl stop pod "$RUNPOD_POD_ID"
