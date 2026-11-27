#!/bin/bash
# All twelve leads pooled (step 4 of the order of work agreed on Nov 27, 2026). Meant to run unattended.
# Every lead of every recording is its own 10-second sequence, so there is twelve times the data of the lead II runs.
# Two sizes of model: the one used so far (scale 1) and one with every width doubled, about four times the parameters (scale 2).
# One call runs one size, so the two sizes can go on two machines that share the volume.
# For that size: learned cuts and fixed cuts at each chunk length given, and a plain model of matching size.
#
#   nohup bash run_leads.sh <scale> <runs at once> <hours> <chunk lengths...> > runs/leads-x<scale>.log 2>&1 &
#   nohup bash run_leads.sh 2 5 11 16 32 > runs/leads-x2.log 2>&1 &
#
# <hours> is a limit for each run: a run still training then stops and finishes from its best checkpoint.
# When everything has finished, the file runs/LEADS-DONE-x<scale> appears and, 15 minutes later, the machine stops itself.

scale="$1"
AT_ONCE="$2"
HOURS="$3"
shift 3

source /workspace/venv/bin/activate
cd "$(dirname "$0")"
mkdir -p runs checkpoints
rm -f "runs/LEADS-DONE-x$scale"

# What every run shares. With twelve times the data, one pass over it is 3,266 steps, so the model is
# measured every 1,000 steps and stops after 6 measurements (6,000 steps) without a better validation loss.
# A run that keeps improving goes on until the time limit, or 150,000 steps (46 passes over the data).
SHARED="--encoding 12leads --seed 1 --eval-every 1000 --patience 6 --steps 150000 --hours $HOURS"

list="runs/leads-list-x$scale.txt"
: > "$list"
for c in "$@"; do
  echo "leads-x$scale-hnet-c$c python -u train_hnet.py --name leads-x$scale-hnet-c$c --chunk $c --scale $scale $SHARED" >> "$list"
  echo "leads-x$scale-fixed-c$c python -u train_hnet.py --name leads-x$scale-fixed-c$c --chunk $c --cuts fixed --scale $scale $SHARED" >> "$list"
done
echo "leads-x$scale-plain python -u baseline.py --name leads-x$scale-plain --width $((384 * scale)) $SHARED" >> "$list"

run_one() {  # run_one <name> <command and its arguments>. Skips a run that already finished.
  name="$1"
  shift
  grep -q "best step" "runs/$name.log" 2>/dev/null && return
  "$@" 2>&1 | sed -u "s/^/[ecg $name] /" | tee "runs/$name.log" > /proc/1/fd/1
}
export -f run_one

# Work through the list, AT_ONCE runs at a time: when one finishes the next one starts.
xargs -P "$AT_ONCE" -L 1 bash -c 'run_one "$@"' _ < "$list"
# Anything that did not finish (a crash) is run once more, two at a time.
xargs -P 2 -L 1 bash -c 'run_one "$@"' _ < "$list"

# The probe's vectors for every model of this batch, while the machine is still on (probe.py, first half).
python -u probe.py vectors checkpoints/leads-x$scale-*-best.pt 2>&1 | sed -u "s/^/[ecg probe] /" | tee "runs/probe-vectors-leads-x$scale.log" > /proc/1/fd/1
date -u > "runs/LEADS-DONE-x$scale"

# Stop the machine so it does not bill while idle. Everything is on the volume, which survives a stop.
sleep 900
source /etc/rp_environment 2>/dev/null
runpodctl stop pod "$RUNPOD_POD_ID"
