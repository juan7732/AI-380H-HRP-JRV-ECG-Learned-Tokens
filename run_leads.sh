#!/bin/bash
# All twelve leads pooled (step 4 of the order of work agreed on Nov 27, 2026). Meant to run unattended.
# Every lead of every recording is its own 10-second sequence, so there is twelve times the data of the lead II runs.
# Two sizes of model: the one used so far (scale 1) and one with every width doubled, about four times the parameters (scale 2).
# One call runs one size, so the work can be spread over machines that share the volume.
#
#   nohup bash run_leads.sh <scale> <runs at once> <hours> <data> <seed> <what to run...> > runs/leads-<...>.log 2>&1 &
#
# <data> is 12leads (PTB-XL only) or 12leads+more (with the recordings of more_data.py added to training).
# On a machine with several GPUs, put CUDA_VISIBLE_DEVICES=<number> in front to choose the card.
#
# <what to run> is a list of:
#   a chunk length, such as 16   H-Net with learned cuts at that length, and the same network with fixed cuts
#   two lengths, such as 8x10    the same pair for a two-stage H-Net: about every 8 samples, then every 10 chunks
#   plain                        the plain model of matching size
#
# The runs of the night of Nov 27, in today's form (they were started with earlier versions of this file, which had no <data> and <seed>):
#   bash run_leads.sh 2 5 11 12leads 1 16 32 plain     on the H200
#   bash run_leads.sh 1 5 8 12leads 1 16 32 plain      on the H100
#   bash run_leads.sh 2 2 8 12leads 1 8x10             on the H100
# The runs of the afternoon of Nov 27:
#   bash run_leads.sh 1 2 5.5 12leads+more 1 8x10      more data, small        bash run_leads.sh 2 2 5.5 12leads+more 1 8x10      more data, large
#   bash run_leads.sh 1 10 5.5 12leads <seed> 16 8x10  seeds 2 and 3 (and 8x10 alone for seed 1)
#
# <hours> is a limit for each run: a run still training then stops and finishes from its best checkpoint.
# When the list has finished, a file runs/LEADS-DONE-<...> appears. The machine stops itself 15 minutes later,
# or as soon after that as no other training run is left on it.

scale="$1"
AT_ONCE="$2"
HOURS="$3"
DATA="$4"
SEED="$5"
shift 5
kind=leads
[ "$DATA" = "12leads+more" ] && kind=more
[ "$SEED" != 1 ] && seed_part="-s$SEED"       # seed 1 keeps the names of the first night
tag="$kind-x$scale$seed_part-$(echo "$@" | tr ' ' '-')"   # for the names of this call's files, for example leads-x1-16-32-plain

source /workspace/venv/bin/activate
cd "$(dirname "$0")"
mkdir -p runs checkpoints
rm -f "runs/LEADS-DONE-$tag"

# What every run shares. With twelve times the data, one pass over it is 3,266 steps, so the model is
# measured every 1,000 steps and stops after 6 measurements (6,000 steps) without a better validation loss.
# A run that keeps improving goes on until the time limit, or 150,000 steps (46 passes over the data).
SHARED="--encoding $DATA --seed $SEED --eval-every 1000 --patience 6 --steps 150000 --hours $HOURS"

# The list of runs, one per line: its name, then its command.
list="runs/leads-list-$tag.txt"
: > "$list"
for c in "$@"; do
  if [ "$c" = plain ]; then
    echo "$kind-x$scale-plain$seed_part python -u baseline.py --name $kind-x$scale-plain$seed_part --width $((384 * scale)) $SHARED" >> "$list"
  else
    chunk="${c/x/ }"   # 8x10 becomes "8 10": two numbers after --chunk mean two stages
    echo "$kind-x$scale-hnet-c$c$seed_part python -u train_hnet.py --name $kind-x$scale-hnet-c$c$seed_part --chunk $chunk --scale $scale $SHARED" >> "$list"
    echo "$kind-x$scale-fixed-c$c$seed_part python -u train_hnet.py --name $kind-x$scale-fixed-c$c$seed_part --chunk $chunk --cuts fixed --scale $scale $SHARED" >> "$list"
  fi
done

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

# The probe's vectors for the models of this list, while the machine is still on (probe.py, first half).
# They go onto the machine's own disk, not the volume: they are large, and are copied to the laptop before the machine stops.
python -u probe.py vectors --out /root/probe-leads $(cut -d" " -f1 "$list" | sed "s|.*|checkpoints/&-best.pt|") 2>&1 | sed -u "s/^/[ecg probe] /" | tee "runs/probe-vectors-leads-$tag.log" > /proc/1/fd/1
date -u > "runs/LEADS-DONE-$tag"

# Stop the machine so it does not bill while idle. Everything is on the volume, which survives a stop.
# If another list is still training on this machine, wait for it.
sleep 900
while pgrep -f "[t]rain_hnet.py|[b]aseline.py|[p]robe.py|[f]inetune.py" > /dev/null; do sleep 60; done
source /etc/rp_environment 2>/dev/null
runpodctl stop pod "$RUNPOD_POD_ID"
