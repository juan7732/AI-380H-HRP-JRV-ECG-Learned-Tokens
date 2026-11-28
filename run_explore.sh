#!/bin/bash
# The exploratory runs of Nov 27, night. One attempt each, one seed unless said; nothing here is a result yet.
#
#   on the pod, in the folder with the scripts and a link to data/:   nohup bash run_explore.sh > runs/explore.log 2>&1 &
#
# Started together (they fit on one 80 GB card):
#   1. hz500:    the two-stage model on lead II at 500 samples per second (targets 20 then 20: about 0.8 s per beat-level chunk)
#   2. timed:    the two-stage model on lead II at 100 per second with time-aware positions (--timed), three seeds
#   3. untrained_cuts.py and beat_attention.py: minutes each, on models that already exist
# When the timed runs have finished:
#   4. together: all twelve leads entering together (--encoding 12together), learned cuts and fixed cuts
#   5. the probe's vectors for the timed runs
# Writes runs/EXPLORE-DONE at the end. Does not stop the pod.
cd "$(dirname "$0")"
python=/workspace/venv/bin/python
shared="--steps 12000 --patience 6 --best-only"
two=/workspace/ecg2/checkpoints

$python -u train_hnet.py --name hz500-hnet-c20x20 --encoding 500hz --chunk 20 20 --seed 1 $shared > runs/hz500-hnet-c20x20.log 2>&1 &
for s in 1 2 3; do
  $python -u train_hnet.py --name timed-c8x10-s$s --timed --chunk 8 10 --seed $s $shared > runs/timed-c8x10-s$s.log 2>&1 &
done

$python -u untrained_cuts.py probabilities > runs/untrained.log 2>&1
models="$two/two-c8x10-s1-best.pt $two/two-c8x10-s2-best.pt $two/two-c8x10-s3-best.pt $two/twofixed-c8x10-s1-best.pt $two/twofixed-c8x10-s2-best.pt $two/twofixed-c8x10-s3-best.pt"
$python -u beat_attention.py train $models > runs/attention-diagnostic.log 2>&1
$python -u beat_attention.py train --labels rhythm $models > runs/attention-rhythm.log 2>&1

while pgrep -f "[t]rain_hnet.py --name timed" > /dev/null; do sleep 60; done
for cuts in learned fixed; do
  $python -u train_hnet.py --name together-$cuts-c8x10 --encoding 12together --cuts $cuts --chunk 8 10 --seed 1 $shared > runs/together-$cuts-c8x10.log 2>&1 &
done
$python -u probe.py vectors --out runs/probe checkpoints/timed-c8x10-s*-best.pt > runs/probe-vectors-timed.log 2>&1
wait
date -u > runs/EXPLORE-DONE
