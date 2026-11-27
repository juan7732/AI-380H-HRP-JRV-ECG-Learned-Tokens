#!/bin/bash
# The two-stage H-Net on lead II (step 3 of the order of work agreed on Nov 27, 2026).
# Learned cuts at both stages, and the same network with fixed cuts at both stages, one run per seed given.
#
#   nohup bash run_two.sh <first target> <second target> <seeds...> > runs/two.log 2>&1 &
#   nohup bash run_two.sh 8 10 1 2 3 > runs/two.log 2>&1 &
#
# The first target is in samples per chunk. The second is in first-stage chunks per second-stage chunk.
# When every run has finished and the probe's vectors are written, the file runs/TWO-DONE appears.
# This script does not stop the machine.

FIRST="$1"
SECOND="$2"
shift 2

source /workspace/venv/bin/activate
cd "$(dirname "$0")"
mkdir -p runs checkpoints
rm -f runs/TWO-DONE

for seed in "$@"; do
  for cuts in learned fixed; do
    name="two-c${FIRST}x${SECOND}-s$seed"
    [ "$cuts" = fixed ] && name="twofixed-c${FIRST}x${SECOND}-s$seed"
    ( python -u train_hnet.py --name "$name" --chunk "$FIRST" "$SECOND" --cuts "$cuts" --seed "$seed" --steps 12000 --patience 6 2>&1 \
        | sed -u "s/^/[ecg $name] /" | tee "runs/$name.log" > /proc/1/fd/1 ) &
  done
done
wait

python -u probe.py vectors checkpoints/two*-c${FIRST}x${SECOND}-s[0-9]-best.pt 2>&1 | sed -u "s/^/[ecg probe] /" | tee runs/probe-vectors-two.log > /proc/1/fd/1
date -u > runs/TWO-DONE
