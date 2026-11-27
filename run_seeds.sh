#!/bin/bash
# The seed study (afternoon of Nov 27, 2026): which part of the beat does the second stage settle on, and what decides it?
# The two-stage H-Net on lead II (targets 8 then 10), trained to the end as in run_two.sh, many times.
# A seed normally sets two things: the starting weights and the order of the batches. Here they are set apart,
# as a grid: every set of starting weights is trained with every batch order. Three more runs repeat the first
# cell exactly, to see how much two runs differ when nothing at all is changed.
#
#   CUDA_VISIBLE_DEVICES=1 nohup bash run_seeds.sh <runs at once> <sets of weights> <batch orders> > runs/seeds.log 2>&1 &
#   CUDA_VISIBLE_DEVICES=1 nohup bash run_seeds.sh 12 7 7 > runs/seeds.log 2>&1 &
#
# Afterwards: the probe's vectors and fine-tuning on both label sets for every run. When all is done, runs/SEEDS-DONE appears.
# This script does not stop the machine.

AT_ONCE="$1"
WEIGHTS="$2"
ORDERS="$3"

source /workspace/venv/bin/activate
cd "$(dirname "$0")"
mkdir -p runs checkpoints
rm -f runs/SEEDS-DONE

# The list of runs, one per line: its name, then its command.
list=runs/seeds-list.txt
: > "$list"
SHARED="--chunk 8 10 --steps 12000 --patience 6 --best-only"
for w in $(seq 1 "$WEIGHTS"); do
  for o in $(seq 1 "$ORDERS"); do
    echo "grid-w$w-o$o python -u train_hnet.py --name grid-w$w-o$o --seed $w --order-seed $o $SHARED" >> "$list"
  done
done
for r in 2 3 4; do  # the first cell again, three times
  echo "grid-w1-o1-r$r python -u train_hnet.py --name grid-w1-o1-r$r --seed 1 --order-seed 1 $SHARED" >> "$list"
done

run_one() {  # run_one <name> <command and its arguments>. Skips a run that already finished.
  name="$1"
  shift
  grep -q "best step" "runs/$name.log" 2>/dev/null && return
  "$@" > "runs/$name.log" 2>&1
}
export -f run_one
xargs -P "$AT_ONCE" -L 1 bash -c 'run_one "$@"' _ < "$list"
xargs -P 4 -L 1 bash -c 'run_one "$@"' _ < "$list"   # anything that did not finish, once more

# The probe's vectors (onto the machine's own disk: they are large and are copied to the laptop), then fine-tuning.
python -u probe.py vectors --out /root/probe-grid checkpoints/grid-*-best.pt > runs/probe-vectors-grid.log 2>&1
for labels in diagnostic rhythm; do
  ls checkpoints/grid-*-best.pt | xargs -P 6 -n 9 python -u finetune.py train --labels "$labels" >> "runs/finetune-grid-$labels.log" 2>&1
done
date -u > runs/SEEDS-DONE
