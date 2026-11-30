#!/bin/bash
# The controls asked for by the author's audit of Nov 27, on lead II (cheap: one lead, small models).
#
#   on the pod, in a folder with the scripts and a link to data/:   nohup bash run_audit_lead2.sh > runs/audit.log 2>&1 &
#
# It waits for the seed study to release the card first: started beside it on Nov 27, 18 of its first 22 runs died
# for lack of memory.
#
# Part 1, fine-tuning, six at a time:
#   a. Do the cuts move during fine-tuning? The three two-stage learned models again (finetune.py now prints the
#      chunk length before and after), then with the ratio loss kept (--ratio), then with the cuts frozen (--freeze-cuts).
#   b. From fresh weights with the ratio loss kept, for the one-stage learned model at target 16. Without it a fresh
#      model has nothing holding its chunk length, so the earlier "from scratch" row was not a chunk-16 model.
#   c. The low-label curve: learned two-stage, fixed two-stage and the plain model at H-Net's size, three seeds each,
#      fine-tuned on 1%, 5%, 10% and 25% of the training recordings (the same recordings for every model).
# Part 2: the same network with a cut at every sample (no compression),
#   three seeds, to separate "chunking helps" from "these layers help". Then the probe's vectors for it and for the
#   beat-detector control (twomarks-*), which is started by hand.
# Writes runs/AUDIT-DONE at the end. Does not stop the pod.
cd "$(dirname "$0")"
python=/workspace/venv/bin/python
two=/workspace/ecg2/checkpoints
one=/workspace/ecg/checkpoints
list=runs/audit-list.txt
: > "$list"
for s in 1 2 3; do
  echo "$two/two-c8x10-s$s-best.pt" >> "$list"
  echo "--ratio $two/two-c8x10-s$s-best.pt" >> "$list"
  echo "--freeze-cuts $two/two-c8x10-s$s-best.pt" >> "$list"
  echo "--scratch --ratio $one/hnet-c16-s$s-best.pt" >> "$list"
done
for fraction in 0.25 0.10 0.05 0.01; do
  for s in 1 2 3; do
    for model in $two/two-c8x10 $two/twofixed-c8x10 $one/plain-wide; do
      echo "--fraction $fraction $model-s$s-best.pt" >> "$list"
    done
  done
done
while [ ! -f /workspace/ecg4/runs/SEEDS-DONE ]; do sleep 60; done
mkdir -p runs/finetune-logs
number=0
while read -r arguments; do
  number=$((number + 1))
  echo "$python -u finetune.py train $arguments > runs/finetune-logs/$number.log 2>&1"
done < "$list" | xargs -P 6 -I{} bash -c {}

for s in 1 2 3; do
  $python -u train_hnet.py --name fixed-c1-s$s --cuts fixed --chunk 1 --seed $s --steps 12000 --patience 6 --best-only > runs/fixed-c1-s$s.log 2>&1 &
done
wait
while pgrep -f "[t]rain_hnet.py --name twomarks" > /dev/null; do sleep 60; done
$python -u probe.py vectors --out runs/probe checkpoints/twomarks-c8x10-s*-best.pt checkpoints/fixed-c1-s*-best.pt > runs/probe-vectors.log 2>&1
date -u > runs/AUDIT-DONE
