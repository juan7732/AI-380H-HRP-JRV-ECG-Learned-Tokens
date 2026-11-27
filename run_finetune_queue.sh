#!/bin/bash
# Fine-tune the twelve-lead models on the labels, one after another as the card has room (Nov 27, afternoon).
#
# Each run starts when its model has finished training (a done file written by run_leads.sh, where one is named)
# and the card has enough free memory. Runs already started by hand are not in this list: the large two-stage
# pair and the small plain model.
#
#   on the pod:  cp run_finetune_queue.sh /root/finetune.py_queue.sh
#                nohup bash /root/finetune.py_queue.sh > /root/finetune_queue.log 2>&1 < /dev/null &
#
# It is copied under a name that contains "finetune.py" on purpose: run_leads.sh keeps the pod on while any
# process with that in its command line is alive, and stops the pod when there is none. This file does not stop
# the pod itself. When every run has finished it writes runs/FINETUNE-QUEUE-DONE and waits ten more minutes, so
# that the laptop, which copies the results every four minutes, has them before the pod goes.
cd /workspace/ecg4
start() {  # start <GB of free memory wanted> <done file, or - for none> <log name> <arguments to finetune.py train>
  if [ "$2" != "-" ]; then while [ ! -f "runs/$2" ]; do sleep 60; done; fi
  while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -gt $(( 143000 - $1 * 1000 )) ]; do sleep 60; done
  /workspace/venv/bin/python -u finetune.py train "${@:4}" > "runs/finetune-$3.log" 2>&1 < /dev/null &
  sleep 300  # a run's memory grows over its first minutes; the next one is not started until it has settled
}
old=/workspace/ecg2/checkpoints  # last night's twelve-lead models
start 28 - leads-x1-hnet-c32 $old/leads-x1-hnet-c32-best.pt
start 28 - leads-x1-fixed-c32 $old/leads-x1-fixed-c32-best.pt
start 38 - leads-x2-hnet-c16 $old/leads-x2-hnet-c16-best.pt
# This afternoon's models: the small two-stage pair with three seeds, then the pair trained with more data at two sizes.
for run in leads-x1-hnet-c8x10 leads-x1-fixed-c8x10; do start 28 LEADS-DONE-leads-x1-8x10 $run checkpoints/$run-best.pt; done
for run in leads-x1-hnet-c8x10-s2 leads-x1-fixed-c8x10-s2; do start 28 LEADS-DONE-leads-x1-s2-16-8x10 $run checkpoints/$run-best.pt; done
for run in leads-x1-hnet-c8x10-s3 leads-x1-fixed-c8x10-s3; do start 28 LEADS-DONE-leads-x1-s3-8x10 $run checkpoints/$run-best.pt; done
for run in more-x1-hnet-c8x10 more-x1-fixed-c8x10; do start 28 LEADS-DONE-more-x1-8x10 $run checkpoints/$run-best.pt; done
for run in more-x2-hnet-c8x10 more-x2-fixed-c8x10; do start 38 LEADS-DONE-more-x2-8x10 $run checkpoints/$run-best.pt; done
# Last, because they matter least: the small learned model from fresh weights, and the small learned model at target 16.
start 28 - leads-x1-hnet-c32-scratch --scratch $old/leads-x1-hnet-c32-best.pt
start 28 - leads-x1-hnet-c16 $old/leads-x1-hnet-c16-best.pt
wait
date -u > runs/FINETUNE-QUEUE-DONE
sleep 600
