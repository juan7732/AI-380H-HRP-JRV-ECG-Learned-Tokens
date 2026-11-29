#!/bin/bash
# Copy the small summary tables out of runs/ (git-ignored, several GB) into results/ (tracked), so that the
# figures in the notebook can be redrawn from the repository alone. Run again whenever a batch's tables are rebuilt.
#
#   bash collect_results.sh
#
# Each batch's tables are made by results_table.py, probe.py score, finetune.py score, boundary_alignment.py,
# ludb.py score, rotated_profile.py score and seed_study.py; LAB-LOG.md says which command made which batch.
mkdir -p results
copy() {  # copy <batch folder in runs/> <file> : becomes results/<batch>--<file>
  [ -f "runs/$1/$2" ] && cp "runs/$1/$2" "results/$1--$(basename "$2")"
}
for batch in batch2 batch3 two gaps leads leads-seeds leads-finetune more grid audit timed together; do
  for file in results-by-run.csv probe-scores.csv probe-scores-rhythm.csv probe-pairs.csv probe-pairs-rhythm.csv \
              boundary-alignment-stage2-all-marks.csv marks-stage1.csv marks-stage2.csv seed-study.csv \
              finetune/finetune-scores-diagnostic.csv finetune/finetune-scores-rhythm.csv; do
    copy "$batch" "$file"
  done
done
copy finetune finetune-scores-diagnostic.csv
copy finetune finetune-scores-rhythm.csv
copy ludb ludb-alignment.csv
copy rotated rotated-scores.csv
copy beats beat-task-scores.csv
copy beats beat-clock-scores.csv
copy explore speed-test.csv
copy audit probe-scores.csv
copy audit probe-scores-rhythm.csv
copy timed probe-scores.csv
copy timed probe-scores-rhythm.csv
copy together probe-scores.csv
copy together probe-scores-rhythm.csv
copy leads-finetune finetune/finetune-scores-diagnostic.csv
copy audit finetune/finetune-scores-diagnostic.csv
copy grid seed-study.csv
copy rotated rotated-scores-rhythm.csv
copy hz500 boundary-alignment.csv
copy hz500 boundary-alignment-stage2-all-marks.csv
ls results | wc -l
du -sh results
