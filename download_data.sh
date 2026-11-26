#!/bin/bash
# Download the public ECG datasets from PhysioNet into data/ (git-ignored).
# Safe to rerun: a finished archive is skipped, a partial one resumes.
#
#   ./download_data.sh            all four datasets
#   ./download_data.sh ptb-xl     only the named ones
#
# ptb-xl       PTB-XL 1.0.3, the main dataset (records at 100 and 500 samples per second)
# ptb-xl-plus  PTB-XL+ 1.0.1, features and fiducial points for the same recordings
# ludb         LUDB 1.0.1, 200 records with expert wave boundaries (stretch, issue #19)
# mitdb        MIT-BIH Arrhythmia 1.0.0, 48 records with beat annotations (stretch, issue #19)

set -u
cd "$(dirname "$0")"
mkdir -p data/downloads

BASE=https://physionet.org/static/published-projects

url_for() {
  case "$1" in
    ptb-xl)      echo "$BASE/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip" ;;
    ptb-xl-plus) echo "$BASE/ptb-xl-plus/ptb-xl-a-comprehensive-electrocardiographic-feature-dataset-1.0.1.zip" ;;
    ludb)        echo "$BASE/ludb/lobachevsky-university-electrocardiography-database-1.0.1.zip" ;;
    mitdb)       echo "$BASE/mitdb/mit-bih-arrhythmia-database-1.0.0.zip" ;;
    *)           echo "" ;;
  esac
}

get() {
  name="$1"
  url="$(url_for "$name")"
  zip="data/downloads/$name.zip"
  if [ -z "$url" ]; then echo "$name: unknown dataset"; return 1; fi

  if [ -f "$zip" ] && unzip -tq "$zip" >/dev/null 2>&1; then
    echo "$name: archive already complete"
  else
    echo "$name: downloading"
    curl -L -C - --retry 8 --retry-delay 10 --retry-all-errors -sS -o "$zip" "$url"
    if ! unzip -tq "$zip" >/dev/null 2>&1; then
      echo "$name: FAILED, archive incomplete or corrupt; rerun to resume"
      return 1
    fi
  fi

  mkdir -p "data/$name"
  unzip -q -n "$zip" -d "data/$name"
  echo "$name: ready in data/$name ($(du -sh "data/$name" | cut -f1))"
}

if [ "$#" -eq 0 ]; then set -- ptb-xl ptb-xl-plus ludb mitdb; fi

for name in "$@"; do
  get "$name" &
done
wait
echo "done"
