#!/usr/bin/env bash
# London Smart Meter (Low Carbon London, UK Power Networks), CC BY 4.0.
# Downloads the partitioned release (759 MB zip, 168 CSV files of 1M rows) and keeps every 4th file,
# which is robust whether the files are ordered by household or by time. ~10-20 min.
set -euo pipefail
source ~/rqr/scripts/env.sh
mkdir -p data/london/raw
URL="https://data.london.gov.uk/download/vqm0d/04feba67-f1a3-4563-98d0-f3071e3d56d1/Partitioned%20LCL%20Data.zip"
[ -s data/london/lcl.zip ] || curl -L --fail -o data/london/lcl.zip "$URL"
unzip -Z1 data/london/lcl.zip | grep -i '\.csv$' | sort -V | awk 'NR%4==1' > data/london/keep.txt
echo "keeping $(wc -l < data/london/keep.txt) of the CSV files"
rm -f data/london/raw/*.csv
xargs -d '\n' unzip -j -o -q data/london/lcl.zip -d data/london/raw < data/london/keep.txt
head -c 400 "$(ls data/london/raw/*.csv | head -1)"; echo
python -m rqr.prep_london --csv-dir data/london/raw --households 1000 --days 365
