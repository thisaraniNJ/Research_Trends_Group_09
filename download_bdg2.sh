#!/bin/bash
# Download the BDG2 files used in Task 5 (Miller et al., 2020b; CC BY-SA 4.0) into the folder given as $1
set -e
DIR=${1:-data}; mkdir -p "$DIR"
BASE=https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/master/data
curl -L -o "$DIR/chilledwater_cleaned.csv" "$BASE/meters/cleaned/chilledwater_cleaned.csv"
curl -L -o "$DIR/weather.csv" "$BASE/weather/weather.csv"
curl -L -o "$DIR/metadata.csv" "$BASE/metadata/metadata.csv"
ls -la "$DIR"
