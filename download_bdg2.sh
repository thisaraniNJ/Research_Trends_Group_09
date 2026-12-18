#!/bin/bash
# Downloading the BDG2 files from the Building Data Genome Project 2 repository
set -e
DIR=${1:-data}; mkdir -p "$DIR"
BASE=https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/master/data
curl -L -o "$DIR/chilledwater_cleaned.csv" "$BASE/meters/cleaned/chilledwater_cleaned.csv"
curl -L -o "$DIR/weather.csv" "$BASE/weather/weather.csv"
curl -L -o "$DIR/metadata.csv" "$BASE/metadata/metadata.csv"
ls -la "$DIR"
