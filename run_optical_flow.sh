#!/usr/bin/env bash
set -euo pipefail

OBJ="${1:-ball}"
TYPE="${2:-norm}"
OUT="${3:-/tmp2/b11902027/OpticalFlow/testing}"

mkdir -p "$OUT/$OBJ"


python tracker.py \
  --video "/tmp2/b11902027/phys-ad/$OBJ/test/$TYPE/0000.mp4" \
  --grid_col 80 \
  --grid_row 50 \
  --save_tracks_npy "$OUT/$OBJ/$TYPE.npy" \
