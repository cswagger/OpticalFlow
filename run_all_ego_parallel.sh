#!/usr/bin/env bash
set -euo pipefail
IFS=$'\n\t'

# ------- config (change defaults here or via flags) -------
SRC_ROOT="/tmp2/b11902027/EgoPER_segment/train"
OUT_ROOT="/tmp2/b11902027/EgoPER_tracks"
PY="python"
SCRIPT="tracker.py"
GRID_COL=80
GRID_ROW=50
NO_RENDER=1
MAX_DIM=640
JOBS=1   # parallel workers (use --jobs to override)

# ------- usage -------
usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

This script scans EgoPER_segment-style folders and runs tracker.py on every segment_*.mp4.

Example:
  $(basename "$0") --src /tmp2/b11902027/EgoPER_segment/train --out /tmp2/b11902027/EgoPER_tracks --jobs 8
  $(basename "$0") --src /tmp2/b11902027/EgoPER_segment/val   --out /tmp2/b11902027/EgoPER_tracks --jobs 8
  $(basename "$0") --render --jobs 4

Options:
  --src DIR       Source root (default: $SRC_ROOT)
                 (e.g. .../EgoPER_segment/train)
  --out DIR       Output root (default: $OUT_ROOT)
                 (will mirror relative tree under this)
  --grid-col N    Grid columns (default: $GRID_COL)
  --grid-row N    Grid rows (default: $GRID_ROW)
  --max-dim N     TV-L1/DIS working max dimension (default: $MAX_DIM)
  --render        Write overlay MP4 too (default: off)
  --python CMD    Python command (default: $PY)
  --script PATH   Tracker script path (default: $SCRIPT)
  --jobs N        Parallel workers (default: $JOBS)
  -h, --help
EOF
}

# ------- parse flags -------
while [[ $# -gt 0 ]]; do
  case "$1" in
    --src)      SRC_ROOT="$2"; shift 2 ;;
    --out)      OUT_ROOT="$2"; shift 2 ;;
    --grid-col) GRID_COL="$2"; shift 2 ;;
    --grid-row) GRID_ROW="$2"; shift 2 ;;
    --max-dim)  MAX_DIM="$2"; shift 2 ;;
    --render)   NO_RENDER=0; shift ;;
    --python)   PY="$2"; shift 2 ;;
    --script)   SCRIPT="$2"; shift 2 ;;
    --jobs)     JOBS="$2"; shift 2 ;;
    -h|--help)  usage; exit 0 ;;
    --)         shift; break ;;
    -*)
      echo "Unknown option: $1" >&2
      usage; exit 1 ;;
    *)
      echo "Unexpected argument: $1" >&2
      usage; exit 1 ;;
  esac
done

SRC_ROOT="${SRC_ROOT%/}"
OUT_ROOT="${OUT_ROOT%/}"

if [[ ! -d "$SRC_ROOT" ]]; then
  echo "[ERROR] SRC_ROOT not found: $SRC_ROOT" >&2
  exit 1
fi

echo "[INFO] SRC_ROOT = $SRC_ROOT"
echo "[INFO] OUT_ROOT = $OUT_ROOT"
echo "[INFO] GRID     = ${GRID_COL}x${GRID_ROW}, max_dim=${MAX_DIM}"
[[ $NO_RENDER -eq 1 ]] && echo "[INFO] Render   = OFF" || echo "[INFO] Render   = ON"
echo "[INFO] Jobs     = $JOBS"
echo "[INFO] Script   = $SCRIPT"
echo "[INFO] Python   = $PY"

# Export config for subshells spawned by xargs
export SRC_ROOT OUT_ROOT PY SCRIPT GRID_COL GRID_ROW MAX_DIM NO_RENDER

# ------- scan all segment mp4s and process in parallel -------
# Only segments, ignores other mp4s if any
find "$SRC_ROOT" -type f -name 'segment_*.mp4' -print0 \
  | sort -z \
  | xargs -0 -n1 -P "$JOBS" -I{} bash -c '
    set -euo pipefail
    IFS=$'\''\n\t'\''
    VID="$1"

    # Mirror relative path under OUT_ROOT, swap .mp4 -> .npy
    rel="${VID#"$SRC_ROOT/"}"          # e.g. tea_u1.../segment_004.mp4
    out_rel="${rel%.mp4}.npy"          # e.g. tea_u1.../segment_004.npy
    OUT_NPY="$OUT_ROOT/$out_rel"

    mkdir -p "$(dirname "$OUT_NPY")"

    # Skip if already exists
    if [[ -f "$OUT_NPY" ]]; then
      echo "[SKIP] exists → $OUT_NPY"
      exit 0
    fi

    echo "[RUN] $VID -> $OUT_NPY"

    if [[ "$NO_RENDER" -eq 1 ]]; then
      "$PY" "$SCRIPT" \
        --video "$VID" \
        --grid_col "$GRID_COL" \
        --grid_row "$GRID_ROW" \
        --max_dim "$MAX_DIM" \
        --save_tracks_npy "$OUT_NPY" \
        --no_render --out none
    else
      "$PY" "$SCRIPT" \
        --video "$VID" \
        --grid_col "$GRID_COL" \
        --grid_row "$GRID_ROW" \
        --max_dim "$MAX_DIM" \
        --save_tracks_npy "$OUT_NPY"
    fi
  ' _ {}

echo "[DONE] all segments processed."
