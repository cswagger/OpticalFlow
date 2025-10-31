#!/usr/bin/env bash
set -euo pipefail
IFS=$'\n\t'

# ------- config (change defaults here or via flags) -------
SRC_ROOT="/tmp2/b11902027/phys-ad"
OUT_ROOT="/tmp2/b11902027/Phys-AD-Grid-Tracks"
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
Usage: $(basename "$0") [options] <object1> [object2 ...]
Examples:
  $(basename "$0") ball clock
  $(basename "$0") --src /tmp2/b11902027/phys-ad --out /tmp2/b11902027/Phys-AD-Grid-Tracks ball gear
  $(basename "$0") --jobs 8 ball gear

Options:
  --src DIR       Source root (default: $SRC_ROOT)
  --out DIR       Output root (default: $OUT_ROOT)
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
ARGS=()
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
      ARGS+=("$1"); shift ;;
  esac
done
OBJS=("${ARGS[@]:-}")

if [[ ${#OBJS[@]} -eq 0 ]]; then
  echo "Error: please pass at least one object name (e.g., ball clock)." >&2
  usage; exit 1
fi

SRC_ROOT="${SRC_ROOT%/}"
OUT_ROOT="${OUT_ROOT%/}"

echo "[INFO] SRC_ROOT = $SRC_ROOT"
echo "[INFO] OUT_ROOT = $OUT_ROOT"
echo "[INFO] Objects  = ${OBJS[*]}"
echo "[INFO] GRID     = ${GRID_COL}x${GRID_ROW}, max_dim=${MAX_DIM}"
[[ $NO_RENDER -eq 1 ]] && echo "[INFO] Render   = OFF" || echo "[INFO] Render   = ON"
echo "[INFO] Jobs     = $JOBS"

# Export config for subshells spawned by xargs
export SRC_ROOT OUT_ROOT PY SCRIPT GRID_COL GRID_ROW MAX_DIM NO_RENDER

# ------- run for each requested object -------
for OBJ in "${OBJS[@]}"; do
  SRC_DIR="$SRC_ROOT/$OBJ"
  if [[ ! -d "$SRC_DIR" ]]; then
    echo "[WARN] object dir not found, skipping: $SRC_DIR"
    continue
  fi
  echo "[INFO] scanning: $SRC_DIR"

  # Find all mp4s under this object, sorted, null-separated (handles spaces/newlines)
  # Then process in parallel via xargs with -P JOBS
  find "$SRC_DIR" -type f -name '*.mp4' -print0 \
    | sort -z \
    | xargs -0 -n1 -P "$JOBS" -I{} bash -c '
      set -euo pipefail
      IFS=$'\''\n\t'\''
      VID="$1"

      # Build output path (mirror source tree under OUT_ROOT, swap .mp4 -> .npy)
      rel="${VID#"$SRC_ROOT/"}"
      out_rel="${rel%.mp4}.npy"
      OUT_NPY="$OUT_ROOT/$out_rel"
      mkdir -p "$(dirname "$OUT_NPY")"

      # Skip if already exists
      if [[ -f "$OUT_NPY" ]]; then
        echo "[SKIP] exists → $OUT_NPY"
        exit 0
      fi

      # Build python args
      echo "[RUN] $VID"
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
done

echo "[DONE] all selected objects processed."
