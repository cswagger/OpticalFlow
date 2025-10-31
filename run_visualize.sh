#!/usr/bin/env bash
set -euo pipefail

# ===================== User config =====================
PY=python
VIS="visualize_new.py"
ARROW_INFO="/tmp2/b11902027/OpticalFlow/scaling_info.json"

# Object + split to run
OBJ="${1:-gear}"            # e.g., gear, clock, ball, clip ...
SPLIT_REQ="${2:-both}"      # train | test | both

# Roots
ROOT_VID="/tmp2/b11902027/phys-ad"                 # .../<OBJ>/<SPLIT>/**.mp4
ROOT_TRK="/tmp2/b11902027/Phys-AD-Grid-Tracks"     # .../<OBJ>/<SPLIT>/**.npy
OUT_BASE="/tmp2/b11902027/Phys-AD-Overlay-No-Mask" # base output root (we mirror the input tree here)

# Viz + selection settings
COLOR_BGR="0,140,255"     # B,G,R
ARROW_THICK=3
ARROW_OUTLINE=1
ARROW_MAX_FRAC=0.08       # max arrow length = 8% of width
MIN_VIS_STEP_FRAC=0.03
TRAIL_LEN=15

CHOOSE_FROM_TOP=600
CHOSEN_POINT_NUM=50
FORCE_TOP_N=10

# Anti-flicker
VIS_HYST=0.25
VIS_WARM=2
VIS_COOL=2
VIS_EMA=0.25

# Concurrency (set to 1 if you’re I/O bound)
JOBS="${JOBS:-8}"

# ===================== Helpers =====================
map_tracks_path() {
  local v="$1"                                   # absolute video path
  local rel="${v#"$ROOT_VID/"}"                  # <OBJ>/<SPLIT>/.../name.mp4
  local base_no_ext="${rel%.mp4}"                # <OBJ>/<SPLIT>/.../name
  local t1="$ROOT_TRK/${base_no_ext}.npy"        # default: .../name.npy
  local t2="$ROOT_TRK/${base_no_ext}_tracks.npy" # fallback: .../name_tracks.npy
  if [[ -f "$t1" ]]; then
    echo "$t1"
  elif [[ -f "$t2" ]]; then
    echo "$t2"
  else
    echo ""   # not found
  fi
}

run_one() {
  local v="$1"

  # Relative path under ROOT_VID (kept for output mirroring)
  local rel="${v#"$ROOT_VID/"}"        # <OBJ>/<SPLIT>/.../name.mp4
  local base_no_ext="${rel%.mp4}"      # <OBJ>/<SPLIT>/.../name

  # Tracks path
  local tracks
  tracks="$(map_tracks_path "$v")"
  if [[ -z "$tracks" ]]; then
    echo "[SKIP] tracks not found for $rel"
    return 0
  fi

  # Mirror tree under OUT_BASE
  local out_path="$OUT_BASE/$rel"      # <OUT_BASE>/<OBJ>/<SPLIT>/.../name.mp4

  # Skip if exists (comment out to overwrite)
  if [[ -f "$out_path" ]]; then
    echo "[SKIP] exists → $out_path"
    return 0
  fi

  mkdir -p "$(dirname "$out_path")"
  echo "[RUN] $rel  →  $out_path"

  "$PY" "$VIS" \
    --video "$v" \
    --tracks_npy "$tracks" \
    --out "$out_path" \
    --mode trails_arrows --trail_len "$TRAIL_LEN" \
    --color_mode fixed --fixed_bgr "$COLOR_BGR" \
    --arrow_thick "$ARROW_THICK" --arrow_outline_thick "$ARROW_OUTLINE" \
    --arrow_max_frac "$ARROW_MAX_FRAC" \
    --min_vis_step_frac "$MIN_VIS_STEP_FRAC" \
    --arrow_info_json "$ARROW_INFO" \
    --choose_from_top "$CHOOSE_FROM_TOP" \
    --chosen_point_num "$CHOSEN_POINT_NUM" \
    --vis_hysteresis "$VIS_HYST" \
    --vis_warmup "$VIS_WARM" \
    --vis_cooldown "$VIS_COOL" \
    --vis_ema "$VIS_EMA" \
    --force_top_n "$FORCE_TOP_N"
}

# Export for GNU parallel
export PY VIS ARROW_INFO ROOT_VID ROOT_TRK OUT_BASE \
       COLOR_BGR ARROW_THICK ARROW_OUTLINE ARROW_MAX_FRAC MIN_VIS_STEP_FRAC \
       TRAIL_LEN CHOOSE_FROM_TOP CHOSEN_POINT_NUM FORCE_TOP_N \
       VIS_HYST VIS_WARM VIS_COOL VIS_EMA JOBS
export -f map_tracks_path run_one

# ===================== Main =====================
declare -a SPLITS
if [[ "$SPLIT_REQ" == "both" ]]; then
  SPLITS=(train test)
else
  SPLITS=("$SPLIT_REQ")
fi

for SPLIT in "${SPLITS[@]}"; do
  echo "[INFO] Object=$OBJ  Split=$SPLIT"
  echo "[INFO] Output base -> $OUT_BASE"
  mkdir -p "$OUT_BASE/$OBJ/$SPLIT" || true

  # Build the file list for this split
  mapfile -t VIDEOS < <(find "$ROOT_VID/$OBJ/$SPLIT" -type f -name '*.mp4' | sort)
  if [[ "${#VIDEOS[@]}" -eq 0 ]]; then
    echo "[WARN] No videos found under $ROOT_VID/$OBJ/$SPLIT"
    continue
  fi
  echo "[INFO] Found ${#VIDEOS[@]} videos."

  # Run (parallel if available)
  if command -v parallel >/dev/null 2>&1; then
    parallel -j "$JOBS" run_one {} ::: "${VIDEOS[@]}"
  else
    for v in "${VIDEOS[@]}"; do
      run_one "$v"
    done
  fi

  echo "[DONE] Split $SPLIT → $OUT_BASE/$OBJ/$SPLIT"
done

echo "All done."
