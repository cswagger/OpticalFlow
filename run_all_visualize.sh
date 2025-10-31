#!/usr/bin/env bash
set -euo pipefail

# ---- roots (edit if your paths differ) ----
VIDEO_ROOT="/tmp2/b11902027/phys-ad"
MASK_ROOT="/tmp2/b11902027/Phys-AD-First-Mask"
FLOW_ROOT="/tmp2/b11902027/Phys-AD-Optical-Flow"
OUT_ROOT="/tmp2/b11902027/Phys-AD-Overlay-Orange"

# Your visualizer script filename (change if yours is called viz_tracks.py)
VIZ_SCRIPT="visualize.py"

# Common visualizer options (copied from your single-file run)
COMMON_OPTS=(
  --auto_select \
  --mode trails_arrows --trail_len 12 --smooth ma5 \
  --color_mode fixed --fixed_bgr 0,140,255 \
  --arrow_thick 3 --arrow_outline_thick 1 --point_outline_thick 1 \
  --arrow_max_frac 0.05 \
  --min_vis_step_frac 0.00008 \
  --arrow_info_json /tmp2/b11902027/OpticalFlow/scaling_ref_train_p95_frac_width.json
)

# Parallelism (set >1 to speed up; 1 = serial)
NUM_JOBS="${NUM_JOBS:-1}"

# ---- function to process one tracks file ----
process_one() {
  local tracks="$1"

  # Rel path inside FLOW_ROOT, e.g. "slide/test/norm/0000_tracks.npy"
  local rel="${tracks#${FLOW_ROOT}/}"

  # Strip "_tracks.npy" to get the stem "slide/test/norm/0000"
  local rel_stem="${rel%_tracks.npy}"

  # Build aligned paths
  local video="${VIDEO_ROOT}/${rel_stem}.mp4"
  local mask="${MASK_ROOT}/${rel_stem}.png"

  # Output path mirrors the same relative folder; filename is just "0000.mp4"
  local out_dir="${OUT_ROOT}/$(dirname "${rel_stem}")"
  local out_file="${out_dir}/$(basename "${rel_stem}").mp4"

  # Skip if inputs missing
  if [[ ! -f "${video}" ]]; then
    echo "[SKIP] video not found: ${video}"
    return 0
  fi
  if [[ ! -f "${mask}" ]]; then
    echo "[SKIP] mask not found: ${mask}"
    return 0
  fi

  mkdir -p "${out_dir}"

  echo "[RUN] ${rel_stem}"
  echo "${out_file}"
  python "${VIZ_SCRIPT}" \
    --video "${video}" \
    --mask  "${mask}" \
    --tracks_npy "${tracks}" \
    --out "${out_file}" \
    "${COMMON_OPTS[@]}"
}

export -f process_one
export VIDEO_ROOT MASK_ROOT FLOW_ROOT OUT_ROOT VIZ_SCRIPT
export -f process_one

# ---- object filtering ----
# Usage: ./run_overlays_by_objects.sh ball clip slide
# If no args are given, process all objects under FLOW_ROOT.
OBJECTS=()
if [[ "$#" -gt 0 ]]; then
  OBJECTS=("$@")
  echo "[INFO] Restricting to objects: ${OBJECTS[*]}"
  # Validate existence
  for obj in "${OBJECTS[@]}"; do
    if [[ ! -d "${FLOW_ROOT}/${obj}" ]]; then
      echo "[WARN] No directory for object '${obj}' under ${FLOW_ROOT}; skipping."
    fi
  done
else
  echo "[INFO] No object list provided; processing ALL objects under ${FLOW_ROOT}"
fi

# ---- gather all *_tracks.npy and run ----
declare -a ALL_TRACKS=()

if [[ "${#OBJECTS[@]}" -gt 0 ]]; then
  # Only within the named objects
  for obj in "${OBJECTS[@]}"; do
    if [[ -d "${FLOW_ROOT}/${obj}" ]]; then
      while IFS= read -r -d '' f; do
        ALL_TRACKS+=("$f")
      done < <(find "${FLOW_ROOT}/${obj}" -type f -name "*_tracks.npy" -print0)
    fi
  done
else
  # All objects
  while IFS= read -r -d '' f; do
    ALL_TRACKS+=("$f")
  done < <(find "${FLOW_ROOT}" -type f -name "*_tracks.npy" -print0)
fi

# Sort the list
IFS=$'\n' ALL_TRACKS=($(sort <<<"${ALL_TRACKS[*]}"))
unset IFS

if [[ "${#ALL_TRACKS[@]}" -eq 0 ]]; then
  echo "No tracks found (pattern *_tracks.npy)."
  exit 1
fi

echo "[INFO] Found ${#ALL_TRACKS[@]} tracks."

if [[ "${NUM_JOBS}" -gt 1 ]]; then
  # Requires GNU parallel
  printf "%s\n" "${ALL_TRACKS[@]}" | parallel -j"${NUM_JOBS}" process_one {}
else
  for t in "${ALL_TRACKS[@]}"; do
    process_one "${t}"
  done
fi

echo "[DONE] Wrote overlays under: ${OUT_ROOT}"
