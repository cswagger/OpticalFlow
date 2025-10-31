#!/usr/bin/env bash
set -euo pipefail

# ===================== Roots (edit if paths differ) =====================
TRACKS_ROOT="/tmp2/b11902027/Phys-AD-Grid-Tracks"
VIDEO_ROOT="/tmp2/b11902027/phys-ad"
FRAMES_ROOT="/tmp2/b11902027/KeyFrames-No-Mask"
INFO_ROOT="/tmp2/b11902027/KeyFrame-Info-No-Mask"

SELECT_SCRIPT="/tmp2/b11902027/OpticalFlow/select_key_frame.py" # adjust if needed
PYTHON_BIN="python"                                             # path to Python

# ===================== Selection parameters =====================
FRAME_NUM=8
SHOULDER_REL=0.5
SMOOTH_WIN=8
AGG="mean"
MIN_DIST=4
NUM_PEAKS=3
NUM_VALLEYS=2
PRIORITY="start_end,peaks,valleys,shoulders,midpoints"

# ===================== Parallelism =====================
NUM_JOBS="${NUM_JOBS:-6}"  # if >1 uses GNU parallel

# ===================== Object filters (optional) =====================
OBJECTS=()

usage() {
  cat <<'EOF'
Usage: run_keyframes.sh [OPTIONS] [OBJECT ...]
Filter by object folder(s) under TRACKS_ROOT. If none are given, process all.

Options:
  -o, --object NAME     Add an object name to process (can repeat)
      --objects=A,B,C   Comma-separated object names
  -h, --help            Show this help

Environment:
  NUM_JOBS              If >1, use GNU parallel with that many jobs
EOF
}

# --------------------- Parse CLI ---------------------
while [[ $# -gt 0 ]]; do
  case "$1" in
    -o|--object)
      [[ $# -lt 2 ]] && { echo "ERROR: $1 requires a value"; exit 2; }
      OBJECTS+=("$2"); shift 2;;
    --objects=*)
      IFS=',' read -r -a _objs <<< "${1#*=}"
      OBJECTS+=("${_objs[@]}"); shift;;
    -h|--help)
      usage; exit 0;;
    -*)
      echo "ERROR: Unknown option: $1"; usage; exit 2;;
    *)
      OBJECTS+=("$1"); shift;;
  esac
done

# --------------------- Build search roots ---------------------
SEARCH_ROOTS=()
if [[ ${#OBJECTS[@]} -gt 0 ]]; then
  for obj in "${OBJECTS[@]}"; do
    obj="${obj#/}"
    if [[ -d "${TRACKS_ROOT}/${obj}" ]]; then
      SEARCH_ROOTS+=("${TRACKS_ROOT}/${obj}")
    else
      echo "[WARN] Object '${obj}' not found under ${TRACKS_ROOT}; skipping."
    fi
  done
  if [[ ${#SEARCH_ROOTS[@]} -eq 0 ]]; then
    echo "[ERROR] No valid object folders found under ${TRACKS_ROOT}."
    exit 1
  fi
else
  SEARCH_ROOTS=("${TRACKS_ROOT}")
fi

# --------------------- Build job list ---------------------
# Each job line: <tracks_npy>\t<video_mp4>\t<frames_dir>\t<info_dir>
build_jobs() {
  find "${SEARCH_ROOTS[@]}" -type f -name "*.npy" | sort | while read -r npy; do
    # Make rel path under TRACKS_ROOT and drop either suffix: .npy OR _tracks.npy
    rel="${npy#${TRACKS_ROOT}/}"          # e.g., ball/test/norm/0034.npy
    base="${rel%.npy}"                    # -> ball/test/norm/0034
    base="${base%_tracks}"                # also handles .../0034_tracks.npy -> .../0034

    # Expect: <obj>/<split>/.../<clip>
    IFS='/' read -r -a parts <<< "${base}"
    if [[ ${#parts[@]} -lt 3 ]]; then
      echo "[WARN] Unexpected path (skip): $rel"
      continue
    fi
    obj="${parts[0]}"
    split="${parts[1]}"

    subpath="${base#${obj}/${split}/}"    # .../norm/0034  OR  0044  OR subdir/0044

    # Mirror structure for video + outputs
    video="${VIDEO_ROOT}/${obj}/${split}/${subpath}.mp4"
    frames_dir="${FRAMES_ROOT}/${obj}/${split}/${subpath}"
    info_dir="${INFO_ROOT}/${obj}/${split}/${subpath}"

    printf "%s\t%s\t%s\t%s\n" "$npy" "$video" "$frames_dir" "$info_dir"
  done
}

mapfile -t JOBS < <(build_jobs)
if [[ "${#JOBS[@]}" -eq 0 ]]; then
  echo "No .npy files under ${SEARCH_ROOTS[*]}."
  exit 1
fi

# --------------------- Worker ---------------------
run_one() {
  local tracks="$1" video="$2" frames_dir="$3" info_dir="$4"

  if [[ ! -f "$video" ]]; then
    echo "[SKIP] Missing video: $video (for tracks: $tracks)"
    return 0
  fi

  # Decide outputs before creating dirs
  local out_plot="${info_dir}/optical_flow_and_chosen_frame.png"
  local out_json="${info_dir}/chosen_frames.json"

  # ---- Skip if outputs already exist ----
  if [[ -f "$out_json" ]] && ls -1 "${frames_dir}/"*.png >/dev/null 2>&1; then
    echo "[SKIP] JSON and frames already exist → $info_dir / $frames_dir"
    return 0
  fi


  # Only create dirs if we're going to run
  mkdir -p "$frames_dir" "$info_dir"

  echo "[RUN] $(basename "$tracks") → $frames_dir"

  "${PYTHON_BIN}" "${SELECT_SCRIPT}" \
    --tracks_npy "${tracks}" \
    --dump_json "${out_json}" \
    --plot "${out_plot}" \
    --frame_num "${FRAME_NUM}" \
    --shoulder_rel "${SHOULDER_REL}" \
    --smooth_win "${SMOOTH_WIN}" \
    --agg "${AGG}" \
    --min_dist "${MIN_DIST}" \
    --num_peaks "${NUM_PEAKS}" \
    --num_valleys "${NUM_VALLEYS}" \
    --priority "${PRIORITY}" \
    --video "${video}" \
    --save_dir "${frames_dir}"

  # Rename: "######-label.png" → "####.png" (4-digit zero-padded)
  shopt -s nullglob
  for f in "${frames_dir}"/*.png; do
    base="${f##*/}"              # e.g., 000123-peak.png
    name_no_ext="${base%.png}"   # 000123-peak
    number="${name_no_ext%%-*}"  # 000123
    if [[ "$number" =~ ^[0-9]+$ ]]; then
      num=$((10#$number))
      new="${frames_dir}/$(printf "%04d" "$num").png"
      if [[ "$f" != "$new" ]]; then
        mv -n -- "$f" "$new"
      fi
    fi
  done
}

export -f run_one
export TRACKS_ROOT VIDEO_ROOT FRAMES_ROOT INFO_ROOT SELECT_SCRIPT PYTHON_BIN
export FRAME_NUM SHOULDER_REL SMOOTH_WIN AGG MIN_DIST NUM_PEAKS NUM_VALLEYS PRIORITY

# --------------------- Execute ---------------------
if [[ "${NUM_JOBS}" -gt 1 ]]; then
  if ! command -v parallel >/dev/null 2>&1; then
    echo "[ERROR] GNU parallel not found. Install it or run with NUM_JOBS=1."
    exit 1
  fi
  printf "%s\n" "${JOBS[@]}" | parallel -j"${NUM_JOBS}" --colsep '\t' run_one {1} {2} {3} {4}
else
  for line in "${JOBS[@]}"; do
    IFS=$'\t' read -r npy video frames info <<<"$line"
    run_one "$npy" "$video" "$frames" "$info"
  done
fi

echo "[DONE] Frames → ${FRAMES_ROOT}   |   Plots/JSON → ${INFO_ROOT}"
