#!/usr/bin/env bash
set -euo pipefail
IFS=$'\n\t'

# ========== Defaults (override via flags) ==========
IN_ROOT="/tmp2/b11902027/Phys-AD-Grid-Tracks"   # where your tracks/series live
OUT_ROOT="./Motion-Plots"                       # where PNGs will be written (mirrors structure)
SCRIPT="./plot_motion.py"                       # your Python script path
PYTHON_BIN="${PYTHON_BIN:-python}"              # or absolute python path
AGG="median"                                    # median | mean | sum
MODE="smooth"                                   # raw | smooth | both
SMOOTH_WIN=7
DPI=160
VALUE_FMT="%.3f"
JOBS=4                                          # >1 uses GNU parallel if available
OVERWRITE=0                                     # 1 = overwrite existing PNGs
EXTS="npy,csv,txt"                              # which extensions to scan
VERBOSE=1

usage() {
  cat <<'EOF'
Usage: ./run_plot_motion.sh [options]

Options:
  --in-root PATH         Root directory containing inputs (default: /tmp2/b11902027/Phys-AD-Grid-Tracks)
  --out-root PATH        Output root (mirrors input structure) (default: ./Motion-Plots)
  --script PATH          Path to plot_motion.py (default: ./plot_motion.py)
  --python PATH          Python executable (default: $PYTHON_BIN or 'python')
  --agg {median,mean,sum}      Aggregation for tracks -> 1D (default: median)
  --mode {raw,smooth,both}     Which series to draw (default: smooth)
  --smooth-win INT       Smoothing window (odd) (default: 7)
  --dpi INT              Output DPI (default: 160)
  --value-fmt STR        Printf-style format (default: "%.3f")
  --exts LIST            Comma-separated extensions to search (default: npy,csv,txt)
  --jobs INT             Parallel jobs (requires GNU parallel) (default: 1)
  --overwrite            Overwrite existing PNGs (default: off)
  --quiet                Less logging
  -h|--help              Show this help

Env:
  PYTHON_BIN=/abs/path/to/python   # alternative way to set Python
Notes:
  * Sets MPLBACKEND=Agg for headless rendering.
  * Output path is OUT_ROOT/<relative-input-path-without-ext>.png
EOF
}

# ========== Parse flags ==========
while [[ $# -gt 0 ]]; do
  case "$1" in
    --in-root)       IN_ROOT="$2"; shift 2 ;;
    --out-root)      OUT_ROOT="$2"; shift 2 ;;
    --script)        SCRIPT="$2"; shift 2 ;;
    --python)        PYTHON_BIN="$2"; shift 2 ;;
    --agg)           AGG="$2"; shift 2 ;;
    --mode)          MODE="$2"; shift 2 ;;
    --smooth-win)    SMOOTH_WIN="$2"; shift 2 ;;
    --dpi)           DPI="$2"; shift 2 ;;
    --value-fmt)     VALUE_FMT="$2"; shift 2 ;;
    --exts)          EXTS="$2"; shift 2 ;;
    --jobs)          JOBS="$2"; shift 2 ;;
    --overwrite)     OVERWRITE=1; shift 1 ;;
    --quiet)         VERBOSE=0; shift 1 ;;
    -h|--help)       usage; exit 0 ;;
    *) echo "Unknown arg: $1"; usage; exit 1 ;;
  esac
done

# ========== Checks ==========
[[ -d "$IN_ROOT" ]] || { echo "IN_ROOT not found: $IN_ROOT" >&2; exit 1; }
[[ -f "$SCRIPT" ]]  || { echo "SCRIPT not found: $SCRIPT" >&2; exit 1; }
mkdir -p "$OUT_ROOT"

# Headless matplotlib
export MPLBACKEND=Agg

# Build find predicates for extensions
IFS=',' read -r -a _exts <<< "$EXTS"
find_pred=()
for e in "${_exts[@]}"; do
  e="${e#.}"  # strip leading dot if present
  find_pred+=( -o -iname "*.${e}" )
done
# remove first leading -o
find_cmd=( find "$IN_ROOT" -type f \( "${find_pred[@]:1}" \) )

# Collect files
mapfile -t FILES < <("${find_cmd[@]}" | sort)
[[ ${#FILES[@]} -gt 0 ]] || { echo "No input files with extensions: $EXTS under $IN_ROOT"; exit 0; }

# Helper: relative path portable fallback
relpath() {
  # $1: absolute or relative path
  # prints path relative to IN_ROOT
  local p="$1"
  # strip leading IN_ROOT/
  p="${p#"$IN_ROOT"/}"
  echo "$p"
}

# Render one file
render_one() {
  local f="$1"
  local rp out_png out_dir
  rp="$(relpath "$f")"
  out_png="$OUT_ROOT/${rp%.*}.png"
  out_dir="$(dirname "$out_png")"
  mkdir -p "$out_dir"

  if [[ $OVERWRITE -eq 0 && -f "$out_png" ]]; then
    [[ $VERBOSE -eq 1 ]] && echo "[skip] $out_png exists"
    return 0
  fi

  [[ $VERBOSE -eq 1 ]] && echo "[run ] $(basename "$SCRIPT") --input '$f' -> '$out_png'"

  "$PYTHON_BIN" "$SCRIPT" \
    --input "$f" \
    --agg "$AGG" \
    --mode "$MODE" \
    --smooth_win "$SMOOTH_WIN" \
    --dpi "$DPI" \
    --value_fmt "$VALUE_FMT" \
    --out "$out_png"
}

export -f render_one relpath
export IN_ROOT OUT_ROOT SCRIPT PYTHON_BIN AGG MODE SMOOTH_WIN DPI VALUE_FMT OVERWRITE VERBOSE

# ========== Execute (parallel or serial) ==========
if [[ "$JOBS" -gt 1 ]]; then
  if command -v parallel >/dev/null 2>&1; then
    printf "%s\0" "${FILES[@]}" | parallel -0 -j "$JOBS" --no-notice render_one {}
  else
    echo "GNU parallel not found; falling back to serial (install with: conda -n base -c conda-forge mamba parallel OR brew install parallel)" >&2
    for f in "${FILES[@]}"; do render_one "$f"; done
  fi
else
  for f in "${FILES[@]}"; do render_one "$f"; done
fi

[[ $VERBOSE -eq 1 ]] && echo "All done. PNGs in: $OUT_ROOT"
