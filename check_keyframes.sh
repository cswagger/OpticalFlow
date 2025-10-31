#!/usr/bin/env bash
set -euo pipefail

# =================== Config ===================
ROOT="${1:-/tmp2/b11902027/KeyFrames-No-Arrow}"  # override with first arg
EXPECT="${EXPECT:-8}"                            # expected number of PNGs
DIGITS="${DIGITS:-4}"                            # video-id and filename digits (default 4)
EXPECT_MODE="${EXPECT_MODE:-exact}"              # exact | at_least
VERBOSE="${VERBOSE:-1}"                          # 1=print progress, 0=quiet

FIND_BIN="find"                                  # GNU find (Linux)
re_vid="[0-9]{${DIGITS}}"
re_png=".*/[0-9]{${DIGITS}}\\.png$"

bad=0
ok=0
total=0

log() { [[ "$VERBOSE" == "1" ]] && printf "%s\n" "$*" >&2 || true; }

# ============== Candidate directories ==============
list_video_dirs() {
  # train: <obj>/train/<video_id>
  "$FIND_BIN" "$ROOT" -mindepth 3 -maxdepth 3 -type d \
    -regextype posix-extended \
    -regex ".*/[^/]+/train/${re_vid}$" -print0
  # test: <obj>/test/<type>/<video_id>
  "$FIND_BIN" "$ROOT" -mindepth 4 -maxdepth 4 -type d \
    -regextype posix-extended \
    -regex ".*/[^/]+/test/[^/]+/${re_vid}$" -print0
}

# ============== Count strict 4-digit PNGs ==============
count_pngs() {
  local dir="$1"
  "$FIND_BIN" "$dir" -maxdepth 1 -type f \
    -regextype posix-extended \
    -regex "$re_png" -printf '.' | wc -c
}

# ============== Check one video-id directory ==============
check_dir() {
  local dir="$1"
  local cnt
  cnt=$(count_pngs "$dir")
  ((total++))

  local pass=0
  if [[ "$EXPECT_MODE" == "exact" ]]; then
    (( cnt == EXPECT )) && pass=1
  else
    (( cnt >= EXPECT )) && pass=1
  fi

  if (( pass == 1 )); then
    ((ok++))
    log "OK   $dir (count=${cnt})"
  else
    ((bad++))
    printf "FAIL\t%s\t(count=%d, expected%s=%d)\n" \
      "$dir" "$cnt" \
      $([[ "$EXPECT_MODE" == "at_least" ]] && echo "-min" || echo "") \
      "$EXPECT"

    # Show matching files (if any)
    local have_any
    have_any=$("$FIND_BIN" "$dir" -maxdepth 1 -type f \
      -regextype posix-extended -regex "$re_png" -printf '%f\n' | wc -l || true)
    if (( have_any > 0 )); then
      printf "  matching files:\n"
      "$FIND_BIN" "$dir" -maxdepth 1 -type f \
        -regextype posix-extended -regex "$re_png" -printf '    - %f\n'
    else
      printf "  matching files: (none)\n"
      # If PNGs exist but don’t match the strict pattern, show them:
      local any_png
      any_png=$("$FIND_BIN" "$dir" -maxdepth 1 -type f -name '*.png' -printf '.' | wc -c || true)
      if (( any_png > 0 )); then
        printf "  NOTE: PNGs exist but names are not %d-digit like 0000.png:\n" "$DIGITS"
        "$FIND_BIN" "$dir" -maxdepth 1 -type f -name '*.png' -printf '    - %f\n'
      fi
    fi
    printf "\n"
  fi
}

# ============== Run ==============
log "Scanning ROOT: $ROOT"
dirs_found=0

# Preview candidates (verbose)
if [[ "$VERBOSE" == "1" ]]; then
  echo "Candidate directories (train/test video_id):"
  while IFS= read -r -d '' d; do
    echo "  - $d"
    ((dirs_found++))
  done < <(list_video_dirs)
else
  while IFS= read -r -d '' d; do
    ((dirs_found++))
  done < <(list_video_dirs)
fi

if (( dirs_found == 0 )); then
  echo "No candidate video directories found under: $ROOT"
  exit 2
fi

log "Found ${dirs_found} candidate directories. Checking ($EXPECT_MODE) ${EXPECT} PNGs named [0-9]{${DIGITS}}.png ..."
while IFS= read -r -d '' d; do
  check_dir "$d"
done < <(list_video_dirs)

printf "SUMMARY: OK=%d / TOTAL=%d, FAIL=%d\n" "$ok" "$total" "$bad"
exit $(( bad > 0 ? 1 : 0 ))
