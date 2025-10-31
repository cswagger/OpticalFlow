#!/usr/bin/env bash
set -euo pipefail

ROOT="/tmp2/b11902027/Phys-AD-Overlay-No-Mask"

# Walk all .mp4 files and emit keys:
#   train -> "obj<TAB>train"
#   test  -> "obj<TAB>test<TAB>anomaly"
find "$ROOT" -type f -name '[0-9][0-9][0-9][0-9].mp4' -print0 |
while IFS= read -r -d '' p; do
  rel="${p#"$ROOT"/}"                 # e.g. ball/test/norm/0000.mp4
  IFS='/' read -r obj tier rest <<<"$rel"

  if [[ "$tier" == "train" ]]; then
    printf "%s\ttrain\n" "$obj"
  elif [[ "$tier" == "test" ]]; then
    anomaly="$(printf "%s" "$rel" | cut -d/ -f3)"
    [[ -z "$anomaly" ]] && anomaly="-"
    printf "%s\ttest\t%s\n" "$obj" "$anomaly"
  fi
done |
# Aggregate and sort
sort | uniq -c |
# Pretty print and compute grand total
awk '
{
  count = $1
  obj   = $2
  tier  = $3
  if (tier == "train") {
    printf "%s %s %d\n", obj, tier, count
  } else {
    anomaly = $4
    printf "%s %s %s %d\n", obj, tier, anomaly, count
  }
  total += count
}
END {
  printf "TOTAL %d\n", total
}'
