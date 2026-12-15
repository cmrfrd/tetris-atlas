#!/bin/sh
# usage: measure.sh FILE.bend [BUDGET]   (BUDGET defaults to --heavy)
# Runs the repository check script on FILE and prints one line:
#   file status real_s user_s sys_s maxrss_bytes
set -u
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
proj=${EVAL_PROJ:?set EVAL_PROJ to the proofs-bend directory (run.sh does)}
f=$1; budget=${2:---heavy}
out=$(mktemp "$here/.measure.XXXXXX")
( cd "$proj" && /usr/bin/time -l ./scripts/check.sh "$here/$f" --check-only "$budget" ) > "$out" 2>&1
status=FAIL; grep -Fxq 'ALL PROOFS CHECK' "$out" && status=OK
real=$(awk '/ real /{print $1}' "$out"); user=$(awk '/ real /{print $3}' "$out"); sys=$(awk '/ real /{print $5}' "$out")
rss=$(awk '/maximum resident set size/{print $1}' "$out")
echo "$f $status real=$real user=$user sys=$sys maxrss=$rss"
[ "$status" = OK ] || grep -v "^ *[0-9]" "$out" | head -20
log=$(sed -n "s/.*; log: //p" "$out"); [ -n "$log" ] && rm -f "$log"
rm -f "$out"
