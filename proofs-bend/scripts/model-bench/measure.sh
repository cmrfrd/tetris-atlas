#!/bin/sh
# usage: measure.sh FILE.bend [BUDGET]   (BUDGET defaults to --heavy)
# Runs the repository check script on FILE (any path) and prints one line:
#   file status real_s user_s sys_s maxrss_bytes
# The full checker log is kept beside FILE as FILE.log.
set -u
proj=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
f=$(CDPATH= cd -- "$(dirname -- "$1")" && pwd)/$(basename -- "$1"); budget=${2:---heavy}
out=$f.log
( cd "$proj" && /usr/bin/time -l ./scripts/check.sh "$f" --check-only "$budget" ) > "$out" 2>&1
status=FAIL; grep -Fxq 'ALL PROOFS CHECK' "$out" && status=OK
real=$(awk '/ real /{print $1}' "$out"); user=$(awk '/ real /{print $3}' "$out"); sys=$(awk '/ real /{print $5}' "$out")
rss=$(awk '/maximum resident set size/{print $1}' "$out")
echo "$(basename -- "$f") $status real=$real user=$user sys=$sys maxrss=$rss"
[ "$status" = OK ] || grep -v "^ *[0-9]" "$out" | head -20
log=$(sed -n "s/.*; log: //p" "$out"); [ -n "$log" ] && rm -f "$log"
exit 0
