#!/bin/sh
# usage: cached.sh FILE.bend CACHE.json [CPU_SECONDS]
# One bend-cache --check-only run of FILE under a CPU limit (default 600 s),
# measured with /usr/bin/time -l. Prints one line:
#   file status real user sys maxrss_bytes checked skipped kept
# The checker output is kept beside FILE as FILE.out.
set -u
proj=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
T=$proj/../artifacts/toolchains/bend2
f=$(CDPATH= cd -- "$(dirname -- "$1")" && pwd)/$(basename -- "$1")
cache=$(CDPATH= cd -- "$(dirname -- "$2")" && pwd)/$(basename -- "$2"); cpu=${3:-600}
out=$f.out
(
  ulimit -t "$cpu"
  cd "$proj" && BEND_NO_TELEMETRY=1 /usr/bin/time -l bun --no-env-file --config=scripts/bunfig.toml --no-install \
    "$T/tools/bend-cache/src/cache.ts" "$f" --cache "$cache" --bend "$T/bend2" --stats
) > "$out" 2>&1
status=FAIL; grep -Fxq 'ALL PROOFS CHECK' "$out" && status=OK
real=$(awk '/ real /{print $1}' "$out"); user=$(awk '/ real /{print $3}' "$out"); sys=$(awk '/ real /{print $5}' "$out")
rss=$(awk '/maximum resident set size/{print $1}' "$out")
st=$(sed -n 's/^bend-cache: checked \([0-9]*\), skipped \([0-9]*\), traces kept \([0-9]*\)$/checked=\1 skipped=\2 kept=\3/p' "$out")
echo "$(basename -- "$f") $status real=$real user=$user sys=$sys maxrss=$rss $st"
exit 0
