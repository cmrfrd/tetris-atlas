#!/bin/sh
# Run Bend entry checks in parallel waves, reporting per-entry time.
# Usage: CHECK_JOBS=4 check-entries.sh ENTRY...
# Exits nonzero if any entry fails; prints failing logs inline.
set -eu

dir=$(dirname -- "$0")
jobs=${CHECK_JOBS:-4}
case "$jobs" in
  ''|*[!0-9]*|0) echo "invalid CHECK_JOBS value: $jobs" >&2; exit 2 ;;
esac

tmp=$(mktemp -d "${TMPDIR:-/tmp}/bend-check-entries.XXXXXX")
trap 'rm -rf "$tmp"' EXIT HUP INT TERM

i=0
pids=""
fail=0
for entry in "$@"; do
  i=$((i + 1))
  idx=$i
  echo "$(date +%s)" > "$tmp/$idx.start"
  sh -c '"$1" "$2" > "$3" 2>&1; echo $? > "$4"; date +%s > "$5"' \
    sh "$dir/check.sh" "$entry" "$tmp/$idx.log" "$tmp/$idx.rc" "$tmp/$idx.end" &
  pids="$pids $!"
  if [ "$((i % jobs))" -eq 0 ]; then
    # shellcheck disable=SC2086
    for pid in $pids; do wait "$pid" || true; done
    pids=""
  fi
done
# shellcheck disable=SC2086
for pid in $pids; do wait "$pid" || true; done

i=0
for entry in "$@"; do
  i=$((i + 1))
  rc=$(cat "$tmp/$i.rc")
  elapsed=$(($(cat "$tmp/$i.end") - $(cat "$tmp/$i.start")))
  if [ "$rc" -eq 0 ]; then
    echo "ok   $entry (${elapsed}s)"
  else
    echo "FAIL $entry (${elapsed}s)"
    cat "$tmp/$i.log"
    fail=1
  fi
done
exit "$fail"
