#!/bin/sh
# Director pacing check. Reads the subscription usage snapshot written by the
# Claude Code status line, appends it to artifacts/director/usage.log, and
# prints how many workers the current usage allows.
#   workers=3  normal
#   workers=2  the weekly window is on course to pass 90% before it resets
#   workers=1  on course to pass 100%, or the five-hour window is above 70%
#   workers=0  a window is above 85%: launch nothing until it resets
# Prints workers=unknown when no snapshot exists; see the director skill.
set -eu
. "$(dirname -- "$0")/common.sh"
snapshot="$HOME/.claude/usage-snapshot.json"
log="$REPO_DIR/artifacts/director/usage.log"
mkdir -p "$(dirname -- "$log")"

if [ ! -s "$snapshot" ]; then
    echo "workers=unknown (no usage snapshot)"
    exit 0
fi
# A snapshot without the five-hour window comes from a status update that
# carried partial data; its weekly figure has been wrong, so it is not logged.
jq -c --argjson now "$(date +%s)" 'select(.five_hour != null) | . + {read_at: $now}' "$snapshot" >> "$log"

# Weekly burn since the first log line of this weekly window, in percent per hour.
jq -rs '
  map(select(.five_hour != null))
  | (.[-1]) as $cur
  | ($cur.seven_day // {}) as $week | ($cur.five_hour // {}) as $five
  | [ .[] | select((.seven_day.resets_at // 0) == ($week.resets_at // -1)) ] as $same
  | ($same[0]) as $first
  | (($cur.read_at - $first.read_at) / 3600) as $hours
  | (if $hours > 0.25 then (($week.used_percentage - $first.seven_day.used_percentage) / $hours) else null end) as $rate
  | ((($week.resets_at // $cur.read_at) - $cur.read_at) / 3600) as $left
  | (if $rate == null then null else ($week.used_percentage + $rate * $left) end) as $projected
  | ($five.used_percentage // 0) as $f | ($week.used_percentage // 0) as $w
  | (if $f >= 85 or $w >= 85 then 0
     elif $f >= 70 or ($projected != null and $projected >= 100) then 1
     elif $projected != null and $projected >= 90 then 2
     else 3 end) as $workers
  | "workers=\($workers) five_hour=\($f)% week=\($w)% week_left=\($left | floor)h rate=\(if $rate == null then "n/a" else ($rate * 100 | round / 100 | tostring) + "%/h" end) projected=\(if $projected == null then "n/a" else ($projected | floor | tostring) + "%" end)"
' "$log"
