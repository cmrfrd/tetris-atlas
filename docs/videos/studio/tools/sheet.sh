#!/bin/sh
# Lay the stills of a project side by side for a look, in frame order.
# Usage: tools/sheet.sh <project> [out name]
# The stills are the PNGs the editor writes to output/still/<project>/ when a
# single frame is rendered. Frame 0 is skipped: the first still asked of a
# freshly loaded page comes out at the wrong frame, so that request is spent
# on frame 0.
set -e
cd "$(dirname "$0")/.."
project=$1; name=${2:-$1}
inputs=""; scaled=""; n=0
for still in $(ls "output/still/$project"/*.png | sort); do
  case "$still" in */000000.png) continue ;; esac
  inputs="$inputs -i $still"
  scaled="$scaled[$n]scale=960:-1[s$n];"
  n=$((n + 1))
done
if [ $((n % 2)) -eq 1 ]; then
  inputs="$inputs -f lavfi -i color=white:s=960x540"; scaled="$scaled[$n]null[s$n];"; n=$((n + 1))
fi
layout=""; places=""; i=0
while [ $i -lt $n ]; do
  layout="$layout[s$i]"; places="$places$((i % 2 * 960))_$((i / 2 * 540))|"; i=$((i + 1))
done
mkdir -p output/sheets
ffmpeg -y -v error $inputs -filter_complex "${scaled}${layout}xstack=inputs=$n:layout=${places%|}" -frames:v 1 "output/sheets/$name.png"
echo "output/sheets/$name.png: $n frames"
