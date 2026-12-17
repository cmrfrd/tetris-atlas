#!/bin/sh
# Rerun the bend-cache scale measurements (about 25 CPU minutes, at most three
# checks at once). Writes under CACHE_OUT (default artifacts/worker-1/cache-scale).
# Each line: file status real user sys maxrss checked skipped kept.
set -eu
src=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
out=${CACHE_OUT:-$src/../../../artifacts/worker-1/cache-scale}
c=$src/cached.sh; w=$src/warm.sh
# 1,000 parts of about 0.5 s each; 1..200 one after another into one cache,
# 201..1000 in three parallel streams into separate caches, then merged.
d=$out/r1; python3 -I "$src/gen.py" "$d" 1000 30000 50 200 1000
"$w" "$d" "$d/A.json" 1 200 | tail -1
for n in 50 200; do "$c" "$d/Join$n.bend" "$d/A.json" 300; done
cp "$d/A.json" "$d/B1.json"; cp "$d/A.json" "$d/B2.json"; cp "$d/A.json" "$d/B3.json"
"$w" "$d" "$d/B1.json" 201 467 > "$d/b1.log" & "$w" "$d" "$d/B2.json" 468 734 > "$d/b2.log" &
"$w" "$d" "$d/B3.json" 735 1000 > "$d/b3.log" & wait
python3 -I "$src/merge.py" "$d/M.json" "$d/A.json" "$d/B1.json" "$d/B2.json" "$d/B3.json"
"$c" "$d/Join1000.bend" "$d/M.json" 300; "$c" "$d/Join1000.bend" "$d/M.json" 300
"$c" "$d/Join50.bend" "$d/cold.json" 300
# 5,000 cheap parts checked in five batch roots, then the 5,000-part Join.
d=$out/r5k; BATCH=1000 python3 -I "$src/gen.py" "$d" 5000 300 5000
for j in 1 2 3 4 5; do "$c" "$d/Batch$j.bend" "$d/c.json" 300; done
"$c" "$d/Join5000.bend" "$d/c.json" 300; "$c" "$d/Join5000.bend" "$d/c.json" 300
