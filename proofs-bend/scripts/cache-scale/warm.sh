#!/bin/sh
# usage: warm.sh DIR CACHE FROM TO
# Checks DIR/CheckK.bend for K = FROM..TO one after another, each in its own
# bend-cache process writing CACHE, and prints cached.sh's line for each.
set -u
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
dir=$1; cache=$2; k=$3; to=$4
while [ "$k" -le "$to" ]; do
  "$here/cached.sh" "$dir/Check$k.bend" "$cache" 60
  k=$((k + 1))
done
