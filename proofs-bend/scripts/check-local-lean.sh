#!/bin/sh
# Run inside the pinned Lake environment. Arguments are a source directory,
# dependency modules in import order, then the proof entry to check.
set -eu
source_dir=$1
shift
modules=$(mktemp -d)
trap 'rm -rf "$modules"' EXIT
export LEAN_PATH="$modules${LEAN_PATH:+:$LEAN_PATH}"
while [ "$#" -gt 1 ]; do
    lean -R "$source_dir" -o "$modules/$1.olean" "$source_dir/$1.lean"
    shift
done
lean -R "$source_dir" "$source_dir/$1.lean"
