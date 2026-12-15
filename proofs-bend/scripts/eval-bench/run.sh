#!/bin/sh
# Rerun every w2 checker-throughput measurement, one check at a time, in the
# foreground. Each line of output: file status real user sys maxrss(bytes).
# Usage: scripts/eval-bench/run.sh [item ...]   items: 1 2 3 4 (default all)
# The long checks (step_nat_1e7 about 4 CPU minutes, search_all about 3,
# the whole-family sets) take minutes each; nothing runs in the background.
set -eu
src=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
# The generators write beside themselves, so they are copied to an ignored
# directory first: EVAL_OUT, default artifacts/director/eval-bench. The generated
# files import ../../../proofs-bend/Tetris/..., so EVAL_OUT must be three levels
# below the repository root.
EVAL_PROJ=$(CDPATH= cd -- "$src/../.." && pwd); export EVAL_PROJ
here=${EVAL_OUT:-$EVAL_PROJ/../artifacts/director/eval-bench}
mkdir -p "$here"
cp "$src"/gen.py "$src"/gen4.py "$src"/flush.py "$src"/roots.py "$src"/measure.sh "$here"/
# two hand-written checks, kept as .txt so the hole and entry scans skip them
cp "$src"/nflush_check.bend.txt "$here"/nflush_check.bend
cp "$src"/base0.bend.txt "$here"/base0.bend
FAMILY=${FAMILY:-$EVAL_PROJ/../artifacts/director/witness/sky6e-k127-family.txt}; export FAMILY
cd "$here"
items=${*:-1 2 3 4}

python3 -I gen.py > /dev/null
m() { ./measure.sh "$@"; }

for item in $items; do
  case $item in
    1)
      m base0.bend
      for f in step_nat_1e4 step_nat_1e5 step_nat_1e6 step_nat_1e7 \
               step_u32_1e3 step_u32_1e4 step_u32_1e5; do m $f.bend; done
      ;;
    2)
      m nflush_check.bend
      for f in walk_1e3 walk_1e4 walk_1e5 walk_3e5; do m $f.bend; done
      ;;
    3)
      for f in search_one search_mid search_all; do m $f.bend; done
      ;;
    4)
      # kind N rounds [P] [nosize]: rounds 0 = literal and size law only;
      # rounds R = R x 1000 queries. P is the bucket prefix length.
      while read -r kind n r p ns; do
        export BUCKET_P=${p:-5}
        if [ "${ns:-}" = nosize ]; then export NOSIZE=1; else unset NOSIZE || :; fi
        f=$(python3 -I gen4.py "$kind" "$n" "$r" | tail -1 | cut -d' ' -f1)
        m "$f"
      done <<'LIST'
bs 1e3 0
bs 1e3 1
fold 1e3 0
fold 1e4 0
rope 1e4 0
rope 1e5 0
str 1e4 0
str 1e5 0
trie 1e3 0
trie 1e4 0
trie 1e5 0
trie 1e4 100
bst 1e3 0
bst 1e4 0
bst 1e5 0
bst 3e5 0
bst 1e4 100
bst 1e5 100
bucket 1e4 0 5
bucket 1e4 100 5
bucket 1e5 0 5
bucket 1e5 100 5
bucket 1e6 0 5
bucket 1e6 10 5
bucket 1e6 0 6
bucket 1e6 10 6
bucket 1e6 0 7
bucket 1e6 10 7
bucket 4628646 0 7 nosize
bucket 4628646 10 7 nosize
bucket 4628646 100 7 nosize
LIST
      ;;
  esac
done
