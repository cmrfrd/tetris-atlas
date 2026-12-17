#!/bin/sh
# Rerun the remembered per-board check benchmarks, one check at a time in the
# foreground (about 3 CPU minutes of checks). Each line: file status real user
# sys maxrss(bytes). PLAN_OUT (default artifacts/worker-1/plan-bench) must be
# three levels below the repository root; FAMILY is the d4 family file.
set -eu
src=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
proj=$(CDPATH= cd -- "$src/../.." && pwd)
out=${PLAN_OUT:-$proj/../artifacts/worker-1/plan-bench}
fam=${FAMILY:-$proj/../artifacts/director/symbolic/smooth/d4/family.txt}
mkdir -p "$out"
cc -O2 -Wall -o "$out/plan_find" "$src/plan_find.c"
# 64 boards, a seeded sample of the family file
python3 -I - "$fam" "$out/sample.txt" <<'EOF'
import random, sys
n = sum(1 for _ in open(sys.argv[1]))
want = set(random.Random(20261217).sample(range(n), 64))
with open(sys.argv[2], "w") as fh:
    fh.writelines(l for i, l in enumerate(open(sys.argv[1])) if i in want)
EOF
"$out/plan_find" "$out/sample.txt" "$fam" 4000 1 > "$out/plans.txt"
g() { python3 -I "$src/gen.py" "$out/plans.txt" "$out" "$@" > /dev/null; }
m() { "$proj/scripts/model-bench/measure.sh" "$out/$1"; }
g base 0 0; m PlanCheckBenchBase.bend
g f1 0 64 16; for s in 0 16 32 48; do m PlanCheckBench_f1_${s}_16.bend; done
g f1all 0 6 6; m PlanCheckBench_f1all_0_6.bend
g f2 0 64 8; for s in 0 8 16 24 32 40 48 56; do m PlanCheckBench_f2_${s}_8.bend; done
for k in f2nomem f2trust f2lit; do g $k 0 16 8; m PlanCheckBench_${k}_0_8.bend; m PlanCheckBench_${k}_8_8.bend; done
g f2p 0 1; m PlanCheckBench_f2p_0_1.bend
