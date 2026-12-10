#!/bin/sh
# Build and run the closed-family producer or its independent replay under a
# wall, CPU and resident-memory watchdog. Every run is one resumable slice:
# the producer reads and writes checkpoints, so a stopped slice loses at most
# the work since its last checkpoint.
#
#   run-family-search.sh walk   NAME H K MID BEAM BUDGET STRICT WIDTH SECONDS
#   run-family-search.sh prune  NAME H K MID BEAM BUDGET WIDTH SECONDS [SEED]
#   run-family-search.sh sample NAME SEED H K MID BEAM BUDGET WIDTH N RNG
#   run-family-search.sh bench  NAME H K MID BEAM BUDGET STRICT WIDTH COUNT
#   run-family-search.sh grow   NAME H K MID BEAM BUDGET CAP ORDER WIDTH SECONDS
#   run-family-search.sh plan   NAME MID BEAM BUDGET LANE WIDTH IN N RNG [H K]
#   run-family-search.sh grow-plan NAME H K MID BEAM BUDGET CAP ORDER WIDTH SECONDS PBEAM PBUDGET LANE
#   run-family-search.sh probe  NAME H K MID BEAM BUDGET CAP PMID PBEAM PBUDGET LANE WIDTH IN N RNG STYLE
#   run-family-search.sh grow-guided NAME H K MID BEAM BUDGET CAP ORDER WIDTH SECONDS PMID PBEAM PBUDGET LANE
#   run-family-search.sh table  NAME H K MID BEAM BUDGET WIDTH ROOTS LANDING [PLANS PMID]
#   run-family-search.sh layer  NAME H K MID BEAM BUDGET CAP PMID PBEAM PBUDGET LANE TRIES WIDTH ROOTS EARLIER SECONDS
#   run-family-search.sh plan-tree NAME TH TK TB MID PBEAM PBUDGET LANE MS DS BUDGET WIDTH IN N RNG ROUNDS RN SECONDS
#   run-family-search.sh replay NAME [BEAM [BUDGET [WIDTH [LIMIT]]]]
#
# MID may be M or M/I: I limits the holes of every board entered before the
# last piece of a bag (default: no limit). BEAM may be B (one depth-first
# search at beam B, 0 = all placements) or wB: iterative widening at beam
# 1, 2, 4, ... up to B (w0: up to all placements, after 16), each stage
# with its own BUDGET and a 2^20-slot memo kept across stages (wins kept,
# losses forgotten), first win returned; raising B never loses a win.
# sample prints out_of_budget (searches that did not finish) and
# finished_lost (no win in the class the knobs allow); with w0 and M/I a
# finished loss is exact for that class (mid <= M, inner holes <= I).
# Files live in $FAMILY_DIR (default ../artifacts/w2/NAME): walk.txt is the
# walk checkpoint (resumed when present). prune seeds from walk.txt: SEED
# solved (default) takes its solved boards and checkpoints to prune.txt,
# SEED all takes every board it lists and checkpoints to prune-all.txt; an
# existing checkpoint is resumed instead. Rounds are incremental (a board is
# checked again only when a leaf of its strategy was removed); a resumed
# slice checks its passed boards once more, since leaves are not saved.
# family.txt holds the live boards at a prune fixed point, family.sha256 its
# digest. sample tests N boards of the seed, picked with seed RNG, for a win
# into the whole seed set and prints won/tried by walk status: the survival
# rate of a first prune round. grow (Tetris/FamilyGrow.bend) checkpoints to
# grow.txt (resumed when present): tag 1 queued, 2 solved, 3 dead rows, each
# solved row followed by tag-9 rows listing the boards its strategy uses.
# Each queued member is searched into the family, else into the family plus
# new boards with height <= H and holes <= K, keeping as few new boards as
# CAP re-solves can find; no win marks it dead and requeues its users. ORDER
# is fifo or cost. An empty queue prints GROW_CLOSED and writes family.txt;
# plan (Tetris/FamilyPlan.bend) is a measurement: it checks the opening plan
# (OPENING_CHECK D=2), then searches one memoryless-in-bag plan per root for
# the empty board, the two opening end boards and N solved members of the
# grow checkpoint IN (a path, or - for none) picked with seed RNG, and prints
# D (distinct end boards) per root with a histogram and median. BEAM partial
# plans, LANE cost per shared column, BUDGET plan evaluations per root;
# with H K every end board must also have height <= H and holes <= K.
# grow-plan is grow with a bag-plan search (PBEAM PBUDGET LANE as in plan)
# tried first for each queued member, its end boards members or new boards
# passing H and K; no valid plan falls back to grow's AND-OR step. It shares
# grow.txt (resumed when present) and adds a tag-10 row after a planned
# member's uses holding its encoded plan.
# probe (Tetris/FamilyGuided.bend) is a measurement on N solved members of
# the grow checkpoint IN picked with seed RNG: STYLE guided searches a bag
# plan (PMID PBEAM PBUDGET LANE, any end board), whose end boards passing H K
# are targets, then the AND-OR search tries the plan's move first, accepts
# targets first and other boards passing H K after, and CAP re-solves
# minimise the boards outside the targets; STYLE plain is grow's loose step
# and minimiser with no plan. It prints per root (GUIDED_ROOT) and a
# histogram and median of the final end-board count (GUIDED_HIST).
# grow-guided is grow with the guided step after the strict one (plan goal:
# end boards members first), sharing grow.txt's format.
# confirm it with prune SEED grow (seeds from grow.txt's solved members,
# checkpoint prune-grow.txt) and replay. bench runs the walk's searches on the first
# COUNT pending boards of walk.txt against its fixed set and prints plays/s
# and roots/s. Logs are appended to NAME.log. Environment: FAMILY_THREADS
# (3), FAMILY_RSS_MB (8192), FAMILY_WALL_SECONDS (14400, hard cap per slice).
# table searches one bag from every board of ROOTS (walk checkpoint rows,
# tag ignored) and writes table.txt: per root an R row with the verdict,
# and for a won root its strategy as E rows (board, mask, piece, rotation,
# column, successor board, mask after) and its end boards as L rows. With
# LANDING a file of rows, every bag must end on one of its boards (H K must
# bound them); with LANDING -, on any board of height <= H and holes <= K.
# PLANS holds one plan row per root (gen-strategy-table.py plan-row), whose
# moves are tried first (boards up to PMID). scripts/gen-strategy-table.py
# writes the literal table from table.txt.
# layer (Tetris/FamilyLayer.bend) builds the next layer of the chain: every
# board of ROOTS gets a one-bag strategy landing on a board of EARLIER (the
# earlier layers), on a new board, or on the mirror of one, chosen to keep
# the new boards few (strict search into the known boards first, else a
# plan-guided search with CAP minimiser re-solves; every new end board must
# win its own bag, TRIES searches per root; then a merge pass). It writes
# layer.txt (canonical new boards, ten columns) and table.txt (R/E/L rows per
# root plus a W row) to the run directory; both passes stop at SECONDS.
# plan-tree (Tetris/FamilyPlanTree.bend) is lookahead over bag plans: a
# root (the empty board and N boards of IN in the target class height <= TH,
# holes <= TK, bumpiness <= TB, picked with seed RNG) is SAFE at depth D
# when one of the first M plans of its plan search (MID PBEAM PBUDGET LANE)
# ends every order on a target board or on a board SAFE at D - 1. MS and DS
# are comma lists; BUDGET bounds plan searches per root search; ROUNDS
# closure rounds then solve up to RN untried leaves each. Writes
# trees-mM.txt (root verdicts and the union's plan-tree nodes) to the run
# directory and stops starting batches after SECONDS.
# FAMILY_BIN_DIR (artifacts/w2/bin) holds the built binaries.
# FAMILY_KINDS (127) is the piece set of every bag as a 7-bit mask (O 1, I 2,
# S 4, Z 8, T 16, L 32, J 64). Below 127 every mode of family-search plays
# that sub-bag game: each bag holds exactly those kinds once, in any order
# (F.draw_sub in Tetris/FamilySearch.bend). replay always checks the 7-bag.
# Sub-bag games are calibration targets, not the standard game.
#
# Examples:
#   run-family-search.sh prune  s1-h4k1 4 1 10 4 20000 8 3600 all
#   run-family-search.sh sample s1-h4k1 all 4 1 10 4 20000 2 3000 1
#   run-family-search.sh sample s1-h4k1 all 4 1 12/1 w0 2000000 64 200 1
#   run-family-search.sh bench  s1-h4k1 4 1 10 4 200000 20000 8 2000
#   run-family-search.sh grow   g1-h6k2 6 2 12 4 20000 40 fifo 6 900
#   run-family-search.sh prune  g1-h6k2 6 2 12 4 20000 8 3600 grow
#   run-family-search.sh plan   p1 14 8 8000 12 3 ../artifacts/w2/g1-fifo/grow.txt 300 1
#   run-family-search.sh grow-plan gp1 8 3 14 4 20000 40 fifo 3 900 8 4000 12
#   run-family-search.sh probe  gd1 6 2 12 4 20000 40 14 8 8000 12 12 ../artifacts/w2/g1-fifo/grow.txt 300 1 guided
#   run-family-search.sh grow-guided gg1 6 2 12 4 20000 40 fifo 6 900 14 8 4000 12
#   run-family-search.sh table  link0 6 2 12/2 w0 2000000 1 roots.txt layer1.txt plan.txt 12
#   run-family-search.sh layer  l2 6 2 12/2 w8 200000 40 14 8 4000 12 3 3 layer-1.txt earlier-1.txt 1800
#   run-family-search.sh plan-tree pt1 3 0 6 12 8 1500 12 4,16,64 1,2,3,5 60 4 walk.txt 200 1 2 200 1500
set -eu
. "$(dirname -- "$0")/common.sh"

mode=${1:-}
name=${2:-}
if [ -z "$mode" ] || [ -z "$name" ]; then
    sed -n '2,115p' "$0" >&2
    exit 2
fi
shift 2

threads=${FAMILY_THREADS:-3}
kinds=${FAMILY_KINDS:-127}
export FAMILY_KINDS=$kinds
rss_mb=${FAMILY_RSS_MB:-8192}
wall_cap=${FAMILY_WALL_SECONDS:-14400}
dir=${FAMILY_DIR:-$REPO_DIR/artifacts/w2/$name}
bin_dir=${FAMILY_BIN_DIR:-$REPO_DIR/artifacts/w2/bin}
mkdir -p "$dir" "$bin_dir"
log=$dir/$name.log

record() {
    printf '%s\n' "$*" | tee -a "$log"
}

build() {
    "$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/Examples/$1.bend" -o "$bin_dir/$2" >> "$log" 2>&1
}

case "$mode" in
    walk)
        [ "$#" -eq 8 ] || { echo "walk needs H K MID BEAM BUDGET STRICT WIDTH SECONDS" >&2; exit 2; }
        build RunFamilySearch family-search
        input=-
        if [ -f "$dir/walk.txt" ]; then input=$dir/walk.txt; fi
        seconds=$8
        set -- "$bin_dir/family-search" walk "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$input" "$dir/walk.next" "$seconds"
        ;;
    prune)
        [ "$#" -eq 7 ] || [ "$#" -eq 8 ] || { echo "prune needs H K MID BEAM BUDGET WIDTH SECONDS [SEED]" >&2; exit 2; }
        build RunFamilySearch family-search
        seed=${8:-solved}
        input=$dir/walk.txt
        case "$seed" in
            solved) checkpoint=prune ;;
            all) checkpoint=prune-all ;;
            grow) checkpoint=prune-grow; seed=solved; input=$dir/grow.txt ;;
            *) echo "SEED must be solved, all or grow" >&2; exit 2 ;;
        esac
        if [ -f "$dir/$checkpoint.txt" ]; then input=$dir/$checkpoint.txt; seed=resume; fi
        seconds=$7
        set -- "$bin_dir/family-search" prune "$seed" "$1" "$2" "$3" "$4" "$5" "$6" "$input" "$dir/$checkpoint.next" "$dir/family.next" "$seconds"
        ;;
    sample)
        [ "$#" -eq 9 ] || { echo "sample needs SEED H K MID BEAM BUDGET WIDTH N RNG" >&2; exit 2; }
        build RunFamilySearch family-search
        seconds=$wall_cap
        set -- "$bin_dir/family-search" sample "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$dir/walk.txt" "$8" "$9"
        ;;
    bench)
        [ "$#" -eq 8 ] || { echo "bench needs H K MID BEAM BUDGET STRICT WIDTH COUNT" >&2; exit 2; }
        build RunFamilySearch family-search
        seconds=$wall_cap
        set -- "$bin_dir/family-search" bench "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$dir/walk.txt" "$8"
        ;;
    grow)
        [ "$#" -eq 9 ] || { echo "grow needs H K MID BEAM BUDGET CAP ORDER WIDTH SECONDS" >&2; exit 2; }
        build RunFamilySearch family-search
        input=-
        if [ -f "$dir/grow.txt" ]; then input=$dir/grow.txt; fi
        seconds=$9
        set -- "$bin_dir/family-search" grow "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8" "$input" "$dir/grow.next" "$dir/family.next" "$seconds"
        ;;
    grow-plan)
        [ "$#" -eq 12 ] || { echo "grow-plan needs H K MID BEAM BUDGET CAP ORDER WIDTH SECONDS PBEAM PBUDGET LANE" >&2; exit 2; }
        build RunFamilySearch family-search
        input=-
        if [ -f "$dir/grow.txt" ]; then input=$dir/grow.txt; fi
        seconds=$9
        set -- "$bin_dir/family-search" grow-plan "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8" "$input" "$dir/grow.next" "$dir/family.next" "$seconds" "${10}" "${11}" "${12}"
        ;;
    probe)
        [ "$#" -eq 15 ] || { echo "probe needs H K MID BEAM BUDGET CAP PMID PBEAM PBUDGET LANE WIDTH IN N RNG STYLE" >&2; exit 2; }
        build RunFamilySearch family-search
        seconds=$wall_cap
        set -- "$bin_dir/family-search" probe "$@"
        ;;
    grow-guided)
        [ "$#" -eq 13 ] || { echo "grow-guided needs H K MID BEAM BUDGET CAP ORDER WIDTH SECONDS PMID PBEAM PBUDGET LANE" >&2; exit 2; }
        build RunFamilySearch family-search
        input=-
        if [ -f "$dir/grow.txt" ]; then input=$dir/grow.txt; fi
        seconds=$9
        set -- "$bin_dir/family-search" grow-guided "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8" "$input" "$dir/grow.next" "$dir/family.next" "$seconds" "${10}" "${11}" "${12}" "${13}"
        ;;
    plan)
        [ "$#" -eq 8 ] || [ "$#" -eq 10 ] || { echo "plan needs MID BEAM BUDGET LANE WIDTH IN N RNG [H K]" >&2; exit 2; }
        build RunFamilySearch family-search
        seconds=$wall_cap
        set -- "$bin_dir/family-search" plan "$@"
        ;;
    table)
        [ "$#" -eq 8 ] || [ "$#" -eq 10 ] || { echo "table needs H K MID BEAM BUDGET WIDTH ROOTS LANDING [PLANS PMID]" >&2; exit 2; }
        build RunFamilySearch family-search
        seconds=$wall_cap
        if [ "$#" -eq 10 ]; then
            set -- "$bin_dir/family-search" table "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8" "$dir/table.txt" "$9" "${10}"
        else
            set -- "$bin_dir/family-search" table "$@" "$dir/table.txt"
        fi
        ;;
    layer)
        [ "$#" -eq 15 ] || { echo "layer needs H K MID BEAM BUDGET CAP PMID PBEAM PBUDGET LANE TRIES WIDTH ROOTS EARLIER SECONDS" >&2; exit 2; }
        build RunFamilySearch family-search
        seconds=${15}
        set -- "$bin_dir/family-search" layer "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8" "$9" "${10}" "${11}" "${12}" "${13}" "${14}" "$dir" "$seconds"
        ;;
    plan-tree)
        [ "$#" -eq 17 ] || { echo "plan-tree needs TH TK TB MID PBEAM PBUDGET LANE MS DS BUDGET WIDTH IN N RNG ROUNDS RN SECONDS" >&2; exit 2; }
        build RunFamilySearch family-search
        seconds=${17}
        set -- "$bin_dir/family-search" plan-tree "$@" "$dir"
        ;;
    replay)
        [ "$kinds" -eq 127 ] || { echo "replay checks the 7-bag only; unset FAMILY_KINDS" >&2; exit 2; }
        build RunFamilyReplay family-replay
        seconds=$wall_cap
        set -- "$bin_dir/family-replay" "$dir/family.txt" "$@"
        ;;
    *) echo "expected walk, prune, sample, bench, grow, grow-plan, grow-guided, plan, probe, table, layer, plan-tree or replay" >&2; exit 2 ;;
esac

if [ "$seconds" -gt "$wall_cap" ]; then seconds=$wall_cap; fi
# The program stops itself at SECONDS; the watchdog allows a margin for the
# final checkpoint write, then kills.
hard=$((seconds + 600))
if [ "$hard" -gt "$wall_cap" ]; then hard=$wall_cap; fi
revision=$(git -C "$REPO_DIR" rev-parse HEAD)
record "start $(date -u +%Y-%m-%dT%H:%M:%SZ) revision=$revision mode=$mode kinds=$kinds threads=$threads rss_mib=$rss_mb wall_seconds=$hard"
record "command $*"

started=$(date +%s)
(
    ulimit -t $((hard * threads))
    exec "$@" +RTS --threads "$threads" --gpu off
) >> "$log" 2>&1 &
child=$!
limit_kib=$((rss_mb * 1024))
peak=0
cpu=
reason=FINISHED
while kill -0 "$child" 2>/dev/null; do
    rss=$(ps -o rss= -p "$child" 2>/dev/null | tr -d ' ')
    case "$rss" in ''|*[!0-9]*) rss=0 ;; esac
    if [ "$rss" -gt "$peak" ]; then peak=$rss; fi
    cpu=$(ps -o time= -p "$child" 2>/dev/null | tr -d ' ' || :)
    if [ "$rss" -gt "$limit_kib" ]; then reason=RSS_LIMIT; kill -KILL "$child" 2>/dev/null || :; break; fi
    if [ $(($(date +%s) - started)) -ge "$hard" ]; then reason=WALL_LIMIT; kill -KILL "$child" 2>/dev/null || :; break; fi
    sleep 1
done
status=0
wait "$child" || status=$?
elapsed=$(($(date +%s) - started))
record "end reason=$reason exit=$status elapsed_seconds=$elapsed cpu_time=${cpu:-unknown} peak_rss_kib=$peak"

if [ "$reason" != FINISHED ] || [ "$status" -ne 0 ]; then
    record "UNKNOWN: slice did not finish cleanly; previous checkpoint kept"
    exit 3
fi
case "$mode" in
    walk) mv "$dir/walk.next" "$dir/walk.txt" ;;
    grow|grow-plan|grow-guided|prune)
        if [ "$mode" != prune ]; then checkpoint=grow; fi
        mv "$dir/$checkpoint.next" "$dir/$checkpoint.txt"
        if [ -f "$dir/family.next" ]; then
            mv "$dir/family.next" "$dir/family.txt"
            (cd "$dir" && shasum -a 256 family.txt > family.sha256)
            record "family $(cat "$dir/family.sha256")"
        fi
        ;;
esac
for f in walk.txt prune.txt prune-all.txt grow.txt prune-grow.txt; do
    if [ -f "$dir/$f" ]; then record "checkpoint $(cd "$dir" && shasum -a 256 "$f")"; fi
done
