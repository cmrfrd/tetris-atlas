#!/bin/sh
# Build and run the closed-family producer or its independent replay under a
# wall, CPU and resident-memory watchdog. Every run is one resumable slice:
# the producer reads and writes checkpoints, so a stopped slice loses at most
# the work since its last checkpoint.
#
#   run-family-search.sh walk   NAME H K MID BEAM BUDGET STRICT WIDTH SECONDS
#   run-family-search.sh prune  NAME H K MID BEAM BUDGET WIDTH SECONDS
#   run-family-search.sh replay NAME [BEAM [BUDGET [WIDTH [LIMIT]]]]
#
# Files live in $FAMILY_DIR (default ../artifacts/w2/NAME): walk.txt is the
# walk checkpoint (resumed when present), prune.txt the prune checkpoint
# (resumed when present, else seeded from walk.txt), family.txt the live
# boards at a prune fixed point and family.sha256 its digest. Logs are
# appended to NAME.log. Environment: FAMILY_THREADS (3), FAMILY_RSS_MB
# (8192), FAMILY_WALL_SECONDS (14400, hard cap per slice).
set -eu
. "$(dirname -- "$0")/common.sh"

mode=${1:-}
name=${2:-}
if [ -z "$mode" ] || [ -z "$name" ]; then
    sed -n '2,19p' "$0" >&2
    exit 2
fi
shift 2

threads=${FAMILY_THREADS:-3}
rss_mb=${FAMILY_RSS_MB:-8192}
wall_cap=${FAMILY_WALL_SECONDS:-14400}
dir=${FAMILY_DIR:-$REPO_DIR/artifacts/w2/$name}
bin_dir=$REPO_DIR/artifacts/w2/bin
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
        [ "$#" -eq 7 ] || { echo "prune needs H K MID BEAM BUDGET WIDTH SECONDS" >&2; exit 2; }
        build RunFamilySearch family-search
        input=$dir/walk.txt
        if [ -f "$dir/prune.txt" ]; then input=$dir/prune.txt; fi
        seconds=$7
        set -- "$bin_dir/family-search" prune "$1" "$2" "$3" "$4" "$5" "$6" "$input" "$dir/prune.next" "$dir/family.next" "$seconds"
        ;;
    replay)
        build RunFamilyReplay family-replay
        seconds=$wall_cap
        set -- "$bin_dir/family-replay" "$dir/family.txt" "$@"
        ;;
    *) echo "expected walk, prune or replay" >&2; exit 2 ;;
esac

if [ "$seconds" -gt "$wall_cap" ]; then seconds=$wall_cap; fi
# The program stops itself at SECONDS; the watchdog allows a margin for the
# final checkpoint write, then kills.
hard=$((seconds + 600))
if [ "$hard" -gt "$wall_cap" ]; then hard=$wall_cap; fi
revision=$(git -C "$REPO_DIR" rev-parse HEAD)
record "start $(date -u +%Y-%m-%dT%H:%M:%SZ) revision=$revision mode=$mode threads=$threads rss_mib=$rss_mb wall_seconds=$hard"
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
    prune)
        mv "$dir/prune.next" "$dir/prune.txt"
        if [ -f "$dir/family.next" ]; then
            mv "$dir/family.next" "$dir/family.txt"
            (cd "$dir" && shasum -a 256 family.txt > family.sha256)
            record "family $(cat "$dir/family.sha256")"
        fi
        ;;
esac
for f in walk.txt prune.txt; do
    if [ -f "$dir/$f" ]; then record "checkpoint $(cd "$dir" && shasum -a 256 "$f")"; fi
done
