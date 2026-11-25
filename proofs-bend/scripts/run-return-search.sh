#!/bin/sh
# Launch successive native Bend budgets; this shell only bounds and records IO.
set -eu
. "$(dirname -- "$0")/common.sh"

fuel=${1:-32}
step=${BEND_SEARCH_FUEL_STEP:-4}
threads=${BEND_SEARCH_THREADS:-4}
rss_mb=${BEND_SEARCH_RSS_MB:-6144}
wall_seconds=${BEND_SEARCH_WALL_SECONDS:-28800}
case "$fuel:$step:$threads:$rss_mb:$wall_seconds" in
    *[!0-9:]*|:*|*::*|*:) echo "expected positive integer fuel, step, threads, RSS MiB, and wall seconds" >&2; exit 2 ;;
esac
if [ "$fuel" -eq 0 ] || [ "$step" -eq 0 ] || [ "$threads" -eq 0 ] ||
   [ "$rss_mb" -eq 0 ] || [ "$wall_seconds" -eq 0 ]; then
    echo "limits must be positive" >&2
    exit 2
fi
if [ -n "$(git -C "$REPO_DIR" status --porcelain -- proofs-bend)" ]; then
    echo "commit the Bend proof project before an overnight run" >&2
    exit 2
fi

mkdir -p "$REPO_DIR/artifacts"
binary="$REPO_DIR/artifacts/return-search"
receipt=$(mktemp "$REPO_DIR/artifacts/return-search.XXXXXX")
started=$(date +%s)
limit_kib=$((rss_mb * 1024))
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/RunReturnSearch.bend" -o "$binary"
revision=$(git -C "$REPO_DIR" rev-parse HEAD)
printf 'revision=%s initial_fuel=%s step=%s threads=%s rss_mib=%s wall_seconds=%s\n' \
    "$revision" "$fuel" "$step" "$threads" "$rss_mb" "$wall_seconds" > "$receipt"

finish() {
    cat "$receipt"
    echo "receipt=$receipt"
    exit "$1"
}

while :; do
    now=$(date +%s)
    if [ $((now - started)) -ge "$wall_seconds" ]; then
        echo "UNKNOWN: total wall limit reached" >> "$receipt"
        finish 3
    fi
    attempt=$(mktemp "$REPO_DIR/artifacts/return-attempt.XXXXXX")
    reason="$attempt.reason"
    printf 'attempt fuel=%s\n' "$fuel" >> "$receipt"
    "$binary" "$fuel" +RTS --threads "$threads" > "$attempt" 2>&1 &
    child=$!
    attempt_started=$(date +%s)
    (
        peak=0
        while kill -0 "$child" 2>/dev/null; do
            rss=$(ps -o rss= -p "$child" 2>/dev/null | tr -d ' ')
            case "$rss" in
                ''|*[!0-9]*) rss=0 ;;
            esac
            if [ "$rss" -gt "$peak" ]; then peak=$rss; fi
            now=$(date +%s)
            if [ "$rss" -gt "$limit_kib" ]; then
                printf 'RSS_LIMIT peak_kib=%s\n' "$peak" > "$reason"
                kill -TERM "$child" 2>/dev/null || :
                sleep 2
                kill -KILL "$child" 2>/dev/null || :
                exit 0
            fi
            if [ $((now - started)) -ge "$wall_seconds" ]; then
                printf 'WALL_LIMIT peak_kib=%s\n' "$peak" > "$reason"
                kill -TERM "$child" 2>/dev/null || :
                sleep 2
                kill -KILL "$child" 2>/dev/null || :
                exit 0
            fi
            sleep 1
        done
        printf 'FINISHED peak_kib=%s\n' "$peak" > "$reason"
    ) &
    monitor=$!

    status=0
    wait "$child" || status=$?
    wait "$monitor" 2>/dev/null || :
    cat "$attempt" >> "$receipt"
    elapsed=$(($(date +%s) - attempt_started))
    printf 'exit=%s elapsed_seconds=%s\n' "$status" "$elapsed" >> "$receipt"
    if [ -f "$reason" ]; then cat "$reason" >> "$receipt"; fi
    limited=0
    if [ ! -f "$reason" ] || ! grep -q '^FINISHED ' "$reason"; then limited=1; fi
    success=0
    if grep -q '^CHECKED_RETURN_CANDIDATE roots=' "$attempt"; then success=1; fi
    unknown=0
    if grep -q '^UNKNOWN:' "$attempt"; then unknown=1; fi
    rm -f "$attempt" "$reason"

    if [ "$limited" -eq 1 ]; then
        echo "UNKNOWN: search hit a resource limit" >> "$receipt"
        finish 3
    fi
    if [ "$status" -ne 0 ]; then
        echo "UNKNOWN: native search failed" >> "$receipt"
        finish 1
    fi
    if [ "$success" -eq 1 ]; then finish 0; fi
    if [ "$unknown" -ne 1 ]; then
        echo "UNKNOWN: native search gave no recognized result" >> "$receipt"
        finish 1
    fi
    fuel=$((fuel + step))
done
