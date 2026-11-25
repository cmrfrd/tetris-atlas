#!/bin/sh
# Monitor successive budgets of a prebuilt native Bend search.
set -eu
binary=$1
revision=$2
artifact_dir=$(dirname -- "$binary")

fuel=${3:-32}
beam=${4:-4}
extra=${5:-}
step=${BEND_SEARCH_FUEL_STEP:-4}
threads=${BEND_SEARCH_THREADS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || printf '4')}
if [ -z "${BEND_SEARCH_THREADS:-}" ] && [ "$threads" -gt 8 ] 2>/dev/null; then threads=8; fi
rss_mb=${BEND_SEARCH_RSS_MB:-6144}
wall_seconds=${BEND_SEARCH_WALL_SECONDS:-28800}
output=${BEND_SEARCH_OUTPUT:-json}
case "$output" in
    json|text) ;;
    *) echo "BEND_SEARCH_OUTPUT must be json or text" >&2; exit 2 ;;
esac
case "$fuel:$step:$threads:$rss_mb:$wall_seconds:$beam" in
    *[!0-9:]*|:*|*::*|*:) echo "expected integer fuel, step, threads, RSS MiB, wall seconds, and beam width" >&2; exit 2 ;;
esac
if [ "$fuel" -eq 0 ] || [ "$step" -eq 0 ] || [ "$threads" -eq 0 ] || [ "$rss_mb" -eq 0 ]; then
    echo "fuel, step, threads, and RSS limit must be positive" >&2
    exit 2
fi
receipt=$(mktemp "$artifact_dir/return-search.XXXXXX")
limit_kib=$((rss_mb * 1024))

record() {
    printf '%s\n' "$*" | tee -a "$receipt"
}

finish_json() {
    exit_code=$1
    trap - EXIT
    exec >&3 3>&-
    if ! wait "$encoder"; then
        printf 'could not stream JSON receipt from %s\n' "$receipt" >&2
        exit_code=1
    fi
    exit "$exit_code"
}

if [ "$output" = json ]; then
    metrics="$receipt.jsonl"
    exporter="$(dirname -- "$0")/return-receipt-json.awk"
    relay="$receipt.output"
    (umask 077; : > "$metrics")
    mkfifo -m 600 "$relay"
    RETURN_JSON_RECEIPT="$metrics" awk -f "$exporter" < "$relay" &
    encoder=$!
    # Keep the original stdout for the encoder and close the relay before waiting.
    exec 3>&1 > "$relay"
    trap 'finish_json "$?"' EXIT
    rm -f "$relay"
    record "json_receipt=$metrics"
fi

record "receipt=$receipt"
record "revision=$revision initial_fuel=$fuel step=$step threads=$threads rss_mib=$rss_mb wall_seconds=$wall_seconds beam_width=$beam"
started=$(date +%s)

wall_limit_reached() {
    [ "$wall_seconds" -gt 0 ] && [ $(($1 - started)) -ge "$wall_seconds" ]
}

while :; do
    now=$(date +%s)
    if wall_limit_reached "$now"; then
        record "UNKNOWN: total wall limit reached"
        exit 3
    fi
    attempt=$(mktemp "$artifact_dir/return-attempt.XXXXXX")
    reason="$attempt.reason"
    stream="$attempt.pipe"
    mkfifo "$stream"
    record "attempt fuel=$fuel run_seconds=$((now - started))"
    tee -a "$receipt" "$attempt" < "$stream" &
    logger=$!
    "$binary" "$fuel" "$beam" ${extra:+"$extra"} +RTS --threads "$threads" > "$stream" 2>&1 &
    child=$!
    attempt_started=$(date +%s)
    (
        peak=0
        next_report=$((attempt_started + 60))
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
            if wall_limit_reached "$now"; then
                printf 'WALL_LIMIT peak_kib=%s\n' "$peak" > "$reason"
                kill -TERM "$child" 2>/dev/null || :
                sleep 2
                kill -KILL "$child" 2>/dev/null || :
                exit 0
            fi
            if [ "$now" -ge "$next_report" ]; then
                cpu=$(ps -o time= -p "$child" 2>/dev/null | tr -d ' ')
                record "running fuel=$fuel run_seconds=$((now - started)) elapsed_seconds=$((now - attempt_started)) cpu_time=${cpu:-unavailable} rss_kib=$rss peak_kib=$peak"
                next_report=$((now + 60))
            fi
            sleep 1
        done
        printf 'FINISHED peak_kib=%s\n' "$peak" > "$reason"
    ) &
    monitor=$!

    status=0
    wait "$child" || status=$?
    wait "$logger"
    wait "$monitor" 2>/dev/null || :
    elapsed=$(($(date +%s) - attempt_started))
    record "exit=$status elapsed_seconds=$elapsed"
    if [ -f "$reason" ]; then tee -a "$receipt" < "$reason"; fi
    limited=0
    if [ ! -f "$reason" ] || ! grep -q '^FINISHED ' "$reason"; then limited=1; fi
    success=0
    if grep -q '^CHECKED_RETURN_CANDIDATE roots=' "$attempt"; then success=1; fi
    unknown=0
    if grep -q '^UNKNOWN:' "$attempt"; then unknown=1; fi
    rm -f "$attempt" "$reason" "$stream"

    if [ "$limited" -eq 1 ]; then
        record "UNKNOWN: search hit a resource limit"
        exit 3
    fi
    if [ "$status" -ne 0 ]; then
        record "UNKNOWN: native search failed"
        exit 1
    fi
    if [ "$success" -eq 1 ]; then exit 0; fi
    if [ "$unknown" -ne 1 ]; then
        record "UNKNOWN: native search gave no recognized result"
        exit 1
    fi
    fuel=$((fuel + step))
done
