#!/bin/sh
# Prune a walk checkpoint to a closed family with process-level parallelism.
#
#   run-family-prune-parallel.sh NAME H K MID BEAM BUDGET SHARDS SECONDS
#
# Every round is a Jacobi prune round: the family is the round's whole input
# and stays fixed, each board of the input is searched for a Known win into
# it (family-search shard, Examples/RunFamilySearch.bend), and the winners
# form the next round's input. The round's boards are split by position
# modulo SHARDS over SHARDS processes; since every check sees the same
# family, the survivors do not depend on SHARDS. A round that removes nothing
# is a fixed point: family.txt (prune's format, with the entry check of the
# empty board) and family.sha256 are written and PRUNE_FIXED_POINT printed.
# A round with no survivor prints PRUNE_EMPTY. Each round is exact given the
# previous one, so no strategy leaves are stored. Unlike prune, a round
# rechecks every survivor, not only those that lost a leaf. A fixed point is
# a candidate only; replay (run-family-search.sh replay NAME) decides it.
#
# Files, in $FAMILY_DIR (default ../artifacts/w2/NAME):
#   walk.txt                 round 1 input (every board it lists, as prune all)
#   par/knobs                H K MID BEAM BUDGET of the run; a resume must match
#   par/round-K.txt          input of round K >= 2: the survivors of round K-1
#   par/round-K-mM/shard-R.txt   survivors of shard R of M in round K
#   par/round-K-mM/shard-R.log   that shard's stderr and stdout
#   family.txt, family.sha256    written at a nonempty fixed point
#   NAME-par.log             per-round counts: in, survived, removed, plays,
#                            seconds; limits, peak RSS and verdicts
# A rerun resumes from the newest par/round-K.txt and skips finished shards
# of that round (when SHARDS is unchanged).
#
# Limits: SECONDS is the wall limit of this invocation (capped by
# FAMILY_WALL_SECONDS, default 14400); on reaching it every shard is killed,
# finished shards are kept and UNKNOWN is printed. Each shard process is
# killed when its resident memory exceeds FAMILY_RSS_MB (default 2048 MiB)
# and gets a CPU-time limit of SECONDS * FAMILY_THREADS. FAMILY_THREADS
# (default 1) threads and FAMILY_WIDTH (default 32) roots per batch per
# process. Memory is about SHARDS * per-process RSS; each process holds the
# whole round input: 55 MiB peak per shard on a 127,423-board seed, so about
# 1 GiB per shard on 2.2 million boards (raise FAMILY_RSS_MB to fit).
# Since batches fork as balanced trees (W.recheck_par), one process with
# FAMILY_THREADS=8 also scales: SHARDS=1 with 8 threads used 7.3 cores.
#
# Jacobi rounds differ from prune's rounds, which apply removals at once
# within a round: on the height <= 2, holes <= 1 universe round 1 keeps 150
# boards here (27 under prune), and both reach the empty set in round 2.
set -eu
. "$(dirname -- "$0")/common.sh"

if [ "$#" -ne 8 ]; then
    sed -n '2,45p' "$0" >&2
    exit 2
fi
name=$1 h=$2 k=$3 mid=$4 beam=$5 budget=$6 shards=$7 seconds=$8

threads=${FAMILY_THREADS:-1}
width=${FAMILY_WIDTH:-32}
rss_mb=${FAMILY_RSS_MB:-2048}
wall_cap=${FAMILY_WALL_SECONDS:-14400}
dir=${FAMILY_DIR:-$REPO_DIR/artifacts/w2/$name}
bin_dir=$REPO_DIR/artifacts/w2/bin
par=$dir/par
log=$dir/$name-par.log
bin=$bin_dir/family-search
mkdir -p "$par" "$bin_dir"
if [ "$seconds" -gt "$wall_cap" ]; then seconds=$wall_cap; fi

record() {
    printf '%s\n' "$*" | tee -a "$log"
}

rows() {
    awk '!/^#/ && NF > 0 { n++ } END { print n + 0 }' "$1"
}

knobs="$h $k $mid $beam $budget"
if [ -f "$par/knobs" ]; then
    if [ "$(cat "$par/knobs")" != "$knobs" ]; then
        echo "par/knobs holds $(cat "$par/knobs"), not $knobs; use another NAME" >&2
        exit 2
    fi
else
    [ -f "$dir/walk.txt" ] || { echo "missing $dir/walk.txt" >&2; exit 2; }
    printf '%s\n' "$knobs" > "$par/knobs"
fi

"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/Examples/RunFamilySearch.bend" -o "$bin" >> "$log" 2>&1

# Newest completed round input.
round=1
input=$dir/walk.txt
while [ -f "$par/round-$((round + 1)).txt" ]; do
    round=$((round + 1))
    input=$par/round-$round.txt
done

revision=$(git -C "$REPO_DIR" rev-parse HEAD)
started=$(date +%s)
deadline=$((started + seconds))
record "start $(date -u +%Y-%m-%dT%H:%M:%SZ) revision=$revision knobs=$knobs shards=$shards threads=$threads width=$width rss_mib=$rss_mb wall_seconds=$seconds resume_round=$round"

while :; do
    count=$(rows "$input")
    if [ "$count" -eq 0 ]; then
        record "PRUNE_EMPTY round=$round"
        exit 0
    fi
    rdir=$par/round-$round-m$shards
    mkdir -p "$rdir"
    round_start=$(date +%s)
    pids=
    r=0
    while [ "$r" -lt "$shards" ]; do
        if [ ! -f "$rdir/shard-$r.txt" ]; then
            left=$((deadline - $(date +%s)))
            [ "$left" -gt 0 ] || left=1
            (
                ulimit -t $((left * threads + 60))
                exec "$bin" shard $knobs "$width" "$input" "$rdir/shard-$r.next" "$r" "$shards" \
                    +RTS --threads "$threads" --gpu off
            ) > "$rdir/shard-$r.log" 2>&1 &
            pids="$pids $!:$r"
        fi
        r=$((r + 1))
    done

    reason=FINISHED
    peak=0
    limit_kib=$((rss_mb * 1024))
    while :; do
        alive=0
        for entry in $pids; do
            pid=${entry%%:*}
            if kill -0 "$pid" 2>/dev/null; then
                alive=1
                rss=$(ps -o rss= -p "$pid" 2>/dev/null | tr -d ' ')
                case "$rss" in ''|*[!0-9]*) rss=0 ;; esac
                if [ "$rss" -gt "$peak" ]; then peak=$rss; fi
                if [ "$rss" -gt "$limit_kib" ]; then reason=RSS_LIMIT; fi
            fi
        done
        if [ "$alive" -eq 0 ]; then break; fi
        if [ "$(date +%s)" -ge "$deadline" ]; then reason=WALL_LIMIT; fi
        if [ "$reason" != FINISHED ]; then
            for entry in $pids; do kill -KILL "${entry%%:*}" 2>/dev/null || :; done
            break
        fi
        sleep 1
    done
    failed=0
    for entry in $pids; do
        pid=${entry%%:*}
        r=${entry#*:}
        status=0
        wait "$pid" || status=$?
        if [ "$reason" = FINISHED ] && [ "$status" -eq 0 ] && [ -f "$rdir/shard-$r.next" ]; then
            mv "$rdir/shard-$r.next" "$rdir/shard-$r.txt"
        else
            failed=$((failed + 1))
            record "shard $r of round $round failed: reason=$reason exit=$status (log $rdir/shard-$r.log)"
        fi
    done
    elapsed=$(($(date +%s) - round_start))
    if [ "$failed" -ne 0 ]; then
        record "UNKNOWN: round $round incomplete ($failed shards failed, reason=$reason); finished shards kept"
        exit 3
    fi

    next=$par/round-$((round + 1)).txt
    {
        printf '# family-prune-parallel survivors of round %s knobs=%s\n' "$round" "$knobs"
        cat "$rdir"/shard-*.txt | awk '!/^#/ && NF > 0' | sort
    } > "$next.tmp"
    survived=$(rows "$next.tmp")
    plays=$(cat "$rdir"/shard-*.log | awk '/^SHARD_DONE/ { for (i = 1; i <= NF; i++) if ($i ~ /^plays=/) { sub(/^plays=/, "", $i); s += $i } } END { printf "%.0f\n", s }')
    record "round=$round in=$count survived=$survived removed=$((count - survived)) plays=$plays seconds=$elapsed shards=$shards peak_rss_kib=$peak"
    mv "$next.tmp" "$next"
    (cd "$par" && shasum -a 256 "round-$((round + 1)).txt") >> "$log"

    if [ "$survived" -eq 0 ]; then
        record "PRUNE_EMPTY rounds=$round"
        exit 0
    fi
    if [ "$survived" -eq "$count" ]; then
        "$bin" family $knobs "$input" "$dir/family.next" +RTS --threads 1 --gpu off >> "$log" 2>&1
        mv "$dir/family.next" "$dir/family.txt"
        (cd "$dir" && shasum -a 256 family.txt > family.sha256)
        record "PRUNE_FIXED_POINT rounds=$round live=$count $(grep '^FAMILY' "$log" | tail -n 1)"
        record "family $(cat "$dir/family.sha256")"
        exit 0
    fi
    round=$((round + 1))
    input=$next
done
