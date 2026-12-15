#!/usr/bin/env bash
# Run from a prepared certificate directory. Streams can be generated in
# disjoint ranges. Reusing an existing file requires replay and a checksum.
set -euo pipefail
export LC_ALL=C
if [[ $# != 2 || ! $1 =~ ^[0-9]{1,3}$ || ! $2 =~ ^[0-9]{1,3}$ ]]; then
    echo 'usage: emit-family-streams.sh FIRST LAST' >&2
    exit 2
fi
first=$((10#$1))
last=$((10#$2))
if ((first > last || last >= 47)); then
    echo 'expected an inclusive range within 000..046' >&2
    exit 2
fi
mkdir -p streams logs
shasum -a 256 -c family.sha256
for ((i=first; i<=last; i++)); do
    id=$(printf %03d "$i")
    roots=roots/$id.txt
    stream=streams/$id.bin
    count=$(wc -l < "$roots" | tr -d ' ')
    expected=50000
    if ((i == 46)); then expected=14655; fi
    [[ $count == "$expected" ]] || { echo "wrong number of roots in $roots" >&2; exit 1; }
    candidate=$stream
    if [[ ! -f $stream ]]; then
        # An interrupted run cannot publish a truncated file as complete.
        [[ $(df -Pk . | awk 'END{print $4}') -gt 6291456 ]] || { echo 'low disk space' >&2; exit 1; }
        candidate=$stream.part
        (ulimit -t 3400
         PRUNE_ROOTS="$roots" PRUNE_STREAM="$candidate" /usr/bin/time -lp ./symbolic prune \
             -H 20 -k 127 -t "${THREADS:-2}" -y 0 -n 1 -M 4 -s 1100 family.txt \
             >"logs/$id.log" 2>"logs/$id.time")
        grep "^PRUNE_SAMPLE n=$count decided=$count won=$count lost=0 " "logs/$id.log"
    elif [[ -s logs/$id.sha256 ]]; then
        shasum -a 256 -c "logs/$id.sha256"
    fi
    (ulimit -t 300
     /usr/bin/time -lp ./replay family.txt "$roots" "$candidate" >"logs/$id.rust" 2>"logs/$id.rust-time")
    grep "^RUST_REPLAY_OK family=4628646 roots=$count " "logs/$id.rust"
    if [[ $candidate != "$stream" ]]; then mv "$candidate" "$stream"; fi
    shasum -a 256 "$roots" "$stream" > "logs/$id.sha256.part"
    mv "logs/$id.sha256.part" "logs/$id.sha256"
done
