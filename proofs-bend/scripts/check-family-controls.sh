#!/usr/bin/env bash
# Run from a prepared certificate directory. A specific rejection and exit
# code are required so a timeout or process failure cannot pass a control.
set -euo pipefail
export LC_ALL=C
shasum -a 256 -c family.sha256
dir=$(mktemp -d controls.XXXXXX)
trap 'rm -rf "$dir"' EXIT
mkdir -p logs
log=logs/controls.log
: >"$log"
rt=(+RTS --threads 1 --gpu off)
reject() {
    local label=$1 expected=$2 reason=$3 status=0
    shift 3
    (ulimit -t 500; "$@") >"$dir/result" 2>&1 || status=$?
    if [[ $status != "$expected" ]] || ! grep -Fq "$reason" "$dir/result" || grep -q '_FULL_OK' "$dir/result"; then
        cat "$dir/result" >&2
        echo "$label failed (exit $status, expected $expected and $reason)" >&2
        exit 1
    fi
    echo "REJECTED $label" | tee -a "$log"
}
mutant() {
    local mode=$1 rust=$2 bend=$3
    case "$mode" in
        trailing) cat "$dir/good" >"$dir/bad"; printf x >>"$dir/bad" ;;
        header) printf X >"$dir/bad" ;;
        *) (ulimit -t 60; ./verify_family mutate "$mode" family.txt <"$dir/good" >"$dir/bad") ;;
    esac
    reject "rust/$mode" 1 "$rust" ./replay family.txt "$dir/roots" "$dir/bad"
    reject "bend/$mode" 2 "$bend" ./bend-stream family.txt "$dir/roots" "$dir/bad" "${rt[@]}"
}

head -n 8 representatives.txt >"$dir/roots"
(ulimit -t 120
 PRUNE_ROOTS="$dir/roots" PRUNE_STREAM="$dir/good" ./symbolic prune -H 20 -k 127 -t 1 -y 0 -n 1 -M 4 -s 1100 family.txt \
    >"$dir/producer")
grep '^PRUNE_SAMPLE n=8 decided=8 won=8 lost=0 ' "$dir/producer"
(ulimit -t 120; ./replay family.txt "$dir/roots" "$dir/good") | sed 's/^RUST/BEND/' >"$dir/expected"
(ulimit -t 120; ./bend-stream family.txt "$dir/roots" "$dir/good" "${rt[@]}") >"$dir/actual"
grep '^BEND_REPLAY_OK family=4628646 roots=8 ' "$dir/actual"
diff -u "$dir/expected" "$dir/actual"
invalid='invalid or incomplete strategy'
mutant illegal 'illegal move' "$invalid"
mutant endout 'endpoint outside the family' "$invalid"
mutant dropmove 'missing move' "$invalid"
mutant droproot 'missing 1 roots' 'missing roots'
mutant duproot 'duplicate or unexpected root' 'duplicate or unexpected root'
mutant truncate 'failed to fill whole buffer' 'bad header'
mutant trailing 'data after end record' 'bad header'
mutant header 'producer walk failed' 'bad header'

reject rust/partial 1 'missing ' ./replay --full family.txt "$dir/good"
reject bend/partial 2 'uncovered boards=' ./bend-stream --full family.txt "$dir/good" "${rt[@]}"
reject rust/repeated 1 'duplicate or unexpected root' ./replay --full family.txt "$dir/good" "$dir/good"
reject bend/repeated 2 'duplicate or unexpected root' ./bend-stream --full family.txt "$dir/good" "$dir/good" "${rt[@]}"
# Keep the empty board so the last rejection must be a coverage failure.
sed '2d' representatives.txt >"$dir/missing"
(ulimit -t 500; ./bend-coverage family.txt representatives.txt "${rt[@]}") | tee -a "$log"
grep -q '^BEND_COVERAGE_OK family=4628646 roots=2314655 ' "$log"
reject bend/missing 2 'uncovered landing' ./bend-coverage family.txt "$dir/missing" "${rt[@]}"
echo 'FAMILY_CONTROLS_OK' | tee -a "$log"
