#!/usr/bin/env bash
# Build or verify the frozen seven-piece witness. Run from proofs-bend.
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."
project=$PWD
sha=c2b7e0569bb72d520e01be95c4cd07aedf995ba751f7dfe50412e9c8a10a3aad

usage() {
    echo 'usage: family-certificate.sh prepare DIR FAMILY | build DIR | emit DIR FIRST LAST | check DIR | controls DIR' >&2
    exit 2
}

build() {
    ./scripts/build-rust-example.sh Examples/ReplayFamily.rs "$1/replay"
    ./scripts/bend Examples/RunFamilyStream.bend -o "$1/bend-stream"
    ./scripts/bend Examples/RunFamilyCoverage.bend -o "$1/bend-coverage"
    cc -O3 -march=native -std=c11 -pthread search-c/symbolic.c -o "$1/symbolic"
    cc -O3 -std=c11 search-c/verify_family.c -o "$1/verify_family"
}

prepare() {
    # Freeze a private copy. A changed producer or checkout cannot silently
    # substitute another candidate underneath a multi-hour verification.
    [[ ! -e $1 ]] || { echo "directory already exists: $1" >&2; exit 1; }
    [[ $(shasum -a 256 < "$2" | cut -d' ' -f1) == "$sha" ]] || { echo 'wrong family' >&2; exit 1; }
    mkdir -p "$1"/{roots,streams,logs}
    cp "$2" "$1/family.txt"
    (
        cd "$1"
        echo "$sha  family.txt" >family.sha256
        shasum -a 256 -c family.sha256
        # Compare columns as numbers. Keep each self-mirror once.
        awk '
          NF != 10 {exit 2}
          {
            for (i=1; i<=5 && $i==$(11-i); i++) {}
            if (i==6 || $i<$(11-i)) {
              if (n%50000==0) {
                if (n>0) close(f)
                f=sprintf("roots/%03d.txt",n/50000)
              }
              print >f
              n++
            }
          }
          END {if (NR!=4628646 || n!=2314655) exit 1}
        ' family.txt
        cat roots/0*.txt >representatives.txt
    )
    build "$1"
}

check() {
    cd "$1"
    [[ $(shasum -a 256 <family.txt | cut -d' ' -f1) == "$sha" ]] || { echo 'wrong family' >&2; exit 1; }
    # macOS Bash 3 drops the zero padding in a {000..046} expansion.
    local i id files=() checks=()
    for ((i=0; i<47; i++)); do
        id=$(printf %03d "$i")
        checks+=("logs/$id.sha256")
        files+=("streams/$id.bin")
    done
    shasum -a 256 -c "${checks[@]}" >logs/checked.sha256
    # Each executable must exit successfully and issue its final receipt.
    # A matching prefix of successful batches alone is insufficient.
    (ulimit -t 3600
     /usr/bin/time -lp ./replay --full family.txt "${files[@]}" >logs/full.rust 2>logs/full.rust-time)
    grep '^RUST_FULL_OK family=4628646 streams=47 roots=2314655 symmetric=664 ' logs/full.rust
    (ulimit -t 7600
     /usr/bin/time -lp ./bend-stream --full family.txt "${files[@]}" +RTS --threads 1 --gpu off \
        >logs/full.bend 2>logs/full.bend-time)
    grep -Fx 'BEND_FULL_OK family=4628646 roots=2314655' logs/full.bend
    grep '^RUST_REPLAY_OK ' logs/full.rust | sed 's/^RUST/BEND/' >logs/expected
    grep '^BEND_REPLAY_OK ' logs/full.bend >logs/actual
    [[ $(wc -l <logs/actual) -eq 47 ]]
    diff -u logs/expected logs/actual
}

case "${1:-}:$#" in
    prepare:3) prepare "$2" "$3" ;;
    build:2) build "$2" ;;
    emit:4) cd "$2"; exec "$project/scripts/emit-family-streams.sh" "$3" "$4" ;;
    check:2) check "$2" ;;
    controls:2) cd "$2"; exec "$project/scripts/check-family-controls.sh" ;;
    *) usage ;;
esac
