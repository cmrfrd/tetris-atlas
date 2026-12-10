#!/bin/sh
set -eu
cd -- "$(dirname -- "$0")/.."
out=../artifacts/boundary-proofs
mkdir -p "$out"
./scripts/bend Examples/RunBoundaryBridge.bend -o "$out/bridge-bend"
./scripts/build-rust-example.sh Examples/CheckBoundaryBridge.rs "$out/bridge-rust"
"$out/bridge-bend" > "$out/bridge-panel.csv"
"$out/bridge-rust" < "$out/bridge-panel.csv"
