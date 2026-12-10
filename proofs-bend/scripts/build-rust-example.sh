#!/bin/sh
# Link a standalone Bend companion to a fresh canonical engine build.
set -eu
cd -- "$(dirname -- "$0")/.."
if [ "$#" -ne 2 ]; then
    echo "usage: build-rust-example.sh SOURCE OUTPUT" >&2
    exit 2
fi
build=$(mktemp)
trap 'rm -f "$build"' EXIT
cargo build --locked --release --manifest-path ../Cargo.toml -p tetris-game --message-format=json > "$build"
engine=$(python3 - "$build" <<'PY'
import json
import sys

with open(sys.argv[1]) as build:
    for line in build:
        entry = json.loads(line)
        if entry.get("reason") == "compiler-artifact" and entry["target"]["name"] == "tetris_game":
            metadata = next(path for path in entry["filenames"] if path.endswith(".rmeta"))
            print(metadata.removesuffix(".rmeta") + ".rlib")
            break
    else:
        sys.exit("canonical tetris_game library missing from cargo output")
PY
)
rustc --edition 2024 -D warnings -O -C lto=fat -L "dependency=$(dirname -- "$engine")" \
    --extern "tetris_game=$engine" "$1" -o "$2"
