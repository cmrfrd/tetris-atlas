#!/bin/sh
set -eu
. "$(dirname -- "$0")/common.sh"
mkdir -p "$REPO_DIR/artifacts/bend-tests"
output="$REPO_DIR/artifacts/bend-tests/game.mjs"
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/Tetris/Game.bend" -o "$output"
bun --no-env-file --config="$PROJECT_DIR/scripts/bunfig.toml" --no-install \
    "$PROJECT_DIR/tests/game.mjs" "$output"
