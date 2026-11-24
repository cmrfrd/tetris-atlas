#!/bin/sh
set -eu
. "$(dirname -- "$0")/common.sh"
scratch=$(mktemp -d "$REPO_DIR/artifacts/bend-solid.XXXXXX")
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/Tetris/Solid.bend" -o "$scratch/solid.mjs"
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/Tetris/Return.bend" -o "$scratch/return.mjs"
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/Tetris/Game.bend" -o "$scratch/game.mjs"
bun --no-env-file --config="$PROJECT_DIR/scripts/bunfig.toml" --no-install \
  "$PROJECT_DIR/research/check-solid.mjs" "$scratch/solid.mjs" "$scratch/return.mjs" "$scratch/game.mjs"
