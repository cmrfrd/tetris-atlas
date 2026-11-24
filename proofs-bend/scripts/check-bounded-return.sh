#!/bin/sh
set -eu
. "$(dirname -- "$0")/common.sh"
scratch=$(mktemp -d "$REPO_DIR/artifacts/bend-bounded-return.XXXXXX")
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/Tetris/Game.bend" -o "$scratch/game.mjs"
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/Tetris/ReturnDag.bend" -o "$scratch/exact.mjs"
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/Tetris/BoundedReturnDag.bend" -o "$scratch/bounded.mjs"
bun --no-env-file --config="$PROJECT_DIR/scripts/bunfig.toml" --no-install "$PROJECT_DIR/research/check-bounded-return.mjs" "$scratch/game.mjs" "$scratch/exact.mjs" "$scratch/bounded.mjs"
