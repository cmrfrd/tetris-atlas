#!/bin/sh
set -eu
. "$(dirname -- "$0")/common.sh"
scratch=$(mktemp -d "$REPO_DIR/artifacts/bend-potential.XXXXXX")
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/Tetris/Potential.bend" -o "$scratch/potential.mjs"
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/Tetris/Game.bend" -o "$scratch/game.mjs"
bun --no-env-file --config="$PROJECT_DIR/scripts/bunfig.toml" --no-install \
  "$PROJECT_DIR/research/check-potential.mjs" "$scratch/potential.mjs" "$scratch/game.mjs"
