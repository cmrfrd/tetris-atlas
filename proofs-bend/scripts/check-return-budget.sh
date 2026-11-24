#!/bin/sh
set -eu
. "$(dirname -- "$0")/common.sh"
scratch=$(mktemp -d "$REPO_DIR/artifacts/bend-return-budget.XXXXXX")
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/Tetris/Game.bend" -o "$scratch/game.mjs"
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/Tetris/ReturnBudget.bend" -o "$scratch/budget.mjs"
bun --no-env-file --config="$PROJECT_DIR/scripts/bunfig.toml" --no-install "$PROJECT_DIR/research/check-return-budget.mjs" "$scratch/game.mjs" "$scratch/budget.mjs"
