#!/bin/sh
set -eu
. "$(dirname -- "$0")/common.sh"
scratch=$(mktemp -d "$REPO_DIR/artifacts/bend-native-return.XXXXXX")
python3 "$PROJECT_DIR/scripts/check.py" "$PROJECT_DIR/research/NativeMain.bend" --check-only
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/research/NativeMain.bend" -o "$scratch/native"
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/research/NativeSearch.bend" -o "$scratch/search.mjs"
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/Tetris/Game.bend" -o "$scratch/game.mjs"
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/Rules/Return.bend" -o "$scratch/checker.mjs"
bun --no-env-file --config="$PROJECT_DIR/scripts/bunfig.toml" --no-install \
    "$PROJECT_DIR/research/check-native-search.mjs" "$scratch/game.mjs" "$scratch/search.mjs"
python3 "$PROJECT_DIR/research/check-native-return.py" "$scratch/native" "$scratch/game.mjs" "$scratch/checker.mjs" "$scratch/checks"
