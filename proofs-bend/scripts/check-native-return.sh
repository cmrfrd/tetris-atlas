#!/bin/sh
set -eu
. "$(dirname -- "$0")/common.sh"
scratch=$(mktemp -d "$REPO_DIR/artifacts/bend-native-return.XXXXXX")
python3 "$PROJECT_DIR/scripts/check.py" "$PROJECT_DIR/research/NativeMain.bend" --check-only
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/research/NativeMain.bend" -o "$scratch/native"
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/research/NativeSearch.bend" -o "$scratch/search.mjs"
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/Tetris/Game.bend" -o "$scratch/game.mjs"
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/Tetris/Return.bend" -o "$scratch/checker.mjs"
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/Tetris/ReturnDag.bend" -o "$scratch/graph-checker.mjs"
bun --no-env-file --config="$PROJECT_DIR/scripts/bunfig.toml" --no-install \
    "$PROJECT_DIR/research/check-native-search.mjs" "$scratch/game.mjs" "$scratch/search.mjs"
python3 "$PROJECT_DIR/research/check-native-return.py" "$scratch/native" "$scratch/game.mjs" "$scratch/checker.mjs" "$scratch/checks"

python3 "$PROJECT_DIR/scripts/check.py" "$PROJECT_DIR/research/NativeDagMain.bend" --check-only
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/research/NativeDagMain.bend" -o "$scratch/native-dag"
bun --no-env-file --config="$PROJECT_DIR/scripts/bunfig.toml" --no-install \
    "$PROJECT_DIR/research/check-native-dag.mjs" "$scratch/native-dag" "$scratch/game.mjs" "$scratch/checker.mjs" "$scratch/dag-checks" "$scratch/graph-checker.mjs"

python3 "$PROJECT_DIR/scripts/check.py" "$PROJECT_DIR/research/NativeBoundedDagMain.bend" --check-only
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/research/NativeBoundedDagMain.bend" -o "$scratch/native-bounded-dag"
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/Tetris/BoundedReturnDag.bend" -o "$scratch/bounded-graph-checker.mjs"
bun --no-env-file --config="$PROJECT_DIR/scripts/bunfig.toml" --no-install \
    "$PROJECT_DIR/research/check-native-bounded-dag.mjs" "$scratch/native-bounded-dag" "$scratch/game.mjs" "$scratch/bounded-graph-checker.mjs" "$scratch/graph-checker.mjs" "$scratch/bounded-dag-checks" "$scratch/dag-checks/full-bag/report.json"

bun --smol --no-env-file --config="$PROJECT_DIR/scripts/bunfig.toml" --no-install \
    "$PROJECT_DIR/research/check-dag-frontier.mjs" "$scratch/game.mjs" "$scratch/graph-checker.mjs" "$scratch/bounded-graph-checker.mjs" "$scratch/dag-checks" "$scratch/bounded-dag-checks" "$scratch/frontier-checks"
