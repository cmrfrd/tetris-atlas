#!/bin/sh
set -eu
. "$(dirname -- "$0")/common.sh"
scratch=$(mktemp -d "$REPO_DIR/artifacts/bend-online-return.XXXXXX")
engine="$scratch/game.mjs"
checker="$scratch/return.mjs"
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/Tetris/Game.bend" -o "$engine"
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/Rules/Return.bend" -o "$checker"
run() {
    bun --no-env-file --config="$PROJECT_DIR/scripts/bunfig.toml" --no-install "$@"
}
driver="$PROJECT_DIR/research/parallel-return.mjs"
run "$PROJECT_DIR/research/check-return-search.mjs" "$engine" --full-bag
run "$driver" --engine "$engine" --out "$scratch/win" --height 4 --cache 0 --workers 2 --work 2000000 > "$scratch/win.log"
run "$driver" --engine "$engine" --verify "$scratch/win/report.json"
run "$PROJECT_DIR/research/check-return-bend.mjs" "$engine" "$checker" "$scratch/win/report.json" "$scratch/bend-acceptance.json"
run "$driver" --engine "$engine" --out "$scratch/work" --height 4 --workers 2 --work 1 > "$scratch/work.log"
run "$driver" --engine "$engine" --out "$scratch/bytes" --height 4 --workers 2 --bytes 1024 > "$scratch/bytes.log"
python3 - "$scratch" <<'PY'
import json
from pathlib import Path
import sys
p = Path(sys.argv[1])
win = json.loads((p / "win/report.json").read_text())
assert win["status"] == "WIN" and win["checkedLeafPaths"] == "5040"
assert all(r["peakEntries"] == 0 and r["replay"]["peakPending"] <= 37 for r in win["results"])
assert len(json.loads((p / "bend-acceptance.json").read_text())["shards"]) == 7
for name in ("work", "bytes"):
    result = json.loads((p / name / "report.json").read_text())
    assert result["status"] == "UNKNOWN" and result["checkedLeafPaths"] == "0"
    assert all(r["certificate"] is None for r in result["results"])
win["results"][1]["firstPiece"] = win["results"][0]["firstPiece"]
(p / "duplicate.json").write_text(json.dumps(win))
PY
if run "$driver" --engine "$engine" --verify "$scratch/duplicate.json" > "$scratch/duplicate.log" 2>&1; then
    echo "ERROR: duplicate initial-piece coverage accepted" >&2
    exit 1
fi
if ! grep -q 'incomplete or incompatible report' "$scratch/duplicate.log"; then
    cat "$scratch/duplicate.log" >&2
    exit 1
fi
echo "Passed parallel-return integration: no-cache WIN, pure Bend replay, work/byte UNKNOWN, duplicate-root rejection."
