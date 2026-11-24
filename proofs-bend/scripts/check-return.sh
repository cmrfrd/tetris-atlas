#!/bin/sh
set -eu
. "$(dirname -- "$0")/common.sh"
scratch=$(mktemp -d "$REPO_DIR/artifacts/bend-online-return.XXXXXX")
engine="$scratch/game.mjs"
checker="$scratch/return.mjs"
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/Tetris/Game.bend" -o "$engine"
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/Tetris/Return.bend" -o "$checker"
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
import copy
import hashlib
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
substituted = copy.deepcopy(win)
item = substituted["results"][0]
certificate = Path(item["certificate"]["file"])
lines = certificate.read_text().splitlines()
header = json.loads(lines[0])
header["start"] = {"$": "State", "board": {"$": "Board", **dict.fromkeys("abcdefghij", 0)}, "remaining": 0}
lines[0] = json.dumps(header)
changed = p / "substituted.jsonl"
changed.write_text("\n".join(lines) + "\n")
item["certificate"] = {"file": str(changed), "sha256": hashlib.sha256(changed.read_bytes()).hexdigest(), "bytes": changed.stat().st_size}
(p / "substituted.json").write_text(json.dumps(substituted))
fractional = copy.deepcopy(win)
item = fractional["results"][0]
lines = Path(item["certificate"]["file"]).read_text().splitlines()
header = json.loads(lines[0]); header["firstMove"] = 0.5; lines[0] = json.dumps(header)
changed = p / "fractional.jsonl"; changed.write_text("\n".join(lines) + "\n")
item["firstMove"] = 0.5
item["certificate"] = {"file": str(changed), "sha256": hashlib.sha256(changed.read_bytes()).hexdigest(), "bytes": changed.stat().st_size}
(p / "fractional.json").write_text(json.dumps(fractional))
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

if run "$driver" --engine "$engine" --verify "$scratch/substituted.json" > "$scratch/substituted.log" 2>&1; then
    echo "ERROR: legacy certificate accepted an injected starting state" >&2
    exit 1
fi
if ! grep -q 'certificate header mismatch' "$scratch/substituted.log"; then
    cat "$scratch/substituted.log" >&2
    exit 1
fi
echo "Rejected legacy starting-state substitution with an updated digest."

if run "$PROJECT_DIR/research/check-return-bend.mjs" "$engine" "$checker" "$scratch/fractional.json" > "$scratch/fractional.log" 2>&1; then
    echo "ERROR: compiled Bend checker received a fractional move" >&2
    exit 1
fi
if ! grep -q 'header mismatch' "$scratch/fractional.log"; then
    cat "$scratch/fractional.log" >&2
    exit 1
fi
echo "Rejected a fractional move before calling the typed Bend core."
