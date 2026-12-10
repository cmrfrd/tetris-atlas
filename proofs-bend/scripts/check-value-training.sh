#!/bin/sh
# Keep native executables, reference outputs and checkpoint evidence together.
set -eu
. "$(dirname -- "$0")/common.sh"

root="$REPO_DIR/artifacts/value-training"
mkdir -p "$root"
run=$(mktemp -d "$root/check.XXXXXX")
printf 'Value training check outputs: %s\n' "$run"

for name in ModelCheck SearchCheck Training; do
    "$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/Examples/RunValue$name.bend" -o "$run/$name"
done

"$run/ModelCheck" > "$run/parity.txt"
"$run/ModelCheck" overfit > "$run/overfit.txt"
python3 "$PROJECT_DIR/scripts/value-reference.py" "$run/parity.txt" "$run/overfit.txt"
"$run/SearchCheck" +RTS --threads 4 --gpu off > "$run/search.txt"
cat "$run/search.txt"

train="$run/Training"
"$train" warmup 1 12 16 2 193 3 2 "$run/continuous.bin" 2 > "$run/continuous.csv"
"$train" warmup 2 12 16 2 193 12 1 "$run/first.bin" > "$run/resumed.csv"
"$train" resume-warmup 0 12 16 2 0 1 1 "$run/first.bin" "$run/resumed.bin" 4 >> "$run/resumed.csv"
cmp "$run/continuous.csv" "$run/resumed.csv"
cmp "$run/continuous.bin" "$run/resumed.bin"
printf '%s\n' 'Checkpoint resume, actor waves, and microbatch widths matched byte for byte.'

python3 "$PROJECT_DIR/scripts/run-value-training.py" --log "$run/metrics.jsonl" -- \
    "$train" warmup 1 12 16 2 193 3 2 "$run/observed.bin" 2 > "$run/observed.csv" 2> "$run/observed.log"
cmp "$run/continuous.csv" "$run/observed.csv"
cmp "$run/continuous.bin" "$run/observed.bin"
python3 - "$run/metrics.jsonl" <<'PYTHON'
import json
import math
import sys

with open(sys.argv[1]) as report:
    rows = [json.loads(line) for line in report]
assert rows[0]["event"] == "started"
final = rows[-1]
assert final["event"] == "completed" and final["completed_updates"] == 2
assert final["batch_step"] == final["optimizer_step"] == 2
assert final["batch_samples"] > 0
assert 0 <= final["lines_cleared"] <= 4 * final["pieces"] / 10
assert final["line_clear_rate"] == final["lines_cleared"] / final["pieces"]
assert abs(final["batch_loss"] - final["loss"]) < 1e-6
assert 0 <= final["mean_value"] <= 1 and 0 <= final["mean_target"] <= 1
assert 0 <= final["value_entropy_nats"] <= math.log(2) + 1e-6
assert 0 <= final["mean_stack_height"] <= final["peak_stack_height"] <= 20
PYTHON
printf '%s\n' 'Training telemetry preserved receipts and checkpoint bytes.'

head -c 32 "$run/first.bin" > "$run/truncated.bin"
cat "$run/first.bin" > "$run/trailing.bin"
printf '\000' >> "$run/trailing.bin"
cp "$run/first.bin" "$run/bad-version.bin"
printf '\000' | dd of="$run/bad-version.bin" bs=1 count=1 conv=notrunc 2>/dev/null
cp "$run/first.bin" "$run/relu-format.bin"
printf 'TKU2' | dd of="$run/relu-format.bin" bs=1 count=4 conv=notrunc 2>/dev/null
for file in truncated trailing bad-version relu-format; do
    if "$train" puct 0 4 16 2 193 3 "$run/$file.bin" > "$run/$file.log" 2>&1; then
        printf 'Accepted malformed checkpoint %s\n' "$file" >&2
        exit 1
    fi
    grep -Fq 'invalid or truncated value-model checkpoint' "$run/$file.log"
done
printf '%s\n' 'Truncated, trailing-byte, unknown-version and ReLU checkpoints were rejected.'

"$train" train 1 8 16 2 279 3 1 "$run/puct.bin" > "$run/puct.csv"
grep -q '^update,1,' "$run/puct.csv"
printf '%s\n' 'PUCT self-training completed an Adam update.'

"$train" train-guided 1 8 16 2 279 3 1 "$run/guided.bin" > "$run/guided.csv"
grep -q '^update,1,' "$run/guided.csv"
"$train" loss 0 8 16 2 71 3 "$run/puct.bin" "$run/guided.bin" > "$run/guided-loss.csv"
grep -q '^loss,8,' "$run/guided-loss.csv"
printf '%s\n' 'Guided PUCT trained on episode returns and supplied fixed-model loss targets.'

"$train" train-quality 1 8 16 2 279 3 1 "$run/quality.bin" > "$run/quality.csv"
grep -q '^update,1,' "$run/quality.csv"
"$train" loss-quality 0 8 16 2 71 3 "$run/quality.bin" "$run/guided.bin" > "$run/quality-loss.csv"
grep -q '^loss,8,' "$run/quality-loss.csv"
printf '%s\n' 'Quality training and frozen quality loss completed.'

"$train" resume-quality-dellacherie 1 8 16 2 0 3 1 "$run/quality.bin" "$run/dellacherie.bin" > "$run/dellacherie.csv"
grep -q '^update,2,' "$run/dellacherie.csv"
"$train" loss-quality-dellacherie 0 8 16 2 71 3 "$run/dellacherie.bin" "$run/quality.bin" > "$run/dellacherie-loss.csv"
grep -q '^loss,8,' "$run/dellacherie-loss.csv"
printf '%s\n' 'Dellacherie quality training resumed and evaluated a frozen target policy.'

TETRIS_MAX_HEIGHT=4 TETRIS_MAX_HOLES=2 "$train" resume-quality-dellacherie \
    1 16 16 2 0 3 1 "$run/dellacherie.bin" "$run/bounded.bin" > "$run/bounded.csv"
grep -q '^update,3,' "$run/bounded.csv"
TETRIS_MAX_HEIGHT=20 TETRIS_MAX_HOLES=2 python3 "$PROJECT_DIR/scripts/run-value-training.py" \
    --max-height 4 --log "$run/bounded.jsonl" -- "$train" resume-quality-dellacherie \
    1 16 16 2 0 3 1 "$run/dellacherie.bin" "$run/bounded-monitored.bin" \
    > "$run/bounded-monitored.csv" 2> "$run/bounded-monitored.log"
cmp "$run/bounded.bin" "$run/bounded-monitored.bin"
cmp "$run/bounded.csv" "$run/bounded-monitored.csv"
python3 "$PROJECT_DIR/scripts/run-value-training.py" \
    --max-height 1 --max-holes 0 --log "$run/bounded-terminal.jsonl" -- \
    "$train" replay-counterexample 0 8 16 2 193 3 "$run/bounded.bin" O 2> "$run/bounded-terminal.log"
grep -q '^counterexample-replay,top-out,0,1$' "$run/bounded-terminal.log"
python3 - "$run/bounded.jsonl" "$run/bounded-terminal.jsonl" <<'PYTHON'
import json
import sys

for path, height, holes in zip(sys.argv[1:], ("4", "1"), ("2", "0")):
    with open(path) as report:
        rows = [json.loads(line) for line in report]
    assert rows[0]["event"] == "started" and rows[-1]["event"] == "completed"
    assert all(row["requested_board_limits"] == {"max_height": height, "max_holes": holes}
               for row in rows)
PYTHON
if TETRIS_MAX_HOLES=invalid "$train" quality 0 8 16 2 193 3 > "$run/bad-limit.log" 2>&1; then
    printf '%s\n' 'Accepted a malformed board limit.' >&2
    exit 1
fi
grep -q 'must be nonnegative integers within board capacity' "$run/bad-limit.log"
printf '%s\n' 'Configurable caps applied to training and exact counterexample replay.'

TETRIS_MAX_HEIGHT=4 TETRIS_MAX_HOLES=2 "$train" resume-worst-case \
    1 16 16 2 0 3 1 "$run/dellacherie.bin" "$run/worst-case.bin" > "$run/worst-case.csv"
grep -q '^update,3,' "$run/worst-case.csv"
TETRIS_MAX_HEIGHT=4 TETRIS_MAX_HOLES=2 "$train" loss-worst-case \
    0 12 16 2 193 3 "$run/worst-case.bin" "$run/dellacherie.bin" > "$run/worst-case-loss.csv"
grep -q '^loss,[1-9]' "$run/worst-case-loss.csv"
printf '%s\n' 'Worst-case targets trained and evaluated against a frozen teacher.'

if "$train" train 0 8 16 2 279 3 1 "$run/zero-waves.bin" 0 > "$run/zero-waves.log" 2>&1; then
    printf '%s\n' 'Accepted a zero actor-wave count.' >&2
    exit 1
fi
grep -Fq 'usage: value-training' "$run/zero-waves.log"
test ! -e "$run/zero-waves.bin"

"$train" replay-counterexample 0 8 16 2 279 3 "$run/dellacherie.bin" OISZTLJO > "$run/legal-trace.csv"
grep -q '^counterexample-replay,survived,8,8$' "$run/legal-trace.csv"
if "$train" replay-counterexample 0 8 16 2 279 3 "$run/dellacherie.bin" OO > "$run/illegal-trace.log" 2>&1; then
    printf '%s\n' 'Accepted an illegal repeated piece in the same bag.' >&2
    exit 1
fi
grep -q 'expected a nonempty legal 7-bag trace' "$run/illegal-trace.log"
TETRIS_COUNTEREXAMPLE_PROBES=1 python3 "$PROJECT_DIR/scripts/run-value-training.py" --log "$run/counterexamples.jsonl" -- \
    "$train" train-counterexamples 2 192 24 3 279 32 1 "$run/counterexamples.bin" 1 \
    +RTS --threads 2 --gpu off > "$run/counterexamples.csv" 2> "$run/counterexamples.log"
python3 - "$run/counterexamples.jsonl" <<'PYTHON'
import json
import sys

with open(sys.argv[1]) as report:
    final = [json.loads(line) for line in report][-1]
assert final["event"] == "completed" and final["optimizer_step"] == 1
assert final["counterexample_attempts"] == 1
assert final["counterexample_capped"] == 1 and final["counterexample_top_outs"] == 0
assert final["counterexample_samples"] == 0
assert final["counterexample_ordinary_loss"] == final["batch_loss"]
PYTHON
printf '%s\n' 'Counterexample mode checked the bag and kept capped searches out of replay.'

TETRIS_COUNTEREXAMPLE_PROBES=4 python3 "$PROJECT_DIR/scripts/run-value-training.py" --log "$run/multi-probe.jsonl" -- \
    "$train" train-counterexamples 2 192 24 3 279 32 1 "$run/multi-probe.bin" 1 \
    +RTS --threads 2 --gpu off > "$run/multi-probe.csv" 2> "$run/multi-probe.log"
python3 - "$run/multi-probe.jsonl" <<'PYTHON'
import json
import sys

with open(sys.argv[1]) as report:
    final = [json.loads(line) for line in report][-1]
assert final["event"] == "completed" and final["optimizer_step"] == 1
assert final["counterexample_attempts"] == 4
assert final["counterexample_last_probe_seconds"] > 0
assert sum(final[f"counterexample_{status}"] for status in
           ("capped", "top_outs", "incomplete", "replay_mismatches", "duplicates")) == 4
assert final["counterexample_samples"] * 9 <= final["samples"]
PYTHON
"$train" probe-counterexamples 0 8 16 2 193 3 "$run/dellacherie.bin" 4 > "$run/fresh-probes.csv"
test "$(grep -c '^probe,.*capped,8$' "$run/fresh-probes.csv")" -eq 4
TETRIS_COUNTEREXAMPLE_MINER=mixed "$train" probe-counterexamples 0 8 16 2 193 3 "$run/dellacherie.bin" 4 \
    > "$run/screened-probes.csv"
test "$(grep -c '^probe,.*capped,8$' "$run/screened-probes.csv")" -eq 4
printf '%s\n' 'Four-probe updates kept the shared replay cap and the frozen probe ran four attempts.'
