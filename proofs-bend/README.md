# Tetris proofs in Bend2

This project studies infinite safe play from an empty 20×10 board with hard
drop only, no hold, no lookahead and every ordering of every seven-piece bag.
The [seven-piece family certificate](STATUS.md#seven-piece-family-certificate)
covers all bag orders from 4,628,646 boundary boards, including empty.
The [streaming checker](Tetris/FamilyVerifier.bend) has a
[soundness proof](Proofs/FamilyVerifier.bend) and a
[proof of its file-reading model](Proofs/FamilyReader.bend). A full verdict gives
infinite play from empty and a fixed policy with zero first-loss counts.
BendTT checks the algorithm. Native Bend and the canonical Rust game
independently replay the witness. See the
[replay guide](REFERENCE.md#run-the-verified-checker) for the command,
evidence and execution assumptions.

The kernel also checks the [first bag](REFERENCE.md#isolating-the-first-bag)
and [one later record](REFERENCE.md#check-a-pair-of-starts-and-the-family-reduction).
A kernel proof of concrete acceptance for the entire family and a general
Rust correspondence theorem remain open.

The [illustrated proof](solution/figures/index.html) follows a real opening
through two possible endings, then shows why every landing has a continuation.
Read [how we found the seven-bag solution](solution/README.md) for the
earlier proofs, the search that closed the family, a worked opening and
the argument from one bag to infinite play.

The [portable witness](REFERENCE.md#preserve-the-frozen-witness) packages
the strategy, pinned verifier sources, proof files and replay receipts.
Use the [archive instructions](scripts/family-bundle/README.md) to check
a saved ZIP without repeating the search.

The separate six-row, two-hole training game has a checked guarantee of
30 draws from empty for every legal bag order.

The [first viability review](STATUS.md#first-symbolic-viability-review)
covers a height-seven placement theorem, its two-draw limit, and a
two-board policy for a reduced O/I game. See the
[research plan](REFERENCE.md#research-plan-for-symbolic-viability) for the
standard-game objective. Run `make test-viability` from `proofs-bend/` to
[reproduce the reduced controls](REFERENCE.md#running-the-viability-controls).

The [ranked proof experiments](REFERENCE.md#ranked-loss-and-ranked-recovery)
cover finite adversarial refutations, bounded recovery and cross-engine
replay. The [current results](STATUS.md#ranked-boundary-certificates)
record their bounds and open obligations.

## Value-model training

Run the native learner and its verification from `proofs-bend/`.

```sh
make value-check

mkdir -p ../artifacts/value-training
run=$(mktemp -d ../artifacts/value-training/run.XXXXXX)
./scripts/bend Examples/RunValueTraining.bend -o "$run/value-training"
"$run/value-training" train-guided 1 256 32 4 1234 32 2 "$run/learner.part" 4 &&
  mv "$run/learner.part" "$run/learner.bin"
"$run/value-training" guided 1 256 32 4 470310 32 "$run/learner.bin"
```

The training arguments after the mode are log₂ actor count, per-episode piece
limit, simulations per turn, search depth, starting seed, and microbatch size.
The example runs two Adam updates, each accumulating four waves of two
actors. Each episode stops after 256 placements or at top-out. The final
optional argument is the number of actor waves per update and defaults to
one. The example publishes the checkpoint after the native writer closes it.
Evaluation uses its own seed and prints a row for each episode. Append
`+RTS --threads N --gpu off` to set the CPU worker count. Invoke the executable
without arguments to see all modes, including
`warmup`, `resume-guided`, and the heuristic baseline. Use `loss` with a fixed
held-out seed range to compare checkpoint loss on the same episode targets.
An optional second checkpoint fixes the guided policy that generates those
targets. Use `train-quality` or `resume-quality` to train the single head
on the combined reward, and `quality` to evaluate that policy.
`loss-quality` compares checkpoints against a frozen quality policy.
Add `-dellacherie` to a quality-mode command to use the placement-feature
prior. The checkpoint stores the next training seed so resumed rounds use
new games. Use a SwiGLU checkpoint (tag `TKSG`) when resuming.
Use the same feature encoder for training, evaluation, and replay. The `TKSG`
tag identifies the model layout. Archived afterstate checkpoints also require
their archived feature encoder, even when the checkpoint loads successfully.

For a monitored run, wrap the native command and set the reporting interval
in seconds. The launcher displays progress on stderr and saves the same
JSON Lines records for plotting. Redirect stdout to keep the episode and
optimizer CSV receipts. Each progress record includes the requested board
limits. An unset limit is recorded as `null`.

```sh
python3 scripts/run-value-training.py --interval 10 --log "$run/progress.jsonl" -- \
  "$run/value-training" train-quality-dellacherie 2 256 48 4 1234 32 4 "$run/quality.bin" 2 \
  > "$run/episodes.csv"
uv run --script scripts/plot-value-training.py "$run/progress.jsonl"
```

The plot defaults to `progress.png` beside the log. Use `--output` for a
different path. The plots include lines cleared per piece and per second. You can plot while training is running.

### Board limits

Use `--max-height` and `--max-holes` on the monitored launcher with
quality training and evaluation modes, worst-case modes, or counterexample
commands. For direct native runs, set `TETRIS_MAX_HEIGHT` and
`TETRIS_MAX_HOLES`. Each launcher flag overrides its corresponding
environment variable. Search checks the settled board after the standard
line clear. A hole is an empty cell with an occupied cell above it in the
same column. Each cap is inclusive. An unset limit allows the full range
for that quantity.

```sh
python3 scripts/run-value-training.py --max-height 6 --max-holes 2 \
  --log "$run/bounded.jsonl" -- \
  "$run/value-training" resume-worst-case \
  2 256 48 4 0 32 32 "$run/learner.bin" "$run/bounded.bin" 2
```

A bounded episode reports `top-out` when the current piece has no
in-bounds placement. Supply the same caps to compare checkpoints or
replay a counterexample. The checkpoint stores the model and optimizer.
An exact policy guarantees ten draws at four rows and two holes.
An adversary can force failure by draw eleven after an S opening. The
longer capped experiments use six rows and two holes. See the
[checked feasibility results](STATUS.md).

### Worst-case targets

Use `train-worst-case` or `resume-worst-case` to train the scalar head
on how many upcoming placements can be guaranteed against every legal
draw within a short horizon. PUCT chooses among placements with the
strongest guarantee. Use `loss-worst-case INPUT TEACHER` to score a
checkpoint on fixed targets, and `quality-dellacherie INPUT` to measure
the trained model with the standard search on new games under the same
limits.

### Counterexample self-play

Use `resume-counterexamples` in place of `resume-quality-dellacherie` to
mine legal draw orders and add checked repair positions to the ordinary
replay batch. The default is one probe per update. Set
`TETRIS_COUNTEREXAMPLE_PROBES=4` on the training launcher to try four.
Independent probes run in parallel and share one replay cap. A small
ordinary batch can leave too little room for one complete set of repair
examples. Check the injected sample count before attributing a replay
improvement to those examples. The default miner searches every legal draw. Set
`TETRIS_COUNTEREXAMPLE_MINER=mixed` to combine exhaustive and screened
probes. The plot reports mining and repair time and confirmed failures
per probe minute. Wrap it with the same training launcher. The
plot adds mining, repair, retest, and replay-sample panels when this mode
reports metrics. The CSV includes each confirmed witness and its search
seed.

To replay a saved CSV witness, use the checkpoint from before that
update, the same simulation count and depth, and the recorded search
seed and piece string.

```sh
"$run/value-training" replay-counterexample 0 256 48 4 "$search_seed" 32 \
  "$checkpoint" "$pieces"
```

Replay prints the outcome, successful placements, and draw count.
It rejects malformed or illegal 7-bag traces before invoking the model.

Use `probe-counterexamples` to test a frozen checkpoint with new search
seeds. This example probes 16 draw orders with up to 256 draws each.

```sh
"$run/value-training" probe-counterexamples 0 256 48 4 1894301077 32 "$checkpoint" 16
```

See the [training reference](REFERENCE.md#learned-value-model) for contracts and
[STATUS.md](STATUS.md) for the current measurements.

## Worktree

The project lives in `tetris-proofs-bend` on `feat/tetris-proofs-bend`.
[STATUS.md](STATUS.md) records the current result,
[OBLIGATIONS.md](OBLIGATIONS.md) the missing claims,
[REFERENCE.md](REFERENCE.md) the game and proof interfaces, and
[AGENTS.md](AGENTS.md) the working rules.

```sh
make -C proofs-bend bootstrap
make -C proofs-bend check
make -C proofs-bend test
make -C proofs-bend overnight-return SEARCH_FUEL=32 BEAM_WIDTH=4
```

`bootstrap` fetches the pinned Bend2 compiler into ignored `artifacts/toolchains`.
The compiler is written in TypeScript and launched by the pinned Bun runtime;
produced native programs also need the compiler's native backend. The tracked
Tetris implementation and proofs are Bend source. Shell scripts launch and
bound the checks and experiments. The Python script below plots diagnostic
receipts offline.

`make check` checks the Bend entries in waves of four by default. Set
`CHECK_JOBS=N` to change the number of concurrent entries. Each check has a
budget of 20 CPU / 60 wall seconds. The runner reports elapsed time per entry.

`make -C proofs-bend codec-factored` runs the algebraic board-codec probes.
`make -C proofs-bend codec-row-sweep` checks the rolling row-count backend
against the structural codec. `make -C proofs-bend codec-row-sweep-wide`
also checks IDs beyond the native word size.
The [codec reference](REFERENCE.md#factored-codec-without-a-board-table)
describes the constructor, supported keys and proof status.
`make test` adds proof-index checks, archive tests and Bend negative controls.
Optional `make verdict` requests
independent kernel checking and needs its separate backend. These checks do not
prove correspondence with [the canonical Rust engine](../crates/tetris-game).
The overnight target compiles [RunReturnSearch.bend](RunReturnSearch.bend), then
runs successive Bend search budgets, starting at `SEARCH_FUEL` and increasing
by four after each completed UNKNOWN. The beam keeps up to `BEAM_WIDTH`
distinct placements at each visible turn. It defaults to four. Use width zero
to keep all generated placements in the original order. All legal draws
remain obligations. The whole run has an eight-hour wall cap. It defaults to
the host CPU count capped at eight native threads and a 6 GiB sampled RSS
cutoff. Set `BEND_SEARCH_THREADS` to override the thread count. This structural
budget is separate from the fixed five-bag game horizon. The runner streams
JSON Lines to standard output and the saved `.jsonl` receipt. Its first event,
`json_receipt`, contains the saved file's path. Set `BEND_SEARCH_OUTPUT=text`
for live text output and a text-only receipt.
The native search reports solved and pending roots, the current root's height,
first placements tried and queued, and the status of all seven first-piece
branches. The watchdog reports elapsed time, CPU time and sampled memory once
a minute.
First placement counts cover the current root and fuel attempt. The receipt
contains counts only, with no move records. A cap hit or UNKNOWN leaves
closure unresolved.

With eight or more threads, the T lane splits a batch into two parts. The
reported count follows the original move order and excludes speculative work
after an earlier success.

For a diagnostic run, choose the same fuel and beam settings with the separate
native entry:

```sh
BEND_SEARCH_WALL_SECONDS=20 make -C proofs-bend diagnostic-return SEARCH_FUEL=72 BEAM_WIDTH=4
make -C proofs-bend profile-return-lanes SEARCH_FUEL=72 BEAM_WIDTH=4
```

Use `fair-return` to give lower-ranked opening placements work while the
highest-ranked unfinished placement is still searching. The same JSON receipt
and plotting command work for both schedules.

`diagnostic-return` reports recursive work, failure locations, the placement
funnel, and open draw and root obligations. `profile-return-lanes` runs the
seven opening draws as isolated processes to measure CPU time per lane. Use
`overnight-return` for throughput measurements. It compiles the uninstrumented
search. See [REFERENCE.md](REFERENCE.md) for field definitions and timing.

Set `BEND_SEARCH_WALL_SECONDS=0` to run without a wall limit:

```sh
BEND_SEARCH_WALL_SECONDS=0 BEND_SEARCH_THREADS=4 make -C proofs-bend fair-return SEARCH_FUEL=1024 BEAM_WIDTH=4
```

The memory watchdog stays active, and each attempt retains the five-bag
search horizon. JSON receives checkpoints throughout the run.

Use the path from the diagnostic run's `json_receipt` event to plot its JSON
Lines file with uv while the search runs or after it stops. The script's inline
metadata supplies Matplotlib:

```sh
uv run --script proofs-bend/scripts/plot-return-search.py "$json_receipt"
```

The script writes `overview.png`, `target-hits.png`, and, when histogram
samples exist, `bottlenecks.png` beside the receipt in a `.plots` directory.
The target-hit plot compares linear and power-law fits and shows hits per
million placement trials. Use `--output-dir` to choose another directory.
To convert a saved text receipt:

```sh
awk -f proofs-bend/scripts/return-receipt-json.awk "$text_receipt" > "$text_receipt.jsonl"
```

## Source layout

- [Tetris/Game.bend](Tetris/Game.bend) implements `init`, `draw` and `play`.
- `Tetris/` holds game observations and certificate definitions.
- `make proof-index QUERY="online policies"` locates each public law and its
  checked body. [REFERENCE.md](REFERENCE.md) maps the check entries.
- `Examples/` holds finite Bend witnesses.
- [Tetris/ReturnSearch.bend](Tetris/ReturnSearch.bend) contains the bounded
  renewal search, exact successor deduplication and independent acceptance
  check. Its public laws live in [ReturnSearchLaws](Proofs/ReturnSearchLaws.bend).
- [Tetris/ReturnDiagnostics.bend](Tetris/ReturnDiagnostics.bend) contains the
  resumable diagnostic evaluator and counter definitions.

Historical experiments and results remain recoverable from Git history. This
checkout starts future computation work from the Bend proof library.
