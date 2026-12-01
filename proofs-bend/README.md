# Tetris proofs in Bend2

This project studies infinite safe play from an empty 20×10 board with hard
drop only, no hold, no lookahead and every ordering of every seven-piece bag.
The current Bend library proves game properties and conditional policy
soundness. **It does not yet contain a closed survival policy or guaranteed
entry from empty.** The bounded low-band renewal experiment is now prepared.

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

`make check` checks the Bend entries under 20 CPU / 60 wall seconds each.

`make -C proofs-bend codec-factored` runs the algebraic board-codec probes.
`make -C proofs-bend codec-row-sweep` checks the rolling row-count backend
against the structural codec. `make -C proofs-bend codec-row-sweep-wide`
also checks IDs beyond the native word size.
The [codec reference](REFERENCE.md#factored-codec-without-a-board-table)
describes the constructor, supported keys and proof status.
`make test` adds two small negative controls. Optional `make verdict` requests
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
