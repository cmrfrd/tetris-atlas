# Bounded streaming traversal of the complete predecessor carrier

`research/InverseApi.bend` exposes the existing pure Bend action/shift lists,
previous-bag candidates, state bucket, admission gate and actual replay. It
adds no game implementation or public theorem. The ordinary type/proof check
uses the unchanged ten CPU/sixty wall limits. The full-state coverage and exact
edge contracts are in [INVERSE-STATE.md](INVERSE-STATE.md).

`research/inverse-carrier.mjs` visits exactly the requested slice of 1,920 slots:
40 actions × 24 shifts × 2 prior bags. Each slot retains one Bend list of at most
sixteen states. It calls actual Bend `accept` for every candidate and actual
Bend replay again for every accepted occurrence. It validates parent admission,
all eleven full U32 words of the replayed child, and the actual returned line
count. Candidate duplicates are retained with their slot and ordinal. No packed
state key, height cut, target projection or probabilistic equality is used.

Slot `s` means action `floor(s/48)`, shift `8+floor((s mod 48)/2)` and bag index
`s mod 2`. The action order is rotations R0/R90/R180/R270, each with columns 0–9.
The loader checks both catalogs and both bag values against those exact
contracts. A full traversal includes every slot even when a bag cannot replay.
Parallel workers may take disjoint intervals. No move is selected after
inspecting a future draw; these are offline one-step inverse occurrences,
without any claimed policy or universal continuation.

## Stream and bounds

`research/scan-inverse.mjs` takes a build receipt, query JSON and fresh output
directory. The input format is `tetris-inverse-queries-v1`, with exactly
`format`, `limits`, and `queries`. Each query contains eleven `child` words,
`piece` 0–6, and optional integer `first`/`count` slot bounds. Missing bounds mean
the full range; null, empty/out-of-range intervals and extra query fields reject.
The child may be raw/unreachable; emitted parents must pass actual admission.

A command has at most 64 input queries and one budget shared by every query:
16,000,000 charged work units, 40,000 internal milliseconds and 65,536 output rows.
All values may be lowered, including to zero for resource controls. Each API
entry costs one unit, except acceptance and replay cost two to conservatively
include their draw/play calls. These units do not bound machine instructions
inside geometric helpers. The external runner allows fifty wall seconds for
each Game process. At most four actual Game processes run together.

The worker retains the small catalogs, at most 64 input states and query receipts,
one candidate bucket and one 60-byte output buffer. It stores no global parent
set or memo. Consumer retention is outside the library's bound; its visitor must
be synchronous. Runtime allocation/GC and loaded code are additional costs.
These are finite structural/data caps, not hard or aggregate RSS guarantees.

Each `edges.bin` record is fifteen little-endian U32 values: query index, slot,
bucket ordinal, ten parent columns, full parent bag, and actual cleared lines.
Thus a command emits at most 3,932,160 bytes. A short write is retried; file errors
fail the command. Output paths use exclusive creation. Parent state words are
never truncated to the compact ten-byte boundary encoding.

`COMPLETE_RANGE` means that the requested interval was exhausted. A command
returns `COMPLETE_RANGES` only if every requested query interval completes.
Work, wall, row or consumer-stop exhaustion gives UNKNOWN, preserving partial
edges. Completed-slot metadata identifies only fully processed buckets; a
partial bucket may be replayed on a later fresh attempt and produce duplicates.
Unstarted queries are not certified complete. Neither status is a Tetris LOSS,
safe-set certificate or negative result for a longer horizon.

Build receipts bind the API/independent Game modules, Base, pinned compiler/Bun,
ordinary check log and exact transitive Bend sources. The scanner also binds
input, host and hash-helper bytes and checks dependency identities again before
writing its final receipt. A missing receipt or nonzero exit is not completed
coverage. The decoded source and compiler-backend bridges remain unproved.

## Checks and use

```sh
make -C proofs-bend test-inverse-carrier
# Or retain an explicitly named fresh run, from the worktree root:
python3 proofs-bend/research/check-inverse-carrier.py \
  --out artifacts/my-inverse-check
bun --smol --no-env-file --config=proofs-bend/scripts/bunfig.toml --no-install \
  proofs-bend/research/scan-inverse.mjs \
  artifacts/my-inverse-check/build.json queries.json artifacts/my-inverse-output
```

The small check is part of `make test`. It rebuilds the pure API and a separate
canonical Game module, retaining positive outputs and all rejected controls.
`research/check-inverse-carrier.mjs` independently constructs sprites from seven
spawn diagrams, generates original-coordinate submasks, restores each column
row by row, and gates them with separate actual Game draw/play. Its conversion
to/from Game states is independent of the producer's converter. It compares the
entire ordered edge stream, not only the producer's accepted count.

Thirteen concrete raw/valid queries cover every piece, refill/exhaustion,
wrong/high bag bits, overflow, globally gapped boards and nonzero clears.
The finite full grids have 24,960 buckets and 138,896 candidates, with 1,301 emitted
edges all replayed separately and a tight sixteen-entry bucket. Twenty-nine
in-process controls cover inputs, catalogs, bounds, caps, malformed lists,
admission, exact bag equality and edge omissions/duplicates/wrong counts.
Four real worker processes scan 480 disjoint slots each; their concatenated
bytes equal the full serial export. Eight complete/partial exports get exact
scalar reconstruction and separate actual Game replay. Ten CLI/export controls
reject overwrite, bad build/state, null/silent-cut inputs, and corrupted real
records whose hashes/counters were rebound. A capped partial export cannot be
promoted to COMPLETE by editing its receipt.

The full default command sequence passes in 606.581622 seconds: all 198 law
declarations across 132 pure files, 55 fresh positive proof entries, all 192
formal mutants (34 Game / 158 specification), 58 formal negatives, sixteen
existing tooling-control groups, the new 29 in-process/ten CLI-export controls
and all prior finite integrations. A fresh `make -j4 test-inverse-carrier` also
passes after the final Make dependency adjustment. The final `make --dry-run -j4
test` matches the checked command order. The four-worker fixture is in the
serial recipe after earlier prerequisite guards, preventing those guards from
overlapping it under parallel make. No test body, ordinary proof limit or
runtime command was changed by that adjustment.

The first full run stopped at the old history-height-three mutant with no
diagnostic. Its exact retained case subsequently rejected at
`Laws.history_height_bounds` in 7.238233 seconds under the unchanged limits. The
original failed run remains failed; the cause of its missing diagnostic was not
established. The successful full rerun had no competing discovery workers. All
failed logs, fresh receipts, source identities and independent audit bindings
remain under `artifacts/inverse-traversal/`.

All old pure sources and public statements remain byte-for-byte unchanged. The
audit binds final source, focused/default control reports, every fresh proof
baseline/mutant rejection, the ordinary height canary, requested R inputs, all
raw outputs and per-job replay receipts. It retains both successful and failed
evidence rather than treating a recheck as repairing the old run.

## Applying the reference carrier

The frozen existing R target (descriptor SHA256
`e6dce6a13c178fc97ee59a5e603bbbc6b65e454590c1a2747522ba35029adbcf`) has 1,333
exhausted-bag boards. All seven current pieces for every board give 9,331
one-step queries. All 146 jobs complete: 17,915,520 action/shift/bag slots and
101,553,272 raw candidate occurrences, retaining 1,371,962 accepted edge
occurrences. Every stored occurrence is independently reconstructed at its
reported scalar candidate position and replayed through the separate canonical
Game module, including exact whole successor and reported line count. Full
requested-slot/candidate/API/work accounting matches every query. The input
audit reconstructs the complete ordered SQL target×piece product, not only the
producer reports. This is finite computational exhaustion of the reference
carrier, with the universal host/backend bridge still unproved.

The cohort takes 669.225063 observed seconds, first with two workers alongside
the regression run, then four only after its terminal handle was observed. Each
job reserves fifteen million producer work units and keeps discovery plus
independent replay below sixteen million combined charged units and fifty
external seconds. The largest job uses 1,586,116 combined units and 18.327940
seconds; the largest output has 10,673 rows. Producer and replay component RSS
maxima are 123,125,760 and 75,333,632 bytes. These are workload observations,
not a throughput scaling theorem, hard RSS limit or aggregate memory
measurement.

Counts include aliases/duplicates and conditionally valid unreachable parents.
There are 531,668 collectively packed occurrences and 840,294 globally gapped
occurrences. Gapped parents cannot occur on actual-init successful histories by
the existing Bend collective-row invariant. Raw parents reach height 20; packed
occurrences satisfy the prior bound parent height ≤ child height + actual
cleared lines, and are therefore at most 12 for this height-eight target. No
reachable-state or distinct-state count is inferred from occurrence totals.

A post-scan draft incorrectly applied the packed height bound to every raw
parent and failed. The retained counterexample has occupied cells only in rows
18–19: columns 262144,0,262144, then seven 786432 words, with only T remaining.
It is live and normalized but globally gapped. T/R0/column 0 clears two rows and
returns the exact empty board/bag 0, dropping height 20 to 0. A closed ordinary
Bend canary checks this exact result and acceptance; three negatives reject
false packedness, height 19 and a wrong line count. It is an external artifact
canary, outside the unchanged 198-declaration corpus.

A fresh stripped blind review agrees after correcting one T-orientation word
from the pure source. An earlier unexecuted reflexivity draft had been written
before that review; it was retained, its body removed, then restored only after
the blind reading and correction. The review/data/checked-source bindings and
workflow correction are explicit in `height-review/`. No unchecked early draft
is presented as a passed proof. The failure reinforces why height pruning must
retain its packed-row premise; no Game rule or existing theorem was changed.

These outputs are untrusted one-step edge occurrences. Before adding a source
to an existing positive-program bank, run its normal complete all-row,
all-current-choice, target SQL, canonical Bend and semantic-control acceptance.
No bank, checkpoint, prior source or restricted-producer UNKNOWN is changed by
this tool. A nonempty safe closed family and universal actual-init entry remain
open. The next constructive step is composing complete piece obligations over
exact parent states and admitting the resulting online programs, then checking
renewal/closure and actual empty-board entry.

The pure proof corpus, Game, native producers, vendored SQLite and toolchain pins
remain unchanged. Optional BendTT kernel checking and uninstalled upstream
lawcheck/statechart tooling remain unrun; no new Bend state-machine core is
introduced. Native/SQLite/root Rust gates are skipped because their source and
dependency closures are unchanged. No installation, root-main merge or push is
performed. The root guide, kernel PERFORMANCE and SQLite docs need no edit.

For the subsequent exact-state composition and admission, see
[INVERSE-PROGRAMS.md](INVERSE-PROGRAMS.md).
