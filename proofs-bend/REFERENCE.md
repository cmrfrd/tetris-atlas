# Game, proof and certificate reference

This guide owns stable contracts. [STATUS.md](STATUS.md) owns current results;
[OBLIGATIONS.md](OBLIGATIONS.md) owns unfinished claims. Historical experiment
parameters remain recoverable through [HISTORY.md](HISTORY.md).

## Game semantics

The target uses 20 playable rows and ten columns, only hard drop, no hold, no
lookahead and every ordering of every seven-piece bag. Remaining bag membership
is visible; the future permutation is not. The Bend kernel is
[Tetris/Game.bend](Tetris/Game.bend); the canonical Rust implementation is
[crates/tetris-game](../crates/tetris-game), with formal correspondence still open.

`Board` stores ten U32 columns in physical order. Low bits hold board cells;
rows 20–31 preserve temporary overflow until clearing. `State` adds remaining
bag membership. `init()` creates empty/full-bag state. `draw(state,piece)` refills
an exhausted mask and either returns a Turn with that piece removed or rejects
an absent piece. `play(turn,rotation,column)` returns Invalid, TopOut or
Played with exact successor state and line count. Constructors are internal;
admitted histories start through the interface.

Shapes use pre-aligned high-nibble cells and low offset metadata. A four-column
window exposes reading, common hard-drop shift, local placement and writing.
The game keeps physical column order and canonical orientation aliases, including
J's R90/R270 labeling. The shape catalog has independent coordinate correspondence
and metadata laws. The placement path clears before testing loss.

For arbitrary raw boards, clearing exactness assumes enough fuel. For normalized
admitted placements, the four-row budget is proved sufficient. Do not erase that
premise when moving between raw-board and reachable-history arguments.

## Proof map

[LAWS.bend](LAWS.bend) is the exact statement index and [PROOF.bend](PROOF.bend)
wires its proofs in the same thirteen subject sections and declaration order.
Follow imports to the relevant Tetris/Proofs modules rather than
maintaining a second exhaustive law list. Representative entry points:

| Family | Public laws / modules | Scope |
| --- | --- | --- |
| Shapes and placement | `shape_geometry`, `shape_cells`, `shape_offsets`, `shape_width`, `window_round_trip`, `right_wall` | Actual catalog and fixed-width interface |
| Hard drop | `height_exact`, `hard_drop_descent_clear`, `hard_drop_blocked_below`, `landing_sprite_disjoint` | Discrete descent, nonoverlap and next-step contact under stated bounds |
| Clearing | `full_rows_exact`, `collapse_board_exact`, `clear_exact`, `placement_clearing_exact` | Structural full-row observation, stable deletion and fuel adequacy |
| State and bags | `initial_state_valid`, `game_history_state_valid`, `draw_removes_one`, `full_bag_exactly_once`, `game_history_bag_partition` | Successful actual histories and exact consumption/refill |
| Conservation | `successful_play_conserves_cells`, `game_history_conserves_cells`, `same_board_bag_cycle_multiple_five` | Four added cells, ten per clear; same-board complete-bag cycles obey five-bag divisibility |
| Reflection | `reflection_play`, `reflection_policy_closed_new_game`, `policy_shards_closed_new_game` | Full-state/piece reflection including S/Z and L/J bag permutation |
| Policy and entry | `closed_policy_new_game`, `policy_entry_new_game`, `controllable_predecessor_exact` | Conditional on complete checker acceptance and required initial/target membership |
| Return certificates | `return_tree_sound`, `return_graph_sound`, `return_graph_all_rows`, `return_graph_bank_new_game`, `shared_return_graph_new_game` | Ranked finite programs, nonempty renewal and entry composition |
| Budgets and geometry | `potential_play_bound`, `return_budget_sound`, `normalized_occupancy_capacity`, `packed_rows_history`, `history_height_bounds` | Exact stated structural/height/occupancy hypotheses; no unconditional survival |
| Reversing transitions | `restore_actual_clear`, `restore_parent_after_play`, `submask_enumeration_complete`, `inverse_replay_complete` | Clearing masks, parent reconstruction and actual replay correspondence |
| Inverse composition | `inverse_partition_split`, `inverse_partition_join`, `inverse_incremental_split`, `inverse_incremental_join` | Supplied replies/turns; host enumeration coverage is a separate obligation |

Common arithmetic, counting and bit lemmas live in `Proofs/Arithmetic.bend`,
`Proofs/Count.bend` and `Proofs/Bits.bend`. `Tetris/Cells` supplies both the
fixed-board column view and paired-column observations. `Tetris/Placement.sprite`
describes the actual pre-clear sprite beside the other placement observations.
`Proofs/Contact` separates catalog contact implications from selection of the
limiting column. `Proofs/OccupancyDrop` reuses general zero-padding fold lemmas.
Structural physical cell counting does not assume a general SWAR-popcount theorem.

Game definitions and executable certificate checkers live in `Tetris/`; proof-only
predicates live beside their subject's arguments in `Proofs/`. Independent
observations remain separate from optimized game operations, so correspondence
claims do not merely compare an implementation with itself. The kernel imports
only Base. There is no parallel `Rules/` tree.
The complete-clearing postcondition lives with its proof in `Proofs/FullClear.bend`;
basic clear bounds remain in `Proofs/Clearing.bend`.

`LAWS.bend` contains public declarations only. Shape observations belong to
`Tetris/Geometry`; the width accessor is `Tetris/Placement.shape_width`.
`Proofs/Geometry.catalog` establishes cell count, offsets, width and checkerboard
counts in one case split; public proofs project the corresponding fact. The
independent coordinate-correspondence proof remains `Proofs/Geometry.exact`.

`Tetris/Equality.Member` is the shared exact list-membership predicate. Policy,
inverse and submask modules specialize it to their element types, preserving
head equality and tail witnesses. Their append helpers use Base's `List.append`
instead of maintaining separate recursive implementations.

### Literal witnesses

- [Examples/FiveBag.bend](Examples/FiveBag.bend): two 35-piece successful traces
  returning to an exhausted empty board. `fixed_order_unbounded_play` covers any
  number of repetitions of either fixed stream, with the mode held fixed.
  Arbitrary permutations or switching are not covered. The 70-state seed fails closure.
- [Examples/T24Return.bend](Examples/T24Return.bend): actual T24 opening and an
  online residual-bag program covering 720 orders into 41 exact C states.
- [Examples/T24LeafJReturn.bend](Examples/T24LeafJReturn.bend): one specified
  T24 endpoint and next-bag J response, covering 720 residual orders into one
  exhausted board. Other next pieces and closure are separate.
- Smaller examples are covered through [Examples/ALL.bend](Examples/ALL.bend).
  An import without qualified calls may be an essential coverage edge.

## Evidence and trust

Literal return witnesses compose intermediate nodes with
`Proofs/ReturnDag.assemble_tree`: they carry acceptance and a depth bound, which
are exactly the facts a parent consumes. Only the final root needs the stronger
nonempty `Program` result. `Proofs/ReturnDag.assemble_single` handles a bag
containing exactly one piece: its seven checked cases share the six absent
responses, and its caller supplies the actual legal response and child proof.
T24 checks its opening before the suffix and its first O response as soon as
that response's child is available, so a broken early move does not require
checking the remaining unrelated branches to report failure.

An ordinary Bend theorem, a compiled checker acceptance, a host finite audit
and a search heuristic are different evidence classes. A certificate is the
witness; a receipt records a check on particular bytes. A digest identifies
bytes, not their mathematical correctness. A plan/preflight is not completed work.

[EVIDENCE.json](EVIDENCE.json) indexes the current checkpoint. Each claim has an
ID, obligation, outcome, evidence class, exact scope, receipt path and SHA-256,
plus limits. Receipt contents bind detailed source/engine/target/checker identities
and dependent artifacts. Keep old immutable attempts when a later result settles
an UNKNOWN. A new target or horizon is a new scope, not merely a new revision of
the same verdict. Registry paths are relative to repository root.

The registry may be available while its ignored artifacts are missing. Missing
payloads prevent replay; never silently treat a manifest as the full certificate.
Recheck hashes before reuse and independently validate leaves/transitions when
required by the interface. Historical receipt verification here means manifest
identity checks unless a fresh replay is explicitly recorded.

### Positive programs and storage

A policy chooses a move after seeing the current piece, before any future draw.
Checking a separately chosen plan for each whole permutation would permit
lookahead. Accepted finite programs must cover every available draw at each
node, exact complete successors, strict rank descent and all target leaves.
All-order replay is a cross-check of that fixed online program.

The execution path is currently mixed. `research/NativeSearch.bend` and
`research/NativeDag.bend` contain native Bend producers, but their current
search machines advance sequentially. The older `research/return-search.mjs`
and `research/parallel-return.mjs` perform search in JavaScript using a
Bend-compiled game module; `research/check-bag-closure.py` checks finite
catalog-pruning ranks with SQLite. These host results have their recorded
finite scopes. Future large computations should use native Bend parallel work
where measured, with host code handling storage and receipts. Preserve exact
input/output and verifier agreement when moving an existing path.

The literal/pure representations live in `Tetris/Policy.bend`, `Tetris/Return.bend`,
`Tetris/ReturnDag.bend`, `Tetris/ReturnCursor.bend`, `Tetris/ReturnGraphBank.bend` and
`Tetris/SharedReturnGraph.bend`. Exact and bounded durations use different
contracts; a bounded leaf may end early. Do not interpret terminal edge counts
as permutation counts. Recurring root programs need progress, not zero-step
acceptance of an already admitted target.

External targets use exact exhausted board keys after full-word/bag validation.
Byte-height boards have a 20-character hex key (ten bytes); larger playable
boards have 50 hex characters (ten twenty-bit columns). Reject noncanonical
encodings. General full states retain all ten U32 words and bag membership.
104-byte DAG row formats and other native/legacy formats must be decoded by their
own implementations, not inferred from similarly named fields.

The native SQLite package and notices remain under [vendor](vendor).
Read-only prepared native lookups keep effects outside proof closures. JS/Wasm
has separate dependencies and does not support Bun filesystem paths through the
vendored lane. Prefilters require exact SQL/full-word equality on possible hits.
Changing backend/codec/index identities requires their own checks; smaller
payloads do not establish lower process RSS. Native work units differ from JS
Game-call counts.

### Negative certificates and inverse layers

A finite obstruction selects an available adversarial draw and covers every
possible legal response (all forty codes or proved equivalent representatives).
It distinguishes invalid/top-out outcomes, exact successors and terminal
nonmembership. Composite forests require full component replay and root coverage;
a supplied sub-receipt alone is insufficient. The outcome concerns its exact
origin, target and horizon, not general game loss.

Inverse layers must bind mask, occupancy budget, selected child slice, all
required siblings and verified output. Independent enumerators/coverage audits
establish the finite result. An upper bound may omit unavailable draw constraints
conservatively: empty upper bounds exclude winners; nonempty ones do not certify
wins. Complete fixed-prefix inversion is still only a necessary screen for a
full online bag policy. Recover capped layers by checked partitions, retaining
accepted ranges and UNKNOWN dependencies explicitly.

For target enlargement, revalidate positives against complete actual endpoint
inclusion. A negative for a smaller target may become false. Incremental split/
join lemmas justify their reply-set algebra; they do not certify arbitrary host
file joins or completeness of supplied draw lists.

### Closure and entry

[research/check-bag-closure.py](research/check-bag-closure.py) checks pruning ranks
for a supplied catalog of accepted whole-bag options. Each row has `root`,
nonempty distinct `ends`, and an `option` digest. Rank zero belongs to outside
boards; finite rank is a removal round; `null` denotes retention. An option
survives only if all endpoints survive. Every retained root needs at least one
such option. Every finite rank requires the corresponding bound and witness.

From repository root, with paths and digest supplied by an accepted catalog:

```sh
python3 proofs-bend/research/check-bag-closure.py   CATALOG_JSONL RANKS_JSONL CATALOG_SHA256 OUTPUT_JSON
python3 proofs-bend/research/check-bag-closure-fixtures.py
```

For shards, repeat `--append PATH` in bound digest order. Preserve complete rows,
newlines and full endpoint coverage. The rank checker relies on independently
accepted option/endpoint receipts; it does not itself replay the game. Empty
closure rejects the supplied option menu. Stronger all-move impossibility needs
a separate complete argument. Safe entry from actual init is an additional check.

## Validation and tools

Commands below run inside `proofs-bend`; the [Makefile](Makefile) is the executable
command index and [toolchain.env](toolchain.env) owns pins. Use scripts' CLI help
for current schemas/flags. Do not resume historical run commands with stale
paths or target identities.

| Change | Required relevant gate |
| --- | --- |
| Pure game, statements, proofs or proof tooling | `make test` (including complete entries, controls and finite integrations) |
| Optional independent kernel recheck | `make verdict`; needs separate BendTT or Lean 4.34.0, not installed by bootstrap |
| Native producer/streaming replay/frontier | `make test-native-return` |
| SQLite adapter/vendor | `make test-sqlite` |
| SQL exact / bounded DAG | `make test-sqlite-dag` / `make test-sqlite-bounded-dag`, plus native gates |
| External target / boundary interface | `make test-state-universe` / `make test-boundary-interface` |
| Suffix stores and banks | `make test-disk-suffix-plans`, `make test-bounded-suffix-plans`, `make test-suffix-root-bank` as affected |
| Negative certificates / forests | `make test-return-obstruction` / `make test-return-obstruction-forest` |
| Native membership filter | `make test-membership-bits` against the bound database/descriptor |
| Inverse tooling / compact index | `make test-inverse-carrier`, `make test-inverse-programs`, `make test-compact-board-index` |
| Root-main merge | All default Cargo gates in parent AGENTS; benchmarks when warranted |

`scripts/check-proof-entries.py` checks PROOF, Examples/ALL, T24Return and
T24LeafJReturn, and rejects uncovered pure sources. `scripts/proof_cases.py`
freezes source/checker bytes, checks a fresh baseline per entry (per selected
public law for PROOF) and demands an expected diagnostic for each isolated
mutation. Public cases retain exact law/proof blocks and referenced public laws,
with only their used imports. Unknown root declaration forms fail closed. The
complete four-entry gate still checks the entire library. `--whole-public` on
`check-mutations.py` retains the original whole-root comparison mode; neither
mode reuses a positive verdict from an earlier run. Never count a timeout, missing
verdict or parsing failure as a rejected mathematical claim. Ordinary gates use
10 CPU / 60 wall seconds. External lawcheck/statechart tools are not bundled.

`make check` and the mutation phase of `make test` run at most two independent
checker processes. Each retains its own 10 CPU / 60 wall-second limit. Use
`make check CHECK_JOBS=1` or `make test CHECK_JOBS=1` for serial scheduling;
the underlying scripts also accept `--jobs 1`. Do not overlap these commands
with other proof/compute batches beyond the working rules' worker cap.

Mutation checks finish all fresh positive baselines before starting negatives.
Workers write separate frozen cases; only the coordinator writes the ordered
receipt. Serial and parallel modes check the same cases and failure locations.
A worker exception cancels queued work and waits for the active bounded checks;
it cannot produce a passing receipt.

For focused edit checks, `python3 scripts/check-mutations.py --match 'reduced-*'`
runs only matching controls with fresh baselines; it does not replace `make test`.

The cursor module also owns positional row access, row counts (through Base's
list length), and fixed-width byte offsets. `Potential.prunable_to(board, depth,
cap)` owns the endpoint-aware budget; `prunable(board, depth)` is its zero-cap
specialization. Their proof subjects remain separately navigable in Proofs.

### Action enumeration

`Predecessor.columns` supplies ascending column ranges. `candidates()` remains
the complete forty-action reference used by the controllable-predecessor laws.
`actions(piece)` supplies 9 O, 17 I/S/Z, or 34 T/L/J actions, omitting equivalent
rotations and out-of-bounds columns. `reduced_action_catalog_complete` proves
representative membership; `play_representative_rotation` proves identical
outcomes for that representative on arbitrary boards/bags/columns. The native
tree and DAG producers use this list and retain the same serialized move codes.
Fuel still counts machine steps and transitions count actual evaluated moves;
old and new resource counts are not interchangeable.

### Performance

Use `make bench` and `make compare`; clang is needed for native benchmarks.
From this directory, representative longer commands are:

```sh
python3 scripts/bench.py --steps 10000000 --runs 5
python3 scripts/bench.py --workload successors --steps 10000000 --runs 5
python3 scripts/bench.py --workload expansion --steps 20000 --runs 5
python3 scripts/compare.py --steps 50000000 --blocks 3
```

`expansion` measures boards, with 280 transition attempts per iteration; the
report gives both iteration and transition rates. Runs use unique artifact
directories, or an explicit fresh `--out` path; accepted outputs are never replaced.

Keep advancing-game, independent-successor and same-board expansion workloads, JS/native output
agreement, paired ABBA and identical-baseline controls. Timing includes process
startup/output but excludes compilation. Synthetic boards need not be reachable.
Source/gzip size, generated code, allocations, RSS and throughput are separate.
Historical kernel results and rejected optimizations are summarized in HISTORY;
there is no general sustained throughput claim. Compiler profiling copies never
supply final proof evidence.
