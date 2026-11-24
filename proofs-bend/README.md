# Tetris proofs in Bend2

An independent Bend2 initiative based on Tetris Atlas `main` at
`d3c22f6d6ae6425f4952063235b57966c46a1208`. The initial worktree is
`../tetris-proofs-bend`, on `feat/tetris-proofs-bend`. Existing Lean proof work
stays in its own worktrees; no Lean or Lake source is imported here.

The kernel refinements (`167ef832`) and rule proofs (`4b7b0f6e`) are integrated
into `feat/tetris-proofs-bend` in `tetris-proofs-bend`. The initial commit
`0dd1be04` remains the benchmark baseline. The separate kernel experiment
worktree remains available; the rule-proof worktree has been retired after
preserving its ignored evidence under `artifacts/integrated-rule-proofs-4b7b0f6e/`.
See [PERFORMANCE.md](PERFORMANCE.md) for the comparison and rejected experiments,
and [RULES.md](RULES.md) for the proof map and its limits. The rule-proof extension
leaves the measured game kernel byte-for-byte unchanged.

The target is 20 playable rows, 10 columns, hard drop only, no hold, no lookahead,
and every legal ordering of each seven-piece bag. The ultimate goal remains a
certified policy-closed set and guaranteed safe entry from a new game. This
starter does not establish that result.

[SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md#check-a-policy-in-shards)
describes the Bend2 certificate checker for mirrored policy shards. Each worker
can check one shard's local replies against the same exact representative set.
Separate coverage checks make these replies compose into a policy for arbitrary
legal prefixes. The empty-board theorem requires its starting orbit to belong
to a passing certificate.

The [ranked entry checker](SYMMETRIC-CATALOG.md#compose-entry-with-recurring-closure)
joins a finite sequence of sharded entry levels to a recurring policy. It
checks all legal draws at each level and passes unused draws to the recurring
policy after reaching its target. This supports certificates whose recurring
set begins after the opening.

The [return-bank checker](SYMMETRIC-CATALOG.md#compose-a-bank-of-return-programs)
offers a second certificate format for recurring play. Each exact return
state has a nonempty online return tree that ends at another bank state.
The controller reuses the existing finite return-tree checks at the
boundaries and accepts a separately checked entry tree. The
[return-graph cursor](SYMMETRIC-CATALOG.md#follow-checked-return-graphs-by-cursor)
follows individual DAG moves with shared suffixes. A
[closed graph bank](SYMMETRIC-CATALOG.md#renew-using-checked-dag-cursors)
can replace a completed cursor with another accepted graph, so a
new-game certificate can keep the shared row representation.
The [shared-row checker](SYMMETRIC-CATALOG.md#check-shared-return-rows-by-block)
validates one row table once for all its roots and composes separately
checked row blocks.

[T24-RETURN.md](T24-RETURN.md) now supplies literal ordinary Bend proofs for the
actual T24 opening and one online return program covering all 720 residual
first-bag orders into 41 exact C states. `make check` checks that large fixture
as a separate bounded entry. [FIRST-BAG-FRONTIER.md](FIRST-BAG-FRONTIER.md) records
the checked mask frontier and its restrictions. The other six initial pieces
and safe closure remain open; the existing T27 response is preserved.

[PHASE-SIX-CONTINUATION.md](PHASE-SIX-CONTINUATION.md) adds literal Bend proofs
for one next-bag J response from one T24 terminal board, with all 720 residual
orders reaching a single exhausted board. Other next pieces and closure remain
unresolved.

[OCCUPIED-ROWS.md](OCCUPIED-ROWS.md) and [OCCUPIED-HISTORY.md](OCCUPIED-HISTORY.md)
establish exact collective row coverage through hard drop, clearing and every
finite actual successful history from init. [HEIGHT-TRANSITIONS.md](HEIGHT-TRANSITIONS.md)
adds exact clearing-height arithmetic and the four-row hard-drop growth bound.
[HEIGHT-ENVELOPES.md](HEIGHT-ENVELOPES.md) proves the directional history bounds
and parent/temporary envelopes, with a seven-drop arithmetic table. Applying them
to complete search and proving safe continuation remain open. The game kernel
remains unchanged.

[PROOF-CONSTRUCTORS.md](PROOF-CONSTRUCTORS.md) shares 110 repeated
word-equality proof prefixes through two internal Bend lemmas. That maintenance
snapshot preserves 135 public, 33 example and two helper laws. Source shrinks by
2,747 bytes; gzip grows slightly and no checker speedup is established. Its 143
registered mutation cases remain; ROW-SUPPORT adds eight.

[PROOF-IMPORTS.md](PROOF-IMPORTS.md) isolates twelve example modules from
the general proof entry while retaining all 135 public and 33 example laws.
`make check` uses the shared complete entry list and rejects orphan formal
sources; `make test-proof-entries` checks that guard and a false literal example.
The optional `make verdict` uses the same entries and remains unrun.

[PROOF-TOOLING.md](PROOF-TOOLING.md) describes frozen proof controls and
per-run baseline reuse: all 140 mutants remain, while identical positive
checks run once for each of 48 entries. `make test-proof-cases` exercises the
snapshot/verdict guards. The full default gate includes those controls.

[MIRRORED-PHASE-TWO.md](MIRRORED-PHASE-TWO.md) checks both
orientations of the six phase-two starts, verifies a reached
Z-first continuation and excludes all-order one-bag return
from the audited third-bag frontier.

[SIX-PHASE-TWO-RETURNS.md](SIX-PHASE-TWO-RETURNS.md) verifies
the six possible phase-two returns, their common two-board
target and a conditional route from an actual third-bag start.

[LOW-BOUNDARY-RETURN.md](LOW-BOUNDARY-RETURN.md) rules out
closure of the recorded 1,339-board height-two family by
bounding the phase-two return into its 92 phase-zero boards.

[NINE-BOARD-RETURN.md](NINE-BOARD-RETURN.md) checks the first
closure round's nine retained boards and rules out exact
one-bag renewal within that set.

[PHASE-TWO-READMISSION.md](PHASE-TWO-READMISSION.md) adds
the exact phase-two family to the closure catalog and
extends its reached S-first route through bag seven.

[PHASE-FOUR-PRUNING.md](PHASE-FOUR-PRUNING.md) checks one-bag
entry and closure beyond the recorded catalog placements.

[SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md) checks renewal
across both orientations of the surviving catalog.

[COMPACT-PHASE-ZERO-EXPANSION.md](COMPACT-PHASE-ZERO-EXPANSION.md)
checks six more phase-zero destinations and their I-first ingress.

[REACHED-PHASE-TWO-EXPANSION.md](REACHED-PHASE-TWO-EXPANSION.md)
checks four more phase-two targets and five reached fourth-bag replies.

[REACHED-PHASE-TWO-SIXTH.md](REACHED-PHASE-TWO-SIXTH.md) checks
complete sixth-bag continuation on the five reached branches.

[REACHED-PHASE-ZERO-SEVENTH.md](REACHED-PHASE-ZERO-SEVENTH.md)
checks a seventh-bag handoff from one reached phase-zero board.

[SEVENTH-PHASE-ZERO-RETURN.md](SEVENTH-PHASE-ZERO-RETURN.md)
tests both orientations of the reached seventh-bag board as destinations.

[REFLECTED-PHASE-ZERO-SEVENTH.md](REFLECTED-PHASE-ZERO-SEVENTH.md)
checks the mirrored handoff by replaying existing tables in memory.

[FIVE-PHASE-AVOIDANCE.md](FIVE-PHASE-AVOIDANCE.md) checks
all five handoffs for a target containing the 53 catalog survivors.

[ALTERNATE-O-OPENING.md](ALTERNATE-O-OPENING.md) checks an all-order
alternate first and second bag and a conditional fourth-bag route.

[PHASE-SIX-EXPANSION.md](PHASE-SIX-EXPANSION.md) widens the phase-six
target and checks an opening repair that changes two final moves.

[ONE-CLEAR-OPENING.md](ONE-CLEAR-OPENING.md) completes the one-clear
search and checks an additional two-order opening repair.

[ONE-CLEAR-FIFTH.md](ONE-CLEAR-FIFTH.md) checks a fifth-bag handoff
and extends the phase-four target.

[REFLECTED-ONE-CLEAR-FIFTH.md](REFLECTED-ONE-CLEAR-FIFTH.md) checks
the fifth-bag handoff in the other orientation.

[ONE-CLEAR-SIXTH.md](ONE-CLEAR-SIXTH.md) checks a sixth-bag handoff
for a selected reached route and verifies the expanded catalog ranks.

[ONE-CLEAR-SIXTH-INGRESS.md](ONE-CLEAR-SIXTH-INGRESS.md) widens the
avoidance target to 89 boards and checks two O-first fourth-bag branches.

[PHASE-FOUR-ESCAPE.md](PHASE-FOUR-ESCAPE.md) completes a fifth-bag
handoff from a reached phase-four board outside that target.

[PHASE-ZERO-ESCAPE.md](PHASE-ZERO-ESCAPE.md) widens the phase-zero
target to 21 boards and tallies checked sixth-bag branches.

[PHASE-TWO-ESCAPE.md](PHASE-TWO-ESCAPE.md) completes a sixth-bag
handoff from a new phase-two start and audits the next closure gaps.

[PHASE-ZERO-PROMOTION.md](PHASE-ZERO-PROMOTION.md) closes both
finite phase-zero handoffs and verifies six second-round survivors.

[PHASE-EIGHT-ESCAPE.md](PHASE-EIGHT-ESCAPE.md) checks two
eighth-bag handoffs and extends the avoidance result to 101 boards.

[PHASE-SIX-ESCAPE.md](PHASE-SIX-ESCAPE.md) checks phase-six
tail repairs, partial ninth-bag coverage and 12-board ingress.

[WIDE-BOUNDARY.md](WIDE-BOUNDARY.md) completes those ninth-bag
handoffs and checks 25-byte keys for taller exhausted boards.

[POLICY-UNION.md](POLICY-UNION.md) replays recombined bag policies
and completes a seventh-bag handoff outside the previous avoidance slice.

[AVOIDANCE-ESCAPE.md](AVOIDANCE-ESCAPE.md) checks two bag handoffs from
starts outside the 106-board avoidance target.

[PHASE-SIX-BOTTLENECK.md](PHASE-SIX-BOTTLENECK.md) checks a two-bag
continuation from a reached phase-six board outside the avoidance slice.

[SHARED-PHASE-SIX.md](SHARED-PHASE-SIX.md) tests exact destination reuse
and checks two more phase-six handoffs.

[PHASE-EIGHT-THREE-BAG.md](PHASE-EIGHT-THREE-BAG.md) checks the first
two three-bag phase-eight starts in the catalog.

[REACHED-PHASE-FOUR-ADVANCE.md](REACHED-PHASE-FOUR-ADVANCE.md) checks two
more two-bag handoffs on branches from the reached three-bag winners.

[I-FIRST-PHASE-FOUR.md](I-FIRST-PHASE-FOUR.md) checks new continuations
on I-first branches of both reached phase-six parents.

[COMPACT-IO.md](COMPACT-IO.md) checks a compact I-then-O suffix and
guarantees two additional bags on that entire branch.

[RANK-FOUR-FRONTIER.md](RANK-FOUR-FRONTIER.md) checks 44 new
full-height phase-six handoffs and tests their reachability
from the two reached phase-eight winners.

[PHASE-SIX-FULL-PREDECESSOR.md](PHASE-SIX-FULL-PREDECESSOR.md)
completes the 126-board phase-six predecessor of the 45-board target.

[PHASE-EIGHT-FOUR-BAG.md](PHASE-EIGHT-FOUR-BAG.md) checks 321
four-bag phase-eight starts and the occupancy gap on renewal.

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
checks full-height entry into the four return starts and checks
low-cell alternatives into the expanded phase-eight family.

[COMPACT-ACTIONS.md](COMPACT-ACTIONS.md) checks seven- and
nine-action bag policies directly in Bend with no DAG table lookup.

[PHASE-ZERO-RENEWAL.md](PHASE-ZERO-RENEWAL.md) excludes five-bag
renewal through the current phase-four slice.

[PHASE-FOUR-WIDE-RENEWAL.md](PHASE-FOUR-WIDE-RENEWAL.md) verifies
that the 44 phase-six starts cannot force a handoff into the
wider cataloged phase-four target.

[PHASE-ZERO-FIVE-BAG.md](PHASE-ZERO-FIVE-BAG.md) checks 12
five-bag starts and rules out their phase-two ingress
through the 122-cell bound.

[PHASE-ZERO-RETURN-TIERS.md](PHASE-ZERO-RETURN-TIERS.md) checks
44 additional five-bag starts and tests the incoming renewal
route into the combined 56-board family.

[PHASE-ZERO-HIGH-RETURN.md](PHASE-ZERO-HIGH-RETURN.md) classifies all
56 phase-zero predecessors of the 321-board phase-eight family.
The full-height phase-two obstruction rules out guaranteed entry
from empty and closure restricted to that phase-eight family.

[BAG-CLOSURE-RANKS.md](BAG-CLOSURE-RANKS.md) documents the
streaming rank checker for single-file or sharded whole-bag policy catalogs.

[I-FIRST-FIFTH.md](I-FIRST-FIFTH.md) checks a fifth-bag
handoff on the wider I-first route and tests entry to the
enlarged 18-board target.

[WIDER-I-RESPONSE.md](WIDER-I-RESPONSE.md) checks a wider
I-first target and a complete third-to-fourth-bag handoff
from a second reached phase-six start.

[THIRTY-THREE-TARGET.md](THIRTY-THREE-TARGET.md) checks
the first-round closure family at full board capacity and
rules out guaranteed entry from empty at any bag horizon.

[PHASE-ZERO-EXITS.md](PHASE-ZERO-EXITS.md) checks two reached
routes through bag seven and updates the closure audit.

[SIXTH-BAG-HANDOFF.md](SIXTH-BAG-HANDOFF.md) extends the
two-board fourth-bag handoff through every fifth- and
sixth-bag order and audits closure of the combined menu.

[UPSTREAM-EIGHT.md](UPSTREAM-EIGHT.md) verifies a 17-board
fourth-bag target with two-bag continuations, excludes
guaranteed entry at any bag horizon, and checks conditional
S- and Z-first routes through bag five.

[REACHED-I-FIRST.md](REACHED-I-FIRST.md) checks two reached
routes through every order of bags four and five using a
common 19-board handoff.

[PHASE-CLOSURE-GAPS.md](PHASE-CLOSURE-GAPS.md) verifies complete
handoffs at phases four and six, checks closure of the expanded
8,077-option menu, and rules out guaranteed return to the
14-board first-round set at any bag horizon.

[SHARED-THIRD.md](SHARED-THIRD.md) verifies nine complete
third-bag handoffs and documents the bounded opening-tail
search and exact weighted coverage census.

[COMPACT-OPENING.md](COMPACT-OPENING.md) reduces the checked
opening handoff to 644 boards and recomputes third-bag coverage
while preserving all 25,401,600 two-bag orders.

[COMPLETE-THIRD.md](COMPLETE-THIRD.md) verifies every second-
and third-bag order after 128 first-bag orders from empty and
updates the exact third-bag coverage census.

[COMPACT-PHASE-ZERO.md](COMPACT-PHASE-ZERO.md) checks a compact
fifth-to-sixth-bag handoff through 549 exact boards and composes the
result with the covered prefix from empty.

[PHASE-ZERO-TARGET.md](PHASE-ZERO-TARGET.md) exhausts one-bag return to
the 53 phase-zero boards from two- and twelve-cell starts and checks
62 additional full fifth-bag programs into the broader pressure family.

[EXACT-EMPTY-RETURN.md](EXACT-EMPTY-RETURN.md) exhausts the exact empty-board
return game. No reachable board can force an empty finish over a full bag.

[FIVE-PHASE-RETURN.md](FIVE-PHASE-RETURN.md) verifies returns to exhausted
empty among covered five-bag orders and checks the recorded menu for closure.

[WEIGHTED-FOURTH.md](WEIGHTED-FOURTH.md) composes the covered third-bag
frontier and verifies fourth-bag continuation for 920,328,548 triples.

[WEIGHTED-THIRD.md](WEIGHTED-THIRD.md) verifies third-bag continuation
for 2,323,376 ordered pairs from actual init.

[BRIDGED-RENEWAL.md](BRIDGED-RENEWAL.md) reuses the phase-six suffix bank
in the verified two-bag policy. It preserves all ordered pairs and raises
checked third-bag coverage to 752,028 pairs.

[EARLY-RENEWAL.md](EARLY-RENEWAL.md) checks third-move alternatives across
all 930 verified first-bag endpoints. It verifies 572 additional returns.

[FOURTH-MOVE-RENEWAL.md](FOURTH-MOVE-RENEWAL.md) checks 49 four-piece
continuations and measures their effect on whole-bag coverage.

[FIFTH-MOVE-RENEWAL.md](FIFTH-MOVE-RENEWAL.md) checks three-piece suffixes
and admits 225 continuations into K′. The paired whole-bag checks preserve
earlier moves and increase coverage for 221 recorded policies.

[REFLECTED-RENEWAL.md](REFLECTED-RENEWAL.md) adds 104 checked phase-six
starts and tests two-piece programs through the existing exact index.
The widened target recovers 71 tails. Fixed first-five decisions still
admit a checked adversarial prefix for every recorded phase-eight opening.

[PHASE-EIGHT-RANK-TWO.md](PHASE-EIGHT-RANK-TWO.md) verifies the phase-eight
two-piece bank and identifies exact prefixes that need earlier changes.

[RENEWAL-SUFFIX.md](RENEWAL-SUFFIX.md) builds a checked singleton bank
into a five-phase target and tests actual renewal choices. The exhausted
empty board has a full checked return, and phase-eight renewal remains
open.

[TERMINAL-FRONTIER-FOLD.md](TERMINAL-FRONTIER-FOLD.md) shares verified final
moves across exact states. The policy keeps complete two-bag coverage and
reaches a smaller frontier of 487,963 boards.

[HYBRID-TWO-BAG-ENTRY.md](HYBRID-TWO-BAG-ENTRY.md) composes the four checked
R openings with the original O, S and Z programs. It preserves complete
two-bag entry into the broader family and reduces the frontier to 574,209
exact boards.

[RANK-TWO-SEARCH.md](RANK-TWO-SEARCH.md) records an accelerated bounded
reverse scan and the resulting two-piece programs and opening searches.

[INVERSE-PROGRAMS.md](INVERSE-PROGRAMS.md) documents bounded routing, full
admission of one-piece inverse programs and the exact old-first bank union.
Run `make test-compact-board-index` for the host lookup controls. The
compact index preserves all 20 playable bits per column across verified
carrier parts. The [L/J comparison](SYMMETRIC-CATALOG.md#recover-the-capped-lj-lookup)
records backing storage and the scoped workload.

Run `make test-inverse-programs` for the producer controls. The initial
rank-one expansion reproduced the verified T-first opening. The later
rank-two expansion adds I, L and J. O, S and Z and safe continuation remain
open for R.

[INVERSE-TRAVERSAL.md](INVERSE-TRAVERSAL.md) supplies a bounded streaming host
reference over the proved carrier, with actual Bend generation/admission/replay,
small disjoint worker ranges and exact full-word output. `make test` includes
its scalar/backend/export/cap controls. This adds computational tooling, with no
new public law or safe-set claim; host/backend correspondence remains unproved.

[INVERSE-STATE.md](INVERSE-STATE.md) extends geometric coverage to full states:
two possible previous bag masks, at most sixteen states per bucket, and an exact
actual draw/play gate. Five universal laws establish bag coverage, replay
soundness/completeness, the bucket bound and full-state predecessor coverage.
The corpus now has 158 public, 38 example and two helper laws. Host traversal,
safe closure and universal empty-board entry remain open; Game is unchanged.

[INVERSE-GRID.md](INVERSE-GRID.md) proves complete factored geometric
board-predecessor coverage: forty actions, twenty-four live shifts, and at most
sixteen parent entries per bucket, with no unknown-parent input to generation.
Every successful live normalized predecessor is represented. Candidate legality,
host traversal correspondence, safe closure and empty-board entry remain separate.
This geometric snapshot has 153 public, 37 example and two helper laws;
INVERSE-STATE subsequently adds the pure complete-state and replay bridge.

[SUBMASKS.md](SUBMASKS.md) proves sound and complete finite clear-mask
coverage for fixed placement metadata, exact general output size and at most
sixteen game candidates. The actual clear mask is retained on normalized inputs.
That snapshot has 148 public, 36 example and two helper laws. INVERSE-GRID
subsequently closes geometric candidate coverage; host correspondence, safe
closure and empty-board entry remain open.

[PARENT-RESTORE.md](PARENT-RESTORE.md) adds four general laws recovering the
exact parent board after a disjoint overlay or live canonical merge, and after
actual clearing or specified successful play from a live normalized parent.
Reconstruction inserts retained full
rows before removing the actual sprite. That snapshot has 143 public, 35 example
and two helper laws. INVERSE-STATE subsequently supplies pure full-state
candidate coverage; host correspondence, safe closure and initial entry remain
open. The game kernel is unchanged.

[ROW-SUPPORT.md](ROW-SUPPORT.md) adds four general laws restricting newly
completed rows to the actual landed sprite and bounding reported clears by its
distinct row count. A horizontal I example distinguishes this from the broader
four-row band. That snapshot has 139 public, 34 example and two helper laws;
the game kernel remains unchanged.
Host inverse traversal correspondence and safe continuation remain open.

[ROW-RESTORE.md](ROW-RESTORE.md) proves exact reconstruction after deleting
full rows, including actual clearing with sufficient fuel and raw overflow.
The separate `Rules/RowRestore.bend` module is proof-facing. Host insertion and
host inverse traversal correspondence remain open.

[REFLECTION-TARGET.md](REFLECTION-TARGET.md) tests a separately identified
1,333-board target and fifty newly checked mixed two-piece responses. Safe
closure and universal initial entry remain open; the old target/checkpoint stay
unchanged.

[MIXED-WINDOW-JOINS.md](MIXED-WINDOW-JOINS.md) completes the retained mixed
joins for all 21 masks, adds 54 more conditional states and checks their literal
program witnesses directly with the ordinary Bend checker. Safe closure and
universal initial entry remain open.

## Start

Requires Git, make, Python 3, and **Bun 1.3.9** on PATH. Bun is already present on
the development machine; see [Bun installation](https://bun.sh/docs/installation)
for another machine. The project does not change a global Bend installation.

```sh
cd /Users/cmrfrd/Desktop/repos/cmrfrd/tetris-proofs-bend/proofs-bend
make bootstrap   # download the exact compiler revision into ../artifacts/
make guide       # language guide shipped with that revision
make test        # proofs, rejection controls, compiled-JS differential checks
make bench       # native CPU throughput baseline; also checks JS checksum
make compare     # archived ABBA comparison against the original Git baseline
```

`toolchain.env` pins [Bend 2.0.40 source](https://github.com/bendlang/bend/tree/0e2f38f759cc830849e489307f3d256a7d148288)
and Bun. Bootstrap is repeatable and does not overwrite an existing mismatched
compiler checkout. Inspect mismatches before replacing the ignored toolchain.
The runner verifies its revision and clean checkout, disables daily telemetry,
and supplies explicit Bun configuration without loading project `.env` files.
After bootstrap, normal proof/tests use local sources and no hub packages.

All generated code, binaries, logs and measurements go under the repository's
gitignored `artifacts/`. Nothing from the compiler checkout is committed.

## Files

| File | Purpose |
|---|---|
| `Tetris/Game.bend` | Small pure game core: native column words, bitmask bag and hard-drop transitions |
| `LAWS.bend` | All public rule contracts, with their intended purpose |
| `PROOF.bend` | Bend2 proof terms discharging every law |
| `Rules/` | Independent coordinate geometry and proof-facing state observations |
| `Proofs/` | Reusable bit-vector, bag, geometry, clearing and transition proofs |
| `OCCUPIED-ROWS.md` | Exact collective row coverage and clearing-preservation laws |
| `HEIGHT-ENVELOPES.md` | Actual-history accumulation, endpoint-cap envelopes and seven-drop arithmetic table |
| `HEIGHT-TRANSITIONS.md` | Search-height correspondence, exact clearing changes and canonical hard-drop/success bounds |
| `OCCUPIED-HISTORY.md` | Hard-drop/play preservation and collective row coverage along actual successful histories |
| `RULES.md` | Rule coverage, proof dependencies and remaining gaps |
| `PROGRESS.md` | Sequential theorem development, commits, checks and open milestones |
| `OBLIGATIONS.md` | Established claims, missing proofs and source correspondence |
| `scripts/` | Pinned toolchain bootstrap, bounded checking and local commands |
| `tests/game.mjs` | Independent cell-based empirical oracle and bag/trace tests |
| `bench/Main.bend` | Runtime-only native/JS benchmark; outside the proof imports |
| `bench/Successors.bend` | Synthetic successor workload on varied normalized boards |
| `PERFORMANCE.md` | Measured changes, controls, tradeoffs and rejected variants |
| `Examples/T24LeafJReturn.bend` | Literal J response and all-720-order return from one exhausted T24 terminal board |
| `TALL-TWO-PIECE.md` | Complete retained two-piece construction and all 41 T24 boundary-response queries |
| `BOUNDARY-RESPONSE-REPAIR.md` | Missing-response retries, checked taller late clears and exact SQL filtering |
| `PHASE-SIX-CONTINUATION.md` | Exact next-bag branch, phase-compatible discovery, acceptance and remaining closure gaps |
| `Examples/T24Return.bend` | Literal actual T opening and compositional finite online return proof |
| `T24-RETURN.md` | Exact finite claim, proof structure, acceptance and controls |
| `FRONTIER-HINT-INDEX.md` | Exact merged program index, origin-checked T24 reuse and capped boundary queries |
| `BUCKETED-PREDECESSORS.md` | Bounded exact bucket/window joins, checked propagation and the missing closure phase |
| `BALANCED-PREDECESSORS.md` | Interleaved piece/source scans, checked propagation and unchanged actual-entry gap |
| `TAIL-PREDECESSORS.md` | All complete capped frontier groups checked in bounded shards; 179,634 added states |
| `MERGED-HEIGHT.md` | Rejected temporary-height expansion and complete capped-offer recovery priority |
| `FIRST-BAG-FRONTIER.md` | Mask-sharded conditional frontier, carry controls and remaining entry gap |
| `PARTIAL-OFFER-HARVEST.md` | Complete capped offers independently accepted and unioned; entry/closure remain open |
| `GRAPH-RETURN.md` | Typed finite graph checker, soundness theorem and large-instance checking boundary |
| `FAIR-RETURN.md` | Bounded current-piece sharding experiment, exact positive-task reuse and finite certificate evidence |
| `POTENTIAL.md` | Proved missing-cell interpretation, hard-drop/history bounds and strict solid-return cutoff |
| `SOLID-ENTRY.md` | Checked online entry for every ordered pair of bags to exhausted solid height six; closure remains open |
| `SURFACE-CLOSURE.md` | Candidate endpoint predicates, sampled continuations and bounded feedback toward macro-policy closure |

The project follows the community [bend-ldd agent skill](https://github.com/nohzafk/bend-ldd/blob/ebff5fa1f732ef82cb453335de40d3837f4c57d1/SKILL.md)
and the [pinned upstream guide](https://github.com/bendlang/bend/blob/0e2f38f759cc830849e489307f3d256a7d148288/guide/GUIDE.md).
Future agents should read `AGENTS.md` before editing.

## Direct game interface

```bend
import ./Tetris/Game.bend as Game

# State before the environment reveals a piece:
Game.init()                                   # -> State
Game.draw(state, Game.T{})                     # -> Maybe<&2, Turn>
Game.play(turn, Game.R90{}, 3n)                # -> Outcome
```

These are call illustrations inside a function, not a standalone program.
`None` rejects a consumed piece; `Invalid` rejects an out-of-bounds placement.
`Played{state, lines}` continues; `TopOut{}` ends play and carries no successor.
The next draw is chosen only after a successful placement. An exhausted mask
refills on that draw. This makes every bag ordering explicit without an RNG or
future sequence inside the policy input. The same `Turn` can be reused to try
another move after `Invalid` because the core is pure.

Board columns are ten `U32` words. Bit zero is the floor; rows 20..31 retain
overflow so completed lines clear **before** loss is checked. One column dispatch
reads the selected four-column window, placement updates those four values, and
one dispatch writes them back without rotating the board. Line collapse is
bounded to four rows. One step does no row/cell-list construction and creates no
arrays.

Shape-column constants are named by their four-bit geometry. Each holds the
already aligned cell mask in its high four bits and a precomputed bottom offset
in its low two bits; `nibble`, `packed_cells` and `bottom` expose their meanings.
The seven constant helpers fold away in generated C, avoiding four runtime
trailing-zero calculations and four alignment shifts per drop. Shape laws prove
that offsets agree with those cells, the cell count is four, and width describes exactly the
occupied columns. The complete board remains directly accessible to proofs.
All four rotation labels are accepted, including symmetric aliases. J's odd
rotation labels mirror the Rust catalog rather than reinterpreting its names.

The supported entry contract is states/turns produced by this interface from
`init`; direct construction/deserialization must separately establish a live,
normalized board and a valid seven-bit mask. Initial validity and full successful-game-history
board/bag subset preservation are established; named-piece prefix/full-bag
accounting is established. Continuous concatenation, exact game-to-bag projection and automatic complete/partial epoch partition are proved. `TopOut` abstracts the canonical
terminal board marker; it provides no operation for post-loss play.

The ordinary laws in [FLOOR-BARRIER.md](FLOOR-BARRIER.md) explain why the
experimental prefix-only row-clear restriction cannot repair a covered floor
hole. Actual Tetris permits the non-prefix clears needed for recovery. Future
controller discovery must retain them. [FULL-PRESSURE.md](FULL-PRESSURE.md) records
two checked full-game finite returns under a proposed endpoint pressure target;
no closed safe family has been found. [PRESSURE-WORKLIST.md](PRESSURE-WORKLIST.md)
records the separately audited reachable queue, bounded parallel continuation
queries and preserved retry checkpoints. [PARENT-REPAIR.md](PARENT-REPAIR.md)
records four checked policy replacements and their independently recomputed
open frontier. [UNIFORM-PRESSURE.md](UNIFORM-PRESSURE.md) follows the tighter
entry through all five cell phases and records two additional returns found
by alternative move ordering. [CONTINUATION-FOLLOWUP.md](CONTINUATION-FOLLOWUP.md)
records three further returns. [BRIDGE-RETURNS.md](BRIDGE-RETURNS.md) records
extracted bridge programs, composition controls, observed four-worker memory and
its preserved 37-program queue. [LOCAL-POLICY-REPAIR.md](LOCAL-POLICY-REPAIR.md)
records local response repairs retaining all those roots and seven checked new
continuations: the current queue has 44 programs and 43,794 unexpanded obligations.

[NORMALIZED-CAPACITY.md](NORMALIZED-CAPACITY.md) proves the universal occupancy
bound after full rows are removed: at most nine cells per row of height bound,
including the sharp 72-cell and 180-cell cases at heights eight and twenty.
This is a necessary budget; safe-family closure remains open.

[STRICT-TWO-BAG-ENTRY.md](STRICT-TWO-BAG-ENTRY.md) records a separate complete
entry into the current endpoint family: all 25,401,600 ordered bag pairs, with
1,638 checked continuations and an explicit Bend Atlas entry check. Its 879,134
second-boundary states still require closure; the 44-program checkpoint remains
unchanged.

[BOUNDARY-KEY.md](BOUNDARY-KEY.md) establishes an exact auxiliary encoding for
exhausted height-eight states: ten column bytes instead of eleven full words.
Six ordinary laws prove the accepted domain and both round trips. All recorded
two-bag frontier states/program roots pass compiled wire checks. The game and
production certificate formats keep their existing representation. An independently
audited copy of the complete frontier uses 145.51 MiB instead of 442.11 MiB,
preserving every state/program/edge and all associated fields.

[COMPACT-CLOSURE.md](COMPACT-CLOSURE.md) records the first 79 freshly checked
continuations from that frontier, including forty rechecked older programs.
The first compact worklist preserves all original states and adds 63,213 new
endpoints. A later checkpoint adds 31 next-phase continuations, bringing it to
110 READY programs while retaining one queried UNKNOWN. Four conditional child
programs for that root remain separate. [ENTRY-REPAIR.md](ENTRY-REPAIR.md) records
a later checked initial-policy repair that detaches that board and adds its
replacement endpoint's continuation: 111 READY / 956,633 NEEDS. The worklist
remains open and is not certified safe.

[BANK-CLOSURE.md](BANK-CLOSURE.md) follows exact frozen-bank reuse through all
five bag phases: 699 checked programs / 984,725 pending states. Independent
closure analysis finds a 627-program cycle with uncovered exits and no closed
subset under the selected choices. Further continuations or different moves
are required for the infinite-play goal.

[EXACT-TARGET.md](EXACT-TARGET.md) freezes those 699 roots as a stricter return
target. Sixteen full-bag probes remain UNKNOWN. Two checked conditional suffixes
produce complete alternative programs, while fourteen independently checked
counterstrategies require earlier changes after specific original prefixes.
The alternatives improve six supported order cases but remove no unsupported
endpoint boards; the selected worklist and complete two-bag entry are unchanged.

[EARLIER-RETURN.md](EARLIER-RETURN.md) extends one conditional return to all 24
orders of the last four pieces. Sixteen streamed counterstrategies identify
where earlier original responses must change, including the empty board's O/I
prefix. Four full-bag searches with those hints remain UNKNOWN. Removing terminal
memo entries corrects a measured memory spike; no closed set is established.

[COUNTER-BANK.md](COUNTER-BANK.md) reuses independently checked rows from an
unfinished search and resolves every I placement after the rightmost opening O.
Their composed counterstrategy rules out that O response for a one-bag return
to the fixed target. Other openings and the infinite-play goal remain open;
two unrestricted retries stay UNKNOWN and the production worklist is unchanged.

[SHARED-COUNTER.md](SHARED-COUNTER.md) independently checks the other edge O
opening and stores each branch's new records beside one shared accepted prefix.
Both edge responses are ruled out for the fixed one-bag target. The historical
full-bag retries retain their UNKNOWN reports.

[FIRST-BAG-OBSTRUCTION.md](FIRST-BAG-OBSTRUCTION.md) completes all seven middle
O positions: 119 component counters pass 1.64 billion actual move checks.
Composition covers all nine O placements and refutes guaranteed first-bag entry
to this exact 699-state target. Other targets, later entry and infinite play
remain open. Lossless certificate archives have verified raw-path restoration;
the selected worklist and complete two-bag entry are unchanged.

[ENTRY-ROOT-UNION.md](ENTRY-ROOT-UNION.md) checks a larger 1,855-root target
containing every first-bag continuation start. The existing online entry passes
fresh compiled Bend acceptance for it. All 2,337 records from the two selected
banks represent 1,855 distinct table/root policies, and every policy still has
an endpoint outside the union. Existing-program closure remains empty; new
responses or continuations are required.

[UNION-RETURNS.md](UNION-RETURNS.md) supplies an explicit exhausted-empty
seven-piece return into that larger target by a checked refill-root conversion
of the initial entry. All 5,040 orders reach its 1,638 continuation starts.
Sixteen fresh native searches remain UNKNOWN; no losing states are inferred.
The added option survives one closure-elimination round, then fails: complete
safe-family closure and infinite play remain open.

[POSITIVE-BANK.md](POSITIVE-BANK.md) builds a bounded bank of 5,617 exact
positive state/rank facts from complete compiled-Bend-accepted source tables.
Fifty-four partial-component certificates pass full Atlas checks and rejection
controls; original whole-query UNKNOWNs stay unchanged. Two bounded phase-zero
discovery waves reuse the known empty-root program but find no new full-root
return. Captured subgames are admitted only after complete independent checks.

[EXTERNAL-TARGET.md](EXTERNAL-TARGET.md) freezes a larger exact 986,580-state
candidate on disk, with eight-MiB SQLite page caches and guarded boundary keys.
One previously pending root gains a checked all-5,040-order return, reaching
1,427 already represented endpoints. The separate later-continuation worklist
advances to 700 READY / 984,724 NEEDS with zero new states. Exact small leaf
Atlas acceptance plus independent SQL inclusion avoids materializing the full
target in RAM; complete closure and infinite play remain open.

[PHASE-REUSE.md](PHASE-REUSE.md) replays 3,813 exact positive subgame facts and
adds nine checked seven-piece continuations from nearby pending boards. All
5,040 orders per root pass full compiled leaf-Atlas acceptance, independent
membership/replay and rejection controls. A separate checkpoint has 709 READY /
984,715 NEEDS, with zero new states; 21 timed-out queries remain unresolved and
selected closure remains empty. An 8,192-entry membership cache preserves the
accepted certificate but is slower in ABBA comparison, so it stays disabled.

[BANK-FOLD.md](BANK-FOLD.md) selects 21 further checked five-piece components
within the existing 8,192-row import cap. The bank grows to 6,841 exact facts;
one revisited root gains a fully checked 5,040-order continuation with 1,289
existing endpoints. The separate worklist reaches 710 READY / 984,714 NEEDS;
twenty other searches stay UNKNOWN and selected closure remains empty. Raw
first-piece components identified in earlier timeouts remain unaccepted.

[CURRENT-PIECE.md](CURRENT-PIECE.md) independently accepts eighteen captured
first-piece responses and builds three small per-board banks. Fresh search
finds J responses; all three complete 5,040-order strategies pass full checks.
The separate checkpoint reaches 713 READY / 984,711 NEEDS with 4,420 new edges
and zero new states. Earlier UNKNOWN attempts remain intact. Fifty-two other
raw components remain unaccepted; selected closure and infinite play are open.

[PHASE-SIX.md](PHASE-SIX.md) addresses high-incoming phase-six dependencies.
Twenty-five source subgames and three captured responses pass fresh full checks;
one new complete return supports an exit used by 132 older programs. The separate
checkpoint reaches 714 READY / 984,710 NEEDS with no state growth. A fixed 2 MiB
negative prefilter preserves exact SQL acceptance and is 7.53x faster on a fixed
equal-certificate ABBA workload. Selected closure and infinite play remain open.

[ALL-PHASES.md](ALL-PHASES.md) scans all 714 accepted source programs and freshly
checks 129 matching subgames. Four bounded searches per cell phase yield three
new complete 5,040-order returns; seventeen remain UNKNOWN. A separate checkpoint
reaches 717 READY / 984,707 NEEDS with 3,821 new edges and no new states. All
selected programs still have unresolved exits; certified safe closure remains open.

[RESPONSE-RECOVERY.md](RESPONSE-RECOVERY.md) accepts seven captured current-piece
responses, each covering all 720 remaining orders. Their five full-root retries
still exhaust the unchanged budgets. The checked checkpoint remains at 717
programs; both original and new UNKNOWN attempts are preserved.

[NATIVE-PREFILTER.md](NATIVE-PREFILTER.md) checks every member of the frozen
SQL family through a native two-MiB bitset and preserves exact SQL on hits.
Same-binary ABBA is 20.33x faster on a fixed work/identical-row workload. A larger
five-phase batch yields one fully checked 5,040-order return / 977 existing
leaves. The separate checkpoint reaches 718 READY / 984,706 NEEDS with zero new
states; its selected closed subset remains empty.

[SQLITE-BOUNDED.md](SQLITE-BOUNDED.md) adds a separate native SQL runner for
positive returns before a fixed horizon. Eight fixture graphs and four captured
intermediate subgames pass full actual/SQL/compiled-Bend checks and controls.
A composition of existing programs covers 25,401,600 ordered bag pairs with
3,976 rows using duration counts. Five fourteen-step root searches remain
UNKNOWN; no new root is installed and the 718-program checkpoint is unchanged.

[POOLED-CLOSURE.md](POOLED-CLOSURE.md) checks all legal move alternatives in a
1,540,429-state corpus using four workers, disk-backed counts and independent
complete Game replay. Its greatest closed subset is empty, so changing the old
selected moves within that corpus cannot establish survival. A fresh complete
1,651,505-state expansion also has empty closure, with matching move-set and
ranked-witness checks. That experiment retains its 718-program source checkpoint.

[BOUNDARY-INTERFACE.md](BOUNDARY-INTERFACE.md) checks all 986,580 candidate
boundaries against the latter intermediate pool. Only its existing 718 boundary
roots pass. Complete independent first-response replay and the old rank witness
exclude every nonempty closed subset of their 2,637,367-state union. Further
intermediate states are required; boundary-only enlargement cannot suffice.
`make test-boundary-interface` runs finite actual-Game and corruption controls.

[SUFFIX-BANK.md](SUFFIX-BANK.md) adds seven fully checked 5,040-order returns
and 9,105 endpoint edges in a separate **725 READY / 984,699 NEEDS** checkpoint.
One rejected suffix is repaired and freshly checked; all prior evidence remains.
The selected closed subset is still empty. The accepted programs introduce
8,432 intermediate states beyond the old boundary union. Its original prototype
peaks near 1.19 GiB; a logical memo cap is not a process-memory bound.

[DISK-SUFFIX.md](DISK-SUFFIX.md) supplies capped disk plan records and tests
unchanged certificates/call counts. Disk storage alone still has a high memory
peak; explicit collection checkpoints improve the tested observations. Seven
root-reachable-bank retries remain UNKNOWN. Fresh complete all-move replay and
rank checking exclude every nonempty closed subset of the expanded 1,659,944-state
corpus. A fresh complete projected interface check also excludes every nonempty
closed subset of its 2,645,799-state union with the external boundary pool; see
[BOUNDARY-INTERFACE.md](BOUNDARY-INTERFACE.md). The checkpoint stays at 725
programs; infinite play and hard memory remain unproved.
`make test-disk-suffix-plans` checks the storage protocol.

[ENTRY-PREFIX.md](ENTRY-PREFIX.md) records a completely replayed three-placement
prefix with 1,026,261 states and six freshly accepted partial-bag components.
Three recovered O/S/Z responses each cover all 720 remaining orders. At that
stage the full seven-choice entry root remains UNKNOWN and the checkpoint stays
at 725 programs.

[ENTRY-RESPONSES.md](ENTRY-RESPONSES.md) then establishes that full return by
checking L/J responses and partitioning the remaining T choice across distinct
first placements. The composed 3,390-row program passes all 5,040 orders and
complete actual/SQL/canonical/strict/census checks. Its separate checkpoint has
**726 READY / 984,698 NEEDS**, 960 new endpoint edges and no new states. The
selected closed subset remains empty. The subsequent
[ENTRY-CLOSURE.md](ENTRY-CLOSURE.md) independently checks all fifteen recent
accepted tables: 1,662,252 states, 146,128,560 complete move evaluations and
3,094,595 alternatives. No nonempty closed subset exists in that corpus or its
2,648,106-state union with B. The 726-program checkpoint remains unchanged;
any winning policy must include states outside this exact family.

[S-RESPONSES.md](S-RESPONSES.md) then checks five missing S responses and two
complete full-bag programs in a separate **728 READY / 984,696 NEEDS** checkpoint.
It adds 2,197 endpoint edges and no states; selected closure remains empty.
A 3.06-GiB adverse producer run is retained. Bounded terminal-memo/GC controls
measure much smaller RSS on that case with equal provisional spools, and known
positive certificates pass fresh checks. These are finite observations, with
hard memory, safe closure and infinite play still open.

[ALTERNATE-RESPONSES.md](ALTERNATE-RESPONSES.md) adds two more complete checked
returns after alternate first placements, reaching **730 READY / 984,694 NEEDS**
and 2,102 new endpoint edges. Selected closure remains empty. It also prepares
the stricter supported-root candidate in [READY-TARGET.md](READY-TARGET.md): all
730 keys are independently checked against their source and B, and native Bend
SQLite compatibility passes. Returns into that candidate, safe closure and entry
from actual init remain open; old B certificates need fresh checks for it.
[C-SUFFIX.md](C-SUFFIX.md) independently checks the new target-specific suffix
index across 783 source tables, retaining 7,840 exact states. No complete stored
root qualifies; new bounded searches and membership-filter controls are recorded
there. [C-FIRST.md](C-FIRST.md) then records 21 alternate first placements,
84 million capped transitions, a checked obstruction for the fixed four-piece
hint cut and 197 actually replayed prefix states for further suffix work.
[C-PREFIX.md](C-PREFIX.md) then checks 99 complete four-piece continuations,
including 88 new root hints. The independently checked bank grows to 8,537 states
across 882 source tables, covering 34 of 35 four-piece bag masks. New initial
responses stay UNKNOWN; safe closure and universal entry remain open. The
boundary checkpoint is unchanged.
[C-MASK58.md](C-MASK58.md) then checks all 12,784 O/S/J three-drop endpoints and
two new I/Z/T/L continuations. The independently checked bank reaches 884 tables
and 8,565 facts with all 35 four-piece masks. A restricted online initial-prefix
test still stays UNKNOWN; mask support is not a closed policy or initial-entry
certificate.
[C-FEEDBACK.md](C-FEEDBACK.md) adds eight complete checked continuations from
captured missing responses and a separately checked 892-table/8,677-state bank.
Exactly those eight parent/draw groups advance to other unsupported draws at the
same parents. Initial-entry searches remain UNKNOWN; the boundary checkpoint
and infinite-play obligations remain unchanged.
[C-PARENT-FIVE.md](C-PARENT-FIVE.md) then checks two complete five-piece
continuations after T/O prefixes, each against all 120 remaining orders. The
final independently checked bank reaches 901 tables / 8,746 facts. Initial
responses remain UNKNOWN; these conditional continuations do not establish safe
closure or infinite play.
[C-FIRST-T.md](C-FIRST-T.md) now checks the first complete initial-piece response
into C: T27 followed by an online strategy for all 720 remaining bag orders. Its
419-row certificate passes complete actual/SQL/canonical acceptance and controls;
a fresh search reproduces identical bytes. The checked bank reaches 912 sources /
8,810 facts. The other six initial pieces and C policy closure remain open.
[C-I-RESPONSES.md](C-I-RESPONSES.md) adds ten checked C4 continuations and two
complete 120-order policies after I6/S4 and I6/T23. The independently checked
bank reaches 924 sources / 8,941 facts. A fresh initial regression retains the
same complete T response; a complete I response and safe closure remain open.
[C-L-RESPONSES.md](C-L-RESPONSES.md) checks three full 120-order policies after
L7/I0, L7/S5 and L7/T24, seven further C4 policies and seven recovered six-order
C3 components. The checked bank reaches 941 sources / 9,085 facts. Full initial
L coverage and safe closure remain open; the same complete T response is retained.
[C-I3-RESPONSES.md](C-I3-RESPONSES.md) adds three complete 120-order policies
after I3/S1, I3/T27 and I3/Z6, plus 18 checked recovered subgames. The final
bank has 962 tables / 9,259 facts; initial regression retains the same T policy
and six UNKNOWN cases. A complete I response and C safety remain open.
[RETURN-OBSTRUCTION.md](RETURN-OBSTRUCTION.md) adds an independent all-forty-move
negative-certificate lane. It checks exact current-bag C-return obstructions after
L7/Z18/T24 and L7/J0, plus a separate 49,744-state negative index disjoint from the
positive bank. These finite exclusions leave other placements, later return and
infinite play open. Run `make test-return-obstruction` for its semantic controls.
[OBSTRUCTION-FOREST.md](OBSTRUCTION-FOREST.md) adds a disk-backed composition
checker for larger finite obstructions. It independently replays each bounded
component before checking all branch responses and rank-decreasing links;
component receipts alone cannot substitute for verification. Run
`make test-return-obstruction-forest` for the new semantic controls.
Its 153-component checked witness rules out a guaranteed first-bag C return
after I3, without ruling out other I placements, later entry or infinite play.
[BOUNDED-SUFFIX-REUSE.md](BOUNDED-SUFFIX-REUSE.md) adds a capped store for
importing checked short policies with extra horizon budget. An existing C2
policy passes fresh actual/SQL/canonical bounded checks; eight two-bag opening
queries stay UNKNOWN. No new entry or safe-family certificate is obtained.
[NEGATIVE-REUSE.md](NEGATIVE-REUSE.md) rejects inner-loop negative lookups after
fixed 63-query ABBA checks and retains a whole-root batch planner instead. It
avoids 1,879,208 calls for the prechecked L7/J0 request while the other 62 jobs
reproduce baseline outputs. The extended optional obstruction gate passes; no
new winning initial piece or runtime speedup is claimed.

## Evidence and trust

[CLEARING-PREDECESSORS.md](CLEARING-PREDECESSORS.md) expands the checked
conditional bank to 122,701 states in 966 sources using bounded row-clearing
predecessors and the literal J witness. It adds the missing rank-four cell
phase, but 490 phase-two boundary queries remain UNKNOWN with no provisional
positive rows. The initial regression retains identical T27 bytes and six
UNKNOWNs. Full initial entry and safe closure remain open; no backend or memory
performance promotion follows.

[PREDECESSOR-BANK.md](PREDECESSOR-BANK.md) adds complete verification of
multi-root suffix sources and `return_graph_all_rows`, checked by the ordinary
Bend checker. A 63,003-row backward-generated source expands the composite
conditional bank to 69,847 exact states. Three initial regressions retain T27
and six UNKNOWNs; C closure and full empty-board entry remain open. Run
`make test-suffix-root-bank` in this directory for the self-contained semantic
controls. The J rank-three capture is subsequently accepted and ordinary-proved
as literal prefix/suffix data in [J-RETURN.md](J-RETURN.md); it does not settle
the initial J response.

[SQLITE.md](SQLITE.md) documents the locally vendored SQLite package, its pinned
source/license, two Bend 2.0.40 compatibility patches and tested native prepared
lookup adapter. The IO module stays outside every proof closure; existing search
and certificate backends retain their frozen identities. Native runtime checks
pass; upstream bundled foreign-effect proof checking and JS/Wasm remain unresolved.

[SQLITE-DAG.md](SQLITE-DAG.md) adds an experimental native exact-SQL return
runner. Six fixture graphs pass complete actual/SQL/compiled-Bend checks and
controls; caps, producer negatives and IO errors remain UNKNOWN. An empty-board
full-bag pilot exhausts two million native work units without a complete root.
The accepted worklist remains unchanged; native and JS work units differ.

`make check` checks the entire import closure and demands `ALL PROOFS CHECK`.
It establishes the statements in `LAWS.bend` under Bend's ordinary checker.
These cover configuration, coordinate shape correspondence, shape metadata,
window round-trip, right-wall rejection, O-rotation equality, exact bag updates,
no-full-row clear identity, the four-line bound, ceiling loss and clear-before-loss
ordering. Every opening piece/rotation also has a proved safe column-zero drop
with four cells, zero lines and six bag members. See [RULES.md](RULES.md) for the
quantifiers and shared primitives. Proof specifications stay outside the runtime
module. Final landing nonoverlap, whole-play/history conservation and conditional
fixed-policy prefix safety are now established. Discrete descent-path clearance and next-step local blocking contact now
characterize the Bend hard-drop stopping point. Formal Rust correspondence and
a concrete accepting survival witness remain open.
Full-row detection additionally agrees with the independent cell observation
on arbitrary boards and indices; see `PROGRESS.md` for subsequent theorem steps.
With sufficient fuel, actual clearing now matches stable row filtering, reports
the exact line count and conserves every unremoved cell. Merging into a board
with no prior full rows is now proved to meet the kernel's four-step budget.

```sh
make verdict  # optional independent BendTT kernel recheck
```

The stronger gate uses Bend's `--verdict`, whose kernel is implemented/proved
upstream in Lean. It needs **Lean 4.34.0** or a prebuilt `BENDTT` executable;
neither is a project source dependency, and bootstrap does not install them.
Parsing and translation into that kernel remain trusted. A plain checker pass
does not substitute for this gate. See [upstream's trust limits](https://github.com/bendlang/bend/tree/0e2f38f759cc830849e489307f3d256a7d148288#limitations).

The initial checks cover 896 bag choices, 32,599 placements and 10,000 trace
steps against a separate cell-based oracle on the compiled JS backend. They
include bounds, aliases, holes, clears of one through four rows, overflow rescue
and top-out. These are finite empirical checks, not Rust equivalence or survival
proofs. The native benchmark also requires its checksum/top-out count to equal
the same workload compiled to JS.

`make test` also checks isolated core mutations: cells, offsets, width,
window write, bounds, shape identity, consumption, absent-piece rejection,
spurious clearing, ceiling cutoff, full-row detection and skipping the clear-before-loss pipeline.
Each entry passes before mutation and must then produce a relevant proof
rejection. These targeted controls do not constitute a complete mutation audit.

`make bench` requires clang 14+ and measures a million placement attempts per
run, three runs, one CPU thread, GPU off. Its fixed seven-piece cycle uses varied
rotations and legal columns 0..6 and resets after top-out. The measurement covers
process start through exit, including output, but excludes compilation. It is a
reproducible initial baseline, not a representative policy/search benchmark or
evidence for survival. Run longer with:

```sh
python3 scripts/bench.py --steps 10000000 --runs 5
python3 scripts/bench.py --workload successors --steps 10000000 --runs 5
python3 scripts/compare.py --steps 50000000 --blocks 3
```

The successor workload evaluates all piece/rotation families and legal columns
on synthetic normalized boards with varied heights and holes. It measures
independent responses rather than an advancing policy. The comparison archives
both source trees and their binaries, warms them, alternates baseline/candidate
runs, checks native/JS outputs, and brackets them with identical-baseline
controls. Every measurement and rejected candidate stays under `artifacts/`.

The scoped GitHub workflow runs `make bootstrap` and `make test` on Linux. A local
passing run does not imply the remote workflow or optional kernel gate ran.

`Rules/History.bend` defines proof-only bag epochs through exact accepted draws.
`Proofs/History.bend` proves physical bit accounting, the seven-draw bound and
full-bag exhaustion after seven draws. These are bag-only histories, not a
survival policy or a complete game trace; see `PROGRESS.md` for sequential scope.

Single-draw accounting uses `Proofs/Count.remove_single_column`: removing a
present singleton clears exactly one occupied bit. Its structural foundation
works at arbitrary word widths; the bag proof checks each actual piece mask
and retains the original unrestricted U32 domain. Arithmetic cancellation and
bit identities live in the shared Arithmetic and Bits proof modules.

Proof-facing column views are shared by occupancy and potential arguments:
`Rules/Cells.columns` extracts the fixed board, and `Rules/ColumnPairs` supplies
paired columns and their projections. `Proofs/Contact` separates local catalog
contact evidence from limiting-column selection. `Proofs/OccupancyDrop` proves
zero-padding folds once and reuses them for sparse row placement, including the
right-wall fit conditions. These helpers do not change the runtime board.

The same history rules also define successful game traces through actual
`draw`/`play` outcomes. `Proofs/GameHistory.bend` derives final board validity and
whole-history physical cell balance. A trace witness is required; the theorem
does not supply an online survival policy.

`Rules/Equality.bend` and `Proofs/Equality.bend` provide a structural whole-state
comparator with both directions proved, for finite certificate table membership.
It includes overflow bits and remaining bag membership.

`Rules/Policy.bend` defines a proof-only finite online lookup table and closed-set
checker; `Proofs/Policy.bend` proves its selected-policy predecessor exactness,
member validity, closure and safety for every finite legal prefix under one fixed
table. The new-game theorem requires an accepted certificate containing `init`.
No such concrete closed set is supplied. `Examples/Policy.bend` checks the local
seven-piece opening and explicitly proves that candidate is not globally closed.
Unavailable draws terminate the prefix runner as illegal input; valid draws must
receive actual successful play. `Rules/Predecessor.bend` and its proofs supply exact existential predecessor
checking over all 40 rotation/column candidates. It checks every available current
piece before choosing a responding move; local acceptance is not global closure
or a selected policy witness.

`Rules/BagHistory.bend` and its proofs establish per-named-piece no-repeat in bag
prefixes, derived seven-draw/exactly-once summaries for complete bags, and those
summaries for finite batch lists. `Rules/BagRun.bend` and its proof connect those
batches to continuous accepted draws through actual automatic refill.
`game_history_bag_trace` projects actual board-evolving histories to those runs,
using exact preservation of the remaining mask through placement.
`Rules/BagPartition.bend` and its proofs automatically partition every accepted
fresh-bag run, and hence every successful new-game history, into complete epochs
and its final prefix. Exact ordered coverage prevents skipped/reordered draws.
An exhausted endpoint has an empty next-bag prefix at effective mask 127; this
normalization executes no draw. The partition alone is not a converse trace
validator: its effective endpoint identifies masks zero and 127. Existing epoch
laws give seven draws and each piece once for complete segments.

`FIVE-BAG.md` describes two checked concrete 35-piece return traces, their
five-phase boundary counts and the formal rejection of the resulting 70-state
online seed family. `make research-cycle` reproduces the bounded offline search;
JSON/log outputs remain under ignored `artifacts/five-bag-search/`. These finite
fixed-order witnesses do not establish all-order infinite play.

`fixed_order_unbounded_play` extends those witnesses to arbitrary repetitions
of either fixed stream under the same visible-turn table, with exact 35n-piece/
14n-line progress. Its `Policy.Follows` relation requires successful actual
advances throughout. The chosen order remains fixed; arbitrary permutations and
switching between orders are outside this theorem. Reusable `AtlasCycle` proof
data and generic induction keep the full closure within the existing checker
budget. The standard all-order survival certificate remains open.

`PARALLEL-RETURN.md` describes the bounded-memory parallel online return search
and its pure Bend checker/soundness theorem. The first-bag three-row result
covers all 5,040 orders with shared-prefix choices and has both streamed and
compiled Bend acceptance evidence. Its endpoint family is not yet certified
safe, and the concrete large certificate is not a literal root proof theorem.
`make research-return RETURN_OUT=../artifacts/parallel-return/my-run` reproduces
it in a fresh output directory. The all-order infinite-play goal remains open.

The native lane now composes that entry with accepted continuations from every
one of its 1,638 endpoints, covering all 25,401,600 two-bag order pairs and ending
at height <=6. `NATIVE-RETURN.md` records its approximately 1.7 MiB single-producer
RSS measurement and 801,149-state on-disk candidate frontier. This is finite
computational entry evidence; safe-set closure and infinite play remain open.
Run `make test-native-return` for the optional native integration gate, which
uses the existing clang-based backend. The native producer remains outside the
proof closure and successful programs still require independent replay.


The same native integration target covers the bounded memo/ranked graph lane in
`research/NativeDag.bend` and `dag-return.mjs`. `NATIVE-RETURN.md` gives the
single-query build/replay commands, cache/output limits, exact hard-state results
and a retained fourteen-piece UNKNOWN probe. Graphs share exact continuations
and verify through fixed-width disk records. Reverify with `--workers 4` for parallel local-row checking; workers use small
heaps, and `bun --smol` also reduces coordinator/serial heap costs. The native
guide records the measured time/memory tradeoff. `GRAPH-RETURN.md` records the
ordinary Bend graph-soundness theorem and optional
compiled Bend graph replay. File/backend correspondence and closed safe-family
discovery remain open.


`SOLID-BOUNDARY.md` records a hole-free boundary-family search experiment:
first-bag entry is independently replayed, while continuation coverage and
closure remain open. `SolidBoundary` now has a proved column/target interpretation and tracked native
DAG support through `--target solid`. Live headers, serial/parallel replay and
compiled Bend checks bind the explicit target. Safe-family closure remains open.


`POTENTIAL.md` develops a physical missing-cell cost for solid returns. Ten ordinary
Bend laws establish its exact interpretation, clearing invariance, a decrease of
at most four per actual successful hard drop, a successful-history work bound and
strict cutoff soundness. A checked one-move example attains four. NativeDag now
uses this proved cutoff only for solid targets; paired search measurements and
independent positive replay are recorded there. Safe-family closure remains open;
Game.bend is unchanged.

The proved-cutoff experiment expands checked solid continuations to 1,344 of the
original 1,416 first-bag endpoints, leaving 72 unresolved. The fixed entry policy
therefore covers 4,738 first-bag orders followed by every second-bag order, or
23,879,520 conditional pairs. `POTENTIAL.md` binds exact evidence and limitations;
whole-frontier continuation and safe-family closure remain open.


The newer policy in `SOLID-ENTRY.md` closes the finite continuation gap: every
one of its 1,133 first-bag endpoints has a checked next-bag program. It covers all
25,401,600 ordered two-bag pairs to solid height six. Compiled pure Bend also
accepts its initial graph against exactly those 1,133 continuation starts.
This supersedes the partial entry-policy coverage above for new-game finite
entry; the original corpus remains unchanged. Safe-family closure remains open.


[BOUNDED-RETURN.md](BOUNDED-RETURN.md) describes a separate pure graph checker
that permits admitted target leaves before the budget is exhausted, while
requiring a real response at the root. Four ordinary Bend laws establish finite
soundness, inclusion of all exact-checker successes, empty rejection and exact
terminal admission. Two literal partial-bag examples exercise early termination.
Exact duration remains the default. A separate `NativeBoundedDagMain.bend` binary
and explicit `--termination bounded` generation/replay mode now check early
targets with positive root progress. Serial, parallel and compiled Bend controls
include mixed seven/fourteen-placement returns. `SURFACE-CLOSURE.md` records a
shorter-first prototype and fresh duration-aware H=18 worklist; further search
and safe-family closure remain open.


[VARIABLE-FRONTIER.md](VARIABLE-FRONTIER.md) documents disk-backed extraction of
actual reachable endpoints from exact or variable-duration graphs, after matching
compiled-Bend acceptance and full streamed actual replay. One-byte disk marks
replace an in-memory graph/visited set; SQLite deduplicates complete states and
durations with an 8 MiB page cache. The native integration gate includes an
independent small DFS oracle and rejection controls. These endpoint censuses do
not establish continuing safety or closure.


The H=18/D=2 worklist now has 251 reachable checked finite-return roots and
85,357 outstanding states after a phase-fair 64-root continuation, with no
inherited negative exclusions. Its initial
program and every reused positive receive canonical compiled Bend replay and
actual endpoint/family auditing. `SURFACE-CLOSURE.md` retains the smaller-height
experiments, the five unresolved longer probes and the exact new checkpoint.
None of these worklists is a certified safe set.


The bridge follow-up has 228 separately checked one-bag components from actual
intermediate solid boards. Retargeted first-leg searches did not produce a
composed return. A broader checked intermediate program supplies 406 additional
hole-containing candidates. `SURFACE-CLOSURE.md` records those limits and keeps
the original unresolved states and main checkpoint intact.


[RETURN-BUDGET.md](RETURN-BUDGET.md) extends the proved potential cutoff to
nonzero terminal caps. Three new ordinary Bend laws preserve successful bounded
histories, characterize the strict filter and recover the old zero-cap rule.
A legal I example attains a nonzero endpoint budget. The fixed private bridge
union uses cap three; arbitrary Boundary goals do not receive that cap.


[ROOT-RECOVERY.md](ROOT-RECOVERY.md) records sixteen further checked one-bag
bridge components, the 247-root target, capped current-piece sharding, disk-backed
endpoint hints and measured native component RSS. The actual unresolved root
and safe-set closure remain open; no capped search negative is a game theorem.


[REGIONAL-RECOVERY.md](REGIONAL-RECOVERY.md) retains the unsuccessful longer
bridge-assisted searches, rejected producer/memory experiments and a possible
two-region policy reduction. Finite actual-game controls pass; bounded local
synthesis remains UNKNOWN and the general embedding/closure proofs are open.


[REGIONAL-BUDGET.md](REGIONAL-BUDGET.md) proves the proposed numeric local and
raised-region height bounds in ordinary Bend. Actual regional closure and the
Game embedding are still separate open obligations.


[REGIONAL-POLICY-SEARCH.md](REGIONAL-POLICY-SEARCH.md) records the disk-backed
repair attempts and a floor-hole obstruction in the prefix-only restriction.
The local searches remain UNKNOWN. A reachable first-bag non-prefix clear is
checked in ordinary Bend; the universal barrier/embedding and survival goals
remain open.
