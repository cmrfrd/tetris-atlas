# Bounded-duration online returns

`Rules/BoundedReturnDag.bend` adds a separate typed graph checker that may finish
after any positive number of successful placements within a depth budget. The
exact-duration checker in `Rules/ReturnDag.bend`, its defaults and the game kernel
are unchanged. Exact duration remains the default. A separate native bounded producer and
explicit `--termination bounded` file/replay lane now use this foundation.

For an admitted start, each available current piece needs one selected legal
move, fixed before the next environment draw. The checker executes that move
through the actual Game interface. Invalid moves and top-outs fail. A zero child
reference now terminates at any positive rank only if the actual successor passes
`Return.check(Finish, goal, successor)`: both admission and target membership are
required. A positive reference must name an older node with the complete exact
successor state and rank one smaller. All stored nodes are checked, including
unreachable ones. Unavailable pieces retain the exact `{40,0}` sentinel.

The root must exist with the exact requested state and rank, and every stored
node must have positive rank. Merely starting inside a target does not supply a
zero-move return certificate. Exhausted mask zero still refills on the next draw;
it is not replaced by full mask 127 for terminal target membership.

## Ordinary Bend claims

Four public laws are discharged through `Proofs/BoundedReturnDag.bend`:

- `bounded_graph_sound`: acceptance constructs a nonempty checked ReturnTree
  whose structural depth is at most the requested budget.
- `bounded_graph_refines_exact`: every exact-checker success is a bounded-checker
  success for the same graph, target, root, state and rank.
- `bounded_graph_rejects_empty`: no empty node list is accepted, for any inputs.
- `bounded_terminal_exact`: at every positive rank, a zero reference equals the
  admitted Finish check on that successor.

The soundness conclusion is existential, reusing `ReturnDag.Program`. It does
not assert equality between the witness tree and the supplied graph's unfolding.
It is an upper depth bound, not an exact number of placements. An Atlas target
means membership of the complete state, including remaining bag mask. A boundary
target means exhausted bag and a height bound, optionally solid columns; it does
not mean an empty board or a proved safe family.

Two literal examples in `Examples/BoundedReturnDag.bend` reuse the existing exact
O-only and O/I partial-bag graphs, increasing all ranks by one. They pass bounded
checking with budgets two/three after one/two actual placements. Exact checking
rejects those same boosted graphs. These starts have masks 1 and 3, not the fresh
mask 127. The O/I graph covers both legal orders without future-piece lookahead.

Following the pinned Bend skill, a fresh statement reviewer read only stripped
claims, frozen imported definitions, example data and pinned Base before proof
construction. The review found the intended finite positive-length upper-bound
meaning and explicitly excluded completeness, graph-linked witness identity,
initial-state coverage and safe-family closure. Sources/review notes and logs
are retained under `artifacts/bounded-return-proof/`.

## Validation and limits

`make test` includes a dedicated compiled-JS control suite, with independently
observed admission/target checks and actual Game transitions. Its 7,786 assertions
cover terminal ranks 0..9, empty graphs, raw invalid bags/overflow/full rows,
Boundary/SolidBoundary/Atlas targets, O rotations/columns and budgets, composed
O/I references, both full/exhausted fresh draw masks, every missing piece response,
wrong successors/references/ranks/roots and actual top-out. This is finite backend
evidence, not a decoder or backend theorem.

Five new isolated, well-typed checker mutations must be rejected after a passing
control: ignoring terminal targets, accepting top-out, omitting J, forgetting the
root and rejecting positive references. The last defect is rejected by the
concrete two-piece early-return example. Two deliberate false claims also fail:
an empty target-satisfying graph progresses, and bounded success implies exact
success. The default suite now contains 100 public laws, 22 example laws,
34 core/46 spec mutations and seventeen negative controls.

The first root check exposed a normal-form proof gap in the terminal equality;
case-splitting its natural budget discharges the unchanged statement. The first
full suite stopped on an overly specific expected mutation diagnostic; targeting
the concrete two-piece example corrected the harness. Rejected logs are retained.
Final gate status and source identities are recorded in `OBLIGATIONS.md` and the
ignored manifest. Ordinary checker results are not BendTT kernel verdicts.
Optional BendTT, extra skill tools, GPU/backend correspondence and root Cargo
merge checks remain unrun. The original proof increment did not rerun unchanged
native integration. The subsequent producer/replay integration is checked
separately below. No throughput or memory improvement is measured
here; the typed checker materializes its finite node list.

## Native generation and streamed replay

`research/NativeBoundedDag.bend` wraps the existing untrusted native machine and
intercepts visits below the root. If the actual state passes the admitted Finish
check, it delivers a zero child reference without inserting that zero-step result
in the memo table. A root visit still searches for real responses. A zero-depth
bounded CLI query rejects. Other steps, candidate ordering, exact full-word memo
identity and bounded eviction are shared with `NativeDag.bend`. Each machine/cache
belongs to one fixed target kind/height and duration mode; begin a fresh machine
when those change.

Build and run from `proofs-bend/` with fresh output directories:

```sh
mkdir -p ../artifacts/bounded-return
./scripts/bend research/NativeBoundedDagMain.bend -o ../artifacts/bounded-return/native
./scripts/bend Tetris/Game.bend -o ../artifacts/bounded-return/game.mjs
./scripts/bend Rules/BoundedReturnDag.bend -o ../artifacts/bounded-return/checker.mjs
bun --no-env-file --config=scripts/bunfig.toml --no-install research/dag-return.mjs \
  --native ../artifacts/bounded-return/native --engine ../artifacts/bounded-return/game.mjs \
  --out ../artifacts/bounded-return/query --termination bounded \
  --start '[0,0,0,0,0,0,0,0,0,0,1]' --depth 2 --height 2 \
  --work 32000000 --cache 16
bun --no-env-file --config=scripts/bunfig.toml --no-install research/dag-return.mjs \
  --engine ../artifacts/bounded-return/game.mjs --verify ../artifacts/bounded-return/query/report.json --workers 4
bun --no-env-file --config=scripts/bunfig.toml --no-install research/check-dag-bend.mjs \
  ../artifacts/bounded-return/game.mjs ../artifacts/bounded-return/checker.mjs \
  ../artifacts/bounded-return/query/report.json ../artifacts/bounded-return/acceptance.json
```

These commands use a known-positive O-only partial bag, not a new game. Replay
commands require a WIN report. A separate actual-empty-game query, omitting
`--start` and using `--depth 14 --height 6`, exhausted its 32m ticks in the retained
run and yields UNKNOWN; replay correctly refuses acceptance of that report.

The live header and report bind `termination: "bounded"`; missing termination
means legacy exact duration. Unknown/null modes reject. Serial and parallel
verifiers permit early zero references only in the explicit bounded mode,
recompute actual successors, require admitted targets and retain strict rank
checks on positive references. The compiled replay records the duration and
checks the library's distinguishing terminal behavior to catch accidental
exact/bounded checker substitution. File decoding and backend correspondence
remain unproved.

The 104-byte row layout is unchanged. Streamed host replay holds bounded row/line
buffers and checks older nodes by positional disk reads; parallel workers verify
disjoint ranges and the coordinator checks complete coverage and digests. The
producer retains depth-first frames/candidates plus a fixed-capacity memo cache.
Optional compiled Bend replay materializes the finite graph, as before; there is
no whole-pipeline RSS cap claimed. One measured solve-only height-twenty run
(depth fourteen, cache power sixteen, 32m tick allowance, one native CPU/GPU off)
finishes in 483,617 ticks / 385,760 placement calls with a 5,515-row program.
`/usr/bin/time -l` reports 0.16 seconds wall and 10,272,768 bytes maximum RSS for
that producer process. This single fixture excludes host replay and compiled
checking; it is not a comparative speedup or a pipeline memory bound. Bounded reports return `logicalPaths: null`
because the exact-duration formula would count future draws after an early
return. No new exact path-count theorem or decoder is claimed.

`make test-native-return` now also exercises twelve small bounded decisions over
cache powers 0/1/16 and six positive programs, each accepted by serial, parallel
and compiled Bend replay. A constructed mixed program has actual terminal
lengths seven and fourteen. The full-bag early-return control uses height twenty
only as an integration target, not a claimed safe family. Twenty-two deliberate
command rejections, five altered-header error reports, legacy exact manifests,
work/byte UNKNOWN, wrong successors/ranks/targets, checker substitution and root
progress are tested. The successful script runs 67 commands. Existing native
and exact graph controls still pass, including 37 decisions/14 defects.

An initial native typecheck rejected a match in the wrong binder order; it was
corrected without changing the interface. The first native integration run
expected a height-six WIN within 32m ticks and instead observed honest UNKNOWN:
8,678,640 search placement calls, 3,440 emitted rows and no accepted root. That
failed expectation is retained. Height twenty supplies the known-positive
integration control, while the unresolved height-six search remains documented.
Sources, reports, binary identities and final gate logs remain under
`artifacts/bounded-native/`. Native typechecking and tested positives are not a
search-correctness or completeness theorem.

## Next obligation

Naive maximum-depth search can explore a second bag on failed first-bag branches
before trying another first-bag placement. Prefer shorter complete returns,
retain mixed one/two-bag strategies when needed, and measure the effect on the
actual candidate-family queries. Never convert budget exhaustion into a negative
or reuse a target/duration cache across changed objectives.
`VARIABLE-FRONTIER.md` supplies disk-backed duration-aware endpoint collection.
`SURFACE-CLOSURE.md` now records a shorter-first prototype, six candidate-family
probes and a fresh H=18 worklist with 251 checked finite programs / 85,357 open
states. The native maximum-depth ordering itself is unchanged; further search
and safe-family closure remain open.

The active goal remains an independently checked closed family containing the
actual empty-board initial state, or guaranteed online entry into it. Neither
these generic laws nor a finite return to a height-bounded candidate establishes
closure or infinite play. Optional BendTT, extra skill tools, GPU/backend
correspondence and root Cargo merge gates remain unrun.
