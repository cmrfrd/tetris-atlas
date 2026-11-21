# Bounded-duration online returns

`Rules/BoundedReturnDag.bend` adds a separate typed graph checker that may finish
after any positive number of successful placements within a depth budget. The
exact-duration checker in `Rules/ReturnDag.bend`, its defaults and the game kernel
are unchanged. Native producers and file replay still use exact duration; this
increment supplies the formal foundation for their later bounded lane.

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
merge checks remain unrun. Native integration is unchanged and was not rerun for
this proof-only checker increment. No throughput or memory improvement is measured
here; the typed checker materializes its finite node list.

## Next obligation

Add an explicitly selected bounded lane to native generation and host/file
replay, keeping exact duration as the default. Early target successes must occur
after a real response and must not be cached as reusable zero-step root programs.
Bind duration mode into headers/reports/cache lifetime and independently replay
all generated positives with this checker. A maximum fourteen-placement boundary
return could then stop at seven when successful instead of forcing a second bag.
No such producer lane or larger witness is delivered here.

The active goal remains an independently checked closed family containing the
actual empty-board initial state, or guaranteed online entry into it. Neither
these generic laws nor a finite return to a height-bounded candidate establishes
closure or infinite play.
