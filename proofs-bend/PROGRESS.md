# Sequential survival-proof development

Work is explicitly authorized in the primary `tetris-proofs-bend` worktree on
`feat/tetris-proofs-bend`, starting at `8a6dd1dc`. Each proved increment is checked,
documented and committed before the next. No runtime change or new axiom is
authorized by a proof failure. The pinned community Bend skill and repository
proof-building workflow apply. Statements with helpers/premises receive blind
back-translation review against the already approved game semantics.

## Requested milestones

1. Exact hard-drop/clearing, including proof that four clear steps suffice: **in progress**.
2. Single-step and whole-history cell conservation and arithmetic consequences: **open**.
3. Valid-state preservation and whole-history seven-bag theorem: **open**.
4. Online predecessor checker and its exactness: **open**.
5. Closed-policy certificate soundness and arbitrary-prefix survival: **open**.
6. Bag-boundary family search and a concrete witness, or retained counterexamples: **open**.

A generic conditional survival theorem does not supply a family/policy witness.
No compact family or five-bag cycle is assumed to exist. If a requested claim is
refuted or remains unresolved, retain the exact statement and evidence here.

## Established increments

### Full-row mask correspondence

`Laws.full_rows_exact` proves, for every raw board and every row index, that the
mask returned by `Game.full_rows` has a bit exactly when all ten physical cells
are occupied. `Rules/Cells.bend` observes bits structurally without calling that
mask function; `Proofs/Rows.bend` proves distribution through word AND by
induction. No reachability, normalization or live-board premise is used.

Blind statement review agreed with this scope and explicitly excluded removal,
shifting, counts, placement and survival. Seven literal boundary controls cover
empty/full rows, rows 19/20/31/32 and a missing tenth cell. They pass; a mutation
replacing the outermost full-row AND with OR is rejected. `make test` passes:
23 public laws, three original rejection controls, twelve core mutations, 896
bag cases, 32,599 placements and 10,000 trace steps. Git whitespace checks pass.
Development diagnostics are retained in ignored `artifacts/theorem-development/`.

The kernel digest remains
`ad6aae79b2ea9f77b1f3f39ca9d54875912ec409c4075919b291261c93a6e2ec`.
This task does not change Rust, merge branches, or alter the toolchain, so root
Cargo and performance checks are not rerun. The optional BendTT recheck and
external lawcheck/falsify/statechart tools remain unavailable/unrun as documented
in `OBLIGATIONS.md`; targeted controls do not replace those gates. Root/scoped
agent guides and `PERFORMANCE.md` were reviewed; their workflow and historical
timing descriptions need no change for this proof-only increment.
