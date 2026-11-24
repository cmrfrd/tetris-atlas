# Check a bag with a compact Bend action plan

[CompactActions.bend](research/CompactActions.bend) checks one
online bag policy from an exact exhausted board to an exact
exhausted destination. It uses five fixed actions for O, I,
S, Z and T. L and J each have one action when the other piece
is still in the bag and one when it has already been consumed.
Equal choices give the fixed seven-action form. The choice uses
only the current piece and remaining bag after the draw.

The checker validates both boundary states and uses the
existing ReturnDag move encoding. It follows canonical Bend
Game draws and plays, counts exactly those paths that reach
the full target board in seven placements, and accepts at 5,040.
Every successful seven-placement path from an exhausted bag
represents a distinct permutation. At a leaf it compares the
whole state, including the exhausted bag. The traversal needs
seven recursive levels and the action plan. It reads no policy
table or stored child state.

## Checked cohort

The 82 checked phase-six policies use seven action bytes each,
and the four checked phase-eight policies use nine. The
610-byte payload excludes exact start and end addresses and
receipt metadata. The accepted DAGs remain as independent
evidence. [PHASE-SIX-FULL-PREDECESSOR.md](PHASE-SIX-FULL-PREDECESSOR.md)

The module type-checks independently with the pinned compiler.
Its compiled checker accepts all 86 compact inputs, covering
433,440 bag orders. It rejects an action alteration and a forged
terminal bag for each of the 86 inputs. Four workers take 3.23
seconds and the largest observed command peaks at 121.3 MiB
RSS. Aggregate memory and comparative throughput are unmeasured.

The first compiled replay finished during a checker rebuild.
The receipt digest audit rejected it. A clean replay bound
all four receipts to the final checker and source.

Compile the research entry from the worktree root with
`proofs-bend/scripts/bend proofs-bend/research/CompactActions.bend -o artifacts/compact-bend-check/compact.mjs`.
The retained runner and evidence are indexed by
`artifacts/compact-bend-check/delivery.json`, SHA-256
`a29139ccf0a4769e39976ae25be83f8029265875a386bc1f500e4545b23db04c`.

The ordinary `make -C proofs-bend check` gate passes separately.
The full suites and optional kernel verdict were skipped. This
is a finite Bend checker for concrete policies. A general
correctness theorem about the compact checker, catalog closure
and guaranteed entry from empty remain open.
