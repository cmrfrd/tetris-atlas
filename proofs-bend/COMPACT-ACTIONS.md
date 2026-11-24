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

## Verify one board per bag mask

`accepts_folded` rebuilds a representative for each mask by
consuming the missing pieces in O, I, S, Z, T, L, J order. It
checks all 448 available-piece edges against the corresponding
representative of the successor mask and checks the exact
exhausted destination. The full mask represents the original
board with its next draw ready to refill. Induction on placements
then identifies the reached board with its representative after
every legal draw. Comparison covers the full board and bag.

The folded check recomputes representatives as needed. For a
successful policy it uses 448 plays for the representatives, 448
for their edges, and 1,792 for reconstructed edge destinations.
This gives 2,688 plays compared with 13,699 in full order replay.
The full replay entry remains available for policies whose
histories can reach different boards with the same bag mask.

An A–B–B–A comparison on the same 86 policies matches every
positive and all 172 controls in each trial. Median summed
positive worker time is 4.469 seconds for full replay and
0.595 seconds for the folded check, a **7.5×** improvement on
this cohort. The largest observed worker-command RSS is
127.2 MiB and 94.9 MiB respectively. Each trial uses four workers
and the same compiled module.

A separate pass extracts 495 eligible phase-eight starts from
the checked 118- and 128-cell additions. Their action payload
totals 3,787 bytes, with 334 seven-action and 161 nine-action
plans. The folded checker accepts all 495 and rejects each
invalid-action and terminal-bag control. The measured cohort
takes 1.48 seconds. Addresses and metadata are separate from
the action payload.

The final source, comparison, extraction and receipts are indexed
by `artifacts/compact-folded-check/delivery.json`, SHA-256
`52c3a772cff7051147434e098e1af822434ac180fe466e1605354e3cb4400f48`.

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
