# A phase-two obstruction for the recorded height-two family

The 1,339 recorded exhausted boards of height at most two contain
no nonempty family closed at every bag boundary. The required
phase-two transition would have to reach one of the family's 92
phase-zero boards. Dual inverse enumeration bounds the entire
winning layer for that target, over all starts of at most twelve
cells, by six boards. Each has twelve occupied cells and height three.

## Freeze the low boundary and check exact layers

Restrict the [5,711-board candidate](PHASE-CLOSURE-GAPS.md) to
height at most two. The source counts in phases zero, two, four,
six and eight are 92, 331, 273, 330 and 313. The phase-two
transition lands among the 92 phase-zero boards, consisting of
empty and 91 ten-cell boards. A phase-two board of height at
most two has two or twelve cells. Its next bag starts with
budget at most 40 for `cells + 4 * remaining`.

Run the two independent inverse enumerations from
[NINE-BOARD-RETURN.md](NINE-BOARD-RETURN.md) over the larger
candidate. They verify 223 exact positive-rank layers across
the five phase groups. The row, candidate and work caps leave
33 layers UNKNOWN and 379 dependent layers omitted. All five
rank-seven layers remain unresolved in this exact pass.
In the phase-two group, four rank-three layers reach the
work cap and block later exact dependencies.

## Propagate verified upper bounds

For a parent mask, use only the available child layers with
verified upper bounds. Take the complete inverse image of the
smallest of those layers, then check the other known draws.
Dropping a draw condition permits more states, and replacing
a child layer by a superset also permits more states. Every
true winner remains in the new parent set. A mask with no
known child has no computed bound. An empty bound excludes
all winners at that mask.

The phase-two calculation reuses 87 exact layers and
independently verifies 30 new upper layers using column-bit
and row-grid inverse enumerations. Both compare every output
state. The dependency audit confirms that every constrained
draw uses the applicable child mask, budget and verified
input digest. The rank-seven upper layer contains six states.
All six have height three. The calculation leaves their
actual winning status unresolved.

Direct compiled Bend replay tests 92,680 placement codes
across the 331 phase-two candidate boards and all seven
possible first draws. For every candidate, O, I and J each
exclude return to the 92 targets. These exclusions use exact
absence from the corresponding six-piece upper layer.
None of the six full-bag candidates is present in the checked
fourth-bag frontier, so the same obstruction excludes all
40,003 reached two- and twelve-cell starts there.

## Consequence for closure

Every reachable nonempty closed family visits all five even
cell-count phases. In particular it needs a phase-two member
with guaranteed return to the family's phase-zero members.
The tested 1,339-board family and all its subsets lack that
transition. This result applies to the recorded exact target
and a one-bag horizon. Other height-two phase-zero targets,
larger boards and longer renewals remain open.

## Evidence and bounds

The local artifacts are under `artifacts/low-boundary-return/`.
`reverse.py` and `audit.py` bind the completed exact layers.
`upper.py` and `audit-upper.py` compute and check the phase-two
upper layers. `first-draw-upper.mjs` and `seal-exclusion.py`
check the named sources and the reached fourth frontier.
The initial first-draw invocation resolved the audit path one
directory too deep. The corrected invocation passes.

The exact pass took 493 seconds, and the upper-bound pass took
35 seconds. Both use at most four concurrent workers, a
65,536-row output limit, a 262,144-entry candidate limit and
a sixteen-million-work cap per producer mask. Peak observed
command RSS was 255 MiB in each pass. The focused checks pass.
The maintained Bend sources and build gates are unchanged.
The full Bend suite, optional BendTT and native/SQLite gates,
and root Rust gates were skipped.


[SIX-PHASE-TWO-RETURNS.md](SIX-PHASE-TWO-RETURNS.md) certifies
all six possible starts and checks their phase-four predecessors.
