# Mirror the six phase-two returns

The union of the [six exact starts](SIX-PHASE-TWO-RETURNS.md)
and their horizontal reflections has twelve phase-two boards.
Each has a checked all-order return to one of four phase-zero
boards. Their upstream and downstream checks give a new reached
Z-first route through bag six. Full-bag entry to this target
from phase four remains excluded within the checked budget.

## Verify both orientations

Reflect the columns and transform each placement and bag mask.
The transformation exchanges S with Z and L with J. Check that
applying it twice restores every original stored row. Replay
all 5,040 orders at each of the six reflected starts using
compiled Game. The compiled Bend checker accepts all six
reflected graphs against their exact terminal boards and
rejects removal of a reached leaf and a wrong terminal bag.

The six original policies end at two phase-zero boards.
The reflected policies end at their two distinct mirrors.
The two mirrored phase-zero boards receive reflected programs
from the existing verified original pair. Fresh compiled Bend,
pressure checks and independent replay accept both programs
and verify the complete reflected endpoint sets. Each of the
twelve phase-two boards therefore has a checked two-bag
continuation.

## Check predecessors of both target sets

For phase-four starts with at most 24 cells, independently
enumerate the inverse layers into the union of twelve phase-two
boards. The checked full-bag winning layer is empty. This
excludes all 221,149 in-budget starts in the audited third-bag
frontier. A work cap initially leaves one rank-four layer and
six later layers unresolved. The empty full-bag layer follows
already from a checked empty child. Rerunning the capped
dependencies with a higher work limit independently verifies
all seven missing layers. All 127 complete layers agree under
reflection with the corresponding reflected bag masks.

For phase-two starts with at most twelve cells, run the exact
inverse calculation into the four phase-zero boards. All 127
layers complete. The full-bag winning layer is exactly the
twelve original and reflected starts. Allowing either terminal
orientation gives no additional winners in this domain. None of
the twelve occurs at the fourth-bag boundary of the previously
audited policy.

## Bind the additional route from empty

For the twelve-board target, the only nonempty six-piece layers
are after S, Z and T, with ten, ten and six suffix states,
respectively. The complete first-move preimages have 18 boards
each. An exact join against the third-bag frontier recovers
the previous S-first start and its mirror with Z first. The
mirror is reached after 62,491 three-bag orders.

Reflect the previously checked full fourth-bag policy to this
new start. Fresh compiled Bend, the pressure check and
independent replay accept the reflected policy. Every order
starting with Z reaches one of two mirrored phase-two boards.
No other first draw finishes in the twelve-board target under
this selected policy. Every order starting with S still reaches
the target under the original policy at the original start.

| First draw of bag four | Three-bag prefixes reaching the start | Conditional four-bag orders | Checked six-bag orders |
|---|---:|---:|---:|
| S at the original start | 128,582 | 92,579,040 | 2,351,655,742,464,000 |
| Z at the reflected start | 62,491 | 44,993,520 | 1,142,907,397,632,000 |

The two starts are distinct. Together they give
3,494,563,140,096,000 six-bag orders on the two conditional
branches. This does not establish a closed set or an entry
policy covering every legal sequence.

## Evidence and bounds

The local plans, code and receipts are under
`artifacts/mirrored-phase-two/`. `mirror.mjs` checks the six
reflected policies. The `reverse` and `reverse-four` runs and
their audits bind the exact predecessor calculations.
`repair.py` checks the seven deferred layers, and
`first-repaired.py` joins the recovered preimages to the
frontier. `phase-zero.py` checks the reflected continuations.
`reflected-graft.py`, the first-draw tallies and `seal.py`
bind the additional reached route and weighted counts.

The reverse runs took 65.8 seconds for the 12-board target and
19.5 seconds for the four-board target, with four workers.
Peak observed RSS per command was 160 MiB and 105 MiB,
respectively. The repair took 24.9 seconds with a 32-million
work cap and peaked at 236 MiB per command.

Focused checks passed. The maintained Bend sources and build
gates are unchanged. The full Bend suite, optional BendTT
and native/SQLite gates, and root Rust gates were skipped.
