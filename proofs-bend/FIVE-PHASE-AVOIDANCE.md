# Exclude guaranteed entry into the 81-board renewal target

The five phase slices below contain all 53 first-round survivors
from the [current catalog](REFLECTED-PHASE-ZERO-SEVENTH.md). From
empty, an adversary can avoid their union at every positive-time
bag boundary or force a loss, regardless of which legal placement
policy the player uses. This also excludes guaranteed entry at a
time chosen by the player.

## Check the phase-eight and phase-zero handoffs

From phase eight, check arbitrary placements into the four
phase-six members of the [reflected first-round projection](SYMMETRIC-CATALOG.md).
At full capacity (budget 206), the two inverse implementations
agree on 123 layers. Four additional layers follow from an empty
child. This covers all 127 nonempty masks. Three six-piece layers
are empty, so I, L or J first suffices to block a one-bag handoff.

From phase zero, check into the 18 phase-eight boards of the same
projection. At budget 208 the I-first exact pass checks 55 masks,
with one cap and seven dependent omissions. The independently
checked upper pass knows 61 masks. Its six-piece layer after I
is empty. The first upper-bound invocation reused the phase-six
budget assertion and rejected the new input. Correcting the
assertion admits budget 208 and leaves the exact run intact.

The three calculations took 66.6, 72.5 and 15.2 seconds with up
to four Game workers. Peak RSS per observed command was 137.6,
211.1 and 173.0 MiB, respectively.

## Compose the five checks

Each successful bag advances the occupied-cell count by eight
modulo ten. The [normalized capacity law](NORMALIZED-CAPACITY.md)
bounds every start in its phase and, with conservation, covers
all successful intermediate states through that bag.

| Start phase | Destination phase | Target boards | Full budget | Available obstruction |
|---:|---:|---:|---:|---|
| 0 | 8 | 18 | 208 | Empty I-first upper layer |
| 8 | 6 | 4 | 206 | Empty I-, L- and J-first layers |
| 6 | 4 | 20 | 204 | Empty I-first upper layer |
| 4 | 2 | 22 | 202 | Only two full-bag winners, both in the phase-four target |
| 2 | 0 | 17 | 200 | Only twelve full-bag winners, all in the phase-two target |

The delivery audit binds the earlier
[phase-six obstruction](SYMMETRIC-CATALOG.md),
[phase-four winner set](REACHED-PHASE-TWO-EXPANSION.md)
and [phase-two winner set](SEVENTH-PHASE-ZERO-RETURN.md) to
the exact target bytes. It checks both winner inclusions and
membership of all 53 catalog survivors.

Begin with I from empty. At the first phase-eight and phase-six
boundaries use I again. After each bag the adversary can force
a loss or a surviving board outside the corresponding target.
Any surviving phase-four board is thus outside the two winners.
There the adversary can avoid the phase-two slice. This puts
any surviving phase-two board outside the twelve winners, so
the adversary can avoid the phase-zero slice. Repeat the same
argument from that phase-zero boundary. The empty starting
board at time zero belongs to the phase-zero slice.

## Check conditional alternatives to the audited opening

Invert the four nonempty phase-eight first-draw layers. The exact
first-draw preimages contain 42 starts after O, 100 each after
S and Z, and 358 after T. The first probe wrapper also needed
its budget assertion updated. Both enumerators then agree.
None of the preimages joins the 637 first-bag boards of the
audited opening.

Among these preimages, 224 distinct boards have 28 cells. A
seven-drop history from empty that reaches one of them clears
zero rows, so every successful prefix lies within the terminal
cell set. Search this restricted domain by actual Game placement.
Across four workers, 197,847,349 placement trials exhaust 36
candidate boards, leave 185 UNKNOWN at the configured memo or
work caps, and yield three concrete first-bag histories. Boards
with 18 cells remain outside this search.

Fresh Game replay checks all three histories from actual init.
Two support Z as the next first draw and one supports T.
Compiled Bend accepts each six-piece suffix on all 720 remaining
orders, reaching the same phase-six board
`00010301000101000000`. Removed-leaf and wrong-bag controls
are rejected. The three histories require different moves
on the first O draw. They are conditional routes of separate
policies. Their integration into an all-order opening remains open.

The full phase delivery under `artifacts/symmetric-phase-eight-ingress/`
at revision `c0a81650` has SHA-256
`e052434381a64df1dfe60b57da09f357cfc9ba4331558b84fd1fc954d2d594ff`.
The alternate-opening delivery in `artifacts/symmetric-phase-six-ingress/`
has SHA-256 `f307222a3fa14bcd5d460a8156020d5f5bf302182f56010f93a073bd37317f59`.
Focused checks passed. Full Bend, optional kernel and Rust suites
were skipped for the documentation-only change. Guaranteed entry
to a larger safe family and infinite play remain open.

[ALTERNATE-O-OPENING.md](ALTERNATE-O-OPENING.md) integrates
one of the conditional histories and preserves the six non-O branches.

[PHASE-SIX-EXPANSION.md](PHASE-SIX-EXPANSION.md) widens the
avoidance target to 85 boards and repairs two first-bag orders.


[ONE-CLEAR-SIXTH-INGRESS.md](ONE-CLEAR-SIXTH-INGRESS.md) widens the
avoidance target to 89 boards. The phase-two slice grows to 24 boards
and the two full-bag phase-four winners stay within the avoided set.


[PHASE-FOUR-ESCAPE.md](PHASE-FOUR-ESCAPE.md) extends the
avoidance target to 91 boards using the I-first bound for a
24-board phase-four slice.

[PHASE-ZERO-ESCAPE.md](PHASE-ZERO-ESCAPE.md) extends the
avoidance target to 95 boards. The phase-zero slice grows to
21 boards and its twelve winners stay in the avoided phase-two slice.

[PHASE-TWO-ESCAPE.md](PHASE-TWO-ESCAPE.md) extends the
avoidance target to 97 boards. The phase-two slice grows to
26 boards and the two winners stay in the avoided phase-four slice.

[PHASE-EIGHT-ESCAPE.md](PHASE-EIGHT-ESCAPE.md) verifies a
22-board phase-eight slice and extends avoidance to 101 boards.

[PHASE-SIX-ESCAPE.md](PHASE-SIX-ESCAPE.md) extends avoidance
to 105 boards. From phase eight, the I-first suffix has no
return into the 12-board phase-six slice.


[POLICY-UNION.md](POLICY-UNION.md) extends avoidance to 106 boards.
The full-bag inverse check keeps the same twelve phase-two winners
after adding the sole new first-round survivor to the phase-zero slice.

[AVOIDANCE-ESCAPE.md](AVOIDANCE-ESCAPE.md) extends avoidance to 108
boards. The enlarged 24-board phase-eight slice still has an empty
six-piece upper layer after I-first from phase zero.

[PHASE-SIX-BOTTLENECK.md](PHASE-SIX-BOTTLENECK.md) extends avoidance to
109 boards. The 13-board phase-six slice has an empty six-piece layer
after I-first from phase eight. Both enumerators agree on all 63 layers.

[PHASE-EIGHT-THREE-BAG.md](PHASE-EIGHT-THREE-BAG.md) extends avoidance
to 113 boards. I-first still blocks the 26-board phase-eight slice,
including both whole-bag winners for the widened phase-six slice.

[REACHED-PHASE-FOUR-ADVANCE.md](REACHED-PHASE-FOUR-ADVANCE.md) expands
avoidance to 115 boards. The enlarged 26-board phase-four slice
still has an empty six-piece upper layer after I-first from phase six.

[I-FIRST-PHASE-FOUR.md](I-FIRST-PHASE-FOUR.md) extends avoidance to 117
boards. The widened 28-board phase-four slice still has an empty
six-piece upper layer after I-first from phase six.
