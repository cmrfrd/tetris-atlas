# Complete a fifth-bag handoff on the one-clear route

The [one-clear opening](ONE-CLEAR-OPENING.md) reaches a checked
fourth bag at all 187 phase-four destinations on the selected
T-first route. One of those destinations now has a checked
fifth bag after every fourth-bag order.

## Select a fold using the actual incoming orders

Count the exact third-bag destinations by Game replay. Rank
the fourth-bag policies by their number of distinct destinations
outside the phase-two continuation menu. Test the best four
reflection classes at terminal heights six and eight, keeping
the first five placements fixed. All eight folds pass compiled
Bend, strict pressure checking and paired replay.

Among the tested folds, choose the greatest number of incoming
third-bag orders per unchecked endpoint. The choice starts at
`03030707010101010000`, reached on 37 of the 5,040 third-bag
orders. Its fold reduces the number of distinct destinations
from 702 to 509 and the unchecked gap to 448. Before adding
the new continuations, the number of fourth-bag orders reaching
a checked next-bag start rises from 599 to 832.

All 448 new phase-two policies pass compiled Bend, strict
pressure checking and separate Game replay of all 5,040 orders.
The four-worker cohort takes 125.8 seconds and peaks at 82.6
MiB per observed command. Compiled Bend accepts the folded
fourth-bag table against the exact 509-board Atlas. It rejects
a removed reached leaf and an incorrect terminal bag.

Under the audited opening, the two designated first-bag orders
and the T-first branch of bag two give 1,440 two-bag prefixes
at the phase-six source. Its checked third bag gives
**53,280 three-bag prefixes** reaching the selected fold root.
All fourth- and fifth-bag orders from it pass, for
**1,353,397,248,000 checked five-bag sequences** on this branch.

## Check the enlarged menu

Add the folded fourth-bag program and all 448 continuations.
The menu has 15,373 options at 14,301 starts. The folded
phase-four start is the only new first-round survivor. The
ranks retain 56, seven and zero. The [sharded rank checker](BAG-CLOSURE-RANKS.md)
independently reproduces the rank and catalog digests while
streaming 22,734,454 edges.

At source revision `d0b199fe`, the delivery receipt under
`artifacts/one-clear-fifth/` binds the fold, third-bag histogram,
continued Atlas and closure audit.
Its SHA-256 is
`de959179ee9c2661a7720f10d804ee2291936381e4512c0b09c739ebd4e672c5`.

## Widen the phase-four target

Add the new fold root and its mirror to the prior 20 phase-four
targets. From phase six, fix I as the first draw and use the
full-capacity budget 204. Independent inverse enumerators agree
on 55 exact suffix layers. One mask hits a cap and seven masks
depending on it remain uncomputed in that pass. A conservative,
independently checked propagation supplies 61 known layers and
an empty six-piece upper layer after I. This rules out a guaranteed
one-bag handoff into the 22 phase-four targets.

The [five-phase avoidance argument](FIVE-PHASE-AVOIDANCE.md)
therefore extends to **87 boards**. All 56 first-round catalog
survivors are inside this target. The unchanged phase-four winning
pair for handoffs into phase two also lies in it. The adversary
can still avoid every target slice at positive bag boundaries from
empty, even when the player uses arbitrary legal placements.
A larger safe family and guaranteed entry remain open.

The inverse and upper passes took 95.8 and 16.4 seconds with four
workers, peaking at 218.6 and 155.8 MiB RSS per observed command.
The phase-four delivery under `artifacts/one-clear-phase-four-expansion/`
has SHA-256 `3a55ec28895f09ea6da28abd4e5ee14c588d9301acadc70035db08178f8a6190`.

Focused replay, Atlas and rank checks passed. The concurrent
`make check` invocation stopped at `Examples/T24Return.bend`.
An isolated rerun passed all four ordinary Bend proof entries.
The full Bend test suite, optional kernel verdict and Rust
suites were skipped.

[REFLECTED-ONE-CLEAR-FIFTH.md](REFLECTED-ONE-CLEAR-FIFTH.md)
checks the mirrored fold and its complete fifth-bag handoff.

[ONE-CLEAR-SIXTH.md](ONE-CLEAR-SIXTH.md) checks a sixth bag
after all outcomes of a selected reached fifth-bag policy.
