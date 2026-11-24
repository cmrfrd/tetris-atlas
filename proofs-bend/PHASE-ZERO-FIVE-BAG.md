# Verify the first five-bag phase-zero starts

The [phase-zero renewal search](PHASE-ZERO-RENEWAL.md)
gave 836 possible predecessors of the verified phase-eight
family at the 130-cell bound. It left 214 unresolved after
the two-draw screen and forward search. Recover exact
layers that had hit the inverse work cap and use those
layers to resolve the remaining starts.

## Split the expensive inverse checks

Choose a remaining draw and partition its exact child
layer into ranges of at most 1,024 boards. Every legal
reply to that draw reaches a board in one of the ranges.
Keep the full child layers for the other draws in every
subproblem. The union of the verified subproblem results
therefore gives the exact unsplit parent layer.

The independent row-grid implementation verifies each of
244 partitions using compiled Bend Game. A separate audit
checks contiguous coverage, the untouched child layers and
exact set union. Controls reject gaps, overflow and a
partition above the configured size. The pass supplies
28 new exact layers under the usual row limit. It also
audits all **81,700** rows of the larger L/J layer and
loads them with a separately capped packed index.

The six-piece layer after I is still an upper bound.
Replacing two of its child layers with exact results
reduces it from 98 to 48 boards. The forward recheck
resolves all 214 outstanding starts using the exact
layers and tighter upper bound.

## Verify twelve five-bag policies

There are exactly **12** normalized phase-zero boards at
or below 130 cells that can guarantee a bag handoff to
the [321 phase-eight boards](PHASE-EIGHT-FOUR-BAG.md).
Every winner has 130 cells. The original upper set of
836, all its exclusions and all 12 positives are bound
to the same frozen targets and capacity.

Compiled Bend accepts each emitted online policy. An
independent Game replay checks all 5,040 bag orders for
each start. The policies use ten distinct phase-eight
destinations, each with four more checked bags. Removing
a required destination, forging its bag mask or removing
the response to I is rejected. These are the first
**five-bag starts** in the checked catalog, whose 31,704
options prune to **475, 392, 333, 12 and zero**.

## Check entry into the new return set

First test the zero-clear route to the broader 836-board
upper set. A phase-four board with at most 74 cells can
reach a phase-zero predecessor at or below 130 cells only
by starting at 74 and clearing zero lines over both bags.
The intervening phase-two board must have 102 cells.
At budget 130, both inverse enumerators establish all
127 phase-two layers. The layer after **I then L** is
empty. This excludes the entire route from any phase-four
board at or below 74 cells, including uncataloged boards.

Next use just the 12 verified phase-zero destinations
and increase the phase-two bound to 122 cells, the most
one bag can produce from any cataloged phase-four board
of at most 94 cells. The two enumerators again check all
127 layers and find the layer after I then L empty.
Thus a return through a phase-zero board at or below 130
cannot be guaranteed from any phase-four start at or
below 94. A wider renewal search through those phase-four
boards must account for phase-zero boards above 130.

## Resource bounds and receipts

The partitioned inverse pass takes 308.92 seconds and
peaks at 145.3 MiB RSS per observed command. The forward
recheck takes 1.38 seconds and peaks at 199.7 MiB. The
two phase-two inverse passes take 75.74 and 54.93 seconds.
Up to four Game workers run concurrently. Aggregate RSS
was unmeasured.

Inputs, sources and receipts at revision `6589eb2c` are
indexed by
`artifacts/phase-zero-five-bag-130/followup-delivery.json`,
SHA-256 `15d35f9b0c84709211946f2d261f660512b6d3b591ce8cdbff709d6e28f32f6f`.
`make check` passed all four ordinary entries covering
132 Bend files. The full Bend and Rust suites, external
skill tools and optional kernel verdict were skipped.
The new five-bag policies give finite survival from
their specified starts. Closure and guaranteed entry
from empty remain open.

[The next-tier check](PHASE-ZERO-RETURN-TIERS.md) extends the
original ingress exclusion to full height, verifies all 44
new 140-cell starts, and checks the combined return family.
