# Verify the first two three-bag phase-eight starts

Add the two new phase-six survivors to the 13-board slice.
The result has 15 boards, including all nine current two-bag
phase-six starts. Test ingress from phase eight at the
206-cell budget for a normalized board and seven incoming
pieces, using all twenty playable rows. [Phase-six handoffs](SHARED-PHASE-SIX.md)

## Resolve the I-first suffix

Fix I as the first draw. The packed-column and independent
row-grid inverses agree on 55 exact suffix layers. One mask
hits a cap and seven dependent masks remain unresolved in the
exact pass. The conservative pass checks 61 upper layers by
relaxing unresolved draw obligations. Its six-piece layer
contains five states. The previous slice had an empty layer.
[Previous inverse result](PHASE-SIX-BOTTLENECK.md)

The exact-layer comparison verifies containment in every
completed mask. The two added target boards add states to
all 55 compared layers, including 94 states across the three
completed five-piece layers.

Check each of the five six-piece candidates directly with
compiled Game. Each has an online suffix into the two new
phase-six boards. One needs only a single destination.
Each suffix passes compiled Bend and independent replay of all
720 orders. The five positives also match the upper bound,
establishing the exact I-first suffix layer for both the
15-board slice and its nine two-bag members.

## Check all full-bag predecessors

Invert the I placement into that suffix layer. Both inverse
enumerators agree on 746 normalized, packed phase-eight
predecessor boards. None already has a policy in the catalog.

Screen all 746 with actual Game. For each possible opening
draw, require a legal move, followed when needed by a legal
I reply into the corresponding upper layer. This necessary
condition uses 1,395,555 placement attempts and excludes 690
starts. Search all 56 remaining starts against each of the two
targets. At each draw, the solver checks whether at least one
legal placement supports every later draw. It uses at most
262,144 memo entries and four million moves per start. Upper
layers restrict the search. The verifier replays every legal
placement of a blocking draw in the rejection witnesses.
There are no resource-limited outcomes among the 56.

Both targets have the same exact two whole-bag winners in
this domain.

- `00007000170007f001ff001ff000ff001ff0007d001ee000fa`
- `0000700017001ff0007f001ff000ff001ff0007d001ee000fa`

Each positive passes the compiled Bend exact Atlas gate and
separate actual-Game replay on all 5,040 orders. Both controls
reject removing a required destination or replacing exhausted
bags with full masks. Each program goes only to the two
recently verified phase-six starts. Their two-bag continuations
give each new phase-eight start an online response to all
**128,024,064,000 three-bag order triples**.

## Check ingress and closure

The prior checked catalog has no incoming option to either
winner. Both winners have 68 cells. In the audited 1,391-board
fifth-bag phase-zero frontier, only 14 boards have at least
40 cells, and each has exactly 40. Reaching either winner in
one bag from 40 cells would require zero clears, so the starting
cells would have to be a subset of the final cells. The exact
subset check excludes all 14 starts for both winners.

The catalog adds two starts and four edges. Its live counts are
**74, fifteen and zero**, and both new boards are the first
phase-eight starts with three verified bags in this catalog.
The previous 109-board avoidance result still holds. The wider
phase-six slice admits the two phase-eight winners, so an
extension of the five-phase argument would need to account for
both boards. Reaching the winners from empty, safe closure and
universal entry remain open.

## Resources and evidence

The exact and conservative passes took 68.4 and 15.6 seconds,
with up to four workers and 170.6 and 181.1 MiB peak observed
RSS per command. The necessary-condition screen peaked at
64.7 MiB. Each 56-start query pass used 2,449,551 Game calls
in discovery. The nine-target query peaked at 261.9 MiB.
The disk-backed rank verifier streamed 30,086,716 edges in 32.6
seconds with 25.4 MiB peak RSS. Aggregate peak memory was
unmeasured.

At source revision `37b395e3`, plans and receipts are under
`artifacts/shared-phase-six-ingress/`. The SHA-256 of
`manifest.json` is
`008d44da75284c8ad8ef31e587e9d11d5473011698735f08c1c9a1e710b112b5`.
The focused inverse, Game, compiled Bend and catalog checks
passed. `make check` passed all four ordinary entries covering
132 Bend files. Full Bend and Rust suites, additional skill
tools and the optional kernel verdict were skipped.
