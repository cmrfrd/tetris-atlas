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
both boards. The later search below checks concrete histories from
empty. Safe closure and universal entry remain open.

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

## Check the incoming phase-zero bag

Add both winners to the existing 24-board phase-eight slice.
Test I-first from phase zero at full capacity, using a 208-cell
budget. Both inverse enumerators agree on 51 exact layers. Two
layers hit a cap and ten dependent masks remain uncomputed in
the exact pass. An independently verified pass establishes 60
upper layers and an empty six-piece upper layer after I.

The five-phase argument now avoids **113 boards** from empty
at every positive-time bag boundary or forces a loss. From
phase zero, I-first avoids all 26 phase-eight targets. From a
surviving phase-eight board outside that slice, a whole-bag
handoff into the widened 15-board phase-six slice is impossible
to guarantee. Its only two whole-bag winners belong to the
avoided phase-eight slice. The other three phase arguments
carry forward. The target includes all 74 first-round survivors.
[Five-phase avoidance argument](FIVE-PHASE-AVOIDANCE.md)

The exact and upper passes took 86.6 and 31.8 seconds with up
to four workers and 177.8 and 176.5 MiB peak RSS per observed
command. The upper launcher initially referenced the phase-eight
seed directory. After correcting the directory, it still selected
exact layers using the prior source phase. Fixing both references
gave the independently checked phase-zero result. Both earlier logs
are retained.

## Screen later reachable frontiers

Read the exact replay receipts for the three phase-six handoffs
and the four earlier tall-start exits. These contain 394,286
distinct audited ninth-bag boards and 2,986 audited tenth-bag
boards. For each board, compute the number of clears needed to
reach a 68-cell winner after two bags from bag nine or one bag
from bag ten. Every initial row that survives must fit into the
corresponding terminal row after deleting cleared rows. Test this
necessary condition using exact row masks.

No audited tenth-bag board fits either target. The ninth-bag
frontier has 704,355 eligible board-and-target pairs, including
eight that need zero clears and 204 that need one clear. These
are admissible search inputs. Reachability needs actual Game
placements throughout the candidate path.

The first census retained a 682.1 MiB JSON file. A replacement
streams replay receipts into SQLite with an 8 MiB page cache,
memory mapping disabled and file-backed temporary storage. It
reproduces the exact counts and the same first 40 pilot inputs
in 12.5 seconds at 34.2 MiB peak RSS. The deduplication index
uses 21.4 MiB on disk and the result JSON uses 37 KiB.

Search all eight zero-clear candidates and the first 32
one-clear candidates. The forward searches hit their work cap,
and the deepest reaches 13 of the 14 required placements.
For the eight zero-clear candidates, also run backwards from
the intended last board, undoing exact sprites and checking
their complete successors with Game. Those eight searches
also hit their caps. The later tiling search below resolves the
eight zero-clear candidates.

At revision `eafb4141`, the inputs, bound receipts and reached
screen are under `artifacts/three-bag-ingress/`. The SHA-256 of
`manifest.json` is
`18a09546464d2cb595a205cf8a9c0c8d2fdaa26136b161a8228e988cd3725e9c`.
The focused checks and `make check` passed. Full Bend and Rust
suites, additional skill tools and the optional kernel verdict
were skipped. Aggregate RSS remains unmeasured.

## Reach both three-bag winners from actual init

Try a seven-plus-seven meet-in-the-middle search on the eight
zero-clear board-and-target pairs. The complete reverse halves
contain 1,334 to 4,830 exact midpoint states per pair. Forward
enumeration hits its 262,144-state layer cap on all eight pairs.
Indexing the midpoint boards by cell membership excludes prefixes
that fit in no single midpoint. That variant also hits the state
cap on all eight pairs. Peak RSS per observed command is 344.2
MiB for the original and 312.7 MiB for the indexed search.

Use conservation to constrain the two-bag path. With zero clears,
the 56 new cells must tile with exactly two copies of each
tetromino. Enumerate all placements from compiled Bend's shapes
that fit inside those 56 cells, then search disjoint exact covers.
For each cover, use compiled Game to schedule its pieces in two
legal bags. The occupancy and remaining bag at each scheduling
step are determined by the subset of already placed pieces. Each
cover can therefore use a fixed 16,384-byte memo for that subset.

Two candidate pairs have legal schedules. The other six have no
static cover with the required multiplicities. An independent
cell-grid enumerator agrees on the candidate placements, checks
both positive tilings and exhausts all six negative pairs.
The eight tiling searches use 37,673 Game calls and peak at
68.8 MiB RSS per observed command, with up to four workers.
The independent grid check peaks at 19.6 MiB.

Both successful schedules start at the same audited ninth-bag
board, `01030301010103010002`. Reconstruct one exact history from
actual `Game.init()` using the checked source policies for bags
one through nine. A fresh Game replay counts **54,487,041,638,400
nine-bag prefixes** through those exact checkpoints, using the
product of the nine local multiplicities. It then checks both
77-placement histories from init through the eleventh bag.
Each of the last fourteen placements adds exactly four cells
and preserves all earlier cells. Controls reject a repeated draw
and a forged final bag mask.

The two final bag pairs are `LJISTOZ / SLJZITO` and
`LJOTSIZ / JZOSITL`. Their exact exhausted endpoints are the
two three-bag winners above. From each reached endpoint, the
compiled Bend exact Atlas gate and Game replay accept all 5,040
orders of its first continuation bag. Each destination already
has two independently checked further bags. This supplies three
arbitrary continuation bags after the respective witnessed
histories. Guaranteed entry from empty for every draw history
and safe closure remain open.

At source revision `62e6433d`, the raw results and complete
move histories are under `artifacts/three-bag-meet/`. The
SHA-256 of `manifest.json` is
`e225caccf1cb945097f88b241b2ddae951a1e5f80c8de2a61b476f799370d43c`.
The first replay wrapper used named properties on the tuple
decoder output. Destructuring those fields corrected the wrapper.
Focused checks and `make check` passed. Full Bend and Rust
suites, additional skill tools and optional kernel verdict were
skipped. Aggregate RSS remains unmeasured.

[REACHED-PHASE-FOUR-ADVANCE.md](REACHED-PHASE-FOUR-ADVANCE.md) extends
selected branches from both winners through bag fifteen.
