# Extend I-first branches from both reached phase-six parents

The two reached three-bag winners use the same pair of phase-six
parents. The previous target admits no guaranteed phase-four
handoff from either parent when I is among the first two draws.
This pass selects new continuations directly from their I-first
branches. [Prior ingress check](REACHED-PHASE-FOUR-ADVANCE.md)

## Fold the six-piece suffixes

Replay the original I-first branches on all 720 suffix orders.
The two branches reach 101 and 123 phase-four boards. One board
in the first branch had a checked continuation from an older
catalog shard. The first source pass assumed all destinations
came from the recent shard. The corrected census retains the
older board in the counts and skips it during source selection.

Keep each original I placement and the next four decisions.
Fold the last two actions against the checked phase-four
catalog. At heights eight and ten, each branch has at least
one unresolved final-two response. Both folds pass at height
twelve. Their endpoint sets have 94 and 112 boards, each with
an existing checked next bag. Compiled Bend and independent
Game replay accept all 720 orders for both suffixes.

Graft the two suffixes into their original full-bag policies.
Both grafts pass compiled Bend and independent all-order
replay. Paired replay verifies that every placement on non-I
branches is unchanged, and checks preservation of the first
five placements on I-first branches.

## Check two more phase-four continuations

For each folded branch, screen the destination with the
smallest phase-two continuation gap and the destination with
the largest incoming order count per missing continuation.
Fold the last two moves of each candidate phase-four policy.
Keep the better policy at each start, then choose the best
ratio for each parent.

| Parent | I-first orders reaching the selected board | Missing continuations before folding | Missing after folding |
|---|---:|---:|---:|
| First | 32 | 578 | 300 |
| Second | 39 | 726 | 363 |

The two sets are disjoint. Search all 663 phase-two starts
using sixteen million work units, a power-16 cache, an eight
MiB table cap and a fifty-second wall limit per query. A
height-sixteen terminal bound verifies 662. The final query
passes at height eighteen. Each passes compiled Bend and
independent Game replay of all 5,040 orders at the same
twenty-row playable height. The two phase-four policies
pass the exact Atlas gate with their complete destinations.
Removed-leaf and wrong-bag controls are rejected.

## Compose the audited four-bag branches

From either reached winner, the twelfth bag ends at each
phase-six parent on 2,520 orders. Combined with the two
new I-first suffix counts, **178,920** twelfth- and
thirteenth-bag prefixes now support all orders of bags
fourteen and fifteen, with I opening bag thirteen. Their
extension covers **4,544,854,272,000 four-bag sequences**
per winner.

Independent replay also counts every order in the grafted
policies that ends at any current two-bag phase-four start.
The two parents contribute 176 and 167 orders. This gives
**864,360** twelfth- and thirteenth-bag prefixes per winner
across all opening pieces, up from 50,400. Every such prefix
supports both next bags. The two new phase-four starts lie
outside the 115-board avoidance target.

The catalog retains **78, fifteen and zero** starts. It has
21,568 options at 20,474 starts. The disk-backed checker
streams 30,782,190 edges in 33.5 seconds with 27.4 MiB peak
RSS. A fourth guaranteed bag from either winner, safe closure
and universal entry from empty remain open.

The recovery passes use up to four workers and take 105.8
and 0.5 seconds, with 79.4 MiB peak RSS per observed command.
The I-first fold screen peaks at 93.1 MiB, and the phase-four
fold screen at 260.6 MiB per command. Aggregate memory remains
unmeasured.

At revision `4c9ef847`, inputs and receipts are under
`artifacts/i-first-phase-four/`. The SHA-256 of `delivery.json`
is `a09e2c797f749dc02f2fef153ea7a5d28adad2972b0369c303deff40f9821794`. Focused compiled Bend,
independent Game replay and catalog checks passed. `make check`
passed all four ordinary entries covering 132 Bend files. The
full Bend and Rust suites, additional skill tools and the
optional kernel verdict were skipped.

## Check ingress into the 28-board phase-four slice

Add the two new starts to the previous 26-board phase-four
slice. The 28-board target contains all 25 current phase-four
starts with two checked bags. Fix I first from phase six and
use the 204-cell budget for the normalized starting board and
seven incoming pieces. Both exact enumerators agree on 51
layers. Two masks hit caps, leaving ten dependent masks
uncomputed. The independent conservative check verifies 60
upper layers and finds the six-piece layer after I empty.

The exact-layer comparison finds 395, 3,292, 2,596, 433 and
three added states in the jointly completed rank-one through
rank-five layers, respectively. The additions still leave
the six-piece upper layer empty. The other four phase
obstructions carry forward, extending the avoidance result
to **117 boards**, including all 78 first-round survivors.
[Five-phase argument](FIVE-PHASE-AVOIDANCE.md)

Test both reached phase-six parents for all ordered pairs
of opening draws containing I. Replay every legal placement
for each pair and check membership in the corresponding
audited five-piece upper layer. When I opens the bag, the
next piece may be any of the other six. When I is second,
the preceding piece may be any of those six. The two
screens make 16,400 and 17,040 placement attempts,
respectively. Neither finds an eligible reply under the
required upper layer at either reached parent. For the
second screen the I-first single-step controls are included
in its attempt count.

## Cost of completing a fixed I-first branch

Replay all twelve I-first branches, one for each parent
and each possible second piece. Each covers 120 draw
orders. For a destination without two checked bags, use the
recorded phase-four option with the fewest missing
phase-two continuations. Stream the catalog to find those
options and take the exact union of missing starts for each
branch.

The smallest such union is for I then O at the first
parent. Its fixed policy reaches 21 boards. Ten draw
orders already have a checked two-bag continuation.
The remaining destinations need **20 phase-four policies
and 18,225 additional phase-two starts** under this
selection. These counts describe the fixed phase-six policy
and the chosen phase-four options. Changing those policies
can change the amount of work. Safe closure and universal
entry from empty remain open.

The exact and upper passes take 77.5 and 25.8 seconds with
up to four Game workers and peak at 170.4 and 196.8 MiB
RSS per observed command. The catalog scan takes 2.5 seconds
at 44.4 MiB RSS. Aggregate memory is unmeasured.

At revision `b3e38e1c`, inputs and receipts are under
`artifacts/i-first-phase-four-ingress/`. The SHA-256 of
`manifest.json` is
`577637b3c7f4915b0aa09bcad6c74d5a045625ed7a8078788bfef2916593e51c`.
The focused inverse, Game and catalog checks passed, as
did `make check`. Full Bend and Rust suites, additional
skill tools and the optional kernel verdict were skipped.

[COMPACT-IO.md](COMPACT-IO.md) checks a smaller set of downstream
phase-two continuation requirements for the I-then-O branch.
