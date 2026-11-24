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
