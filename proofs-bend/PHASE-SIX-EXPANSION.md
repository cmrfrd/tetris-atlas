# Widen phase-six renewal and improve the audited opening

The [85-board avoidance target](#check-the-wider-phase-six-target)
extends the earlier five-phase test with four new phase-six boards.
A separate opening repair preserves all first- and second-bag
orders and increases the number of checked third-bag continuations.

## Check the wider phase-six target

Among reached six- and sixteen-cell starts with recorded
whole-bag policies, rank exits by the number of distinct
destinations outside the existing 20-board phase-four target.
Choose the two smallest gaps from distinct reflection classes.
The sources have 337 and 365 distinct destinations, all outside
that target. Add both boards and their reflections to the prior
four phase-six targets. Fresh compiled Bend checking and replay
verify all 5,040 orders for each of the four added exit policies.
The removed-leaf and wrong-bag controls reject the certificates.

At phase-eight budget 206, two independent inverse enumerators
check 112 exact layers. Four follow by empty-child induction.
Two masks hit caps and nine dependencies remain omitted in the
exact pass. The full-bag layer is empty because a dependent
six-piece layer is empty. The exact six-piece layers after I,
L and J are all empty. The upper-bound pass verifies 125 masks
in total. It does not change the full-bag result.

The [five-phase avoidance argument](FIVE-PHASE-AVOIDANCE.md)
therefore works with eight phase-six destinations in place of
four. From empty, an adversary can avoid the resulting **85-board
target** at every positive bag boundary or force a loss, even
against arbitrary legal placements. The phases and the other
four target slices follow the earlier argument. Single-draw
upper preimages beyond the prior bounds give no matches to the
637 starts of the audited first bag.

The inverse and upper passes use four workers and take 100.0
and 22.8 seconds. Peak RSS is 224.8 and 193.8 MiB per observed
command, respectively.

## Reduce the no-clear opening search

Revisit the earlier 224 candidate boards with 28 occupied cells.
Seven drops from empty can reach these boards only without a
line clear. Precompute the piece shifts that fit entirely inside
each target. Skip a placement call if none of its shifts fits
the unoccupied target cells. Also skip an incomplete board
when a connected component of those cells has a size
indivisible by four. Every remaining tetromino must occupy four
cells within one component. Compiled Game still checks actual
hard drops and every accepted transition.

The original capped search found three histories and left 185
boards UNKNOWN. The refined search finishes all 224 candidates
and finds sixteen histories, including the three already known.
All 39 earlier conclusive outcomes agree. Game calls fall from
197,847,349 to 2,710,677. The longest of the four worker commands
takes 1.95 seconds, compared with 15.43 seconds before. These are
measurements for the same frozen input. Eighteen-cell targets and
multi-bag reachability remain outside this comparison.

## Change only the final move on two first-bag orders

At all 5,040 penultimate prefixes of the retained opening, try
every final action. The 201,600 calls yield four hits into the
older exact first-draw preimages. Two of the hits use the same
new action and reach `03030303010101070f00`. Patch those two
orders and keep separate graph rows where shared prefixes
require different decisions. Paired Game replay verifies all
5,040 orders. It confirms the first six placements on the two
changed orders and every move on the other 5,038 orders.

The new board has a checked second-bag policy. Its T-first
branch uses a checked six-piece suffix that reaches
`00000003000100010300` on all 720 remaining orders. That
phase-six board has a [checked third- and fourth-bag handoff](PHASE-CLOSURE-GAPS.md).
Fresh compiled Bend checking accepts the opening against all
638 actual first-bag destinations and rejects a removed leaf
and an incorrect terminal bag. This covers all **25,401,600**
two-bag order pairs. The two revised orders followed by T in
bag two cover **36,578,304,000 four-bag sequences**.

Game replay gives the new second-bag program 1,354 orders into
the same frozen third-bag continuation set, compared with 518
for the displaced endpoint's program. The revised opening
raises total supported two-bag prefixes from 6,026,812 to
6,028,484. The baseline remains available in the catalog.

The exhausted-empty refill version passes the same exact Atlas
checks. Add it, the new second-bag policy and two reflected
phase-six exits to the prior menu. The independent rank checker
streams 21,746,024 edges from 14,734 options at 13,688 starts
in 22.3 seconds at 25.5 MiB peak RSS. The pruning rounds retain
54, seven and zero. All 54 first-round survivors are inside the
85-board avoidance target.

At source revision `9732a4e6`, the receipts under
`artifacts/reached-phase-six-expansion/` have SHA-256 digests

- Phase-six target delivery `69fd804974e0b36ddff00484dd5e3765dfc2680425110183b59d637117facb8f`.
- Opening repair delivery `f103a18b4e173a4e718bda53e831c4922d91978b34ba7c682ebc67134fc851f3`.
- Search comparison `63d65af3d818646f284747866a7e19b7b1c259867708bc65d5b0cb0859b6174d`.
- Closure summary `5968772ff85aa85cd8320aefa7515bd529bb888329ccdc453fb48ad018357e7c`.

Focused compiled checks, replay and rank verification passed.
The full Bend test suite, optional kernel verdict and Rust
suites were skipped for the documentation-only change. A
closed family and guaranteed entry from empty remain open.

[ONE-CLEAR-OPENING.md](ONE-CLEAR-OPENING.md) completes the 18-cell
search and checks two further opening tails.
