# Test renewal with both board orientations

[The surviving policy catalog](PHASE-FOUR-PRUNING.md) needs new
phase-two and phase-four boards to contain a reachable closed family.
Add the horizontal reflection of every catalog option and screen the
projected menu. Check the resulting phase targets independently with
arbitrary legal placements.

## Screen the reflected options with a single catalog pass

Reverse the ten column bytes of each exhausted board. Use the smaller
of the two exact keys to represent its pair during pruning. Add the
original and reflected choices at each such pair. A reflected policy
must still be checked on the original Game, with its piece identities,
action codes and column positions reflected as well.

Stream the checked 12,739-option catalog and its 18,491,774 endpoint
edges. Drop options that already leave the expanded menu. Then prune
the remaining options on their full endpoint sets. A separate pass
unfolds both orientations of the initially eligible options and
repeats pruning with physical board keys. It reproduces the same
option lists and survivors.

| Pruning round | Reflection classes | Physical boards |
|---:|---:|---:|
| Before pruning | 11,003 | 21,990 |
| One | 35 | 69 |
| Two | 7 | 14 |
| Three | 0 | 0 |

The projection has an empty fixed point even with every reflected
option provisionally available. The pass took 5.75 seconds at 24.2 MiB
peak RSS. It is a host graph calculation over the checked endpoint
receipts. Positive policies in the subsequent Game checks require
individual replay.

The 69-board set includes the original 15 phase-two survivors and
three reflected additions. Its 20 phase-four boards consist of the
original 18 and two reflected additions. These two exact target
slices are the inputs to the compiled Bend checks.

## Check the 18 phase-two destinations

At full phase-four capacity (budget 202), the exact pass checks 79
nonempty masks. Six hit caps and 42 are omitted for missing dependencies.
A conservative propagation checks the full bag using known draw constraints
and independently enumerates 116 exact or upper layers in total.

The full-mask upper layer contains exactly `00000300030307010303` and
its reflection, `03030107030300030000`. Both have a 162-row policy.
Compiled Bend certificate checking and separate Game replay verify all
5,040 orders from each board. The reflected policy reaches the two new
phase-two boards `01010303010101010003` and `01010303010101010300`.
Both policies fail the removed-leaf and wrong-terminal-bag controls.
Thus the two raw board keys are the exact full-capacity winning layer
for the new 18-board target. Each already belongs to the phase-four
slice of the previous catalog.

The exact and upper passes took 95.5 and 74.4 seconds, with at most
four Game workers and 200.7 MiB peak RSS per observed command.
The first independent enumeration rejected the larger seed under a
15-row limit copied from the prior run. The corrected enumeration binds
all 18 seed boards in both passes. At source revision `539ac0c9`,
the delivery receipt in `artifacts/symmetric-phase-two-handoff/` has
SHA-256 `4f08d7ff155b21b402e025a7bfc81b765af12880f4e2b7ff9143695975c9bdb9`.

## Check phase-six entry to the 20 phase-four destinations

At full phase-six capacity (budget 204), restrict the inverse
calculation to the 63 nonempty masks available after I. The exact
pass checks 55 layers, with one capped mask and seven omitted
dependencies. Conservative propagation and independent inverse
enumeration establish 61 known layers, including an empty six-piece
upper layer. I first therefore rules out guaranteed entry into
the 20 phase-four boards from any reachable phase-six boundary.

This rules out safe closure within the 69-board set and all its
subsets, even with arbitrary legal moves. A reachable bag-closed
family must contain a phase-four board outside the 20. It must
also contain a phase-two board outside the 18, since otherwise
all its phase-four starts would be confined to the two winners
and the same I-first obstruction would block renewal.

The passes took 67.1 and 13.4 seconds with four workers and peaked
at 211.8 MiB per observed command. Measured command peaks give
no aggregate memory bound. The delivery receipt at revision
`539ac0c9` is under `artifacts/symmetric-phase-four-ingress/`,
SHA-256 `14a328ff62d2030ecd22da2774d0c3d0c983f8f12a09ad641822ce13d8b6aebf`.
Focused graph, inverse and replay checks passed. Full Bend,
optional and Rust suites were skipped for these documentation
changes. A larger closed family and guaranteed entry remain open.

## Exclude positive-time return to the nine phase-zero destinations

At full phase-two capacity (budget 200), the exact inverse pass checks
111 masks. One mask hits a cap and 15 dependent masks are omitted.
Independently checked upper layers cover 124 masks, including the full
bag. Its upper layer has twelve starts. Bounded forward search constructs
a 162-row policy from each, and compiled Bend checking and direct Game
replay accept every policy across all 5,040 orders. The missing-leaf and
wrong-bag controls fail for all twelve. The complete winning layer is
therefore the same twelve boards as the mirrored phase-two family.
The selected policies collectively reach four of the nine target boards.

To force a two-bag handoff into the nine targets from phase four, a
policy must end its first bag in those twelve winners. They are a subset
of the 18 phase-two targets above, so only the two checked phase-four
starts could force that first bag. Both fit the earlier budget 92, and
the [frozen I-first audit](MIRRORED-PHASE-TWO.md) has an empty winning
suffix for the exact twelve-board target at that budget. Thus neither
start can force the intermediate handoff. Together the two capacity
checks and the earlier obstruction cover every reachable phase-four
source, including boards above the earlier budget.

From empty, the first positive phase-zero boundary is after five bags.
It is always preceded by a phase-four boundary two bags earlier. For
any fixed online policy the adversary can use the two-bag obstruction
at those phase-four boundaries, repeating it every five bags if play
continues. The result is a loss or avoidance of all nine targets at
every positive boundary. A reachable bag-closed family therefore also
needs a phase-zero board outside these nine. Guaranteed entry into a
larger family remains open.

The exact and upper passes took 126.7 and 32.2 seconds with four workers
and peaked at 193.8 MiB per observed command. The four-worker replay
batch peaked at 87.4 MiB per command. At source revision `162c54be`, the
delivery receipt under `artifacts/symmetric-phase-zero-ingress/` has
SHA-256 `8690d126bdf02c4d43f596191c55736cfc3477392485b23bf31491e0c2d2a9b6`.
Focused inverse, replay and receipt checks passed. Full Bend, optional
and Rust suites were skipped for this documentation-only change.

[COMPACT-PHASE-ZERO-EXPANSION.md](COMPACT-PHASE-ZERO-EXPANSION.md)
extends the phase-zero return exclusion to a 15-board target.

[REACHED-PHASE-TWO-EXPANSION.md](REACHED-PHASE-TWO-EXPANSION.md)
extends the phase-two check to 22 boards.

[FIVE-PHASE-AVOIDANCE.md](FIVE-PHASE-AVOIDANCE.md) combines
checks of all five phase slices into a positive-time entry exclusion.

## Check the latest catalog with both orientations

Replay the pruning calculation over the 35,999-option catalog
from the [148-cell phase-eight expansion](PHASE-SIX-FULL-PREDECESSOR.md).
It contains 34,884 original boards and 64,645 physical boards
after including reflections. The test provisionally offers
both orientations of every original policy, using its exact
exhausted endpoints. After checking endpoint membership in
the doubled catalog, 9,562 physical options remain eligible.

The projected pruning rounds leave 4,749, 4,681, 4,546, 56
and zero reflection classes. An independent queue calculation
uses physical column tuples and both orientations and agrees on
the empty fixed point. Comparing projected counts to the earlier
verified original ranks also shows that each round retains
exactly the classes represented in the unreflected calculation.
The projection can only add survivors because it includes every
original option. Equal counts therefore imply identical survivor
classes at each round. The 56 last classes are all phase zero.

This tests the doubled menu, including mixed choices among those
stored options. New online policies may use the enlarged target
with different placements. The host closure check takes 65.1
seconds and peaks at 87.2 MiB RSS. The closure and rank comparison
receipts under `artifacts/phase-eight-reflected-catalog/` have
SHA-256 digests
`718f9bf29353c9f5560641d560f34c5c365b1839295a8293fd49ac8178d3c416`
and `97b30605ba73b1a417eee4468489c7d5c82a0b920f1b58cc5f745a4e6a0861d3`.

## Check phase-zero entry into the reflected phase-eight target

The 4,490 checked phase-eight boards and their distinct
reflections form a target of 8,980 exact boards. From a normalized
phase-zero start with at most 90 cells, one bag adds at most 28
cells. Thus only 236 target boards, 118 in each orientation, can
be reached at this occupancy bound.

The column and independent row-grid inverse checks verify all
63 nonempty masks without I. The layer after I then O is empty,
so no such phase-zero start can guarantee entry to the target in
a bag. This allows mixed endpoints and arbitrary legal placements.
The first run stopped at the independent verifier's inherited
118-board seed check. The verified retry binds the 236-board
union, takes 23.82 seconds with four workers and peaks at
80.1 MiB per observed command.

The exact audit at
`artifacts/phase-zero-reflected-low-90/audit-exact.json` has
SHA-256 `62568c6ad6d37f57292fc2e2e410d3649d60f6233a5c74482bed3ec29ce015cf`.
The ordinary Bend checks pass. The full Bend and Rust suites and
optional kernel verdict were skipped. A larger closed family and
guaranteed entry from empty remain open.

## Extend the reflected ingress exclusion through 100 cells

With a 128-cell budget, 1,580 boards can appear at the end of
the bag. Reuse the checked 118-budget layers. The new shell
checks 207 partitions across all 31 nonempty masks of the five
pieces left after I and O. The combined five-piece winning
layer contains 82 states, all in the new shell.

Independent column and row-grid inversions give 154 possible
boards after I that can respond to O and 638 after O that can
respond to I. Requiring both opening branches gives 902
normalized 100-cell candidates. Other starts fail at least one
of the two fixed prefixes. Each candidate still needs an online
response to every remaining draw.

From each of the 902 starts, I first defeats the full-bag
handoff to the exact reflected union. Both move orders reproduce
every exclusion, using 5,533,920 compiled Game probes combined.
The forward search uses up to 200,000 placement probes per
opening query and leaves zero candidates open. The controls
accept a known five-piece winning suffix and reject a
low-occupancy state that cannot reach any target. Thus no
normalized phase-zero board through 100 cells can guarantee
a one-bag handoff to the 8,980-board target.

The shell and forward passes take 128.65 and 1.86 seconds,
respectively, with up to four workers and peaks of 118.4 and
130.8 MiB per observed command. The full-bag pass uses compiled
Bend Game and the checked upper layers. The delivery under
`artifacts/phase-zero-reflected-low-100/delivery.json` has
SHA-256 `925b74eef8c7a7bb6ca39a973ed68e47a90b04801daa25dff12060d3b0c2258f`.
The original 130-cell prefix replay resumed from 5,047 checked
slices. Higher reflected ingress tiers, safe closure and
guaranteed entry from empty remain open.

## Prove shape, clearing and loss reflection

`Rules/Reflection.bend` reverses ten full column words, swaps
S/Z and L/J, and pairs the canonical rotations. Only T's quarter
turns exchange labels. Game's L and J labels already pair after
reflection. The proof checks all 28 piece/rotation combinations,
including the packed offsets and width, by definitional equality.

`Proofs/Reflection.bend` checks board involution, exact full-row
mask invariance and equivariance of the clear loop. The mask
proof moves the seed of a left conjunction fold to its reflected
position using 32-bit associativity and commutativity. The clear
proof follows shrinking fuel, reflecting each column splice and
preserving the line count. The final law instantiates the actual
full-row mask on both boards. No assumptions about reachability,
normalization or occupancy are required for these statements.

The loss law uses the existing correspondence between the game
and the overflow observation. Reversing that observation preserves
the disjunction over all ten columns, so the actual loss decision
agrees before and after reflection, including on raw overflow
boards.

The ordinary Bend checker accepts all six public laws. Isolated
mutations reject a dropped board column, a wrong T rotation and
a reset clear count. These proofs discharge the shape, clearing
and ceiling obligations for a future reflection quotient.

## Prove reflection of legal placements

The reflected left column is `10 - width - column`. The proof
checks every fitting column for each width from one through four.
It uses the same raw column distances on reversed active columns
and proves the nested minimum is invariant under the corresponding
permutation. Independent of the vertical shift, reversing the
placed sprite gives exactly the sprite at the mirrored column,
including placements adjacent to either wall.

`Laws.reflection_legal_play` connects those identities to the
actual merge, clear and ceiling functions. It applies to all
canonical orientations, raw boards and recorded remaining words.
Its only premise is that the original column fits the shape.
The result has the mirrored board and identical line count when
play succeeds, and the same terminal classification otherwise.
The reflected placement retains the recorded remaining word.
The targeted mutation that omits width from the reflected
column calculation is rejected.

## Prove reflection of the complete game state

`Laws.reflection_draw` swaps S/Z and L/J in the low seven
bits, preserving all other raw bits. The proof follows the
actual exhausted-regime check, full-bag refill, piece selection
and selected-bit consumption. It covers rejected draws and
successful draws for every U32 mask. `Laws.reflection_play`
uses the same reflected turn and carries its reflected bag
through a fitting move, including any line clears and top-out.

Reflecting twice restores every raw state and piece. Actual
`Game.init` is fixed, including its full bag. These laws give a
matching legal draw and response in either orientation. A search
implementation still needs exact orbit membership and correct
action reconstruction. Existing inverse runs used both
orientations explicitly.

The ordinary gate passes all twelve reflection laws. Five
targeted mutations are rejected, including a mask that omits
the L/J swap and a reflected column that ignores the width.
The full suite and optional BendTT kernel check were skipped.

## Checkpoint for the reflected 110-cell search

The 138-cell budget leaves 5,792 target boards. The search
reuses the 128-budget layers after I and O and inverts the
new pressure shell in partitions of at most 2,048 child boards.
Both inverse enumerators have checked all 160 partitions
for the first 15 suffix masks, consisting of five singletons
and ten pairs. The higher suffix masks and the full
handoff remain open at this checkpoint. The first launcher
lost its board decoder when replacing a string-keyed membership
set with the exact packed index. The retry restores decoding
for emitted rows and retains the independent row-grid comparison.

The checkpoint at
`artifacts/phase-zero-reflected-low-110/rank-two-checkpoint.json`
has SHA-256
`f095dd75be595bf3f5dd3435bb46115d7767b5e06593338c8bc72467093970a0`.
The original 130-cell replay has 5,240 checked slices and
resumes after the reflected search's checked stages.

## Finish the 110-cell ingress check

The corrected inverse pass verifies all 515 partitions across the
31 nonempty suffix masks after I and O. The exact five-piece
layer has 1,252 boards, of which 1,170 are in the new pressure
shell and 82 are inherited. Invert O after I and I after O,
then require both at the root.

The initial root inversion used the 138-budget six-piece
layers alone. It omitted branches that clear a line on the
first drop and reach a layer at budget 128. Add the checked
128-budget layers before the last inverse. The combined
six-piece layers contain 2,626 boards after I and 13,410 after
O. The final root carrier grows from 14,898 boards to 17,256.
The original carrier is a verified strict subset of the corrected
carrier.

Both move orders reproduce the full-bag exclusion for all
17,256 starts. I defeats 16,856 of them and Z defeats 400.
The two move orders use 139,198,019 compiled Game probes.
There are no open candidates. Together with the 100-cell
result, this excludes a guaranteed one-bag handoff to the
8,980-board target from every normalized phase-zero start
through 110 occupied cells.

The shell took 798.76 seconds. The corrected forward pass
took 36.83 seconds. The largest observed command RSS was
303.5 MiB in the shell and 413.6 MiB in the forward pass.
The delivery under
`artifacts/phase-zero-reflected-low-110/delivery.json` has
SHA-256 `a35bb66e20fc625743fb967f23755da196334f6c5d4f0614426008ec5b367057`.
The original 130-cell replay resumed with 5,694 checked
slices. Higher reflected ingress tiers, a closed safe set and
guaranteed entry from empty remain open.

## Pack the checked suffix tables by reflection

A host-side pass matches every board in each completed suffix
table against its reflected mask and board. The 31 suffix
tables and seed have 1,769,102 states. Every orbit has two
members. Packing one representative per orbit reduces the
stored payload from 70,764,080 to 35,382,040 bytes. The
pack has 884,551 rows across 20 files.

A second membership pass reconstructs each orientation's
keys and verifies exact coverage in both directions. The
pack and check take 4.11 seconds and peak at 68.1 MiB RSS.
The pack at
`artifacts/phase-zero-reflected-low-110/quotient/carriers/manifest.json`
has SHA-256 `5822d0a8815341e9626b8bb29e3141390cf6d40b43f5b052abe4e96f8bc2ef3c`.
These storage measurements cover the checked tables. A search
using the packed tables and its worker throughput and memory
remain to be verified.

## Verify the packed lookup during actual-game search

`research/reflected-board-index.mjs` loads verified representatives
on demand, sharing a single exact index across paired masks.
For a self-reflecting mask it picks the smaller 40-byte
little-endian board key. The lookup compares all ten words after
choosing the orientation.

The runtime audit finds all 1,769,102 physical layer rows through
the packed lookup. It checks one deliberately absent board per
row and verifies every seven-bit mask mapping. A manifest with
an inconsistent mask pairing is rejected.

A four-worker A–B–B–A comparison runs the same 1,024 110-cell
roots and repeats the same 9,061,717 compiled Game probes.
In the packed run only the verified 138-budget suffix tables
use reflection. The lower-pressure tables and exact target
stay the same. Every verdict, query and recheck agrees.

| Measure | Physical indexes | Reflected indexes |
| --- | ---: | ---: |
| Median cohort time | 2.88 s | 2.78 s |
| Median largest worker RSS peak | 394.7 MiB | 280.7 MiB |
| Median largest worker footprint peak | 369.9 MiB | 246.7 MiB |
| Entries loaded across four separate workers | 8,418,816 | 4,892,196 |

These are per-worker memory peaks. Aggregate memory and
throughput outside the sample were unmeasured. The 130-cell
scan uses the separate unreflected target and its original
indexes.

The runtime audit and benchmark are indexed in
`artifacts/phase-zero-reflected-low-110/quotient/` at
`runtime-coverage.json` (SHA-256
`00d1f753422fc1602880e03b0a37b2992fce3a730516b516a3890a69620a6ad6`)
and `benchmark/summary.json` (SHA-256
`5c4b6abac08c75646ddf23ddbb0854479905e0b4f9abcfa77db1cebd7e3d1070`).

## Check the ten known phase-zero handoffs as a joint target

Reflect all five independently checked phase-zero policies
from [the earlier handoff search](EXPANDED-PHASE-ZERO-INGRESS.md).
Each reflected witness changes the ten raw columns, bag bits,
move columns and canonical rotation choices. The compiled
Bend Atlas checker accepts each reflected program. Separate
Game replay covers all 5,040 orders from each board, checks
the exact reflection of all endpoint multiplicities and
rejects the three corrupted certificates. The five programs
have 1,311 stored rows and end in the mirrored phase-eight
family. Their starts are distinct from the five originals.

Allow a prospective phase-two policy to end at any of these
ten exact phase-zero boards. At the full phase-two budget of
200, two inverse enumerators check all 31 suffix masks after
I then L. The exact five-piece layer holds 21 boards, one
more than for the five original endpoints. The independently
verified I/L preimage contains 22,669 phase-two boards, an
increase of 23.

Both forward move orders reject all 22,669 using legal fixed
two- or three-draw prefixes and the checked suffix tables.
L then I excludes 12,916. Each of the remaining 9,753 has a
three-draw exclusion. The replay and rechecks use 30,250,687
compiled Game probes. It follows that no normalized phase-two
board can guarantee a one-bag handoff into the ten, even when
a policy can mix the two orientations.

The four-worker inverse and forward passes peak at 107.4 and
96.7 MiB RSS per observed command. The full evidence is
indexed by `artifacts/phase-two-ten-reflected/delivery.json`,
SHA-256 `8ad246371ec4341d98a6c48d7f8deb1aaf9a5e219ead4a20f2ef6026e7827a08`.
The ordinary Bend gate passes. Other phase-zero starts may
admit the missing handoff. Closure and guaranteed entry from
empty remain open.

## Test reflection during inverse enumeration at 120 cells

A phase-zero start with 120 occupied cells gives budget 148.
All 8,980 targets fit that budget. The new inverse driver
chooses one representative of each pair of reflected remaining
masks. Its partner is reconstructed by reversing all ten words
and swapping the appropriate bag bits. With a self-reflecting
mask whose selected draw is also fixed, the driver partitions
only one child board per orbit and reflects the output. All other
required draw constraints use their complete available layers.
The separate audit checks the child coverage, the canonical mask
choice and every reflected output. A capped partition remains
open.

The first-rank pilot computes the five single-piece masks after
I and O. The S/Z and L/J pairs each share an enumeration. The
T-only mask uses a reflection-invariant draw and half of the
target seeds. A separate physical run enumerates all five
without those reductions. Both column and row-grid enumerators
verify each run. The combined outputs match byte for byte
across all five masks and contain 570,732 rows.

The new run checks 13 partitions where the physical run uses
25. Observed per-command RSS peaks are 117.1 MiB and 129.4 MiB
respectively. These measurements cover just the first rank.
The remaining ranks and the 120-cell handoff are still open.
The full inverse driver is queued behind the live 130-cell
full-bag run, then joins the earlier pressure layers before
inverting the two opening draws.

The pilot manifest under
`artifacts/phase-zero-reflected-low-120/pilot-delivery.json`
has SHA-256
`64d13ab5254e093d851eb176d898063eddae33c73e06c0d5345c54ee32d26e3f`.

## Lift a representative response to the physical board

The existing reflection laws now support an executable reply
adapter. A quotient controller can select a move on the mirrored
visible turn and pass that choice to `ReflectionPolicy.replay`.
The adapter draws the actual piece and executes the mapped
rotation and column on the physical board. It uses no future
draw information.

`Laws.reflection_policy_reply` proves the adapter reproduces the
reflected successor and line count. Its premises are an actual
draw and a successful move on the mirrored state. Success
supplies the width-fit fact needed by the playing lemma.
`Laws.reflection_policy_orbit_step` preserves the condition that
the successor or its reflection belongs to the stored
representative list.

The ordinary Bend gate passes with the two new laws. The
isolated mutation mapping against the physical turn in the
mirror branch is rejected. The full suite and optional
BendTT check were skipped. These laws cover one reflected
response. Universal closure, a complete quotient policy checker
and guaranteed entry remain open.

## Check closure using representatives

`ReflectionPolicy.closed` checks all seven piece names at every stored
representative. It skips draws that the current bag disallows and requires
each legal draw to have a successful placement whose full successor state
belongs to a stored orbit. Membership compares the board and remaining bag.
During physical play the controller uses the visible turn in the stored
orientation and maps the chosen move back if the state was reflected.

Three ordinary Bend laws prove physical step safety and membership, safety
for every finite legal draw prefix, and the specialization to `Game.init()`.
The last law requires the initial orbit to be present in a passing
certificate. The opening fixture exercises all seven draws using five
successor representatives. It rejects a missing successor orbit and rejects
the opening-only policy as a global certificate. Two mutation checks reject
omitting J and accepting a top-out.

The executable checker uses exact list lookup. Search throughput and memory
measurements above apply to the separate partitioned enumeration. A concrete
passing safe set and guaranteed access from a new game remain open.

## Audit the second reflected rank and prepare forward verification

The second rank completed 245 independently checked partitions. Its nine
available combined masks contain 2,065,148 rows in total. The L/J-only
mask has 541,382 checked rows at pressure 148 and 191,890 inherited lower
rows. Their union exceeds the 600,000-row per-layer limit, so subsequent
inverse ranks use the other available draw constraints. The independent
rank-two audit checks 258 partitions across both completed ranks and
confirms complete layers for 14 masks.

The four-worker forward sweep is queued after the full inverse run and
independent prefix audit. It checks the partition receipts for both opening
orders and binds the exact parent carrier before searching. It selects
verified pressure bounds for each mask, including a pressure-148-only
layer when the combined layer exceeds the row limit. Each worker admits at
most 1.8 million packed board rows and keeps at most 65,536 memo entries
per query. Missing or unadmitted tables leave branches to the forward
search. A capped search remains open. Exclusions require the same
exhausted opening draw in both placement orders. A positive must pass the
compiled Bend certificate checker and independent replay of all 5,040 orders
from its exact starting board.

The 118, 128 and 138 lower-tier inputs passed fresh audits. A fixture built
from the first two ranks checked the forward input loader and rejected
altered rank and prefix bytes. The fixture checked receipt handling and
memory admission. Live forward queries and the full 120-cell handoff
remain pending. The preflight manifest is
`artifacts/phase-zero-reflected-low-120/rank-two-forward-preflight.json`
with SHA-256
`dce29b1def10b69606055ae85acf264060499ffcd4cb32d5f366b65522b75ae3`.

## Check a policy in shards

A Bend2 `PolicyShards.Shard` contains local state representatives and their
reply table. A shard can be checked on its own with
`ReflectionPolicy.check_entries(local, policy, representatives)`,
where `representatives` is the shared exact set of possible successors.
`Laws.policy_shards_join` combines local check results over that same set.
`PolicyShards.closed(shards, representatives)` additionally requires every
global representative to be covered by some shard, in either orientation.

On each draw the controller chooses the first matching shard using the
current board and bag. Its reply can take the game into an orbit handled by
any shard. The three safety laws cover a physical step, any finite legal
prefix, and a new game if its initial orbit belongs to the certificate.
The checks use exact lists. A worker needs its own reply table and access to
the global representative set. Aggregate memory and a file-backed
implementation of the certificate interface remain unverified.

Four literal examples exercise cross-shard successors, reflected dispatch,
missing coverage and missing replies. Both targeted mutations were rejected.
The ordinary checker covered 182 public laws and 45 examples. The full test
suite and optional BendTT check were skipped for this change.

## Recover the capped L/J lookup

The independent audit through rank three checked 785 partitions and 21
complete masks. The S/L/J and Z/L/J masks still have upper bounds.
The T/L/J merge crossed its forward row cap and supplied no combined
table to rank four. A disk-backed merge verified all 263 T/L/J
partition receipts and recovered 803,434 distinct upper-bound rows.
This merge includes exact full words and deduplicates on disk.

The host compact index joins the two checked L/J components in memory.
Each pair of 20-bit columns takes five bytes, and membership compares all
ten columns on collision. It validates source digests and enforces an
allocation limit before building. The combined 733,272 L/J rows use
26,720,408 bytes of backing storage versus 39,816,640 for two existing
indexes, a 32.9% reduction. A paired comparison during the live inverse
search checked all 733,272 hits and their single-bit mutations in each
implementation. Building the compact index took longer in that comparison.
The backing calculation bounds its arrays. The full process includes
runtime, working buffers and other allocations.

The next check applies the omitted S or T draw to every recovered
S/L/J or T/L/J parent. It binds 237,048 and 803,434 upper-bound rows
respectively. Each shard uses both placement orders and compares the
compact lookup with the existing two-index lookup. The L/J refinement
is queued after the active search workers. Game results are pending.
`make test-compact-board-index` passed; the full test suite was skipped.
The preflight manifest under `artifacts/phase-zero-reflected-low-120/`
is `lj-refinement-preflight.json`, SHA-256
`9bd9b0a83d8ad3774321eab359380755897dc4c0a23bac6dc382d0b5d754a345`.

## Compose entry with recurring closure

A Bend2 entry plan lists successive state frontiers. Each level carries
its own reply shards. The checker requires coverage of the current
frontier and requires every legal draw from each local representative to
have a successful reply into the next frontier. The last level targets
the recurring set. The physical controller plays the current draw
before passing the remaining input to the next level.

`Laws.policy_entry_arrival` proves that a checked plan reaches the target
given enough legal draws. A shorter input can stop at a waiting state.
If the controller reports a rejected draw, the actual Game bag rejects
that draw at the reported state. Invalid moves and top-outs are ruled out
during entry. `Laws.policy_entry_new_game` composes this with sharded
closure to cover every legal prefix from the actual empty board with a
full bag. Entry membership is checked at the initial frontier, so the
recurring set can begin after the opening.

Six examples cover an external target, leftover draws, short input,
an actually absent draw, missing targets and an unchecked later level.
Two targeted mutations were rejected for ignoring a later check and
treating a short prefix as sufficient. The ordinary checker covers 184
public laws and 51 examples. The full suite and optional BendTT check
were skipped for this change. The concrete accepting entry and closure
certificates and their file-backed verification are still open.

## Check the five inverse ranks and both opening prefixes at 120 cells

The final inverse audit checks 1,001 partitions and 23 complete masks.
The five-piece upper bound after I and O has 8,092 rows. It retains
the conservative bounds from earlier capped masks. The independently
audited prefix pass gives 19,312 states after I, 118,682 after O, and
134,886 phase-zero starts that meet both necessary opening conditions.
It validates every one of the 35 prefix partition receipts.

The first forward launch stopped at its positive control. The control
was pointed at the 1,252-row intermediate tier while still requiring
the earlier 82-row fixture. The repaired runner binds the original
82-row control and passed the input check on the full parent carrier.
The retry uses 256-start shards to reduce repeated table loads. The
failed startup logs are preserved and the repaired Game queries are running. No candidate was classified
by the failed launch.

The inverse and recovery inputs are indexed by
`artifacts/phase-zero-reflected-low-120/forward-recovery-preflight.json`,
SHA-256 `dc1b439a0aaa3f536fcf3e9d86a49cf3c365e0d093308c2f1ce1c614309a1417`.

## Prepare the actual first bag as sharded entry

The ranked entry fixture uses the source already accepted in
[ENTRY-REPAIR.md](ENTRY-REPAIR.md). Its 5,309 reachable policy rows
are distinct exact states. Choosing one representative per reflected
board-and-bag orbit leaves 5,103 states split across seven levels.
The 1,638 accepted exhausted boards give 1,551 target orbits. This
conversion leaves the original strategy and receipts in place.
The new policy can choose the reflected reply at a shared orbit.

The first compiled fixture run detected a host serialization error
in the current-piece field of a `Turn`. The binding is corrected
and passes the interface check. Full certificate checking, 5,040-order
replay, and missing-reply and wrong-bag controls are queued again. The prepared input is
`artifacts/sharded-actual-first-bag/entry-plan.json`,
SHA-256 `c39d94c1209ef9be6d6e553267cc40b0363fa7c4df89ad4b7fd413b20bcffe5f`.
This target is a finite first-bag frontier. Its closure remains open.

## Apply the recovered L/J constraint

Both placement orders, using the two different indexes, agree for every
row in the S/L/J and T/L/J upper sets. Applying the previously omitted
draw leaves 197,756 of 237,048 S/L/J rows and 692,590 of 803,434 T/L/J
rows. The two passes use 44,427,632 compiled Game probes. The T/L/J
result still exceeds the original 600,000-row merge cap. These are
tightened suffix bounds. The running forward sweep uses the
previously audited prefix carrier.

The refinement receipt under
`artifacts/phase-zero-reflected-low-120/lj-refinement/summary.json` has
SHA-256 `774f08dd219c47dca13af6843bb9b11fb8aeb93b61858f2a676235b9c1cade5c`.

## Test fixed triples before full-bag search

The first 1,024 starts of the reflected 120-cell forward carrier
received a separate fixed-prefix check. It tests orders of I, O and
one other piece against audited remaining-mask upper bounds.
An exclusion requires both placement orders to exhaust the same prefix.
A capped attempt leaves that condition unresolved.

The fixed triples exclude 359 starts, including 124 that the full-bag
queries left UNKNOWN. The full-bag queries exclude 144 other starts
that pass this screen. Together the two checks exclude 503 of the
1,024 sampled starts. The fixed-triple screen uses 38,127,515 Game
probes including rechecks. Its four 256-start sample commands take
3.30 to 4.23 observed seconds each, with a 143.1 MiB peak command RSS.
The sample uses one spare worker slot during the forward drain.

The comparison binds each sample row to the same exact carrier ordinal.
Its receipt under `artifacts/phase-zero-reflected-low-120/triples-sample/`
is `summary.json`, SHA-256
`29e55547ff47951eafa5b051710c30b722945e464b458aa924529d6ca89f10e0`.
The full fixed-triple driver is prepared. The sample does not establish
the exclusion rate for the entire carrier.

## Replay the sharded first bag and test native equality

The corrected host fixture replays all 5,040 legal first-bag orders
through compiled Bend `PolicyEntry.enter` from the actual empty board.
It reaches 1,628 distinct physical endpoints, all with an exhausted bag
and membership in the prepared target orbits. The test takes 180.9
observed seconds. The direct acceptance and two corruption controls
each exceed the 240-second wall limit. Their timed-out subprocesses
were cleaned up and the replacement trial uses process-group termination.

A prototype using `U32.is_eq` compiles to native unsigned-column
comparison. Both versions agree on sampled extreme and single-bit
column changes and 20,000 pairs from the entry fixture. Across four
100,000-comparison runs, the structural comparator uses 404 to 407 ms
of process CPU and the prototype uses 9 to 11 ms. The prototype
exceeds the full proof entry's ten-CPU-second gate. The worktree
restores the structural comparator and passes the ordinary four-entry
check. The frozen native build is queued for an end-to-end experiment,
followed by the full fixed-triple carrier pass.

The original compiled replay receipt
`artifacts/sharded-actual-first-bag/replay.json` has SHA-256
`c877b43a30f3490a54d740c486375005d0e29583378cc34057d19c084388b88c`.
The target remains a finite frontier awaiting a recurring policy.

## Complete the fast first-bag trial

The frozen native-equality build accepts the full sharded first-bag
certificate, rejects the deleted opening reply and wrong target bag,
and replays all 5,040 orders into 1,628 distinct physical endpoints.
The four runs use 1.54 to 1.94 observed seconds each and peak at
105.1 MiB command RSS. The earlier structural build's replay reached
the same endpoint count. The equality-only prototype exceeded the worktree proof entry's
ten-CPU-second gate. The later [combined change](#check-native-word-equality-and-stop-at-the-first-match)
passes the gate.

The trial receipt `artifacts/sharded-actual-first-bag-fast-equality/summary.json`
has SHA-256 `8b0eaad69510e089d52e826e7ec259e6e47322f29f7f31dd50bcd7505e4c19de`.
The result certifies behavior of the frozen compiled fixture over one
bag. The supplied next frontier still needs a recurring policy.

## Give the prefix screen priority over full-bag search

The previous 120-cell dispatcher drained before the full fixed-triple
run began. An audit binds all 15 completed forward receipts, including
flushed pending files, to their exact starts. They contain 791 checked
exclusions and 3,049 open results across 3,840 starts. No earlier
receipt is discarded.

The replacement runner will reconcile the exhaustive fixed-triple
carrier with the earlier receipts. It schedules only previously
unqueried starts that survive the screen and begins each new full-bag
search with L and J. The first four old shards validate the same 503
distinct exclusions as the sample. The selected-request control
rejects duplicate ordinals. The full fixed-triple screen is running
with four workers. The filtered full-bag search follows its audit,
and the original forward command remains the fallback if it fails.

The checkpoint receipt
`artifacts/phase-zero-reflected-low-120/forward-filtered-preflight.json`
has SHA-256 `3512d867a823d715fa7350930b92f4dbe356e06dafd341c84cc211c9516f9adb`.

## Check native word equality and stop at the first match

The proved column comparator uses `U32.is_eq` and compiles to a native
word comparison. Its proof derives equality of the complete bit words
from the comparison result, including overflow bits and remaining-bag
words. State membership and move selection stop when the current
list entry matches. Bend2 now proves that exact state membership finds
a stored state anywhere in the list and that the first matching reply
takes priority.

In the exact first-bag state corpus, both implementations agree on
all 2,048 sampled lookups. Both also return the same hit count across
four 16,384-query runs. The structural lookup uses 4.91 to 5.09 seconds
of process CPU and the combined lookup uses 0.071 to 0.090 seconds.
A compiled control confirms that a match skips the unused tail and
that a miss still consults it. The isolated query measurements cover
this list workload. A new end-to-end timing of the combined build
remains pending.

The ordinary proof gate and proof controls pass with 186 public laws
and 51 examples. Focused mutations reject dropping the tail, skipping
the first reply and ignoring a column word. The full suite and optional
BendTT check were skipped for this change.

## Compose a bank of return programs

`ReturnBank.closed` checks a finite table of exact states and return
trees. Every stored tree must contain a response and lead back to a
state in the table. At a terminal leaf the controller selects the tree
for the actual successor. Until then it keeps only the current tree
cursor and responds to the visible draw with the existing Game move.

`Laws.return_bank_prefix` composes a checked entry tree with this
closed table for every finite legal prefix. `Laws.return_bank_new_game`
specializes the result to the empty board with a full bag. The earlier
DAG soundness theorem supplies a checked return tree for an accepted
graph. This bank executable works on trees. Direct execution from shared
or disk-backed DAG rows still needs a correspondence proof.

The ordinary four-entry checker, proof controls and both targeted
mutations pass. Four examples cover a successful local handoff,
tree selection after a terminal leaf, a missing destination and
an attempted restart with no move. The full suite and optional BendTT
check were skipped. No concrete closed bank and entry pair has passed
the new checker yet.

## Finish the 120-cell fixed-triple screen

An independent audit reconciles all 527 shards and the earlier
forward receipts across the complete 134,886-start carrier.
The fixed-triple sweep excludes 94,486 starts in 5,819,818,098
Game probes. The earlier full-bag receipts exclude another 244
starts outside that set. Of the other rows, 1,734 have a prior
open result and 38,422 have not received a full-bag query.
The four-worker selected-ordinal search is running on those 38,422.

The reconciliation is
`artifacts/phase-zero-reflected-low-120/filter-scope-audit.json`,
SHA-256 `2a24f54d8b0484d4dd81735ac5d939c4e86a7d2c53aaa3fa29fcc4f24ff9313d`.

## Follow checked return graphs by cursor

`ReturnCursor.find` opens a DAG at a specified row. The cursor carries
that row and the shared list of older rows. A move selects the stored
response to the visible piece, runs the actual draw and placement,
and either follows the child reference or reaches the target.

`Laws.return_cursor_root` binds an accepted graph to the cursor's exact
state and rank. `Laws.return_cursor_step` proves that a successful
advance retains the actual successor state and a checked older row
with rank one lower. It proves target membership on a rank-one
terminal move and rules out a failed move. An unavailable reply comes
from an absent Game draw in the executable. The cursor follows shared
rows without creating a return tree.

Four literal examples check a lower-rank child, its terminal board,
an absent draw and a missing identifier. The ordinary four-entry
checker and proof controls pass. The targeted mutations reject
selecting a different piece's edge or substituting a child identifier.
The full suite and optional BendTT check were skipped.
[Graph-bank execution](#renew-using-checked-dag-cursors) now composes
these cursor moves. The [row address law](#address-checked-rows-by-position)
connects the abstract cursor lookup to the fixed-width layout.

## Renew using checked DAG cursors

`ReturnGraphBank.closed` checks each stored graph against the exact
set of bank starts. At the terminal move the controller opens the next
graph at the actual board and remaining bag. The start law checks that
the replacement cursor represents this same state. Advances within
a program follow shared, older rows and lower its current rank.

`Laws.return_graph_bank_prefix` proves that a checked entry graph
and such a closed bank cover every finite legal prefix. The new-game
version binds the entry graph to `Game.init()`. Execution carries
a current cursor and access to a finite table of shared row lists.
It uses the current piece when selecting a move. The bank contract
does not require materializing the expanded trees.

Four examples check an accepted entry graph, a move in a second graph
after the first reaches its target, an incorrect restart bag and a
missing destination. The ordinary four-entry checker, proof controls
and two targeted mutations pass. The full suite and optional BendTT
check were skipped. A concrete accepting closed bank, bounded
disk-reader correspondence and guaranteed entry into such a bank
remain open.

## Check shared return rows by block

`SharedReturnGraph.check` validates one immutable row table and
checks each requested root against its exact board, bag and rank.
Each bank entry then refers to the same table. Bend2 proves that
this shared check supplies bank closure and composes with an
accepted actual new-game graph. A second proof composes a checked
prefix block with its checked suffix. Workers can validate disjoint
row ranges against the same older rows and target. The current
lookup still works on in-memory lists.

The ordinary checker, four literal examples and proof controls pass.
Two targeted mutations reject skipping the root check or a row in
a block. The full test suite and optional BendTT check were skipped.

A SQLite-backed fold takes the five newly accepted phase-zero
programs and their five reflected versions. It maps 2,090 source rows
to 2,070 shared rows with ten roots and 42 finite targets. An
independent byte audit checks all source rows, rewritten child
identifiers, decreasing ranks and root states. Compiled input
binding passes. The full compiled check is queued behind the live
search. This fixture tests finite handoffs from phase zero into
phase eight. A recurring bank remains open.

The independent remap receipt
`artifacts/deep-shared-return-rows/audit.json` has SHA-256
`9f3e4dc4c7c822fbe72cf6fc9194f3ccb13795c512ba4515b3961261acc21483`.

## Address checked rows by position

`Laws.return_graph_row_address` proves that, for a checked graph of
length `N`, looking up a positive in-range row ID returns the same
cursor as selecting slot `N - ID` in its newest-first list. Both
lookups return the exact older suffix. The premise writes `N` as
the ID plus the number of newer rows, so the subtraction stays in
range. The proof derives consecutive IDs from the checker.

The disk table writes those rows oldest first. It stores row ID
`ID` at byte offset `104 * (ID - 1)`. The bounded-buffer host
audit streams the accepted 2,070-row fixture and compares every
sequential row to the positioned reader. It follows all 6,228
stored child references, checks their ranks and rejects invalid IDs.
The receipt is `artifacts/deep-shared-return-rows/audit-addresses.json`.
The Bend2 law covers positions in the exact row sequence. The host
audit covers the current fixture's byte decoding and file reads.
General decoder and file correspondence remain open.

## Admit the twenty checked phase-zero handoffs

Extend the reflected 35,999-option catalog with the ten earlier and
ten later physical handoffs from phase zero to phase eight. Bind every
added root and its complete destination set to its compiled acceptance
receipt and row table. All destinations already had a catalog root in
one orientation, and the added policies supply 16 new physical roots.

The simultaneous pruning rounds leave 4,757, 4,689, 4,554, 64 and
zero reflection classes. All 20 handoff roots survive through round
four. A separate physical-board queue computation agrees on the empty
fixed point over 64,661 boards. This checks the expanded stored menu.
The exact phase-two obstruction into the 20 handoff roots still
constrains a future certificate using these routes.

The host calculation took 65.4 seconds and peaked at 85.9 MiB RSS.
Its receipt at `artifacts/augmented-handoff-closure/summary.json`
has SHA-256
`386af3b5bf837ddf72edd0ceeb7bea9a8fa29734e1802f41ac334b58a652ebc2`.

## Search for entry into all final-round boards

The last nonempty pruning round contains the original 56 reflection
classes plus the classes of all twenty checked phase-zero handoffs.
Two handoff classes were already present. The original classes
remain by monotonicity under catalog extension, and the union has
exactly the 64 classes recorded in that round. Both orientations
give 128 physical phase-zero targets.

Freeze the 128-board union for a full-budget inverse check from
phase two. The existing 56-board and 20-board exclusions were for
separate targets. The union lets an online policy select among all
128 destinations after each draw. The new search checks the 31
nonempty masks after I then L by both enumerators at budget 200,
then extends the fixed prefix and tests the resulting starts for
counterprefixes if the suffix check completes. A capped or omitted
mask leaves the full exclusion open.

Input checks confirm the exact seed words and reject an omitted
board, a changed ordering, and a corrupted word. The calculation is
queued after the existing Game workers. The target under
`artifacts/phase-two-final-64-orbits/target.json` has SHA-256
`2e89edfe1ffb3d8d16210150bf196b8cbd7dad14f04f7f475074aab42371a6a7`.

## Enlarge the target after the Z, S retries

Replay independently verifies the four reflected Z-first
policies and their exact endpoint histograms. Admitting all
28 physical handoffs gives 64,669 cataloged physical starts.
The reflected pruning rounds leave 4,761, 4,693, 4,558, 68
and zero classes. The independent physical queue again finds
an empty fixed point. The 136 boards in the last nonempty
round consist of the earlier 128 plus the eight new orientations.
The receipt at `artifacts/closure-after-z-first/summary.json`
has SHA-256
`cbb9de8a9839ea3f0afc468eae5d03da8afc4455143322e8b4904df996d06c84`.

Nine further originals pass the [S and Z retry](EXPANDED-PHASE-ZERO-INGRESS.md#certify-the-nine-starts-with-s-first-and-z-first-gaps).
All nine reflections pass independent checking at a drained
checkpoint. The 46 handoffs and the 128 previous target boards
form a 154-board union. The full-height inverse search on that
union has started. A rank-two layer for T and J reaches its work
cap, leaving the full exclusion open. The earlier 128-board
test remains separate unless the larger target receives a
complete exclusion. The enlarged target at
`artifacts/phase-two-154-target/target.json` has SHA-256
`b1aacb10cd77deeed19eb343e1cf554d3bf525b0f0b33d0ba860f099c2310579`.

## Recover the eight outstanding masks

The reflected catalog with 46 checked handoffs contains 64,687
physical starts. Pruning leaves 4,770, 4,702, 4,567, 77 and zero
reflection classes. Physical-board elimination agrees on the empty
fixed point. The 154 physical boards in the last nonempty round
match the frozen inverse target exactly. The receipt at
`artifacts/closure-after-sz/summary.json` has SHA-256
`59f40dc9fa9cf71292bdd03e4a4313439582db5a680424d109901de3bf64bf6d`.

The first inverse pass audited 23 masks. T/J hit the 16-million-work
cap, blocking its seven supersets in the suffix lattice. The recovery
binds the same 154 input boards and reuses the 23 complete layers after
checking the dependency, state-table and independent audit digests.
It raises the work cap to 48 million for the eight outstanding masks
and retains the existing parent and output row caps. The T/J recovery
produces 24,860 boards, and the row-grid recheck independently agrees.
All 31 masks now have two agreeing enumerations. The five-piece
suffix layer after I then L has 36 boards. The two necessary
fixed-prefix preimages have 1,283 and 34,913 boards. The forward
screen and its reordered replay exclude all 34,913 candidates:
19,783 by L then I and 15,130 by legal three-draw prefixes. The
checks use 49,027,101 forward and 21,326,480 replay probes.

No normalized phase-two state at playable height guarantees a
one-bag handoff into the 154-board target. Any recurring
bag-boundary set has to visit phase two and then phase zero, so
its phase-zero slice must include a board outside this target.
The waiting 128-board run was retired after auditing target
inclusion. The result leaves larger or different safe sets open.

The preflight at `artifacts/phase-two-154-recovery/preflight.json` has SHA-256
`686b695011899ae48c8c24f582694adc1424f5d9f8c44cf3d6c50ed042e9964f`.

The completed obstruction audit at
`artifacts/phase-two-154-recovery/delivery-audit.json` has SHA-256
`99d70374c5987f45b31efe6acd0b85776bbaefc563d070157fc49fe688d06cff`.

## Prepare catalog admission for the S/Z/T handoffs

The 81 new originals have 81 distinct reflected starts. The
resulting 162 boards are disjoint from the earlier 46 handoff
roots, and 14 already occur in the 154-board final layer. The
combined target contains 302 physical boards. All 81 reflections
pass independent compiled acceptance, weighted endpoint comparison,
and replay of all 5,040 orders. The resulting catalog has 64,835
physical starts and prunes to 4,844, 4,776, 4,641, 151 and zero
reflection classes. Its last nonempty round is exactly the
302-board target. The catalog receipt at
`artifacts/closure-after-szt/summary.json` has SHA-256
`8590b5b7067c9da2c87a5ed00951071c7f536e863e8096cec72ea969fe736f5b`.

## Partition the larger full-height inverse check

For each remaining-piece mask, select one drawable piece
and partition its verified destination layer into contiguous
ranges of at most 1,024 rows. A partition computes the exact
parents with a successful selected-piece response into that
range and a successful response into the complete respective
layer for every other drawable piece. Taking the set union
covers every possible selected-piece successor. The row-grid
checker independently enumerates each range from its own
geometry and checks the exact parent set. The two fixed draws
can use the same partition machinery with only the stipulated
draw in each preimage.

The driver joins the ranges using a disk-backed set with a
4 MiB SQLite page cache and at most 131,072 merged rows per
layer. Each range is checked against the source bytes, and
other piece layers are bound whole. Missing, duplicate and
out-of-order ranges reject. A capped range leaves the mask
open. These are work, row and cache bounds. Worker and aggregate
RSS for the new search are unmeasured.

The 154-target T/J control runs in six partitions and exactly
reproduces all 24,860 monolithic rows. The 302-target suffix
check completes at a drained four-worker checkpoint. The input control
and reference receipts under `artifacts/phase-two-302-partitioned/`
have SHA-256 digests
`165df3a13a537dff4acc65786b1045d90fca66a6538dd4830a40e644d49f3700`
and `e7a5aa85304e92fd6f0513ec55969bc59d2c029a3b94036b5645f20ce758deb7`.

### Prove the partition step in Bend2

`inverse_partition_split` and `inverse_partition_join` prove
both directions of the partition equivalence for an arbitrary
finite list of target chunks. The selected response uses
`Policy.play_move` on the actual visible turn and requires
membership of the complete resulting Game state, including
the remaining bag. A reply into the concatenated list supplies
a reply into a chunk. A reply into any chunk supplies a reply
into the concatenated list. The other draws' Boolean guard
travels with the checked response through both constructions.
Invalid plays and top-outs cannot witness a response.

The laws concern the exact supplied target lists. Range
exhaustiveness, file binding and the independent enumerations
remain computational checks. The ordinary proof entries,
proof controls and both targeted mutations pass. The mutations
remove the right side of a join or discard the later chunks.

### Recover the complete 302-target candidate list

All 31 suffix masks pass independent enumeration across 149
partitions. Their five-piece layer after I then L has 123
boards. The fixed L preimage has 6,524 boards, and the fixed
I preimage has 228,598. The latter exceeds the original
131,072-row merge cap even though all seven component
partitions pass.

Reassemble the final row directory from the same checked
parts, with a 262,144-row cap and the 4 MiB SQLite page cache.
An independent audit rechecks both fixed preimages against
their exact source intervals and agrees on every packed board.
The follow-up forward screen uses 28 requests and at most
8,192 candidate rows per request, with a reordered check for
each claimed exclusion. Its preflight covers every ordinal.
The four-worker screen completes at a drained checkpoint.
Both move enumerations exclude all 228,598 candidates:
145,669 by L then I and 82,929 by other legal three-draw
prefixes. They use 781,259,534 forward probes and 190,805,800
replay probes. No normalized phase-two board at playable
height guarantees a one-bag handoff into the 302-board target.

One range started before three intake assertions were added.
The final audit matches its exact worker source and checks the
three assertions against that range's bound candidate receipt.
Both versions use identical move enumeration and replay.

A recurring bag-boundary set must include a phase-zero state
outside this target. Wider targets and entry from empty remain
open. The completed audit at
`artifacts/phase-two-302-forward/delivery-audit.json` has
SHA-256 `a8e28779fba74072f9b36fbfe0db4097bdcbdec4409d11f4f4509144f93c478e`.

The receipts are `artifacts/phase-two-302-partitioned/audit.json`
(SHA-256 `4a92b4245dd1be3b9e9ca61926b16940f598a33b50d4293a9ff48cc968473120`)
and `artifacts/phase-two-302-forward/prefix-audit.json`
(SHA-256 `241c1abd728d0b1bdee3ff7d3fd70be4e0ba5056ff4136c8b2c64974e084c51c`).

## Stage two routes outside the 302-board target

The 44 new 130-cell handoffs and their reflections would add
88 physical roots beyond the checked 302. Their independent
reflected-policy checks are queued. The resulting 390-board
union still needs its own closure and entry checks.

The forward 120-cell sweep has receipts for 23,040 of 38,422
starts. It excludes 6,669 and leaves 16,371 capped, each with
zero solved opening pieces at the current probe limit.
A deeper pilot selects six starts from each reflection's
nearest capped boards to the known 120-cell handoff. Their
distances are four changed cells in one orientation and
12 to 14 in the other within the completed receipts. Prefer
the checked root action for each piece and retain every legal
action with a three-million-probe limit per draw. The four requests pass input binding and run at a drained
checkpoint. The plan at
`artifacts/phase-zero-reflected-low-120/near-known-pilot/plan.json`
has SHA-256
`5d3f4677fbe4350b663509482c03eacc8b873681112408d2274dab578df12f6b`.

The deeper pilot excludes all six starts at distance four,
three on L first and three on J first. Both placement orders
agree. The other six cap without solving an opening draw.
The 12 trials yield no new return policy. They take 38.39
observed seconds, with 142,798,873 discovery probes and
9,474,815 reordered probes. The summary at
`artifacts/phase-zero-reflected-low-120/near-known-pilot/summary.json`
has SHA-256
`553da5e0f8b850ace95ac25e3ccd0edafdebdea174bae63e21651df7566578a8`.

### Prepare the 390-board full-height check

All 44 new reflected handoffs pass independent compiled
acceptance and all-order replay. Their endpoint histograms
match the reflected original histograms. The resulting
390-board union passes its packed seed preflight. The
four-worker calculation is staged at a drained checkpoint.
The catalog has 64,923 physical starts and prunes to 4,888,
4,820, 4,685, 195 and zero reflection classes. Independent
physical-board elimination agrees on the empty fixed point.
Its last nonempty round comprises exactly the 390-board
inverse target. The catalog receipt at
`artifacts/closure-after-remaining-130/summary.json` has
SHA-256 `9b1dcb9eb8a71c3198bdbb6e392028a610fc1d6c3bb986c84199e2a7e65fbb19`.
The preflight at
`artifacts/phase-two-390-partitioned/input-preflight.json` has
SHA-256 `ac6cc13984f3ca47b2b4c46cffc1107b420312bd091e7914cdc41d2cfc383591`. The partition driver keeps a
131,072-row cap on internal layers and a 1,048,576-row cap
for the terminal candidate file. The latter is an on-disk
merge with a 4 MiB SQLite cache. The audit builds its own
disk-backed union and compares the sorted output as a stream.
The forward checks process one range of up to 8,192 boards
per worker.

The previous 302-board counterprefixes are encoded as two
bytes per candidate and joined against exact packed states
in sorted order. The hints only determine which prefix to
try first. Every exclusion needs fresh discovery and
reordered replay against the enlarged suffix layers. The
larger inverse and forward results are pending.

### Recover two output-capped first-I ranges

The 390-board run completes all 31 suffix masks in 199
independently checked partitions. The layer after I then L
contains 576 states. The exact L preimage contains 22,133.
The final I preimage has 20 completed ranges and two ranges
that reach the 65,536-row per-part cap.

The recovery preflight binds each completed result to its
exact input bytes and verifies the complete interval map.
Reuse the 20 accepted ranges and split each capped 1,024-row
range into four ranges of 256. The recovered join and
independent disk audit compare the full packed row union.
Forward requests will then replay any earlier counterprefix
against the larger target. This recovery shares the next
four-worker checkpoint with the 16-start distinct-action
retry, after the running 168-cell check.

The audited suffix and recovery preflight receipts at
`artifacts/phase-two-390-partitioned/` have SHA-256
`001135d08523c009bbe2c7b0baf0597823214862b0e5dc03e1194b0aeefd8bae`
and `dc7d7241a0049d0bada376961848b0b4ebb9f0bf0676419db2f951b4c4c76830`.
The full 390-board exclusion or a surviving handoff remains
open.

Both capped ranges complete after splitting. The prefix
audit binds 29 exact parts across the two preimages and
validates all 777,228 final candidates. Input checks bind
95 forward ranges. The completed, independently audited
screen excludes 776,952 starts across those ranges.
The remaining 276 starts pass the screened fixed-prefix
conditions and still need a full-bag check. The receipt at
`artifacts/phase-two-390-partitioned/delivery-audit.json`
has SHA-256
`61a7f1d72c603ad2268d6b91492279e7de92add705789fd03966354fdd44dcbf`.

A 32-start pilot tests survivors across their occupancy
tiers. It uses the exact checked suffix layers when present
and actual Game moves for the remaining obligations.
At mask 125, the fixed-L preimage supplies a necessary
condition. Membership still requires checking the other
legal draws at that mask. The pilot bounds the search memo
and retains one representative of each shape and column.
Every prospective policy requires compiled acceptance and
independent replay of all 5,040 orders. The recovered
prefix audit at
`artifacts/phase-two-390-partitioned/recovered-prefix-audit.json`
has SHA-256
`b873dc198e481fe1867085d33cca8f915230f1dc7b848a2956cd3f06d08fe058`.

### Prioritize I-first in the full-bag follow-up

The 32-start pilot excludes 24 in both move orders. In each
case, neither move order finds any viable response to I
as the first draw. Eight starts hit the search limit and
no policies are accepted. The pilot receipt at
`artifacts/phase-two-390-partitioned/survivors/summary.json`
has SHA-256
`e710c4ba0827a78dd863d3b0d149d04ef9d692999d020fb3c8cabb71d45dec90`.

The follow-up binds those 24 exclusions and covers the other
252 starts, including the eight capped in the pilot. It tries
I first at the root. Inside mask 125, a checked L preimage
membership discharges the L branch during search. The
witness builder still reconstructs that move for replay.
The search caps each ordering at 32 million calls, 45 seconds
and 65,536 memo entries per start. Positive witnesses still
require the full compiled Bend and replay checks.

### Check closure with ten more phase-zero policies

The five 130-cell policies and their five independently
accepted reflections add ten physical starts to the
catalog. The physical work queue and reflection-quotient
pruning agree on an empty fixed point. The latter prunes
64,933 physical starts to successive sets of 4,893, 4,825,
4,690, 200 and zero reflection classes. The host graph
pass takes 68.83 seconds and peaks at 96.35 MiB RSS.

The last nonempty round is exactly the old 390 targets
plus the ten new starts in both orientations. The packed
400-board seed is bound separately for the next phase-two
predecessor calculation. That target still needs a checked
incoming handoff. Neither the 390-target prefix audit nor
the bounded full-bag pilot covers the enlarged target.

The closure receipt at
`artifacts/closure-after-distinct-tail-130/summary.json`
has SHA-256
`c02649f34954309526220ba69277409e9b925121943ca5d93617f9aae7982588`.
The seed manifest at
`artifacts/phase-two-400-seed/target.json` has SHA-256
`31d9566bafbe1dc16707c96c2f3b947e7dcf24882670ace8e3769c27f142f168`.

### Complete the 390-target full-bag census

The follow-up accepts 102 phase-two starts and excludes 150
in both move orders. The earlier 24 exclusions complete
classification of the 276 screened survivors. No start in
this carrier remains unresolved. There are 36 winners at
122 occupied cells and 66 at 132. Every accepted policy is
checked by compiled Bend and independently replayed over
all 5,040 bag orders. The 514,080 replays reach 14 distinct
phase-zero boards in the frozen 390-board target. The
discovery and acceptance peaks per observed worker were
179.56 MiB and 73.67 MiB RSS. The receipt at
`artifacts/phase-two-390-partitioned/survivor-census/summary.json`
has SHA-256 `a03fc18dd90b6c98391f1c3763439c5fba6ac3869cd8ae3aa66f7f6715badd3a`.

Adding the 102 policies gives 65,035 physical starts and
10,378 initially eligible physical options. Both closure
calculations reach the empty fixed point. The quotient rounds
retain 4,944, 4,876, 4,741, 251, 51 and then zero classes.
The last nonempty physical set consists of precisely the
102 new starts. Its size and composition identify the next
handoff to search, from phase four into phase two. Since a
bag adds at most 28 cells, such a start has at least 94
occupied cells. The preflight verifies the packed seed and
queues the partitioned 202-cell pressure search. Closure
and guaranteed entry from empty remain open.

The closure receipt and its phase-four ingress target in
`artifacts/closure-after-phase-two-census/` have SHA-256
`535ce6003629c899f4cc3630ed80113b3b7dfabbf988e1c5f7cefb2495278db9`
and `2df35abdefcf55ef6c0d7f26e19c121684620bc2e399ae9c79540ed7a53106c8`, respectively.

### Reuse exact layers for the 400-target extension

The two incremental inverse laws work on a list of actual
drawn turns. Each turn has a baseline and an added child
layer. Every complete expanded reply set either has
baseline replies for all supplied turns or has one reply
into an added child with expanded replies for every other
turn. The reverse law reconstructs the expanded replies
from either case. Each reply contains a move and exact
`Game.Played` successor membership. The enumeration must
still supply every applicable draw and independently
validate each inverse partition.

The 400-target driver freezes 33 baseline layers and
reaudits the 199 baseline suffix partitions. It schedules
inverse work through the changed child rows when their
total is smaller, or rescans the smallest complete child.
It streams byte-ordered joins and uses an independent
disk-backed audit for the expanded and added carriers.
A fixed-draw layer can reuse its old predecessor rows and
enumerate just the new child contribution. A 1,296-case
control checks the mixed-child rule for two draws and
two choices each. A Bend mutation that drops the other
draws is rejected. The complete 400-target search and
forward classification remain open.

### Preserve fixed-prefix exclusions for the larger target

The 390-target receipts bind a counterprefix for each
excluded ordinal. A two-byte stream now preserves the
prefix code or the unresolved marker for each of the
777,228 rows. It covers all 95 shards and occupies
1,554,456 bytes. The rebind confirms 500,009 counters
of L then I and 276,943 three-draw counters.

For the L-then-I group, invert the newly admitted
mask-93 suffix boards through I and then L. A prior
counter can be invalidated only if its root lies in
this new fixed-prefix preimage. One streamed disk
join therefore identifies the old two-draw exclusions
that still hold. Each new inverse range requires the
independent checker. No old exclusion has been carried
forward yet. The incremental carrier audit remains
a dependency.

The counter receipt at
`artifacts/phase-two-400-seed/prior-counters/receipt.json`
has SHA-256 `6ae87319e08455da06a061aded61cfbbcc6055d3868929607ee17c9c230dc59d`.

### Audit both pending inverse carriers

The 400-target incremental run completes all 33 layers
and checks 131 inverse partitions. The exact I-then-L
carrier contains 940,486 boards. Its difference from the
390-target carrier is 163,258 boards, and independent
disk assembly checks that every old row is retained.
The 400-target full-bag classification remains open.
The audit at
`artifacts/phase-two-400-seed/incremental/audit.json`
has SHA-256 `95f2ac1b84f60d184eb8776eb2a705175d07a49b91416f81a9dfad4fbe383fbc`.

Phase-four ingress into the 102 verified phase-two starts
completes all 31 exact suffix masks and both fixed-prefix
layers, with 77 independently checked partitions. The
final I-then-L carrier contains 354,781 phase-four boards.
Each still needs online full-bag classification. The audit
at `artifacts/phase-four-to-102/audit.json` has SHA-256
`72e730a053749b1582830399fca2b4e72e578cb4f4462afb6634bbf9d361e885`. The two completed carriers supply
finite necessary-condition screens for their targets.
Renewal and entry from empty remain open.

The default Bend suite for the incremental laws now
passes, including 222 mutation checks. BendTT remained
unavailable.

### Reconcile the completed 120-cell batch

The dispatched search and reconciliation terminate for
all 134,886 starts in the scoped carrier. There are
106,245 exclusions and 28,641 unresolved starts. No
new policy is accepted. The receipt at
`artifacts/phase-zero-reflected-low-120/forward-filtered/summary.json`
has SHA-256 `86999aefd6cba95f99409b3a228a0b7efb0c7d9250da2b4a6c34281ecc3e63aa`.

The separate compiled shared-row check accepts ten
finite returns from 2,070 rows into 42 targets, rejects
its wrong-rank control, and reports an open bank.
The 140-cell split-tier dispatcher exits before
starting its inverse workers. Its input preflight
remains available. No further jobs are started at
the pause checkpoint.
