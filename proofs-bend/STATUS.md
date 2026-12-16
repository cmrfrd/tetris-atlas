# Current status

The scoped Bend renewal experiment completed its first metered overnight run
on 2026-11-25. The previous JavaScript/Python search pipeline, vendored SQLite
layer and ignored research artifacts were removed. Historical finite search
counts remain in Git history where tracked.

The forward bag-return experiment was stopped and its local run files and
benchmark artifacts were deleted. The historical measurements below record
what the trials observed.

The retained Bend library has ordinary proofs for geometry, hard-drop placement,
clearing, bag accounting, successful histories, and conditional online-policy
and return-certificate soundness. Two literal fixed-stream families and other
finite examples are still in `Examples/`. These claims are scoped to their
statements. The game kernel retains the 20×10, hard-drop-only variant.

**A finite strategy now covers the standard game from empty.** See the
[seven-piece family certificate](#seven-piece-family-certificate) for the
exhaustive computational checks and the remaining kernel obligation.
The root theorem in `Proofs/InfinitePlay.bend` still has two holes on
its original opening. A formal bridge to the canonical Rust game is open.

The training caps define separate games. Under the six-row, two-hole caps, the checked
hard-drop policy guarantees 30 placements from empty under every legal
draw order. The checked horizon is 31 placements when T is
revealed first and 30 when O is revealed first. With four rows and two holes, the exact guarantee
is 10 placements. An adversary starting with S can force failure by draw
11.

## Seven-piece family certificate

On 2026-12-15 UTC the entire [seven-kind family](#a-closed-family-for-the-seven-kinds-4628646-hole-free-boards-up-to-height-6)
was replayed from a frozen list of 4,628,646 distinct boards. It contains
the empty board. At each bag boundary the policy starts a record for that
board or its reflection. At each reveal the record supplies one legal
placement and a continuation for **every** still-available piece. Even
when the adversary chooses the order adaptively, the seventh placement
returns to a board in the family. Repeating this argument covers every
finite prefix of every legal sequence from a new game.

The witness allows the policy to remember the start of the current bag and
the moves so far. It uses no hold or preview. The 20×10 game, clear before
loss and standard seven-piece refills apply throughout. Hole-free columns
of height at most six describe the boards **between bags**. The check
places no such restriction on intermediate boards. It establishes a
sufficient family, with no claim of minimality or optimal play.

There is also a [fixed rule](Proofs/FamilyPolicy.bend) requiring only
the current board, revealed piece and remaining bag. Take the first legal
placement from which every remaining order can still be played online
into a covered boundary. The step proof preserves this property until
the bag runs out, then renews it for seven draws. This rule may search
the rest of a bag and may choose different moves from the stored record.
The measured replays use the records. They do not measure this search.

| Quantity | Result |
| --- | ---: |
| Unique boards at bag boundaries | 4,628,646 |
| Boards equal to their own reflection | 664 |
| Stored representative records | 2,314,655 |
| Expanded positions, counted separately per record | 2,863,882,979 |
| Selected moves in the records | 6,119,978,143 |
| Last moves of a bag, before expanding shared paths | 958,749,506 |
| Line clears summed over the stored moves | 2,948,301,876 |
| Board and draw-order pairs covered (4,628,646 × 5,040) | 23,328,375,840 |
| Files | 47 |
| Total bytes of strategy streams | 6,233,396,661 |

The counts cover a branching strategy. Neither the move count nor the
line total describes a single game. Every distinct prefix has a decision.
Paths with identical complete states inside a record share the same
suffix. Reflection exchanges J with L and S with Z. Thus two boards per
record, less the 664 self-reflections, give the full board count.

### Checks and limitations

- Canonical Rust replayed all 47 chunks against their exact requested
  starting boards. The first native Bend pass consumed the entire family
  and returned `BEND_FULL_OK`. All 47 receipts agreed on counts and the
  digest of post-clear boards, bag masks and line counts.
- A second full native Bend pass folded the same 47 files through
  `Cert.add` and `Cert.finish` in one process. It returned `BEND_FULL_OK`.
  Its entire output matched the first pass byte for byte. This checked
  global landing coverage together with the moves that established each
  starting board.
- The full Rust pass returned `RUST_FULL_OK` after 12,239,956,286
  calls to the canonical placement operation, once on each original
  and reflected edge. It checked exact mirrored boards, bag masks,
  clears, loss and both landings. The 47 receipts agreed with both
  the per-file Rust runs and native Bend. This checks the engine on
  the whole selected strategy, without claiming equivalence elsewhere.
- An independent comparison sorted the ten numeric column words directly.
  It found exactly one record per representative and no missing boards.
  The Bend coverage check enumerated all 282,475,249 possible ten-column
  keys in the landing domain and required a trie hit on one side for every
  lookup accepted by the bitset. Removing one nonempty representative
  failed with `uncovered landing`.
- Both implementations agreed on the positive control. All 21 negative
  checks rejected their inputs with the expected diagnostics. These include
  missing decisions, an out-of-family landing, repeated roots or files,
  incomplete coverage and broken framing. A separate cross-check of the C
  generator against Rust found zero differences on 231,308 placements
  across 10,000 board and piece pairs.
- The independent kernel checked the generic stream implications, the
  board invariant and the reflection reduction. The native
  move check covered all 1,792 piece and byte pairs and recognized
  exactly 162 legal placements.
- For the [empty-board record](REFERENCE.md#isolating-the-first-bag),
  the kernel returned `ALL PROOFS CHECK` on `frozen_family_opening`.
  From `Game.init()`, the proof covers all 5,040 first-bag orders using
  2,031 positions and 4,015 moves. Each of the 502 different landings
  satisfies the full generated predicate by a kernel-checked equation.
  Native Bend and Rust also agreed on the isolated record.
- The predicate uses 177,012 distinct decision nodes. Its 2,314,655
  accepting paths encode one board per mirror pair, with 664 fixed
  points. A separate file audit parsed the emitted constructors and
  field order, expanded the paths and their reflections, and removed
  each resulting board from the frozen list exactly once. There were
  no missing or extra rows. The audit also detected a dropped accepting
  branch, an added branch, a swapped column order and an aliased digit.
  The audit is external to the kernel.

The [soundness theorem](Proofs/FamilyCertificate.bend) concludes
`Branches.InfinitePlay()` from a successful pure replay and coverage test
on seven draws and ten columns. It derives entry from the empty record.
The [fixed-policy theorem](Proofs/FamilyPolicyCertificate.bend) uses the
same premise to prove that the numerator of every coefficient in
[FirstLossSeries](Proofs/FirstLossSeries.bend) is zero for that one rule.
This proves all offsets directly, with no assumption about recurrence order.

There is a second kernel route. [FamilyReturn](Proofs/FamilyReturn.bend)
shows that after an opening, either the game admits infinite play or
some admitted board fails to win a bag back into the family.
[FamilyRepresentative](Proofs/FamilyRepresentative.bend) moves any
failure to the representative side by reflection. The kernel checked
`frozen_boundary_suffices` for the literal predicate and opening. Its
sole remaining premise rules out a failed representative. The predicate
on the **landing** still accepts both sides of a mirror pair.

The kernel also checked `frozen_policy_zero` for that literal family.
It uses the same remaining premise. If the count at any offset were
positive, [the trace proof](Proofs/FamilyPolicy.bend) would produce
a failed return from an actual finite losing word of the fixed rule.
This is a one-way implication. A failed return at an unreachable board
need not produce a loss from empty.

[FamilyShardCover](Proofs/FamilyShardCover.bend) now gives the remaining
premise from two inputs. Every stored start must win a bag into the full
landing predicate, and every representative the predicate accepts must
have a stored start in one orientation. The kernel checked this implication.
It also checked `FromShards.bend` against the frozen opening and diagram.
Its `survive` and `zero` conclusions both require `Ready` and `Covers` for
the same trie.
The concrete inputs for all 2,314,655 representatives remain open.

The [two-start example](REFERENCE.md#check-a-pair-of-starts-and-the-family-reduction)
joins the empty record with a real landing from the opening. Its record
in stream `007` uses 517 positions and 1,241 moves and finishes on 79
distinct boards. The diagram admits the mirror of that starting board.
The kernel checked both wins against the same landing predicate and
checked the reflected lookup. The example covers one later start, leaving
the other transitions from the opening outside its scope. The checker
rejected a claimed lookup of a third board absent on both sides.

In a separate audit, enumerating the opening orders and counting paths
through its shared states both gave 437 of 5,040 orders ending on that
later board. Testing every row of `representatives.txt` against the decoded
diagram gave 1,177,939 direct matches only, 1,136,052 reflected matches
only and 664 self-mirrors. No start missed both tests. These counts are
external checks. They explain why the proof needs both orientations.

The concrete closure check runs in native code. Its file reader, compiler
and execution remain part of the computational trust base. A kernel proof
could discharge either the pure stream premise or the failed-return
premise. Both bypass the original two-board opening in
[the obligation tree](OBLIGATIONS.md#obligation-tree).

The distinction matters for that opening. Appending the two boards of
`Chain.layer1()` to the input and using `PRUNE_ROOTS_OUT=1` to exclude
them from the landing set gave `decided=2 won=0 lost=2` (574 states,
20 rows, mask 127). This diagnostic only tests a direct return to this
family within one bag. It leaves other families and longer entries open.

### Evidence and reproduction

The local evidence is under `artifacts/certificate/` in the
`tetris-proofs-bend` worktree. The input is `frozen.txt`.
`run/streams/` holds the strategy, `run/roots/` the start lists and
`run/logs/` the per-file receipts, resource measurements and audits.
`run/streams.sha256` lists the 47 pairs of root and stream hashes in
chunk order. `entry-zero/` holds the current literal predicate,
opening, two conditional theorems and export audit. `entry-closed/`
preserves the earlier proof into the list of endpoints. These large artifacts
are excluded from Git. The
[replay instructions](REFERENCE.md#verifying-the-seven-piece-family)
also work with the original `sky6e-k127-family.txt`.

The [portable witness](REFERENCE.md#preserve-the-frozen-witness) in the
same directory is `tetris-atlas-7bag-v1.zip` (3,493,664,421 bytes, or
6,483,466,473 bytes unpacked). The ZIP includes the replay source at
`dadf694f595eac3952d07ce352df6d011be219d7`, all 47 streams, their root
lists, the diagram, opening, conditional proofs and original receipts.
The later shard proofs live in this checkout. The archive does not
depend on paths in the original worktree. Its companion `.zip.sha256`
supports a quick check before extraction.
The separate directories `shards-667847af/` and `verification-667847af/`
hold the generated shard example and the new verification logs.

A fresh extraction passed all 1,884 file checks, the framing and diagram
audits, the 21 rejection controls and both full replays. Native Bend
confirmed global coverage. All 47 chunk receipts agreed across engines,
and both complete logs matched the archived copies byte for byte.
The kernel checked the extracted implications, opening and conditional
first-loss proof. Regenerating the six opening outputs reproduced each
file byte for byte.

The proof checkout passed `make test frontier` with 515 routine entries,
11 heavy entries, four archive tests, all three negative controls and the
two expected holes on the original route. Workspace formatting, strict
Clippy, tests including doctests, and documentation checks passed.
The existing codec constant-evaluation warnings remain.

| Input or manifest | SHA-256 |
| --- | --- |
| `tetris-atlas-7bag-v1.zip` | `667847af2903718c9a36ccb8a54f323965b0c1cfc9c98654d38162d82caabeb9` |
| `frozen.txt` | `c2b7e0569bb72d520e01be95c4cd07aedf995ba751f7dfe50412e9c8a10a3aad` |
| `run/representatives.txt` | `4a825ef13aa334dd1f47c4ef868589430592a6deea28b277ee396b3d32676905` |
| `run/streams.sha256` | `67670fc92d1952c8f15445f74f732d18e6c930b6399ea68d0e66c174ed94c9b3` |
| `entry-closed/empty.bin` | `8a84d1ff3c96e551ba8c3dfefc1f33cb1b648f9e91de19cd3d0f1fca4842ca0e` |
| `entry-closed/ends.txt` | `b734033fb57521cde7b33f5f912a09cf573607c3cbf3f88a80d388f41001bc49` |
| `entry-closed/Opening.bend` | `a50ab46db80bb31bf2a3ce6e9954eb280d8db33bab9f61250e5bc525e6ef829a` |
| `entry-zero/Boundary.bend` | `cbe95d82a578753179bbc416816347682b12c7382a69a8fbdcbf787bee476b67` |
| `entry-zero/Opening.bend` | `c144c2b882524e0cf23587f1ab76764d740710d992f4302275c8eb5422d712dd` |
| `entry-zero/Closure.bend` | `4c117cc3cb2440db7333bab208a4d6948950b251ded7d50f013b2efdbb034bba` |

| Check | CPU seconds | Wall seconds | Peak RSS in bytes |
| --- | ---: | ---: | ---: |
| C generation, sums across chunks and largest peak | 14,320.10 | 7,885.13 | 196,509,696 |
| Rust chunk replay, sums and largest peak | 473.68 | 514.50 | 38,993,920 |
| Full canonical Rust replay with reflections | 553.12 | 965.28 | 73,531,392 |
| First Bend replay, including waits for the producer | 1,732.10 | 6,358.52 | 136,921,088 |
| Combined Bend replay and global coverage | 2,595.78 | 14,976.32 | 565,133,312 |
| Independent ten-column check | 2.59 | 4.70 | 473,956,352 |
| Separate Bend landing-domain scan | 101.25 | 105.66 | 591,183,872 |
| Kernel implications and native move catalog | 580.26 | 720.56 | 1,261,584,384 |
| Kernel proof of the first bag into the endpoint list | 173.01 | 209.17 | 1,129,463,808 |
| Export of the full predicate, opening and implications | 9.02 | 12.82 | 403,554,304 |
| Independent expansion of the exported paths | 7.00 | 10.26 | 603,832,320 |
| Kernel proof of entry and the conditional representative reduction | 523.54 | 646.73 | 4,159,029,248 |
| Same check including the conditional fixed-policy zero counts | 530.93 | 665.35 | 4,365,942,784 |
| Extracted Rust replay with reflections | 575.97 | 879.95 | 73,285,632 |
| Extracted native Bend replay and global coverage | 1,976.98 | 5,763.19 | 587,726,848 |
| Extracted kernel proof of entry and both conditional implications | 535.99 | 861.17 | 4,045,045,760 |
| Kernel proof of reflected lookup and the coverage reduction | 520.90 | 649.07 | 790,986,752 |
| Kernel proof joining two records and checking both lookups | 779.03 | 1,126.11 | 4,641,456,128 |
| Kernel assembly for the frozen family, conditional on winning starts and coverage | 722.16 | 1,053.07 | 4,139,597,824 |

Runs overlapped. Wall times include contention and must not be added
together for an end-to-end time.

## Earlier results and check budgets

The per-entry Bend check budget is 20 CPU seconds and 60 wall seconds.
The existing rolling-to-canonical roof proof reached the former 10-second
CPU limit and passed with the new budget in 10.65 CPU seconds.

The CPU-only composed roof-leaf check reached its 135 CPU second
ceiling. It passed after the ceiling was doubled to 270 seconds,
using 139.4 CPU seconds, 154.95 wall seconds, and 2.73 GB peak RSS.
Routine and other extended check budgets are unchanged.

The [value laws](Proofs/ValueLaws.bend) give a threshold formulation of online
safety. They check the minimum over legal next draws, the maximum over one
placement after the current draw, threshold closure and finite-prefix safety
for a certified Atlas or exact turn support without stored placements, an
arithmetic form for binary indicators, and the
natural-rank bound on target-free transitions. Finding a compact score with
closure and entry from the actual empty board remains open.

The independent Bend kernel accepted the equivalence between all-zero first-loss
counts and universal finite-prefix safety of the actual online runner. A positive
count constructively yields a word on which that runner fails. From every
standard seven-bit mask the denominator counts exactly the input words accepted
by `Game.draw` at every horizon. Equal column heights give the same observed
successor on a fitting move that clears neither board. On a clear, even a
shared full-row mask can expose different heights. For one deleted row strictly
below a column's top, its height always drops by one.
[Safety proof](Proofs/FirstLossSafety.bend) · [Numerator](Proofs/FirstLossWords.bend) ·
[Prefix proof](Proofs/FirstLossPrefixes.bend) · [Skyline proof](Proofs/FirstLossSkyline.bend) ·
[Clear witnesses](Examples/FirstLossSkyline.bend) · [Column clear proof](Proofs/FirstLossClearHeight.bend)

For every successful game history from empty, the deposits into any two
columns differ by at most 20. Bend's kernel checks this against `Game.play`,
including the clear counter and bag draws. Each move's ten deposits depend
only on its piece, rotation and column. Repeating a block with a one-cell
or larger gap between two columns is impossible beyond 20 repetitions.
A standard bag deposits 28 cells across ten columns, so any fixed bag
placement profile has such a gap. The companion arithmetic proof supplies
the divisibility argument. A policy that ignores the board and chooses
solely from bag mask and piece repeats its placements on a repeated bag
order. It must fail by draw 147 from empty. The two formal proofs share the
column ledger mathematically and use independent kernels.
[Column history](Proofs/FirstLossLoadHistory.bend) · [Drift bound](Proofs/FirstLossDrift.bend) ·
[Bag arithmetic](Algebra/FirstLossDrift.lean)

A finite return bank can now execute any fixed online move policy. The
independent Bend kernel checks equality of the two runners for every finite
piece word and every raw game state. Zero first-loss counts from the empty
board therefore give the bank and entry required by the root theorem.
The construction uses a symbolic enumeration of raw boards and masks.
It establishes existence without claiming a practical table size.
[Policy compiler](Proofs/FirstLossBank.bend) · [Board universe](Proofs/BoardUniverse.bend)

Lean checks a bijection between mixed-radix prefixes and legal bag words,
their exact cylinder probabilities, and the derivative formula for the
first-loss series on the open unit ball. A positive discount gives zero
exactly when every stream stays live at every finite time, for an initially
live prefix predicate. Signed rational features closed under averaging give
an upper bound on recurrence order. Conversely, a common local recurrence
of order `d` gives `d` features by taking the first `d` coefficients at each
state. A first loss on draw `L` forces dimension at least `L` on any such
domain containing that state. Exact coefficient minors also give lower bounds. Backward loss layers give a second certified cutoff. If two
consecutive layers coincide throughout a finite domain, all later layers
coincide. On `N` complete states the first `N` coefficients suffice. A
concrete certificate for an online policy
from the empty board remains open.
[Measure and Taylor proofs](Algebra/FirstLossMeasure.lean) · [Feature proofs](Algebra/FirstLossClasses.lean)

A failed recurrence identity at offset `i` now implies a successful
`i`-draw path to a state where the local identity fails at offset zero.
The proof uses the signed residual of the same proposed weights. This also
justifies checking local identities only on successful descendants.
[Residual and path proof](Algebra/FirstLossClasses.lean)

A width-`d` signed piece-level realization also computes loss in every
seven-draw block with width `d`. Its block transition is the seventh power of
the piece transition, and its output sums the seven possible first-loss
offsets. The new recurrence can have different coefficients.
[Block formula and recurrence](Algebra/FirstLossClasses.lean)

The opening T turn is its own reflected observation. Its horizontal
orientations have width three on the ten-column board, so reflection
fixes no fitting column. Its two vertical orientations exchange under
reflection. The independent Bend kernel therefore rules out strict move
equivariance for any deterministic policy surviving this first draw.
Mirrored outcome classes can still share a value while the policy chooses
one member of a tied pair.
[Opening reflection obstruction](Proofs/FirstLossMirror.bend)

The independent Bend kernel checks the signed rational recurrence all the
way to the root. It suffices to establish a one-sided bound at offset
`d` on each successful descendant of the empty board. Each older coefficient
is multiplied by its exact legal suffix count, giving every term the same
denominator even across multiple refills. The coefficient of the newest
term must be positive. An exact signed identity satisfies the bound.
If the first `d` counts are zero, the bound forces the next count to
zero. Every failed game with an initial zero window supplies a replayable
successful prefix to a state that violates this local implication.
[Finite-window obstruction](Proofs/FirstLossCutoff.bend) · [Rational upper-bound theorem](Proofs/FirstLossRational.bend)

Policy selection also admits a finite scalar test. In a finite game of
`N` live states, minimize the loss probability over placements after each
visible draw. Lean proves that zero optimal risk through `N` draws is
equivalent to existence of one stationary visible-turn policy that survives
forever from that state. One selector works for every zero-risk state at
once. The exact risk increases monotonically with horizon and stays in
`[0,1]`. This generic game theorem assumes a full-support law on legal draws
and at least one listed action per turn. No smaller concrete Tetris cutoff
or evaluation of the optimal risk at the empty board follows from it.
[Finite adversarial game](Algebra/FirstLossGame.lean)

For a fixed policy and any width, the reachable zero-extension test is
both necessary and sufficient. A successful prefix transports universal
safety to its endpoint. Conversely, an initial zero window and local
extension certify that same policy on every finite word. The test still
requires a proof on all successful descendants. Reflection preserves
every coefficient when both the policy and board are reflected, even
when the policy itself has asymmetric tie-breaking.
[Reachable cutoff](Proofs/FirstLossReachable.bend) · [Reflection](Proofs/FirstLossConjugate.bend)

The independent Bend kernel checks how to join two finite online
guarantees. A handoff through `d` draws and a further `k`-draw guarantee
at every admitted endpoint gives `d+k` draws. From any such horizon one
stationary rule realizes the whole corresponding first-loss zero window.
It chooses the first placement that guarantees the longest achievable
continuation, up to a fixed cap. Each decision uses only the visible
turn. This is an existence and correctness construction.
[Handoff](Proofs/FirstLossHandoff.bend) · [Policy extraction](Proofs/FirstLossHorizonPolicy.bend) · [Reachable viability gap](Proofs/FirstLossViability.bend)

Lean also proves that when all successful placements advance the bag to
the same next phase, the minimum loss probability is an integer divided
by the exact number of legal prefixes. An upper bound strictly below the
mass of one word therefore certifies zero loss through that horizon.
Separately, a nonnegative potential that bounds immediate loss plus
expected successor potential bounds total loss at every horizon. If its
initial value is zero, every Taylor coefficient at the start vanishes.
[Optimal loss counts](Algebra/FirstLossGame.lean) · [Potential certificate](Algebra/FirstLossClasses.lean)

A legal fixed placement rule survives the first 35 draws of every standard
seven-bag stream from empty. It assigns O/T, S/Z and L/J to disjoint
three-column strips and drops I vertically in the remaining column. Every
complete bag raises the maximum in every strip by exactly four rows.
Column 2 can receive a cell only on odd rows, while column 7 receives
cells only on even rows. The parities exclude every line clear. After
five bags each possible next piece has a support at height 20 in its
own strip, so **every legal stream first loses on draw 36**. The Lean
proof uses symbolic hard drops from the standard adversarial runner.
The Bend kernel checks the local strip height and clear bounds.
[Exact first-loss proof](Algebra/FirstLossStripParity.lean) · [Strip merge](Proofs/FirstLossStrip.bend) · [Clear bound](Proofs/FirstLossClearProfile.bend)

Both the uniformly weighted finite-bag count and the infinite-stream
Taylor series put unit mass on draw 36. The minimum homogeneous
recurrence order from the first offset is exactly 36 by piece and
six by bag. For general nonnegative finite-support sequences, the
piece order is the last positive draw, and grouping by bags rounds
that order up after division by seven. Run
`make -C proofs-bend verify-first-loss-strips` with the sibling Lean
proof project available. [Distribution and recurrence](Algebra/FirstLossStrips.lean)

A five-bag schedule eliminates the cumulative column imbalance. At each
five-bag boundary every column has received exactly 14 cells per cycle,
in every draw order. Its phase is recoverable from the visible board and bag.
On the repeated deal O I S Z T L J, the fixed schedule first tops out on
draw 32. The first-loss numerator for that draw is therefore positive. One
finite witness suffices by `first_loss_word_nonzero`. Even choosing between
both horizontal T orientations at every T reveal fails by draw 34 on this
same deal. These are independently kernel-checked Bend results about that
menu. [Schedule and witnesses](Examples/FirstLossProfile.bend) ·
[Menu exclusion](Proofs/FirstLossMenu.bend) · [First-loss numerator](Proofs/FirstLossSafety.bend)

The boundary theorem permits other placements. If the ten occupied-column
counts differ by at most one at every bag boundary, their within-bag spread
is at most 3, 4, 4, 4, 3 in the five successive phases. After bag `b`, a ten-bit mask
identifies the columns receiving one cell above the mean rounded down. Its population repeats
0, 8, 6, 4, 2. The exact per-bag quota equation characterizes the next
balanced boundary. An independent additive proof shows that closing one bag
with balanced counts in every legal order is equivalent to assigning one
valid footprint to each remaining piece. A player can revise the assignment
after each reveal. Every one of the 45 possible column pairs can receive
two cells while each of the other eight columns receives three. Giving
the two smaller deposits to two currently most-filled columns reestablishes
balance from *every* balanced full-bag board. A stationary solver can therefore
keep every bag boundary balanced on the total standard-game trace. Its
placement choices may still top out in the actual game. With an additional
board guard such as non-loss, testing quota feasibility at every intermediate
node preserves exactly the winning
positions for that guarded bag objective. The guard still needs a geometric proof. [Boundary ledger](Algebra/FirstLossProfile.lean) ·
[Online quota equivalence](Algebra/FirstLossQuota.lean)

For standard-game survival, the same boundary balance plus total holes
and the worst single column's holes at most 16 at every draw is sufficient.
The local height bound uses the absence of full rows after clearing. The
scheduled opening S I Z forces nine total holes with a worst-column count
of three under every footprint-preserving policy. Its combined burden of
12 still fits the 16-hole budget. Constructing a single online policy that
maintains both boundary balance and the combined budget remains open. Run
`make -C proofs-bend verify-first-loss-profile` to check the Lean and Bend
results. [Height and opening proofs](Algebra/FirstLossProfile.lean)

One piece-only opening meets both requirements through the entire first bag.
It separates L/J, Z/T and I/O/S into lanes of widths 3, 3 and 4. A skyline
that omits clears bounds the true column heights after adding back the common
clear count. Lane-local proofs give at most 12 holes total, 3 in one column
and height 6 after every prefix of every deal. At refill columns 1 and 3
(zero-based) have received two cells each and all others three. Eight upper
skylines cover the refill and can bound subsequent hard drops. They carry
heights and cell counts. Exact row occupancy still determines future clears.
At draw eight, a selector inspects at most five plans using only the actual
board and current piece. It prefers a plan meeting the guard for every
one of the six possible next reveals, falling back to the current-draw
guard when necessary. Its afterboard has height at most 10 and joint
burden at most 16 on all first deals. A single stationary policy realizes
the opening and this handoff using the bag size and board population
modulo ten. Retaining the chosen plan for the rest of bag two guarantees
height at most 13 on every prefix and restores balance at the second refill.
Before bag three starts, its layout can be selected from the remembered
bag-two plan. Every third-bag prefix then has height at most 19, and after
the third bag all columns have received eight or nine cells since the
opening. This covers every ordered triple of legal deals. Reusing any of
the same five plans for bag four leaves a spread of at least two on every
order. New piece placements for bags four and five preserve the earlier quotas.
Bag four finishes with 11 or 12 deliveries per column, and bag five
finishes with exactly 14 in each. This five-bag ledger can repeat from
any board. Repeating O,I,S,Z,T,L,J gives a checked first loss on the T at
draw 33. Every earlier post-clear board on that stream is live. From the
draw-32 board, every legal T,L,J completion with exactly equal final
column counts forces the losing T placement. Alternative placements for
T, L and J survive both remaining orders once equality is relaxed.
[Exact obstruction and safe continuation](Algebra/FirstLossOpeningConflict.lean) ·
[Five-bag opening ledger](Algebra/FirstLossOpeningCycle.lean)

After the deal O I S Z T L J and the next O, simply taking the first
passing plan admits burden 18 on I.
Another plan keeps every possible ninth draw within budget at that state.
Extending the joint hole budget through draws 9–14 for every deal and
renewing the rule at later refills remain open.
[Opening and three-bag proofs](Algebra/FirstLossBurial.lean)

The Taylor coefficients now refer directly to a fixed valid solver in the
standard Lean game. At each reveal a digit selects exactly one of the
pieces still in the bag. The inverse encoder recovers the same digits, and
the first n digits determine the settled board after n draws. A zero
coefficient at draw n therefore excludes precisely all first failures at
that draw. Zero at one positive discount is equivalent to universal
survival from empty. At k refills the legal-prefix denominator is
5,040 to the power k. An independently proved order-d recurrence needs
only a strict upper bound below one prefix's probability on each of the
first d coefficients. A concrete indefinitely surviving solver or a
verified recurrence with these bounds remains open.

The seven-draw totals are integer multiples of the probability of one
complete prefix. For a recurrence of order d on those totals, a single
rigorous bound `G(z) < z^(7*d) / 5040^d` at `0 < z ≤ 1` suffices. The
strip policy illustrates the role of the recurrence. Its discounted risk
is exactly `z^36`. At discount one it loses with probability one.

Once an order bound D is independently proved, an order-d recurrence
can be certified or rejected by D exact linear equations using only
the first D+d coefficients. The weights of the original bound may be
unknown. The smallest width whose equations have a solution is the true
minimum. For the strip solver, six equations suffice at any proposed bag
recurrence width.
A width-d recurrence gives a literal polynomial fraction for the whole
bag sequence. Put the first bag at power zero, reverse the recurrence
weights in the denominator Q, and set Q(0) = 1. Then Q times the series
is a polynomial P of degree below d. For a valid online solver with that
certified recurrence, P is zero exactly when every legal stream survives.
In a reduced fraction (P and Q coprime), order d is possible exactly
when the degree of Q is at most d and the degree of P is strictly below
d. A polynomial first-loss series may need a large order even with Q = 1.
[Polynomial certificate](Algebra/FirstLossRationalSeries.lean) ·
[Finite recurrence identification](Algebra/FirstLossRecurrenceWindow.lean) ·
[Strip-policy bounds and geometric renewal](Algebra/FirstLossPolicyExamples.lean)
[Policy and Taylor coefficient correspondence](Algebra/FirstLossPolicySeries.lean)

For every valid stationary solver in the standard Lean game, the bag-loss
series has a rational recurrence. Its order is at most the number D of
live refill boards reachable from empty under that solver. All seven
within-bag positions obey the same recurrence. Interleaving them gives
a recurrence of order at most 7D for the original piece series, with
nonzero weights possible only at multiples of seven. The coefficients retain
their original uniform legal-prefix probabilities. Two reachable refill
boards have identical future bag-loss probabilities if and only if their
first D such probabilities agree. The number of distinct profiles is itself
an order bound. For any family of valid stationary policies and any fixed
discount in (0, 1], the infimum of the discounted first-loss objective is
zero exactly when some policy in the family survives every legal sequence.
This follows from a positive, policy-independent lower bound on a loss.
For a common reachable-board budget D, the probability of losing in the
first D bags has denominator 5040^D. This finite objective attains a
minimum in every nonempty family. Any exact minimizer wins if the family
contains a winning policy.

A separate shortest-loss argument gives the same survival horizon directly.
Deleting the bags between two equal refill boards on a losing trace gives
another legal stream that loses earlier. Thus the first 7D piece coefficients
vanish exactly when the policy survives every legal input. A universal upper
bound is D ≤ 1023²⁰, since each settled row omits at least one cell.
A small bound and an initial zero window for a winning policy remain open.
[Shortest loss](Algebra/FirstLossBoundaryCutoff.lean) ·
[Exact prefix transfer](Algebra/FirstLossTransfer.lean) ·
[Actual bag recurrence](Algebra/FirstLossBoundaryOrder.lean) ·
[Polynomial and infimum certificates](Algebra/FirstLossBoundaryCertificate.lean)

Splitting the actual first-loss series at the first live return to empty
gives an exact renewal equation. A concrete solver wins precisely when
its first-excursion loss coefficients vanish. Only multiples of five bags
contribute to the first-return series. [First-return proof](Algebra/FirstLossExcursion.lean)

Bounding only one refill phase now suffices. For a policy with C reachable
boards at bag indices congruent to r modulo five, r+5C bags give a complete
survival test. The best phase never increases the all-board cutoff. The
bag series has a denominator supported only at multiples of five and a
numerator of degree below r+5C. [Phase cutoff](Algebra/FirstLossPhaseCutoff.lean)

At a prescribed refill, surviving and arriving empty has probability at
most 5/7 for every valid standard policy. Either skew piece can be saved
for last, and neither can perfect-clear the board. If the sole allowed
live target at bag five is empty, survival after n five-bag blocks is at
most (5/7)^n. Thus a winning home phase must include a nonempty board.
[Exact repeat law](Algebra/FirstLossSingleRefill.lean) ·
[Skew-last lower bound on loss](Algebra/FirstLossEmptyTarget.lean)

Exact reversal of a hard drop uses at most 336 height-and-row-mask
candidates for one standard placement and target board. Alternating the
placement unions and draw intersections recovers the online bag game.
Pruning a finite pool yields its largest refill-closed family. Applied to the
full grid, its membership test for empty is equivalent to existence of a
zero-first-loss policy. A ten-cell shelf now passes every individual last-piece
test and both orders of a final S/Z pair from a common two-cell board.
With one partial row beneath that board, all six orders of a final I/S/Z
trio reach the shelf. Two more partial rows handle O as well, giving 24
verified orders from one 24-cell board. The actual bag clock and cell
count force any entry from a new game to occur at depth 31 modulo 35.
Entry and the universal verdict remain open.
[Refill proofs and rebuild command](REFERENCE.md#reversing-a-refill-target)

Every aligned five-bag block with balanced endpoints adds at least one
gap to the skyline that omits clears. All ten columns receive 14 cells.
If every deposit filled its column exactly, the strip between the initial
and final skylines would have 70 black cells on a checkerboard. Its five
T pieces force odd parity. This proves linear growth of the envelope gaps
even for one legal stream.

A line clear can remove buried holes by exposing empty space at the top
of a column. If no clear removes a hole, each five-bag obstruction adds
at least one *physical* hole. Starting at a five-bag boundary, an endpoint
cap of H holes therefore forces a hole-removing clear within H+1 balanced
blocks. A live settled board has at most 189 holes, yielding a bound of
190 blocks (6,650 draws) when the five-bag endpoints are balanced. Only the
final board needs the height or hole bound.

Restarting the envelope on the actual board at every refill gives a
sufficient certificate. At the end of each seven-piece bag, check column
balance on the actual board and check that the sum of the envelope gaps
plus the largest column gap is at most 16. Monotonicity protects all
earlier draws of the bag. Finding a single online policy that renews both
conditions from empty is open.
[Checkerboard, hole removal, and renewal proofs](Algebra/FirstLossEnvelopeDrift.lean)

For a fixed placement per piece during one bag, each column's worst
clear-free height is an exact recurrence on the subset of pieces used.
A seven-piece bag has 128 subsets and 448 choices of a last piece over
all subsets. Every maximum is attained by a legal order. This compresses
the proof of a column bound without storing 5,040 permutation leaves.
The opening shows the cost of combining these maxima. Every draw order
has joint gap burden at most 15, while summing the separate column maxima
and adding the worst column gives at least 20. Preserving attainable
joint skylines resolves this discrepancy. Each subset extends its
predecessors by one drop and discards dominated candidates. Every retained
vector is attainable, every legal ordering is dominated by a retained
vector, and this recurrence preserves the exact joint-gap test. The first
refill has exactly eight maximal skylines. Any collection of attainable
skylines covering all opening orders by dominance needs all eight.
A refill's column-balance check uses only its starting counts and the
seven placement footprints. The remaining obligation is to choose plans
that satisfy the joint hole guard at every reachable refill.
[Column recurrence](Algebra/FirstLossBagRoof.lean) ·
[Joint guard](Algebra/FirstLossBagFrontier.lean) · [Minimal opening cover](Algebra/FirstLossOpeningFrontier.lean)

A cut through any set of columns also limits how long the lane assignments
can last. With a fixed group assigned exclusively to any proper subset of
columns, a legal solver must already violate the one-cell balance bound at
the sixth refill and must lose by bag 106, on every legal order. For the
four-column I/O/S lane the corresponding limits are three balanced bags
and 60 live bags. The bounds follow from aggregate deliveries and allow
adaptive placements within either side. Renewal therefore requires changing
the allocation across each permanent cut or allowing pieces to cross it.
Even if pieces switch lanes freely between bags, when the endpoints of an
aligned five-bag block are balanced, every cut with an odd number of
columns on one side must be straddled by at least one placement. Each column receives 14
cells in that block, and whole tetrominoes contribute multiples of four.
[Column-cut proof](Algebra/FirstLossLaneDrift.lean) · [Odd-cut theorem](Algebra/FirstLossProfile.lean)

Run `make -C proofs-bend verify-first-loss-burial` for the opening and cut
bounds, `make -C proofs-bend verify-first-loss-profile` for odd cuts, and
`make -C proofs-bend verify-first-loss-envelope` for drift and renewal.

A scalar score also gives a local policy certificate. At each reveal take
the cheapest move, charging one for failure. A nonnegative score that bounds
the mean of those costs makes its zero set closed under one online policy.
Conversely any stationary winning policy defines such a zero/one score.
A positive error allowance works if every score above the chosen safe
threshold is separated by a gap and the verified sum of the best costs over
all legal reveals lies strictly below that gap threshold at every low-score
state. The size of the bag scales the corresponding mean bound. The direct
standard-game specialization uses the actual finite legal placements,
post-clear loss test and bag transition. It proves equivalence to
`TetrisSolvableValid` when all scalar functions are allowed. Constructing a
compact score and discharging its local inequality remain open.
[Scalar game theorem](Algebra/FirstLossGame.lean) · [Standard-game certificate](Algebra/FirstLossScore.lean)

The bag, total holes and occupied-cell count modulo ten cannot by themselves
supply this certificate over all live boards. A full-bag board with five
alternating solid 20-cell columns has the same three features as the empty
board. An O touches a ceiling-height column in every legal placement, while
a different empty column prevents a clear. Every O reply tops out. The
restricted-domain theorem allows this board to be excluded when the local
score proof counts every transition leaving the candidate domain as failure.
If the score assigns the comb and the initial state the same value, every
certified domain containing the initial state must exclude the comb.
[Geometric obstruction and domain restriction](Algebra/FirstLossScore.lean)

The [first-loss series](Proofs/FirstLossSeries.bend) connects two exact
statements for the same fixed policy. Every first-loss numerator vanishes
if and only if every legal finite input survives. The Bend frontend also
checks that a single rational linear relation among the first `d + 1` piece
coefficients on a domain closed under successful play propagates to every
later turn. Equalizing horizons multiplies both parts of each coefficient by
the same legal suffix count, even across refills. If the domain contains the
empty board, a nonzero newest coefficient in the relation and `d` initial
zeros imply survival on every legal prefix. A concrete policy, its relation,
and the initial zeros remain open. A fixed wall-drop policy distinguishes
two equal-population boards even at the next bag boundary. The independent
kernel accepted the window induction, the arbitrary-refill denominator
product, and an independent algebraic proof that a linear operator
propagates a polynomial identity. Runtime-dependent template arguments
still block the kernel verdict on that original propagation proof.
The reachable-state inequality proof above supplies a separately checked
route to the same root.

BendTT accepted the renewal equation from the actual new game at each
individual draw. The count of words first losing on that draw equals the
count losing before any live empty refill, plus the number first returning
at each earlier draw times the corresponding count from a fresh game.
Consequently the earliest loss and its exact multiplicity can be read from
the before-return counts. A positive return count supplies a physical play
history. BendTT also accepted the finite reconstruction of the full
loss list using only the excursion and return coefficients as inputs.
[Reconstruction](Proofs/FirstReturnReconstruction.bend) ·
[Draw-level renewal](Proofs/FirstReturnEmpty.bend) ·
[Prefix witnesses](Proofs/FirstReturnHistory.bend)

For the stored two-trace table, BendTT accepted every five-bag frontier
and the exact formula `F[35*k+1] = 5 * 2^k` for every nonnegative k, with draw numbers
starting at one. It is a concrete losing policy with a short recurrence.
[Five-bag scalar recurrence](Examples/FirstReturnFiveBags.bend)

The pre-return zero extension condition has a fixed-coefficient version
in Bend. For width d the single multiplier `7^(d+1)` works at every
state, because it bounds the number of legal words of length d+1. A
policy-specific proof of the inequality and its initial zero window is
still required. The repeated second-bag strategy fails this test at width
seven from either opening endpoint, for every choice of nonnegative weights.
[Uniform excursion bound](Proofs/FirstLossExcursionBound.bend) ·
[Repeated-table obstruction](Examples/SecondBagGap.bend)

BendTT also checked that a successful hard drop of S or Z cannot empty
a live normalized board, for any rotation or column. On a legal stream
ending every bag in S, a surviving policy must therefore visit nonempty
boards at all positive refill boundaries.
[Last-piece obstruction](Proofs/FirstReturnLastPiece.bend)

A fixed online policy now has an exact two-target loss decomposition
for every cutoff. Counts for first visits to each target and the live
prefixes still outside both suffice to recover each later loss count.
The stored five-bag policy supplies a concrete schedule with first hits
on a nonempty refill on draw 7 and on empty on draw 35. This policy loses
on five of the seven opening pieces. A pair covering all adversarial
continuations of a surviving policy remains open.
[Two-target identity](Proofs/FirstReturnPair.bend) ·
[Five-bag schedule](Examples/FirstReturnPair.bend)

BendTT accepted an exact split of each draw's first-loss count before
and after a positive-time visit to any chosen set of states. The same
online policy gives infinite play if the opening and every target state
are safe until the next visit. A positive entry and a single closed-table
check on a finite refill family also suffice. For an empty-board refill,
safety on just the initial excursion is equivalent to full prefix safety, with both fresh-bag
mask representations handled. Equivalently, every before-return
first-loss count for the new game must vanish. A finite zero window and a
one-step extension proof on the states reachable before that return suffice.
Every safe policy satisfies this extension test for every width. Finding a
policy with any of these certificates remains open. The existing second-bag table loses on the
same 17-draw continuation from both opening boards when played past its
certified seven-draw interval. The loss precedes any empty-board refill.
With the five-lane opening, that word first loses on
draw 24 for each of the 5,040 opening orders. This also rules out a
seven-draw extension certificate for the repeated table from either board.
[Count split](Proofs/FirstLossExcursionMass.bend) ·
[Empty-refill coefficients](Proofs/FirstLossExcursionZeros.bend) ·
[Finite window](Proofs/FirstLossExcursionCutoff.bend) · [Closure](Proofs/FirstLossRenewal.bend) ·
[Losing continuation](Examples/SecondBagLoss.bend)

The [one-piece class proof](Proofs/FirstLossClasses.bend) computes every
first-loss fraction from a class's one-piece loss fraction and its fractions
of legal draws reaching each live class. A positive common denominator
permits merging different bag phases when those fractions agree. The
[Lean companion](Algebra/FirstLossClasses.lean) independently derives this
aggregation, the order bound `d <= r` for `r` classes and the resulting
first-`r` zero test. Bend's frontend
checks the game-specific proof body. The backend and a concrete template
specialization hit runtime-dependent template arguments. The
[reachable wall-drop witness](Examples/FirstLossClasses.bend) rules out
bag mask and maximum height as the entire class key for this policy. Two
ten-piece paths end at mask 30 and height 19 with next-piece loss
probabilities of 1/4 and 3/4.
A compact quotient for a candidate surviving policy remains open.

The [bag-loss decomposition](Proofs/BagLossSeries.bend) now bridges the
piece and bag counts, including arbitrary endpoint weights and all later
bags. Iterating the whole-bag operator preserves those exact counts.
Zero bag counts and universal finite-prefix safety from the actual
new game imply each other for the same policy. The [fresh-bag conservation
law](Proofs/BagLossMass.bend) accounts for all 5,040 orders independently
of the board or policy. These are Bend frontend results. The independent
kernel accepted the isolated block-window induction and common-denominator
proof. It still rejects runtime-dependent template arguments in the complete
series. The strip policy has a finite bag recurrence and eventually loses.
A bag recurrence with a sufficient initial zero window for a surviving
policy remains open.

### Frontier gate and director setup

On 2026-12-10 the open theorem moved under a mechanical gate. The
[obligation tree](OBLIGATIONS.md#obligation-tree) listed four open leaves at that point,
all in [Proofs/InfinitePlay.bend](Proofs/InfinitePlay.bend). `make
frontier-only` passed on commit 19d87dc7 plus the gate files: the digests
match `frontier.lock`, no other Bend file has a hole, nothing imports the
frontier file, and the checker reports exactly four holes and no other
error. That check used 294 CPU seconds of its 330-second heavy budget,
almost all of it re-checking the imported first-bag opening. The full
`make check` passed all 366 entries on the same tree in about eleven
minutes of wall time with four jobs. The six-row renewal experiment is
retired as a rule for new work; its results below are history. The next
section records the first hole move.

### Infinite play reduced to a closed board family

[Proofs/BoundaryFamily.bend](Proofs/BoundaryFamily.bend) proves
`boundary_family_plays_forever`: a list of exhausted-bag boards in which
every member wins one whole bag back into the list for every order, plus
the same from `G.init()`, gives `Branches.InfinitePlay()`. The reply at
each reveal is the first candidate move whose subgame wins, so no strategy
tree is stored. The candidate generator and the board test are parameters.
`boundary_bank_plays_forever` is the instance with every rotation and
column as candidates and exact list membership as the test. No statement
has a height or hole cap.

The frontier file now applies this law with the proven board set as the
test. Its holes went from four to three: the family, the closed check and
the entry check. `make frontier-only` reports exactly three holes and the
check takes about one CPU second. Nothing about the existence of a family
is proven; that is the content of the three holes.

The worker measured the ordinary checker on `F.wins` with an accept-all
test: 64 plays in 1.43 CPU seconds, 325 in 5.24, and the full depth-seven
tree from `G.init()`, 13,699 plays, in 207 CPU seconds and 222 MB. That is
about 15 ms per `G.play`. A family member therefore costs at least three
and a half CPU minutes to check by reduction, before any failed
candidates. I reran the entry checks, not these timings.

### First search for a closed boundary family

[Tetris/FamilySearch.bend](Tetris/FamilySearch.bend) and
[Tetris/FamilyWalk.bend](Tetris/FamilyWalk.bend) search natively for a
family that satisfies leaves F1 to F3. A walk starts at the empty board,
solves each board's next bag for every order with a beam of ranked
placements, and adds the resulting boards. A prune then removes boards
that cannot win into the surviving set and repeats.
[Tetris/FamilyReplay.bend](Tetris/FamilyReplay.bend) is a separate
checker that shares only the game with the producer. Acceptance height
and hole limits, the mid-bag height limit, the beam and the memo budget
are search knobs. A miss under any of them is UNKNOWN.

No closed family was found on 2026-12-10, and nothing was refuted. Each
walk stopped at a thirty-minute slice with most discovered boards still
pending, so each prune ran on the solved boards alone and emptied. These
are the worker's numbers from its own logs; I checked the five entries on
the integration tree and read the first two run logs, and did not rerun
the searches.

| Acceptance | Roots tried | Solved | Unsolved | Pending | Prune of solved |
| --- | --- | --- | --- | --- | --- |
| height ≤ 4, holes ≤ 1 | 10,012 | 7,718 | 2,294 | 575,105 | 7,718 → 1 → 0 |
| height ≤ 5, holes ≤ 1 | 10,357 | 8,884 | 1,473 | 939,163 | 8,884 → 3 → 0 |
| height ≤ 6, holes ≤ 2 | 10,390 | 9,854 | 536 | 1,543,768 | 9,854 → 2 → 0 |

All three used a beam of four and three threads, at about 1.6 million
plays and 5.7 roots per second and under 400 MB. At height four, new
boards per solved root fell from about 250 to about 21, and about 60% of
solved roots landed only on boards already known. Unsolved boards there
stayed unsolved at beams of six and eight. Pruning an unclosed walk says
nothing about whether a family exists; the walk has to close, or the
prune has to start from every known board, before its result means
anything. Checkpoints are under `artifacts/w2/` in the worker-2 worktree.

#### Walks do not close; partial walks do not prune

A further half-hour slice of the height ≤ 4, holes ≤ 1 walk on eight
threads, taking pending boards in shuffled order, processed about 5,200
roots. 55% were unsolved, against 23% in the first ten thousand, and the
pending count rose from 575,105 to about 883,000, roughly 59 new boards
per root. Eight threads ran at about 2.8 roots per second, slower than
three had. I stopped the slice; the earlier checkpoint is unchanged. The
set reachable under "accept any low board" is in effect the whole space of
low boards, so closing a walk by exhaustion is ruled out at this speed.

The prune can now start from every board of a checkpoint and has a
sampling mode. The worker sampled 3,000 boards from each of two
checkpoints for a win into the whole known set at beam four. 338 survived
at height ≤ 4 (11.3%) and 238 at height ≤ 6, holes ≤ 2 (7.9%). Every
sampled solved board survived and about 10% of pending boards did. A
surviving board uses about 600 distinct leaf boards. A partial walk is a
poor seed: a frontier board survives only if some strategy lands entirely
on boards the walk happened to list.

A profile put about 87% of the time in set lookups and reference counts.
Stopping the last piece at its first accepted placement and testing the
height and hole limits before any lookup raised throughput on the same
2,000 roots and two threads from 4.5 to 26 roots per second, with
identical play and node counts. One to two threads gave 1.58 times;
eight threads were not measured after the change. These are the worker's
measurements. I checked the entries and did not rerun the benchmarks.

#### Complete low universes: sampled first-round survival

A prune seeded with every valid board under a limit gives a real answer
for that universe. Before paying for full prunes I sampled 3,000 boards
of each universe for a win into the whole universe, at beam four, budget
20,000 and mid-bag height twelve. Seeds list every board with even cell
count and no full row; they were written by a host script kept under
`artifacts/director/`. I ran these samples myself on commit 76128ddd.

| Universe | Boards | Survive of 3,000 |
| --- | --- | --- |
| height ≤ 3, holes ≤ 1 | 4,323,393 | 99 (3.3%) |
| height ≤ 4, holes ≤ 1, bumpiness ≤ 6, cells ≤ 24 | 341,271 | 37 (1.2%) |
| height ≤ 4, holes ≤ 1, bumpiness ≤ 8, cells ≤ 28 | 2,196,407 | 276 (9.2%) |
| height ≤ 5, holes ≤ 1, bumpiness ≤ 8, cells ≤ 30 | 3,532,785 | 347 (11.6%) |

The full prune of the 127,423-board height ≤ 2, holes ≤ 1 universe
finished: 27 boards survived the first round and none the second, in 965
seconds on four threads and 11.3 billion plays. That universe is empty at
beam four. I stopped the height ≤ 3 prune after 38,540 boards, of which
seven had survived, because a full first round would take about a day and
the sample already answers it. Survivors in the larger universes end on
about 650 distinct boards each. Nine boards in ten of even the
flattest universe cannot return to it within one bag at this beam, so a
second round would have to find, for each survivor, a strategy that lands
only on the surviving tenth. These are estimates at beam four, not
refutations. They say that low predicate universes are a poor place to
look, and that the number of distinct end boards per strategy is the
quantity to attack.

#### Growing a family by minimal additions

[Tetris/FamilyGrow.bend](Tetris/FamilyGrow.bend) grows a family from the
empty board. Each member is first solved into the current family; failing
that, into the family plus boards passing a loose predicate, and the set
of new end boards is then shrunk by re-solving against subsets of it.
Members found unwinnable are marked dead and their users re-queued.

Three fifteen-minute runs at loose predicate height ≤ 6, holes ≤ 2, three
threads (worker's logs; I read the first run's summary and did not rerun):

| Order, beam | Roots | Members | Queued | Dead | End boards per solved root | New per root, early to late |
| --- | --- | --- | --- | --- | --- | --- |
| first in first out, 4 | 961 | 137,190 | 136,241 | 11 | mean 491 | 481 to 54 |
| lowest cost first, 4 | 421 | 84,959 | 84,538 | 0 | mean 583 | 862 to 82 |
| first in first out, 6 | 427 | 107,771 | 107,357 | 12 | mean 533 | 504 to 119 |

No solved root used fewer than 65 end boards, and over 92% used 257 or
more. Shrinking removed about a quarter of the new boards at forty
re-solves per root and about half at four hundred. The queue grew in
every run. Shrinking the end-board set of a strategy the beam already
chose does not find strategies with few end boards, because the moves
early in the bag were chosen without regard to where the bag ends. By
contrast the fixed-lane first bag in `Proofs/BagOpening.bend` ends on two
boards from the empty board. Whether few-end-board strategies exist for
typical boards is therefore still open; this search could not see them.

#### Bag plans end on about four boards

[Tetris/FamilyPlan.bend](Tetris/FamilyPlan.bend) searches for a plan per
root: one move per piece, which may depend on whether one partner piece
is still in the bag, as the first-bag opening does. A plan is replayed
over every order through the game and scored by its number of distinct
end boards, then by their quality. The evaluator reproduces the opening:
two end boards from the empty board.

On 300 boards drawn from the solved members of an earlier grow run
(height ≤ 6, holes ≤ 2), every board had a valid plan: 77 ended on two
boards and 223 on three or four, none on more. The empty board and both
opening end boards came out at four, or two for the empty board when end
boards were limited to height eight and three holes, so the search finds
local optima. The price is rougher end boards: the worst one averaged 5.6
rows and 3.2 holes. With end boards limited to height eight and three
holes, 90 of 100 boards still had a plan. A root took about 8,000 plan
evaluations and 0.6 seconds on three threads. These are the worker's
numbers; I read the first hundred from its log and did not rerun them.

Growing a family with plans did not close in a fourteen-minute run with
the old search as fallback: 19 of 696 roots were solved by a plan, the
rest fell back and each added about 330 boards. The fallback's boards sit
at the hole limit, where plans rarely keep the limit. The fallback, not
the plans, drove that growth.

#### Plans alone do not sustain play

I ran plan-only growth from the empty board on commit 94852be8, giving
the fallback search no budget so that a root with no valid plan is dead
and its users must re-plan around it.

| End-board limit | Roots | Planned | Dead | Outcome |
| --- | --- | --- | --- | --- |
| height ≤ 8, holes ≤ 3 | 79 | 19 | 60 | the empty board died after 38 seconds |
| height ≤ 10, holes ≤ 5 | 864 | 204 | 660 | paused at five minutes, 124 members alive |
| height ≤ 14, holes ≤ 9 | 1,718 | 486 | 1,232 | paused at five minutes, 667 members alive |

About three roots in four had no valid plan even under the loosest limit.
Fixed placements end on few boards but clear too few lines, and the
damage accumulates within two or three bags. The adaptive beam search is
the reverse: about 1% of its roots die and it ends on about 500 boards.
A family needs something between the two. With every end board required
to stay within six rows and two holes, the plan search (my run on commit
38290a8b) found a plan for 132 of the same 300 sample boards, 23 ending
on two boards and 109 on three or four, and none for the other 168. These runs are at one plan
search setting and prove nothing about what other plans could do.

#### The search now uses the machine

A full prune of the 2,196,407-board flat universe on eight threads ran at
36 checks per second on about 1.4 cores. The cause was the parallel split:
each batch forked into one board and the rest of the list, and the
runtime never moves a task once placed, so most of a batch ran on one
core. Batches now split in balanced halves, and one process on eight
threads uses about seven cores (worker's measurement on the 127,423-board
universe; I checked the entries and have not yet remeasured).

`scripts/run-family-prune-parallel.sh` also runs a prune as rounds of
independent shard processes that each see the whole round input. On the
height ≤ 2 universe it keeps 150 boards after round one and none after
round two, identically for one and eight shards. The single-process prune
keeps 27 after round one because it removes losers as it goes, so later
boards are checked against a smaller set. Both orders of removal are
sound steps toward the same greatest fixed point, and both end empty.

#### Plan-guided adaptive search

[Tetris/FamilyGuided.bend](Tetris/FamilyGuided.bend) combines the two
styles. The best plan's moves are tried first at every turn, its end
boards within six rows and two holes are the targets, other boards under
that limit are accepted only as trial boards, and the trial boards are
then minimised.

On the same 300 smooth boards (worker's run; I read the summary line and
did not rerun):

| | Guided | Plain |
| --- | --- | --- |
| Solved | 289 | 300 |
| Median end boards | 20 | 494 |
| Ending on at most four boards | 76 | 0 |
| Ending on more than 64 | 47 | 300 |

So a strategy can be both adaptive and about twenty times more
concentrated, on smooth boards. Growing a family with it for fifteen
minutes did not sustain play: of 877 roots, 263 died, against 11 of 961
for plain growth; 448 guided searches failed and fell back; new members
per root stayed near 150 and the queue grew linearly. The queue fills
with the plan's own end boards, which pass the height and hole limit but
are rough. Height and holes are therefore too coarse a test of which
boards a strategy may end on. That closes this setting, not the hybrid:
the targets need a smoothness test, or the plan should be kept only when
its end boards are already members.

#### Flat universes are empty at beam four; the adaptive walk does not saturate

Three compute-only results on commit 8a95309b, run by the director.

The full prune of the 2,196,407-board flat universe (height ≤ 4, holes
≤ 1, bumpiness ≤ 8, cells ≤ 28) at beam four, budget 20,000, reached its
fixed point in three rounds: 78,838 boards after round one, 39 after
round two, none after round three (`PRUNE_EMPTY`, 2,275,269 checks,
12,805 seconds on eight threads). No family lies inside this universe
for this search.

The height ≤ 6, holes ≤ 2 adaptive walk ran a further two hours on three
threads from worker-2's checkpoint. It processed 70,102 roots and knew
9,203,841 boards; 13,249 roots (19%) were unsolved. New boards per root
fell from 242 to 87 across the slice. At that rate of decline the walk
would need more than a hundred million roots before a root stops adding
boards, far past the thirty million boards that fit in 8 GiB.

| Roots | Known boards | New per root over the step |
| --- | --- | --- |
| 10,550 | 1,618,450 | |
| 22,166 | 4,026,443 | 207 |
| 33,686 | 5,600,311 | 137 |
| 45,206 | 6,882,059 | 111 |
| 56,726 | 8,029,860 | 100 |
| 68,246 | 9,055,802 | 89 |

#### The search is not monotone in its beam

The same 200 boards of the 3,532,785-board universe (height ≤ 5, holes
≤ 1, bumpiness ≤ 8, cells ≤ 30), first round, three threads:

| Beam | Budget | Won into the universe | Mean memo misses per root |
| --- | --- | --- | --- |
| 4 | 20,000 | 28 | 9,900 |
| 4 | 2,000,000 | 34 | 10,100 |
| 8 | 2,000,000 | 14 | 272,000 |
| 16 | 2,000,000 | 7 | 1,745,000 |

A wider beam wins fewer roots. The search is depth-first, so a wider beam
spends its budget exhausting bad subtrees before it backs up. Every
"empty at beam four" result above is therefore a statement about this
search. True first-round survival in this universe is at least 17% and
unknown above that. A search that widens step by step and returns the
first win would be monotone; none exists yet.

#### Well boards

A universe the earlier runs never covered: hole-free boards with column
nine empty and the other nine columns between 0 and 7 high with adjacent
steps of at most two, even cell count (599,511 boards,
`artifacts/director/gen_well.py`). These are the boards a player keeps
when the I piece is saved for a well.

| Test | Result |
| --- | --- |
| First-round survival, 3,000 boards, beam 4, budget 20,000 | 122 (4.1%) |
| Same on 200 boards with hole-free end boards | 10 |
| Same 200 at full width, budget 2,000,000 | 0; every root exhausted the budget |
| Plan search, 300 boards, hole-free end boards up to height 10 | 1 board has a plan |
| Plan search, same 300, end boards up to height 10 and two holes | 129 have a plan: 18 end on two boards, 110 on three or four, 1 on more |

The hole limit applies to end boards only; nothing restricts the search
to hole-free placements, so the full-width run enumerates far too much.
An exact answer for this universe needs a search over hole-free
placements only, which does not exist yet.

### Earlier board-family research by the owner (survey)

Worker-1 read, without changing anything, the sibling checkouts
`tetris-atlas-family-*` (one snapshot, 2026-11-20) and their
continuation `tetris-atlas-board-families` (to 2026-11-23). That work is
in Lean with a hole cap of one to three at every retained state. The
worker's summary, not checked by me; its notes are in
`artifacts/director/survey/family-checkouts-survey.md`.

- Proven there: an online first bag from the empty board for every order
  (`FreshBayFirstBag.online_seven`), 210 plans each with one adaptive
  pair; one-step "response hubs" (three columns at heights a, a, a+1 where
  every piece has a fixed reply that adds no hole); a 42-order two-piece
  recovery from a two-hole state; the law that holes after a placement
  plus four equals holes before plus the rise of the footprint.
- Proven impossible there: a fixed seven-placement plan whose placements
  never move each other's landings (`no_orderFree_bag_plan_standard`: the
  minimum widths sum to 13 columns). Several closure and renewal
  candidates are refuted with counterexamples.
- Measured there: the first bag ends on 236 boards, 34 of which fail
  within two draws at cap two. No closed family was found; renewal stayed
  open.
- Not tested there: landing only on popular boards, chains of small
  layers, pruning a universe of low boards. Our results add those and do
  not contradict theirs.

The lead worth following is a certificate format, `FamilySimulation.RuleGraph`
with `RuleCompiler.check` and `TaxonomyAtlas.checked_survival`: a node
is a family of boards given by a geometric predicate, a rule is one move
proven to work for every board of the family, and a closed finite graph
with the start in it gives survival without listing boards. That is the
kind of certificate that would escape the table budget here. It was not
closed in Lean either.

### A complete plan search in C, calibrated on the solved sub-games

Worker-3, integrated 2026-12-10. [search-c/complete.c](search-c/complete.c)
is a plain C11 program (build line in its header) that enumerates every
D-robust plan from a board with no ranking: one fixed move per kind, or
with `-p` one partner dependency per kind, such that for every subset of
the bag the pieces played in every order give at most D boards. It then
closes from the empty board, breadth first or as an exact depth-first
AND-OR search, and writes the family and one plan per board.
`Examples/RunPlaceCheck.bend` prints the Bend engine's outcome for the
same random placements. I built both on the integration tree and compared
300,000 placements: identical (the worker compared 4.2 million).

The worker's results (not rerun by me; the two long runs below are
mine and in progress):

| Game | Known | Plans | D | Height limit | Result |
| --- | --- | --- | --- | --- | --- |
| {O,S,Z} | won, 7 boards | fixed | 1 | 5 | family of 7 boards found, 84 table edges; exact Bend prune keeps all 7, entry won |
| {S,L} | won, 13 boards | fixed | 1 | 7 | family found, 66 boards after reordering (264 edges); prune keeps all, entry won |
| {S,Z} | lost | fixed | 1 | 3 and 4 | exhausted, no family |
| {O,I,L,J,S} | won, 4 boards | fixed | 1 | 8 | family of 3 boards (240 edges); prune keeps all, entry won |
| each six-kind game | open | fixed | 1 | 20 | exhausted: the empty board has no plan |
| each six-kind game | open | fixed | 2 | 8 | cut by time at 8 minutes |
| four six-kind games (without O, S, Z or T) | open | partner | 1 | 8 | 240 to 480 plans from the empty board; closure not run |
| full game | open | fixed | 1, 2, 3 | 20 | exhausted: the empty board has no plan |
| full game | open | partner | 1 | 8 | exhausted: the empty board has no plan |
| full game | open | partner | 2 | 8 | not run by the worker |

Calibration passes: the tool finds the known kind of family where one
exists, and the exact prune confirms each. The fix over the earlier
searches was completeness and depth-first order, since the cycles are 5
to 10 bags deep with about 500 plans per board.

For the full game the empty board has no plan at all in the classes
exhausted so far. The five-lane opening already in this project uses
partner dependencies for three kinds and ends on two boards, so the
class that can contain it, partner plans with two boards per subset, is
the one that matters, and it is the run started by the director on
this commit (`artifacts/director/complete/k127-d2-h8-p`), together with
the six-kind game without O (`k126-d1-h8-p`).

The exact Bend prune of the 341,271-board flat universe was stopped to
free cores after about 200,000 boards of round one, with about 7%
surviving; its checkpoint is in `artifacts/family/x-f-h4k1b6c24`. That
universe allows one hole, and the known sub-game families need two to
six, so its result would say little.

### Any invariant preserved by one bag gives infinite play

[Tetris/Invariant.bend](Tetris/Invariant.bend) and
[Proofs/Invariant.bend](Proofs/Invariant.bend) (worker-1, integrated
2026-12-10; I reran the three files, each under two CPU seconds) prove

```
law invariant_plays_forever:
  for ~cands: G.Turn -> +List<P.AtlasMove>
  for ~inv: G.Board -> Bool
  for ~step: Inv.Step(~cands, ~inv)
  for start: {inv(G.empty()) == True{} : Bool}
  Branches.InfinitePlay()
```

where `Inv.Step(~cands, ~inv)` says every board that passes `inv` wins
one whole bag, against every order, into boards that pass. No list of
boards and no covering premise appear. The list that the family
reduction needs exists as a term, the enumeration of all boards filtered
by `inv`, and is never evaluated: `board_listed` shows every board is in
the enumeration by induction on the bits of a word, and every statement
spells the enumeration the same way so the checker never unfolds it.

The kernel now checks the final law. The earlier version passed the
universe of 2^320 boards as a template argument, forcing normalization.
The [filter proof](Proofs/Invariant.bend) now passes the list as ordinary
data with its completeness equation. [The example](Examples/Invariant.bend)
uses its step hypothesis once to rule out a failed return. Both have
passed `--verdict`. The [seven-piece certificate](#seven-piece-family-certificate)
supplies a concrete predicate, with the later-bag proof still open in
the kernel.

### Calibration: the search tools miss small families that are known to exist

Worker-3 added a piece-set knob (`FAMILY_KINDS`, a 7-bit mask; the bag
holds exactly those kinds and refills to them; `F.draw_sub` in
`Tetris/FamilySearch.bend`) and ran the tools on sub-bag games that the
Lean project proves winnable on the standard board (worker's runs; I
reran the checks of the nine changed files, not the searches).

| Game | Known | Plan from empty | Plan tree | Layer builder from empty | Exact prune seeded with the known family |
| --- | --- | --- | --- | --- | --- |
| {O,I,L,J,T} | won | one end board | core up to 12 boards, empty board not in it | folds: 4 layers, 4 boards | all 4 kept |
| {O,I,L,J,S} | won | one end board | core at most 1 | dies with holes ≤ 3; folds with holes ≤ 6: 5 boards | all 4 kept |
| {O,S,Z} | won | one end board | nothing | dies at layer 8 | all 7 kept |
| {S,L} | won | one end board | nothing | dies at layer 17 | all 13 kept |
| {S,Z} | lost | one end board | nothing | dies at layer 11 | walk closes at 161 boards, prune empty |
| each six-kind game | open | one or two end boards | nothing | dies at layer 1 or 2 | walk and prune cut by time |

The worker rebuilt the published parking and lane strategies in an
independent Python simulator; seeding the exact prune with their boards
returns every one as a fixed point with the entry won, so the engine,
the simulator and the exact search agree.

What this says:

- The exact prune is sound and confirms known families.
- Finding a family works only for five kinds, and only through the layer
  builder. For {O,S,Z} and {S,L}, where closed families of 7 and 13
  boards exist and are made of fixed-placement plans with one end board,
  every finder fails: the plan search ranks plans by the cost of the next
  board and never reaches the parking moves, the plan tree takes its
  alternatives from that ranking, the layer builder looks one bag ahead,
  walks do not close, and the generated universes allow one hole where
  the parking families need two to six.
- So the negative results of the plan, plan-tree, layer, walk and
  universe searches on the full game do not show that small families are
  absent. They show these searches would not find one. The closed routes
  that rest on them are marked below.

What is needed is a search that is complete for a class of plans, with no
ranking, calibrated to find the 7-board and 13-board families first.

### Frame laws: what a placement reads and writes

[Tetris/Frame.bend](Tetris/Frame.bend) and
[Proofs/Frame.bend](Proofs/Frame.bend) (worker-1, integrated 2026-12-10;
I reran both files, under one CPU second each) prove, for every board:

- `merge_outside`, `put_window_frame`: a placement writes only its
  four-column window, and only the fields below the shape's width.
- `merge_window` (clipped at the wall), `merge_window_fit` (unclipped,
  for real shapes at a fitting column) and `merge_reads_window`: the new
  window depends only on the old window.
- `shape_width_cells`, `place_window_tail`: a shape has no cells at or
  past its width.
- `play_no_clear`: a fitting placement that completes no row is
  `G.finish` of the merged board with no lines.
- `collapse_cols`, `full_rows_cols`: a clear acts on each column
  separately, and a row is full exactly when it is set in every column.
- `play_frame`: with no row completed, every column outside the piece's
  own columns is unchanged after `G.play`.

The worker reports `--verdict` passes on `Proofs/Frame.bend`. Nothing
uses these laws yet. They are the first step toward a certificate over
families of boards given by a local pattern.

### Plan trees die at the first level

Worker-3 built a `plan-tree` mode
([Tetris/FamilyPlanTree.bend](Tetris/FamilyPlanTree.bend)): from a board
of a target class it looks, with lookahead and a memo, for a tree of
fixed-placement plans (one move per piece, one partner dependency) whose
every branch is back in the class within a depth limit, choosing among up
to M alternative plans per board. 200 sampled boards of the class plus
the empty board, plan budget 1,500, four threads (worker's runs; I read
the summary lines of the first run and did not rerun):

| Target class | M | Depth 1 | Depth 2 | Depth 3 | Depth 5 |
| --- | --- | --- | --- | --- | --- |
| no hole, height ≤ 3, bumpiness ≤ 6 | 4 | 0 safe of 201 | 0 | 0 | 0 (28 cut by budget) |
| same | 16 | 0 | 0 | 0 (15 cut) | 0 (152 cut) |
| height ≤ 4, one hole, bumpiness ≤ 8 | 4 | 0 | 0 | 0 | 0 |
| same | 16 | 0 | 0 | 0 (16 cut) | 0 (187 cut) |
| same | 64 | 0 | 0 | 0 (all cut) | not run |

Among the 74,279 and 79,608 boards the two searches visited, not one has
a plan whose end boards all lie in the class, so no tree can exist at any
depth or width. With a much looser class (height ≤ 6, two holes,
bumpiness ≤ 12) 3 of 201 roots are safe at depth one and none of their
10 leaves is, so nothing closes. A probe from a board with nine columns
full to height four still ended at height five: seven pieces do not fit
in separate columns, so fixed placements stack differently by order.

Fixed-placement plans with one partner were the only strategies cheap
enough for the table budget. They cannot keep a board inside a low
class even for one bag. And fully adaptive play does not close low
classes either: the exact prune of the smallest flat universe is at 4.7%
first-round survival. Low classes are not closed for any strategy found;
taller classes give families far beyond the checker.

### The 14-column method is written down

At the owner's request (2026-12-10) worker-1 wrote an explanation of why
the seven-piece 7-bag game is solved on 14 columns, from the Lean proof
`wide_tetrisSolvableValidFor`. It is the last section of
[REFERENCE](REFERENCE.md#background-why-the-7-bag-game-on-14-columns-is-solved).
In short: each kind owns a two-column lane and plays one fixed move per
bag phase, so the board depends on which kinds have been drawn and not
on their order; 28 cells per bag are exactly two 14-cell rows, so every
column rises four per two bags and rows complete across the board; three
cells buried in row 0 by the first S, Z and T act as a floor; and the
certificate is an arithmetic invariant closed under every move, with no
list of boards. The director spot-checked names and statements against
the Lean source, not the mechanism.

### Earlier strategy and no-go results by the owner (survey)

Worker-2 read, without changing anything, the Lean bridge work in
`tetris-atlas-proofs/proofs/` and the round-9 board-family work in
`tetris-atlas-strategy-abstractions/proofs/`. The worker's summary, not
checked by me; notes in
`artifacts/director/survey/survey-prior-strategies.md`.

- Proven winnable there: the seven-piece game on 14 columns
  (`wide_tetrisSolvableValidFor`), each kind in its own two-column lane,
  so order inside a bag never matters; any five kinds at width 10
  (`subBag_five`); and at width 10 the piece sets {O,S}, {O,S,Z} and
  {S,L} by parking, a schedule by bag number in which the bag-boundary
  board is the same for every order, with periods of 5 or 10 bags and 24
  to 39 states.
- Proven impossible there: play made only of hole-free placements inside
  aligned lanes is lost within 121 bags (`lane_nogo`); every return to
  the same state takes a multiple of 35 pieces, and one that is not a
  multiple of 70 needs a clear above an unfinished row, so a buried hole
  (`san_cycle`, `torn_thirtyfive_needs_hole`).
- The stated gap for the real game: seven kinds into five lanes. Two
  pieces of a bag must share a lane, so play must branch on order, and
  lane parity has to change through parking or through placements that
  straddle lanes. The Lean lane-word model excludes straddling moves, and
  an in-lane seven-kind search was lost at heights 6 and 7. No design
  exists.
- "Online build-clear" certifies two draws from a hub; "family rules"
  lift one checked move to every board with the same low-band summary.
  Neither gives a closed family.

Lead: the parking schedules are exactly cheap per-bag plans with very few
boundary boards. What was never searched is the same kind of schedule
with straddling placements and holes allowed, which the native plan
search here can express.

### Width-bounded bag strategies: the empty board needs width two, and has it

`search-c/lattice.c` (worker-1) searches a class wider than plans. A
width-D strategy gives every subset S of the bag at most D boards, and
every one of them has a placement of each remaining kind into the boards
of S plus that kind. The move may depend on the board. The enumeration
has no ranking or beam, so "none" is exact for the class and the height
limit used.

Checked by me on the integration tree:

- The C engine agrees with `complete place` on 300,000 random placements
  for two seeds.
- Width one from the empty board: none, exhausted in under a second with
  the height limit at 20, which is no limit beyond the game. So no closed
  family of the standard game has width one. This is a claim of the C
  search, not a checked law.
- Width two from the empty board exists. I turned the worker's strategy
  (158 states, 528 edges) into a Bend proof with
  `scripts/gen-family-proof.py`; the checker accepts that the empty board
  hands off, against every order, onto the two boards
  `1 7 1 0 3 1 2 7 13 7` and `1 7 1 0 3 1 2 7 14 13` (column words, both
  of height at most four). The generated files were not kept; link 0
  already proves a first bag.

The worker's runs, not rerun by me:

| Game | Width, height limit | Outcome |
| --- | --- | --- |
| {O,S,Z} | 1, 5 | family of 7 boards, confirmed by the exact Bend prune |
| {S,L} | 1, 7 | family of 64 boards, confirmed (the plan search found 66) |
| five kinds, mask 103 | 1, 8 | family of 3 boards, confirmed |
| {S,Z} | 1 at heights 3 and 4; 2 at height 4 | exhausted, none |
| six kinds without I, without L, without J | 1 | no strategy from the empty board |
| every other game of at most six kinds | 1 | a strategy from the empty board exists |
| full game, closure at width 2, height 8 | | `TIME_CUT`, proves nothing |

Every end set of the plan search on 11 cases appears among the end sets
of this search, and a brute force in Python gives the same minimal end
sets on 6 small cases.

The targeted closure `lattice close` (worker-1) asks, for each board,
for a strategy ending inside the family so far, then for one with new end
boards, depth first from the empty board. A memoised test that never
removes a strategy keeps only boards that can still win the rest of the
bag into the allowed end boards.

Rerun by me: {O,S,Z} at width 1, height 5 gives a family of 8 boards;
mask 103 at width 1, height 8 gives 4; {S,Z} at width 1, height 4 is
exhausted (288,017 boards with no strategy, none cut). From the empty
board into its two known end boards the query answers in 0.04 seconds
(3,545 nodes; the unrestricted run took 454 seconds), and into the first
of them alone it answers "none" at once. The worker also reports {S,L} at
height 7 (112 boards), the Bend prune confirming all three families, and
312 targeted queries agreeing with the full enumeration.

Full game at width two, height 8: nothing was decided. Every run ended
`TIME_CUT`, which proves nothing. A step that needs new end boards costs
as much as the unrestricted search: the end board `1 7 1 0 3 1 2 7 13 7`
of the known opening stayed undecided at widths two and three, and the
director's two 80-minute runs on the opening's end boards (31 million
nodes each) never filled more than 34 of the 127 subsets. They were
stopped to free the cores. Whether those two boards have a strategy of
width two is unknown.

### The second bag at width two: both opening end boards have a strategy

Worker-1 added exact options to `lattice root` (minimal conflict sets,
suffix checks, sub-bag checks, a lazy SAT mode through z3) and one
restriction, `-N NEW`: only placements that add at most NEW holes. A
strategy found under `-N` is a real strategy; "none" under `-N` proves
nothing and is printed as such.

- None of the exact options decided the second bag at height 8. The lazy
  SAT mode decides height 5 quickly and runs out of memory at height 8.
- With `-N 1`, both end boards of the width-two opening have a width-two
  strategy for the next bag. I reran the first (61.6 seconds on four
  threads) and proved both in the Bend checker through
  `scripts/gen-family-proof.py` (316 states, 1,056 edges, files not kept):
  `1 7 1 0 3 1 2 7 13 7` hands off onto `13 7 15 11 7 29 6 15 29 63` and
  `13 7 27 14 7 29 6 15 29 63`; `1 7 1 0 3 1 2 7 14 13` hands off onto
  `13 7 27 14 31 3 6 27 126 29` and `29 15 31 27 63 7 14 55 254 61`.
- Those four end boards are tall (heights 6 to 8, 36 to 46 cells: only
  one or two rows cleared in the second bag). Asking for lower or cleaner
  end boards from the first board (height limit 6, or at most one hole
  on end boards) was cut after 150 seconds on six threads each. Proves
  nothing.
- A strategy for a bag restricts to every sub-bag, so "none" on a sub-bag
  settles the whole bag. From the first board every sub-bag of three to
  five kinds has a width-two strategy; the slow six-kind ones are
  {O,S,Z,T} plus two of {I,L,J}.

So there is a certified two-bag chain at width two, 1 to 2 to 4 boards,
and no closed family: the four boards have no strategy yet, and the chain
is climbing.

The closure driver now accepts the restriction (worker-1, second task):
`close` and `target` take `-N`, a board that fails under it is unknown and
never dead, and such a run ends FOUND or TIME_CUT. `-C R` requires every
new end board to lie at least R cleared rows below its root, `-p` tries
the cleared-row tiers from high to low, and `close` prints a per-bag
table. Rerun by me: without the new flags {O,S,Z} is still FOUND with 8
boards and {S,Z} still EXHAUSTED; with `-N 1`, {S,Z} ends TIME_CUT with
every board unknown, as it must.

Rows cleared by the known width-two chain:

| Bag | From | End boards | Rows cleared | End cells |
| --- | --- | --- | --- | --- |
| 1 | empty | 2 | 1, 1 | 18, 18 |
| 2 | first end board | 2 | 1, 1 | 36, 36 |
| 2 | second end board | 2 | 1, 0 | 36, 46 |

A family needs 2.8 rows per bag on average; this chain clears one or
fewer. Looking for more, from the first end board, all with `-N 1`, none
of which proves anything:

- every board at most 6 rows high, width two: "none" under the
  restriction after 24 minutes on two threads (510 million nodes);
- every board at most 6 rows high at width three, and at most one hole
  on end boards at width two: cut at 40 minutes on two threads each;
- at least two rows cleared, widths two and three: cut at 160 seconds;
- at least four rows cleared: "none" under the restriction;
- the closure slice from the empty board accepted no new strategy.


### The seeded closure at width two added no link

The seeded targeted closure of the full game (width two, width-three
fallback, height limit 8, at most one new hole per placement, eight
threads) was stopped after about two hours. It made 33 queries and
accepted no strategy. Three boards were cut at the 400-million-node
budget: the opening's first end board when asked for a different
strategy, and two third-bag boards. A cut proves nothing. The run is
resumable from `artifacts/director/lattice/close-h8n1/state.txt`. The
width-bounded search is parked: its known chain clears one row per bag
or fewer, and no third-bag board has a strategy of width two or three
within these budgets.

The full gate is sensitive to machine load. A full `make frontier` run
beside an eight-thread search failed on `Proofs/CodecRoofTraceGuarded.bend`
and `Proofs/CodecRoofFullBin.bend`, which use about 16 of the 20 CPU
seconds the routine budget allows; both pass alone. Run on a quiet
machine at commit 87547806, the full gate passed: every entry `ok` and
`FRONTIER OK: 2 open leaves, 2 holes, no other error`.

### First symbolic viability review

The [first three objectives](REFERENCE.md#objectives-in-execution-order)
used the game at `731e2d18`, Bend 2.0.40 and the pinned BendTT kernel.
**One-step compression works. Two-step survival needs more information.**
The positive and negative reduced controls agree with the exact reference.
The standard-game invariant and entry proof remain open.

#### Height seven on ten columns

[`roof_acceptance`](Proofs/ViabilityRoof.bend) proves that on boards of
height at most seven with no complete rows, the ten heights clamped from
below at three and two flags decide acceptance of **every** proposed
rotation and column after clearing. Each flag says whether its row (five
or six from the floor) has no buried gap. A low drop fits immediately.
For a high drop the heights fix the landed sprite. Only rows five and up
can clear, and a hard drop cannot fill a buried gap. This leaves at most
`4 × 5^10 = 39,062,500` codes for this test.

The [sharpness witness](Examples/ViabilitySharp.bend) fixes the skyline
and total population. Two drops, I and J, realize all four answer pairs.
One extra bit therefore cannot encode both answers on the normalized
domain. These four boards need not be reachable. The initial kernel run
on `roof_one_bit_fails` exhausted an internal step budget. Case analysis
on the two decoder answers and the board's bit passed unchanged limits.
The full import graph took 354 seconds. Separating the observations from
the geometry proofs let the same example pass the routine kernel check
in 2.33 seconds (1.99 CPU seconds, 173 MiB peak RSS).

The [original ten-draw pair](Examples/ViabilityFixtures.bend) differs on
one-step L feasibility. A stronger [pair after twelve draws](Examples/ViabilityHorizon.bend)
shares the exact skyline, cell count, all row deficits, both flags and
remaining mask 17 (O and T). One occupied cell on row six moves from
column seven to three, counting columns from zero. Both boards survive
one draw. Only the second survives **both orders** of the next two.
After T at column zero, clearing the top row leaves enough space on the
right for O on the second board. On the first, no T response works.
The kernel checks both histories and the split. Native evaluation with
both distinct actions and all 40 rotation-column proposals per draw
found neither survives three or seven draws under this cap.

Bend and Rust agreed byte for byte on 500 records for the first pair
and 232 for the second, including transitions, masks and clears. The
first set includes all 162 distinct in-bounds drops and 78 aliases per
board. Geometry probes can restore an unavailable draw. Actual histories
use only legal draws. The J quarter-turn labels are reversed between
engines. This finite comparison leaves the general Rust bridge open.

#### Discovery and exclusion

The [class bounds](Proofs/ViabilityClasses.bend), [timing comparison](Proofs/ViabilityTiming.bend)
and [seven-draw reduction](Proofs/ViabilityGame.bend) passed kernel
verification. Exact classes agreed with independent explicit enumeration
on every board at every refill round in both reduced games, including
odd occupancy. The C symbolic reference and its explicit check also agreed.
For the ten-column four-row negative control we reused the existing
[reference result](#an-exact-symbolic-solver-for-the-row-capped-game).

The O/I search started with the skyline and no hand rule. Pure skyline
lost empty at refill round seven. Adding one floor-gap flag retained empty.
The table reports **refill** boards after stabilization. Upper counts
include unresolved boards. All lower rows except pure skyline contain empty.

| O/I feature beyond skyline | Nonempty classes | Lower boards | Upper boards | Positive table bytes |
|---|---:|---:|---:|---:|
| None | 621 | 2 | 11,437 | — |
| Floor gap | 975 | 200 | 11,257 | 654 |
| Row three gap | 975 | 5,292 | 10,602 | 2,029 |
| All three gap flags | 2,789 | 5,829 | 9,709 | 7,648 |
| Row three locations | 1,263 | 7,454 | 9,942 | 2,602 |
| Rows two and three locations | 5,839 | 7,925 | 8,667 | 8,993 |
| Whole board | 50,625 | 8,275 | 8,275 | 63,171 |

Both bounds retained the same 16,425 boards after one bag with all
three flags. They diverged on bag two. The [one-cell witness](Examples/ViabilitySplit.bend)
uses boards `[8,8,2,0]` and `[8,12,2,0]`. Both orders from the first
can reach key 17920 and play another bag. The second can do so after
O then I. After I then O, **every** successful path reaches 17984,
which cannot guarantee another bag. Keeping gap locations on row three
separates the boards. This witness concerns the full normalized domain.

With a floor flag at **every draw**, 18 classes (111 bytes) described
28 refill boards and 56 singleton obligations. The reachable component
of a selector trying horizontal I and O from left to right has two boards.
[The policy](Examples/ViabilityPolicy.bend) checks every finite O/I word
by induction from empty, even without bag restrictions. I leaves either
board unchanged. O alternates between empty and `[3,3,0,0]`. Empty alone
cannot close even at refills. The reduced two-class table `0 7`, `96 7`
is nine bytes including line endings. These sizes count sparse table
data only. The feature code, selector and replay are separate.

On 5 × 4 O/T the player can guarantee **47 successful placements from
empty**. An adversary can force failure by draw 48. No board remains
after 27 bags and round 28 checks equality.
All three gap flags leave 59,959 possible refill boards. With exact
locations in the bottom two rows, per-draw upper iteration leaves 4,939
refill boards. Refill-only iteration eliminates empty on round 25 and
all boards on round 28. Its independently replayed certificate has
52,020 positive ranks (457,364 bytes), versus 99,545 (876,134 bytes)
for concrete ranks. The coarser rank of empty is 24 versus 23 exactly.
Both certify exclusion over all 923,521 normalized boards.

The [native regression](REFERENCE.md#running-the-viability-controls)
also rejects missing obligations, malformed tables and a deleted root rank.
With one native thread the compressed O/T rank run used 10.10 CPU seconds
including monitoring, 12.59 wall seconds and 92.2 MiB peak RSS. Separate
replay used 2.49 CPU seconds, 3.08 wall seconds and 8.5 MiB. The rank table
SHA-256 was `72571e138a6a8b2f09a01215df50dd92bbaa7b3510b46247de597b8c26052b2d`.
Replay is exhaustive native Bend. The kernel checks the general rank
argument and literal witnesses. A proof connecting the optimized array
solver to the abstract iteration remains open.

**Next test.** Learn a short refill predicate on the positive control
using locations of gaps exposed by clears. Check every admitted board
and every draw with the concrete verifier. Charge the selector and
predicate code as well as any tables before comparing representations.

### Paired columns on the four-column control

The [viability plan](REFERENCE.md#research-plan-for-symbolic-viability)
uses a reduced 4 × 4 board with O and I. In column words consider
`[a, a, b, b]` with `a & b = 0`. Play horizontal I or place O on the
lower pair, choosing the left pair on an empty board.

A finite check against `play_gen` in [symbolic.c](search-c/symbolic.c)
at `731e2d18` covered every pair of words below each height bound in
the four-row engine. For each source it required both responses to
return `Played`, preserve the pair equalities and disjointness, and
stay inside that bound. The horizontal I also had to clear one row
and restore the source exactly.

| Maximum occupied row | Source boards | Passing responses |
|---|---:|---:|
| 3 | 27 | 54 |
| 4 | 81 | 162 |

As a negative control, forcing O onto the higher pair in `[15, 15, 0, 0]`
returned top-out. These counts overlap between the bounds. The check
covers the proposed moves in a reduced game, independently of bag order.
It neither measures all winning boards nor certifies the standard game.
The [native Bend replay](Examples/ViabilityReplay.bend) checks the 81
height-four boards and both orders. The kernel verifies the two-board
separation below and the [smaller online policy](Examples/ViabilityPolicy.bend).

On the same 4 × 4 game, a separate [two-board refill rule](REFERENCE.md#when-a-refill-rule-needs-fewer-features)
distinguishes an invariant at refills from one at every draw. Replaying
both orders from each of the two boards in `play_gen` gave the four
specified returns. For the partition into that pair and its complement,
three finite checks supply the obstruction to per-draw closure.

| Source | Draw | Target | Successful placements |
|---|---|---|---:|
| `[0,15,15,0]` | O | Any live board | 0 of 3 |
| Empty | O | The pair | 0 of 3 |
| `[0,3,3,0]` | I | The pair | 0 of 5 |

These exhaust distinct orientations and fitting columns for the listed
draws. The argument in the plan uses the whole normalized board domain.
It makes no reachability claim for the obstructing boards under the
chosen policy.

A separate replay with the Rust engine at `731e2d18` used
`TetrisBoard<4, 4>::apply_piece_placement` and the reduced draw rule.
It confirmed both sets of paired-column replies, the four two-piece
paths with their line counts and the three obstructions. It also checked
all 32 assignments of the single feature to predicates containing empty
at refill. Each predicate is a union of the pair and its complement.
There are two choices at refill and four choices for each singleton bag.
For each assignment, require a successful move into the appropriate
successor predicate on every legal draw from every admitted board in
the 50,625-board domain. Stop at the first violation per assignment.
**Zero of 32 passed.** Both engines agree on the tested cases. This is
a finite result for this partition and a two-piece bag.

### An exact symbolic solver for the row-capped game

`search-c/symbolic.c` computes the exact safe set of the game capped at
H rows over all boards, as decision diagrams
([REFERENCE](REFERENCE.md#exact-safe-set-of-the-row-capped-game-c-symbolic)).
The director reran its `check` on the integrated file: `CHECK_OK`, all 21 configurations agree with explicit enumeration, including sub-bag games whose safe set is nonempty and takes up to 12 iterations to reach.

Results so far.

| H | Boards without a full row | Result |
| --- | --- | --- |
| 2 | 1,046,529 | `EMPTY`, also by explicit enumeration in `check` |
| 3 | 1,070,599,167 | `EMPTY` after one bag (director's run, one and four processes) |
| 4 | 1,095,222,947,841 | `EMPTY` after three iterations: 2,923,245 boards win one bag, 1,343 win two, none wins three (director's run, about 40 CPU-minutes) |
| 5 to 8 | 1.1e15 to 1.2e24 | open: no iteration finished yet |

The tool runs each subset size on several processes (`-j`). The director
checked that this changes nothing: at cap 3 all 129 result files are
byte-identical between one and four processes; at cap 4 the first
iteration from four processes is byte-identical to the single-process
file of the earlier version; and `check` prints `CHECK_OK` on the
parallel version.

Cost, from the worker's measurements (not rerun by the director). The
diagrams stay small in the first three subset sizes at every cap (under
1.6 million nodes at H = 8). Subset sizes five and six dominate. The
first iteration is projected at about 5 CPU-hours at cap 6, 9 at cap 7
and 10 to 11 at cap 8, by extrapolation from single steps. Later
iterations can cost more than the first: at cap 4 the second iteration's
size-two sets reach 5.2 million nodes against 0.12 million in the first.
Starting each subset from the previous iteration's set was tried and
dropped: identical files, no speed-up.

What a result would mean. `EMPTY` at H is exact for every cap up to H.
`NONEMPTY` with the empty board inside would be the first closed family
known for the full game. It would not be a Bend proof: the family would
have to be exported and shrunk until the checker can replay it.

So no strategy keeps every board within four rows forever, from any
board; the empty board itself survives two bags and not three. This is
exact, with no hole, shape or beam limit.

Memory is the limit above cap 4, not time. With two processes sharing
8 GiB, caps 7 and 8 were cut in subset size five of the first iteration
and cap 6 one subset short of finishing it; single results there are 10
to 34 million nodes. Cap 6 finished size five after a resume in
one-piece-step mode. None of these cuts proves anything.

A boundary option was added (`-b`): bag-boundary boards stay below a low
row while boards inside a bag may use the whole cap. The director
checked it against explicit enumeration on 11 small configurations
(4 to 6 columns, 4 to 6 rows, boundary rows 1 to 5, the 7-bag and five
sub-bags); all agree, including nonempty safe sets of up to 84,945
boards and fixed points after up to 20 iterations. The standard `check`
still prints `CHECK_OK`.

Where the runs stopped, 2026-12-11. No cap above 4 is decided, and none
of this proves anything.

| Run | Reached | Stopped by |
| --- | --- | --- |
| cap 6 | first iteration, subset size six: one one-piece step done (40 million nodes) | memory, with one process and a 5.5 GiB table cap |
| cap 7 | first iteration, subset size five: 2 of 21 subsets | memory with two processes; then stopped for disk |
| cap 8 | first iteration, subset size five: 25 of 105 one-piece steps (6 to 23 million nodes each) | memory with two processes; then stopped for disk |
| boundary rows 4 under cap 8 | first iteration, subset size three: 13 of 35 subsets, up to 22 million nodes | stopped at 8.2 GiB resident |

Two limits bind. Memory: single results at cap 6 reach 34 to 40 million
nodes, and the tool's cap counts its tables while resident memory runs
about 45% higher, so two processes passed 8 GiB (8.9 GiB at cap 6) and
were stopped. Disk: the state files take about 10 bytes per node, the
runs had written 18 GB with 16 GiB left on the volume, so the scratch
files were pruned and the heaviest runs stopped. The boundary option
made the early subset sizes heavier, not lighter (22 million nodes at
size three against 1.5 million without it). Saved state: subset size
five of cap 6 and size four of caps 7 and 8, under
`artifacts/director/symbolic/`.

A partitioned mode (`-T 1`) removes the memory wall at cap 6 so far.
Each set is kept as its parts by top-row pattern; on the saved cap 6
results the largest part is 4% to 10% of a set (worker's measurement),
while the bottom row and the other variable orders do not split them.
Director's checks of this mode:

- `check` prints `CHECK_OK` on all 21 configurations, and `check -T 1`
  on the 12 that use the top-first order (the other 9 are skipped);
- cap 4 recomputed from scratch with `-T 1` gives the same counts as the
  whole-set path, 2,923,245 then 1,343 then none, and the same result
  line, at 0.9 GiB peak resident memory against about 4 GiB before.

Running, read at midnight on 2026-12-12 (director's runs, nothing decided):

- Cap 6, `artifacts/director/symbolic/H6p`: `-T 1` from the saved
  subset-size-five results, three processes, 7.5 GiB resident cap, under
  four hours per slice. Six of the seven size-six results are written
  (86 to 110 million part nodes each, 0.24 to 0.44 GB, about 40 to 95
  minutes per subset and process); the seventh is three quarters done.
- Cap 8, `artifacts/director/symbolic/H8p`: the same flags from the saved
  size-four results. Subset size five took 88 minutes on three processes
  (21 results, 0.2 to 0.56 GB each). In size six one process was cut by
  its 2.5 GiB share of the memory cap; the other two are at 142 and 145
  million part nodes after 53 minutes with the first 64 of 1,024 parts
  done, against 38 million at the same point at cap 6. The largest part
  is 14 million nodes. Size six at cap 8 needs two processes with 3.75
  GiB each, and about 10 GB of disk.
- Sub-games at cap 4, `artifacts/director/symbolic/sub` (director's
  runs, `-T 1`, two processes, 4 GiB). Boards that win one bag, two
  bags, and so on:

  | Kinds (mask) | Counts per iteration | Result |
  | --- | --- | --- |
  | all seven (127) | 2,923,245; 1,343; 0 | `EMPTY`, 3 iterations |
  | without T (111) | 21,705,390; 305,192; 9,497; 520; 44; 0 | `EMPTY`, 6 iterations, exact |
  | without L (95) | 20,809,366; 228,421; 4,933; 148; 28; 0 | `EMPTY`, 6 iterations, exact; without J (63) is its mirror image |
  | without I (125) | 61,999,175; 718,632; ...; 38; 0 | `EMPTY`, 5 iterations, exact |
  | without O (126) | 68,383,284; ...; 0 | `EMPTY`, 7 iterations, exact |
  | without S (123) | 60,305,147; 1,304,585; 80,462; 11,065; 1,414; 220; 6; 0 | `EMPTY`, 8 iterations, exact; without Z (119) is its mirror image |
  | O, I, S, L, J (103) | 540,328,500; 20,313,808; 5,341,782; 1,685,362; 933,962; 751,907; ... 582,132; 582,129; 582,129 | `NONEMPTY root=in`, 29 iterations: 582,129 boards, the empty board among them |

  So within four rows the player loses whichever single kind is removed
  from the bag: all seven six-kind games are `EMPTY` at cap 4. The five-kind game O, I, S, L, J is won within
  four rows: its safe set is 582,129 boards (447,186 part nodes, a
  1.7 MB file, about two hours on two processes) and contains the empty
  board. This is the first nonempty safe set from this tool at width 10.

### Limiting only the bag-boundary boards is too heavy for the diagrams

Director's run, 2026-12-12, `artifacts/director/symbolic/bnd`: the full
game with bag-boundary boards within 2 rows (1,046,529 boards) and 6
rows allowed inside the bag (`-H 6 -b 2 -T 1`, two processes, 5 GiB).
Subset sizes one to three took 0.1, 34 and 442 seconds; size four was
cut after 26 minutes when one process reached its 2.5 GiB share. It
decides nothing. The same shape with 3 boundary rows was stopped in
size three. A universe of a million boundary boards is small enough to
decide one board at a time, so this shape moves to an explicit prune in
C (worker-1, `experiment/w1-prune`).

### Second iterations cost far more than first ones; cap 8 stopped

Director's runs, 2026-12-12.

- Six kinds without O at cap 5 (`sub/k126-H5`): 139,026,198,896 boards
  of 1.1e15 win one bag (26.8 million part nodes, 29 minutes on two
  processes). In the second iteration subset size one took 6.5 minutes
  and size two was cut for memory after an hour at 2.5 GiB per process;
  in the first iteration those two sizes took 7 seconds together. On
  one process with 7.5 GiB it fitted in memory but not in time: in two
  hours it finished five of the fifteen size-two subsets (7 to 51
  minutes each, up to 419 million part nodes), with sizes three to six
  still to come. Stopped by the director on 2026-12-12 and the work
  files deleted; the first-iteration set is kept. A cut proves nothing:
  whether six kinds without O survive within five rows is still open.
- The same pattern at cap 4: five kinds, 89 seconds for the first
  iteration and 1,195 for the second; seven kinds, 564 and 1,166. The
  first iteration starts from a set with no structure (every board
  without a full row); every later one starts from a set that is costly
  to describe.
- Cap 6, full game (`H6p`): the last subset of the first iteration has
  took four slices (about 12.7 hours on one process). The first
  iteration is done: 11,912,188,023,871 boards of 1.146e18 win one bag
  within six rows, the empty board among them (138 million part nodes,
  largest part 16.4 million, a 622 MB file). The second iteration was
  cut for memory at 7.9 GiB in subset size one, on its second subset,
  after 19 minutes. Stopped: a cut proves nothing, and cap 6 does not
  fit this method inside 8 GiB.
- Cap 8, full game (`H8p`): stopped by the director and its state (15
  GB) deleted. Subset size six was costing 1.7 to 1.9 GB and about 2.5
  hours per subset and process (400 to 450 million part nodes each); the
  first iteration alone needed about 10 more hours and 20 GB of a disk
  with 19 GiB free, and on the evidence above a second iteration would
  not fit in memory. A cut proves nothing. Reaching cap 8 needs a
  different method, not more slices of this one.

### From a safe set to a closed family (five kinds, calibration)

Worker-1 (`experiment/w1-extract`, integrated) added `export` and
`extract` to `search-c/symbolic.c`; see
[REFERENCE](REFERENCE.md#exact-safe-set-of-the-row-capped-game-c-symbolic).
`extract` uses a saved set as a membership test and builds a family
from the empty board by exact one-bag searches into the set.

The director's reruns on the five-kind set above:

- `export` writes 582,129 boards, the run's own count, with the empty
  board among them.
- `extract -m worst -x 2` grows a family of 1,617 boards in 25 seconds
  and shrinks it to 796 boards with 81,235 table edges in 182 seconds;
  702 of the boards are two rows high, 92 three, one four, and none has
  more than 20 cells. The tool's separate replay pass accepts it
  (`EXTRACT_OK`, 95,520 bag orders).
- The exact Bend prune, which shares no code with the solver, seeded
  with those 796 boards and `FAMILY_KINDS=103`, prints
  `PRUNE_FIXED_POINT live=796 rounds=2 checks=796 entry=WON` in 12
  seconds, and its `family.txt` is the same set.
- `check` prints `CHECK_OK` with and without `-T 1`.

This is the whole route once, on a width-10 game: exact safe set,
extraction of a closed family, independent confirmation in Bend. It is
a five-kind game, so it says nothing about the standard game, and there
is no generated proof file for it (`gen-strategy-table.py` reads
seven-kind tables only).

The worker's measurements, not rerun by the director (family size after
growing, then after shrink 1 and shrink 2):

| Set | Boards in the set | `count` | `worst` |
| --- | --- | --- | --- |
| O, cap 2 | 1,031 | 5, 5, 5 | same |
| O, I, cap 3 | 589,722 | 22, 10, 10 | same |
| O, I, L, J, cap 3 | 340 | 66, 39, 35 | 68, 39, 37 |
| S, L, cap 3 | 406,632 | 2,787, 1,605, 1,563 | same |
| O, I, S, L, J, cap 4 | 582,129 | 1,873, 1,407, 1,092 | 1,617, 1,024, 796 |

The families are far from minimal: the width-one search found a
three-board family for the same five kinds (under a height limit of 8,
so not necessarily inside four rows). A family from this greedy
extraction is a few hundred times larger than the best known, but 796
boards and 81,235 edges is inside what one checker run can replay
(about 470,000 edges). Extraction fails, as it should, on sets that are
not fixed points (S, L at iterations 1, 3 and 6).

### Explicit exact prune over a listed universe (C)

Worker-1 (`experiment/w1-prune`, integrated) added `symbolic prune` to
`search-c/symbolic.c`; see
[REFERENCE](REFERENCE.md#exact-safe-set-of-the-row-capped-game-c-symbolic).
Given a list U of bag-boundary boards, it computes the largest F inside U
from which every bag order is won back into F, with every board inside
the bag within H rows; H can be the real 20. It decides one board at a
time by an exact search over (board, kinds left), in whole-set rounds,
on several threads, and resumes from a state file.

Director's change before integration: the search skips a state when no
number L of later row clears can bring it back into the live set. The
worker started L at the board's height minus the largest live height.
That is only justified when no empty row lies under a filled one: such
a board can lose more height than it clears rows (a floating block that
is cleared whole). The integrated code starts L at the number of
nonempty rows minus the largest live height, which holds for every
board. No result changed.

Director's reruns with the integrated code (`artifacts/director/symbolic/p`):

| Universe | Kinds, cap | Live boards per round | Agrees with |
| --- | --- | --- | --- |
| 933,962 boards (symbolic iteration 5) | 103, 4 | 751,907; ...; 582,132; 582,129; 582,129 (24 rounds) | the symbolic safe set: `family.txt` is the same 582,129 boards |
| 305,192 boards (symbolic iteration 2) | 111, 4 | 9,497; 520; 44; 0 | the symbolic counts |
| the 796-board family | 103, 4 | 796 | the extraction and the Bend prune |
| boards within one row (1,023) | 127, 8 | 0 | mirror on and off, one and two threads: the same |

- A sample of 400 two-row boards (seven kinds, cap 8) gives 4 winners
  with the row test on and with it compiled out (`-DPROWS=0`); the row
  test makes it ten times faster.
- `check` and `check -T 1` print `CHECK_OK`.
- The seven-kind check at cap 4 (2,923,245 boards from symbolic
  iteration 1) gives 1,343 live boards after round 1 and none after
  round 2, the symbolic counts, in 59 minutes on three threads.

New exact fact from the small run: no family of boards within one row is
closed for the seven-kind game, whatever happens inside the bag up to
eight rows.

Samples of one round, seven kinds, real 20 rows inside the bag (a sample
proves nothing):

| Universe | Boards | Win one bag back into the universe | Roots per second and thread |
| --- | --- | --- | --- |
| within two rows, any holes (`-u rows:2`) | 1,046,529 | 1.4% (worker, 2,000 boards); 1.0% (director, 400) | 23 to 31 |
| no holes, column heights up to 3 | 989,527 | 22.7% (director, 300 boards) | 2.0 |

**No family of boards within two rows is closed.** Director's run,
2026-12-12, `symbolic prune -H 20 -k 127 -t 4 -u rows:2`
(`artifacts/director/symbolic/p/rows2-H20`), 84 minutes:

```
ROUND 1 live=16359 removed=1030170 decided=523745
ROUND 2 live=68 removed=16291 decided=8199
ROUND 3 live=0 removed=68 decided=34
PRUNE_FIXED_POINT live=0 root=out H=20 K=127 rounds=3
```

Of the 1,046,529 boards within two rows, 16,359 win one bag back into
two rows against every order, 68 win two bags, none wins three. The
boards inside a bag may use all 20 rows, so this is a statement about
the standard game: from any boundary board within two rows, and for
any strategy, some order of the next three bags ends a bag on a board
taller than two rows or loses. It is exact for this universe and says
nothing about families that use taller boundary boards.


### Exact closure directed from the empty board (C)

Worker-1 (`experiment/w1-lazy`, integrated) added `symbolic close`; see
[REFERENCE](REFERENCE.md#exact-safe-set-of-the-row-capped-game-c-symbolic).
It asks the question of `prune` without listing the universe: the
universe is a predicate on boards, and only boards reached from the
start board are decided. A board is marked dead only when an exact
one-bag search finds no strategy into the universe minus the dead
boards, so a dead board is in no closed family inside the universe. It
ends with a closed family and its table (`CLOSE_OK`, after an
independent replay), or with the start board dead (`CLOSE_ROOT_OUT`,
exact), or with a cut that proves nothing. The director read the death
rule and the memo rules in the diff and found them exact.

Director's reruns (`artifacts/director/symbolic/c`):

- Five kinds (103), cap 4, universe "within four rows", no safe set
  given: `CLOSE_OK boards=390 edges=42669` in 308 seconds with 112,339
  boards marked dead. `symbolic prune` keeps all 390 live, and the
  exact Bend prune prints `PRUNE_FIXED_POINT live=390 rounds=2
  checks=390 entry=WON`. This is half the size of the family extracted
  from the full safe set (796 boards), found without computing that set.
  The family differs from run to run (the worker's had 341 boards)
  because the order of decisions depends on timing.
- The same with the 582,129-board safe set as the universe:
  `CLOSE_OK boards=836 edges=87066`.
- Seven kinds, boards within one row, cap 8, and boards within two
  rows, cap 20: `CLOSE_ROOT_OUT` in under a second, agreeing with the
  prune. The empty board cannot win even one bag back into two rows.
- `check`, `check -T 1`, the 796-board prune and the `extract` table
  (byte-identical) are unchanged.

Not reproduced by the director: seven kinds and six kinds (111) at cap
4 within four rows, where the exact answer is that the root is out. The
worker's runs were cut at 42 minutes with 142,000 and 1,030,000 dead
boards and the root still open. Refuting a root this way is slow.

Worker's measurements on the standard game (seven kinds, 20 rows inside
the bag, 170 seconds on one thread; cuts, so they prove nothing):

| Universe | Family so far | Won | Dead | Decided per second |
| --- | --- | --- | --- | --- |
| within 3 rows | 85,880 | 189 | 288 | 4.5 |
| within 4 rows | 60,907 | 96 | 124 | 2.0 |
| no holes, heights up to 3 | 34,718 | 105 | 192 | 2.8 |
| no holes, heights up to 4 | 30,104 | 70 | 53 | 1.0 |
| within 4 rows, at most 2 holes | 64,051 | 106 | 67 | 1.4 |

Each board that wins adds a few hundred new end boards, so the open
boards grow about a hundred times faster than they are decided. The
calibration game closes because its strategies land on few boards; the
standard game has not shown that yet.

### A cut for hole-free universes makes the exact search 14 times faster

Director's change to `pbound` in `search-c/symbolic.c`, 2026-12-12. When
every target board is hole-free, a filled cell above the lowest hole of
its column must have its row cleared before the bag ends: a hard drop
cannot reach the hole, the hole's row is not full, and the cell stays
above the hole until its own row goes. Those rows join the rows that
must be cleared, each costing its missing cells out of the cells still
to come. `prune` applies it when no live board has a hole, `close` when
the universe has `sky:` or `holes:0`.

Checks (`artifacts/director/symbolic/c`), old build against new:

- Sample of 300 hole-free boards with heights up to 3, seven kinds, 20
  rows: 68 winners both times; 151 seconds and 36.7 million states
  before, 10.5 seconds and 2.8 million after.
- Five kinds (103), the 58,025 hole-free boards with heights up to 2,
  20 rows: the same live count in each of 20 rounds (24,778; 21,266;
  ...; 17,640) and the same final family, byte for byte.
- The 796-board family stays whole (boards with holes: the cut is off).

The cut also has a form for targets that may hold a few holes: when no
target board has a hole in more than K columns, a row with such covering
cells in more than K columns must be cleared. Check: five kinds (103),
the 254,845 boards within two rows whose holes lie in at most one
column, 20 rows. Old and new builds give the same live count in each of
25 rounds (57,411; 36,589; ...; 27,758), the same final family byte for
byte, and `root=in`.

Exact by-products of these runs:

- Five kinds, boards within two rows with holes in at most one column,
  real 20 rows inside the bag: the largest closed family has 27,758
  boards and contains the empty board.

- Five kinds, hole-free boards with heights up to 2, real 20 rows inside
  the bag: the largest closed family has 17,640 boards and does not
  contain the empty board.
- Seven kinds, the same universe: 1,427 boards win one bag, none wins
  two (already implied by the two-row result).

**No family of hole-free boards with column heights up to 3 is
closed.** Director's run, 2026-12-12, `symbolic prune -H 20 -k 127 -t 8`
on `u/sky3.txt` (989,527 boards), 60 minutes with the cut:

```
ROUND 1 live=201929 removed=787598 decided=495154
ROUND 2 live=52274 removed=149655 decided=101027
ROUND 3 live=2687 removed=49587 decided=26158
ROUND 4 live=0 removed=2687 decided=1344
PRUNE_FIXED_POINT live=0 root=out H=20 K=127 rounds=4
```

So 20.4% of these boards win one bag back into the universe, 5.3% two
bags, 0.27% three and none four, with the real 20 rows inside the bag.
The two exact results so far have the same shape: boards within two
rows last at most two bags, hole-free boards up to height 3 at most
three. Whether the number of bags keeps growing with the height of the
universe, or a closed family appears, is what the next universes test.

### The exact search is 2.3 times faster again (worker-1)

Worker-1 (`experiment/w1-fast`, integrated 2026-12-12) changed how
`symbolic prune` decides one board, with every decision unchanged:

- The cut works on bit-sliced row fills and stops as soon as the rows
  that must clear for every possible number of cleared lines already
  cost more cells than the bag adds.
- A placement that fills no row is computed from the parent's column
  heights and row fills instead of by the engine; one that fills a row
  still goes through the engine.
- Kinds are tried one at a time, the kind that refuted most often
  first, and a kind with at most four candidate placements is decided
  at once, so a refuted position never generates its other kinds.
- Positions with one kind left are no longer stored.
- The cut now charges every cleared line: a line that was a nonempty
  row of the board costs its missing cells, any other line ten. The
  director checked the argument in the diff. It does not fire on the
  universes below.

The director read the diff and reran, on the build of the integrated
file:

- The worker's self-check build (`-DPBCHECK`: every generated placement
  compared with the engine, and the new cut with the old one) on four
  samples with fresh seeds (height 4; two rows; two rows with holes in
  one column for five and for seven kinds): no mismatch.
- Samples against the build before, same seed: identical survivors
  (235 of 1,000 at height 4, 221 of 1,000 at height 3, 3 of 300 within
  two rows) and 38.3 to 16.4, 33.4 to 14.6 and 13.5 to 8.5 CPU seconds,
  each including about 4.5 seconds of loading.
- Exact runs: hole-free heights up to 2 gives 1,427 then none; the same
  universe for five kinds (103) 17,640 boards with the empty board out;
  two rows with holes in one column for five kinds 27,758 with the
  empty board in; `check` prints `CHECK_OK`; `close` for five kinds
  within four rows ends `CLOSE_OK` (408 boards; the family depends on
  timing).
- The full height-3 run again: 201,929, 52,274, 2,687, none, the same
  counts per round as before, in 27 minutes on seven threads against 60
  minutes on six.

The worker's measurements, not rerun: a memo shared by the threads
cannot help (about 2% of child lookups hit); most of the remaining time
is in positions with two kinds left; a much smaller memo is about 7%
faster on a sample. Keeping losses across rounds was not built.

The hole-free boards with heights up to 4 (8,717,049 boards,
`p/sky4-H20`): 2,044,762 (23.5%) win one bag back into the universe.
Later rounds are reported under "One hole up to height 4 is not
enough" below.

### What the boards that survive share (worker-1 scout)

Worker-1 (`experiment/w1-scout`, integrated 2026-12-12) added
`prune -l K` (write every round's live set, stop after round K) and a
per-board sample file, and used them to compare survivors with boards
that die. No seven-kind prune ended with a live board.

Checked by the director:

- The round option changes no result: hole-free heights up to 2 gives
  1,427 then none for seven kinds, and for five kinds (103) a stop after
  round 1 at 24,778 boards followed by a rerun reaches the same 17,640
  boards as before, the same `family.txt` byte for byte.
- **Cell parity splits every universe.** A bag adds 28 cells and a
  cleared row removes 10, so the parity of the cell count never changes
  at a bag boundary. Only boards with an even cell count can follow the
  empty board, and the prune of a universe is the prune of its even
  boards together with the prune of its odd boards. Rerun for the five
  kinds S, Z, T, L, J (124) on hole-free heights up to 2: the full
  universe keeps 6,737 boards, 6,594 odd and 143 even; the even boards
  alone (29,013) keep exactly those 143. Every universe from here on
  lists even boards only, at half the cost.
- **With S, Z and T in the bag, hole-free families sit on odd boards.**
  Call a column pair (0,1), (2,3), ..., (8,9) an odd lane when its two
  heights differ by an odd amount. Of the 6,737 boards above, 5,662
  have exactly three odd lanes. A hole-free board with an odd number of
  odd lanes has an odd cell count, so the empty board can never reach
  it. An even board with an odd number of odd lanes needs an odd number
  of holes. This is the likely reason every hole-free universe has died
  for seven kinds, and why the proven opening lands on boards with one
  hole. It is an observation on families, not a proof.
- The six-kind game without O on hole-free heights up to 2: 14,182,
  2,675, 522, 42, none (rerun, same counts as the worker).
- **One hole at the boundary helps.** Samples of 400 boards, seed 41,
  seven kinds, on universes written by the director's own generator
  (`artifacts/director/genu.py`): heights up to 3, even, at most one
  hole (4,323,393 boards, the worker's count): 13% win one bag, 20 of
  43 hole-free boards and 32 of 357 one-hole boards; against hole-free
  targets alone the hole-free boards win 20%. Heights up to 4, even, at
  most one hole, adjacent heights differing by at most 8 in total
  (2,278,629 boards): 31% win one bag, 32 of 33 hole-free boards and 93
  of 367 one-hole boards. That is the highest one-bag survival of any
  seven-kind universe so far. A sample proves nothing about the fixed
  point; the exact prune of this universe is running
  (`p/h4e1h-b8`, about 57 thread-hours for round 1 on this build and
  about 17 with the cut of the next section).
- In the worker's 600-board sample of the height-3 universe, one-hole
  boards win 26 of 98 when the adjacent height differences sum to less
  than 9, 18 of 175 from 9 to 11, and 5 of 268 above (director's
  tabulation of the worker's file).

The worker's measurements, not rerun:

- Cell count mod 10 moves by 8 per bag (4 for six kinds), so a family
  must hold boards in all five residues of its parity; in dying runs
  the residue classes empty one after another.
- All five six-kind games (without O, I, S, T, L) die on hole-free
  heights up to 2, in 3 to 8 rounds. Five-kind games with both S and Z
  (masks 31, 124, 29) close there with the empty board out; without S
  and Z (99, 97, 35) with the empty board in.
- Six kinds without O on the even hole-free boards up to height 3
  (494,763): 275,136, 239,386, 229,031 after three rounds, the decay
  slowing; cut in round 4, so it decides nothing.
- 1,267 of the 1,427 boards that die in round 2 of the seven-kind
  height-2 run are refuted by every first kind: no single kind explains
  the deaths.
- Smooth surfaces die: heights up to 8 with adjacent heights differing
  by at most 1 (19,681 boards) keeps 8 boards, then none.

### A cut for one-hole universes: 2.5 to 3.4 times faster (worker-1)

Worker-1 (`experiment/w1-holecut`, integrated 2026-12-12) strengthened
the hole rule of `symbolic prune` for live sets whose boards have holes
in at most one column, with at most J holes in it (both read from the
live boards before every round). A filled cell of a board in the search
whose row is never cleared keeps every empty cell below it in its
column empty to the end of the bag. So a win needs one column E such
that these rows are all cleared: every row with a cell above a hole in
another column; every row with a cell of E above its (J + 1)-th lowest
hole; and, when one of those rows itself holds a hole of E, every row
with a cell of E above that hole. The cut tries the rows common to
every E first, then each E. The director read the proof in the diff:
each forced set is a set of rows that a winning play must clear, which
is all the cost bound needs.

The director's reruns on the build of the integrated file:

- Samples with fresh seeds against the build before, `sample.txt`
  byte-identical: heights up to 4 with one hole (250 boards, 68 win)
  47.9 to 14.1 CPU seconds; heights up to 3 with one hole (500 boards,
  66 win) 32.5 to 13.2.
- The worker's `-DHCCHECK` build, which decides with the old rule every
  position that the new cut rejects and the old one accepts: 9,299,677
  and 4,468,586 such positions on two fresh samples, none wins.
- Exact runs unchanged: hole-free heights up to 2 for seven kinds
  (1,427, none) and five kinds (17,640, same file); two rows with holes
  in one column for five kinds (27,758, same file).
- Both builds on the even boards with heights up to 2 and at most one
  hole (127,423 boards, `genu.py 2 1 -1 0`) for five kinds (103): the
  same live set after each of 25 rounds, ending on 10,851 boards with
  the empty board inside; 159 against 96 CPU seconds.

The exact prune of the height-4 one-hole universe (`p/h4e1h-b8`) was
resumed from its first slice on this build.

### One hole within two rows is not enough, for seven kinds or six

Director's runs, 2026-12-12, `artifacts/director/symbolic/p6`: the
127,423 even boards with heights up to 2 and at most one hole
(`genu.py 2 1 -1 0`), exact prune with the real 20 rows inside the bag,
live boards after each round:

| Kinds | Live per round | Result |
| --- | --- | --- |
| all seven (127) | 4,030, 18, 0 | empty |
| without O (126) | 21,860, 4,101, 720, 64, 0 | empty |
| without I (125) | 14,897, 649, 0 | empty |
| without S (123) | 41,556, 16,132, 9,019, 4,437, 1,446, 446, 56, 12, 1, 0 | empty |
| without T (111) | 27,997, 4,949, 976, 102, 0 | empty |
| without L (95) | 27,607, 3,364, 481, 59, 0 | empty |

The five kinds O, I, S, L, J close on the same universe with 10,851
boards and the empty board inside (section above). For seven kinds the
empty board does not win even one bag into this universe. Of the 4,030
boards that win one bag, 3,910 are hole-free; the 18 that win two are
all hole-free with 6 or 8 cells. One-hole boards serve as landing
boards for hole-free ones but almost never survive themselves (120 of
about 98,000), so the set collapses one round later than without the
hole (hole-free heights up to 2: 1,427, then none).

### Which freedom makes boards last (worker-1 grid)

Worker-1 (`experiment/w1-grid`, integrated 2026-12-12) pruned ten
small even universes completely for seven kinds and added
`PRUNE_ROOTS=FILE` (decide listed boards instead of a random sample).
None kept a board; every one was empty within three rounds and the
empty board lost round 1 in each.

Rerun by the director on universes from `genu.py`:

- Even hole-free boards with heights up to 3 and bumpiness up to 8
  (80,577 boards, the worker's count): 18,550, 343, none, the worker's
  counts. This was the longest-lived of the ten.
- Even boards with heights up to 5, bumpiness up to 8 and at most one
  hole, in the bottom row (2,762,657 boards, the worker's count): 138
  of a 300-board sample (seed 71) win one bag, all 23 hole-free boards
  and 115 of 277 one-hole boards. The worker's 400-board sample gave
  52%. This is now the highest one-bag survival of a seven-kind
  universe; a sample proves nothing about the fixed point.

The worker's measurements, not rerun (live boards per round):

| Even universe | Boards | Live per round |
| --- | --- | --- |
| heights ≤ 3, bumpiness ≤ 4 | 2,311 | 0 |
| heights ≤ 3 or 4, at most 3 height changes | 3,875 / 10,085 | 0 |
| heights ≤ 3, bumpiness ≤ 6 | 19,931 | 286, 0 |
| heights ≤ 3, at most 4 height changes | 21,251 | 40, 0 |
| heights ≤ 3 or 6, at most 8 cells | 22,421 / 29,986 | 2, 0 |
| heights ≤ 3, at most 10 cells | 67,223 | 137, 0 |
| heights ≤ 3, bumpiness ≤ 4, one bottom-row hole | 20,211 | 63, 0 |
| heights ≤ 4, bumpiness ≤ 4, one bottom-row hole | 29,863 | 113, 0 |

Its one-bag tests of chosen boards against a universe plus extra
landing boards (samples, they prove nothing) rank the freedoms:
roughness first, then a hole in the bottom row, then height, which
helps only boards that already have a hole. A cell limit, a limit on
height changes and holes above the bottom row do not help. Boards with
a hole land almost only on boards with a hole. Of the 343 boards that
win two bags in the rerun universe above, 97.7% win a third when
one-hole boards are added as landing boards.

### One hole up to height 4 is not enough: empty after six rounds

Director's run, 2026-12-12 and 13, `artifacts/director/symbolic/p/h4e1h-b8`:
exact prune for seven kinds, real 20 rows inside the bag, of the
2,278,629 even boards with heights up to 4, bumpiness up to 8 and at
most one hole (`genu.py 4 1 8 0`). Live boards after each round, from
the round files:

| Round | Live | Hole-free | One hole | Empty board |
| --- | --- | --- | --- | --- |
| start | 2,278,629 | 163,605 | 2,115,024 | in |
| 1 | 702,974 | 161,968 | 541,006 | in |
| 2 | 206,257 | 145,469 | 60,788 | in |
| 3 | 82,621 | 80,251 | 2,370 | in |
| 4 | 22,642 | 22,318 | 324 | out |
| 5 | 427 | 353 | 74 | out |
| 6 | 0 | | | |

`PRUNE_FIXED_POINT live=0 root=out rounds=6`. No family closes inside
this universe. Two things are new. The empty board wins three bags in
a row with every bag ending in this universe, one more than the two
links proven in Bend (that is a search result, not a proof in the
checker). And the two kinds of board behave differently: hole-free
boards hold while boards with a hole remain to land on, and the boards
with a hole fall by a factor of 4, 9 and 26 in the first three rounds.
The family dies because the holed boards cannot sustain themselves.

The hole-free universe up to height 4 (`p/sky4-H20`, 8,717,049 boards
of both parities) was resumed: 2,044,762 after round 1 and 1,095,155
after round 2 (556,429 even, 538,726 odd), a much slower fall than at
height 3 (201,929, then 52,274). The empty board is still in after
round 2. Round 3 is running.

### Holes are repaired; the need moves toward rougher boards (worker-1)

Worker-1 (`experiment/w1-debt`, integrated 2026-12-13) added two
sample options to `prune` (`ends.txt`, the end boards of the one
strategy found for each winning board, and `PRUNE_ROOTS_OUT=1`, listed
boards are not landing boards) and studied the boards with a hole in
the run above. The director rebuilt the tool and ran the end-board
listing on 40 boards of round 5 (all win; 46,139 end boards), and
tabulated the round files by bumpiness:

| Round | Hole-free, bumpiness 0-1, 2-3, 4-5, 6-7, 8 | One hole, same classes |
| --- | --- | --- |
| start | 9, 570, 9,330, 63,916, 89,780 | 50, 5,950, 116,804, 833,642, 1,158,578 |
| 1 | 9, 570, 9,329, 63,611, 88,449 | 48, 4,668, 69,066, 267,278, 199,946 |
| 2 | 9, 570, 9,257, 60,087, 75,546 | 24, 1,508, 12,296, 29,176, 17,784 |
| 3 | 9, 548, 7,907, 37,400, 34,387 | 0, 84, 366, 1,020, 900 |
| 4 | 6, 420, 4,006, 10,950, 6,936 | 0, 2, 12, 88, 222 |
| 5 | 0, 22, 69, 140, 122 | 0, 0, 0, 10, 64 |

Smooth hole-free boards hold almost completely for three rounds and
then fall with the rest.

The worker's measurements, not rerun (samples of 100 to 324 boards;
they prove nothing about a fixed point):

- No quantity gets worse along every chain of holed boards. In the
  late rounds 99% of the end boards of holed boards are hole-free: a
  hole is paid off within one bag.
- A holed board can often force a repair when rougher hole-free
  landing boards are allowed: into hole-free boards up to height 6 and
  bumpiness 10, 17 of 200 holed boards of round 1, 60 of 200 of round
  2 and 171 of 200 of round 3 win a bag; into the universe's own
  hole-free boards 1, 4 and 82.
- The best holed boards have the hole in the bottom row under a single
  cell; all 74 holed boards of round 5 are of that kind, at bumpiness
  7 or 8, the cap.
- Boards that die in round 2 are rescued by rougher landing boards
  (bumpiness 10 with a bottom-row hole: 68%; with height 5 as well:
  88%), and the rescuers then need rougher boards again. In universes
  with bumpiness up to 10 or 12 the boards at the cap win one bag only
  7 to 8% of the time. The need moves in bumpiness, not in holes.

So every universe tried so far dies from its cap inward, whether the
cap is on height, bumpiness or holes.

### Closure from the root does not scale to all boards within three rows

Director's trial, 2026-12-13: `symbolic close -H 20 -k 127 -u rows:3`
from the empty board, one thread, cut at 3,000 seconds. It decided
5,144 boards (1.7 a second): 2,043 won, 1,565 proven dead, and the
family held 470,851 boards, 468,808 of them still undecided. Each
winning board adds about 230 boards to decide, as in the worker's
earlier short cuts. A cut proves nothing. A complete universe cannot be
decided from the root at this rate, so the programme stays with listed
universes: next the hole-free boards of each height with no other cap
(height 4 running; heights 5 and 6 are 30 and 141 million even boards
and need the memory work of `experiment/w1-big`).

### Six kinds without O close on hole-free boards up to height 3

Director's run, 2026-12-13, `artifacts/director/symbolic/p6/sky3e-k126`:
exact prune of the 494,763 even hole-free boards with heights up to 3
(`genu.py 3 0 -1 0`) for the six kinds I, S, Z, T, L, J (mask 126), real
20 rows inside the bag. Live boards per round: 275,136, 239,386,
229,031, 224,808, 222,944, 222,092, 221,774, 221,630, 221,568, 221,542,
221,520, 221,514, 221,514.

**`PRUNE_FIXED_POINT live=221514 root=in rounds=13`.** From each of
these 221,514 boards the player wins a whole bag of the six kinds,
against every order, ending on one of them, and the empty board is one
of them. This is the first closed family containing the empty board
for a game with S, Z and T together, and it is hole-free at every bag
boundary. It is a search result for a six-kind game: the Bend model
has seven kinds, so nothing here is a proof in the checker, and it
says nothing directly about the standard game.

The family is 45% of its universe: every board with at most 2 cells,
95% of those with 4, falling to about 40% from 14 cells up; 196,534 of
its boards reach height 3; all five cell-count residues hold 41,000 to
46,000 boards. The same universe with O added (seven kinds, both
parities) is empty after four rounds, and the scout's height-2 run for
these six kinds died in five. So for six kinds the step from height 2
to height 3 is the step from nothing to a large family. The seven-kind
run on hole-free boards up to height 4 (2,044,762, then 1,095,155) is
in round 3.

The other six-kind games on the same universe
(`p6/sky3e-k{125,123,111,95}`, exact):

| Game | Live boards per round | Result |
|---|---|---|
| without O (126) | 275,136 ... 221,514 | closed, 221,514 boards, empty board in, 13 rounds |
| without S (123) | 315,188, 293,054, 288,679, 287,602, 287,349, 287,288, 287,275, 287,274, 287,274 | closed, 287,274 boards, empty board in, 9 rounds |
| without I (125) | 120,877, 56,299, 24,329, 5,773, 241, 0 | empty after 6 rounds |
| without T (111) | 242,838, 173,058, 144,779, ... 26, 18, 10, 2, 0 | empty after 28 rounds |
| without L (95) | 210,123, 152,034, 128,862, 115,922, 107,306, 101,202, 96,387, ... 62,947, 61,344 | stopped after 26 rounds, still losing about 2.5% a round; not decided |

The game without Z is the mirror image of the one without S. So on
hole-free boards up to height 3 the six-kind games split: dropping O,
S or Z leaves a large closed family, dropping I or T leaves none.
Without I the family collapses in six rounds; without T it shrinks by
a tenth to a quarter each round for 28 rounds.

### Hole-free universes without a list: 8 times less memory (worker-1)

Branch `experiment/w1-big`, integrated 2026-12-13. `symbolic prune`
now takes `-u sky:B[,even]`: every hole-free board with heights up to
B and no full row, never listed. A board is its ten heights and its
index a base-(B+1) number; the universe, the live set and the status
take 4 bits per index and the live test is one bit, with no hash
table. `-e 0` keeps no end lists and decides every live board again
each round. The per-thread memo is capped at 64 MiB on these
universes (549 hits in 21 million states: it was nearly useless).
Three speed ideas (no memo at two kinds left, a faster leaf test, a
lazy two-kinds decision) each gained under 3% and are not in the
code.

Checked by the director with the branch build against the binary
before it: the built-in `check` ends `CHECK_OK`; heights up to 2 for
the six kinds without O gives 14,182, 2,675, 522, 42, 0 with every
round file byte-identical in the compact layout with `-e 0`, in the
table layout, and across nine cuts and resumes; `-u sky:3,even`
against the listed file gives the same 1,200-board sample file; the
one-hole universe (table layout) gives the same sample and end
files; `-u sky:4,even` lists 4,358,525 boards, the count of even
boards in the listed height-4 file. The end-board file of a sample
differs between layouts and thread counts (another strategy for the
same decisions; every end board is in the universe).

Worker's measurements, not rerun: a 2,000-board sample of the even
height-3 universe takes 264 MB instead of 2.03 GB at the same CPU
time; `-u sky:5,even` (25,350,275 boards) runs in about 300 MB and
about 42 thread-hours a round; `-u sky:6,even` (111,004,537 boards)
in about 400 MB and 150 to 450 thread-hours a round.

### Hole-free boards up to height 4: empty after nine rounds

Director's run, `artifacts/director/symbolic/p/sky4-H20`, seven
kinds, real 20 rows, 8,717,049 boards of both parities. Live boards:
2,044,762, 1,095,155, 688,452 (355,254 even, 333,198 odd; 448,671 of
them reach height 4). The empty board is still in after round 3. The
share kept per round rises (23%, 54%, 63%) but has not reached 100%.
From round 4 the run continues on the even boards alone
(`p/sky4e-r3`, universe = the 355,254 even boards left after round
3, which has the same fixed point as the even half): only even
boards can follow the empty board, and this halves each round.

**The even half is empty.** Rounds 4 to 9 on the even boards:
224,891, 123,498, 44,470, 3,629, 18, 0
(`PRUNE_FIXED_POINT live=0 root=out rounds=6` on the 355,254-board
list). So no closed family of even hole-free boards with heights up
to 4 exists for the seven kinds, and none containing the empty
board, which is still in after round 6 and out after round 7. The
six-kind games that closed at height 3 kept 87% and 93% in their
second round and over 96% in their third; this run never kept more
than 63%. The odd half stays at round 3 (state kept).

The height-5 run is next: `p/sky5e`, `-u sky:5,even -e 0`,
25,350,275 boards, about 42 thread-hours for round 1 and far less
after it.

How much headroom helps (samples, `artifacts/director/symbolic/smp`):
the same 800 random even hole-free boards with heights up to 3,
decided for one bag against the even hole-free boards up to height
B. Winners: 165 (B = 3), 435 (4), 608 (5), 661 (6), 676 (7). Two
more rows of headroom take a low board from a 21% chance to 76%;
beyond height 6 it flattens near 85%. So about 15% of low hole-free
boards cannot end a bag hole-free at any height in reach, and a
family must avoid them. A uniform sample of each whole universe wins
one bag less often as B grows (22%, 18%, 17%, 12% for B = 4 to 7):
the added boards are mostly high and rough.

The run on heights up to 6 with one bottom-row hole (`p/h6b8r1`,
3,586,745 boards) is stopped, not refuted: 319,502 of 1,793,533
first-round decisions took 22 thread-hours, so one round costs about
125 thread-hours, and the one-hole universes below it all died by
losing their holed boards.

### Hole-free boards up to height 5: empty after 28 rounds

Director's run, `artifacts/director/symbolic/p/sky5e`
(`prune -H 20 -k 127 -e 0 -u sky:5,even`, 25,350,275 boards, ten
threads, 3.5-hour slices). Live boards: 5,028,062 after round 1
(20%), 2,977,928 after round 2 (59% kept), 2,220,691 after round 3
(75% kept). The empty board is in after each. Height 4 kept 54%, 63%
and 63% in its second to fourth rounds before emptying; the six-kind
games that closed kept 87% or more from their second round on; the
six-kind game without T kept 71%, 84%, 88% and still emptied after 28
rounds. So three rounds do not tell which way this goes. Round 1 cost
about 45 thread-hours, round 3 about 2 hours of wall time on a loaded
machine.

Rounds 4 to 7: 1,822,411, 1,574,577, 1,403,689, 1,274,761 live (82%, 86%, 89%, 91% kept), the empty board in. From round 8 the run used the faster build below (five to ten
minutes a round instead of an hour or two).

**It empties.** Rounds 8 to 28: 1,173,672, 1,089,926, 1,018,116,
955,683, 898,712, 846,484, 797,961, 751,653, 705,455, 658,887,
610,249, 559,000, 503,814, 442,652, 374,370, 293,066, 198,288,
95,062, 16,529, 455, 0 (`PRUNE_FIXED_POINT live=0 root=out
rounds=28`). The loss per round fell until round 15 (46,308) and
then grew again until nothing was left. The empty board is in after
round 25 and out after round 26. So no closed family of even
hole-free boards with heights up to 5 exists for the seven kinds.
Lifetimes so far: 4 rounds at height 3, 9 at height 4, 28 at height
5; each universe lasts about three times longer than the one below
and still empties.

More headroom does not funnel play into a small family either
(`close -m count` from the empty board, 50 minutes each, both cut,
so nothing is proven): six kinds without O among hole-free boards up
to height 6 reached 61,996 boards after 2,020 decided (about 31 new
end boards per decided board, 15 dead); seven kinds up to height 8
reached 115,569 boards after 380 decided (about 300 per decided
board, 40 dead).

Also tried: the 26,281 boards made of five flat two-column lanes
with heights up to 8 (`fn/pf8`). None wins one bag.

### A closed family for the seven kinds: 4,628,646 hole-free boards up to height 6

Director's run, 2026-12-14, `artifacts/director/symbolic/p/sky6e` and
`p/sky6e-r14`. The exact prune of the 111,004,537 even hole-free
boards with column heights up to 6 (`-u sky:6,even`, seven kinds, the
real 20 rows inside the bag) ends in a fixed point that is not empty:

**`PRUNE_FIXED_POINT live=4628646 root=in H=20 K=127`.**

From each of these 4,628,646 boards the player wins a whole bag of
the seven kinds against every order, seeing only the current piece
and the kinds left, and ends on one of them; the empty board is one
of them. This is the first closed family found for the standard game
in this project: a search witness that the game can be played
forever from the empty board. It is not a Bend proof, and F1 and F2
stay open (see the next sections for why a family of this size
cannot be checked as tables).

How it was computed. Round 1 in the plain mode: 17,202,197 boards win
one bag. Rounds 2 to 14 with `PRUNE_CHAOTIC=1`: 9,133,987, 6,749,881,
5,762,357, 5,284,611, 5,025,299, 4,874,473, 4,783,875, 4,727,350,
4,692,291, 4,670,089, 4,655,864, 4,646,618, 4,636,434; from round 9
each round removed about 0.63 of the one before, where height 5 kept
rising past 1. The 4,636,434 boards left were then pruned as a list
with strategy end boards kept (`PRUNE_SKY=0 -e 1`), so that only
boards whose end boards were removed are decided again: 18 more
rounds, removing 1,798, 1,242, 1,200, 870, 680, 520, 406, 376, 274,
204, 70, 46, 54, 26, 10, 10, 2, 0, in 45 minutes. The greatest fixed
point of a sub-list that contains it is the same set, so the result
is the greatest fixed point of the whole universe.

The family is `artifacts/director/witness/sky6e-k127-family.txt`
(not committed; 110 MB; sha256 `c2b7e0569bb72d520e01be95c4cd07aedf995ba751f7dfe50412e9c8a10a3aad`).

Checks at discovery, before the [full replay](#seven-piece-family-certificate):

- An independent replay in Python with its own drop and clear code
  (the engine of `search-c/verify_share_cert.py`): the stored
  strategies of 1,500 family boards, the empty board first and then
  boards reached from it (`share` with `SHARE_ROOTS=1500
  SHARE_ORDER=bfs SHARE_DUMP=1`), followed through every order:
  2,458,661 states, 197,563 different end boards, every end board in
  the family, no board above 10 rows inside a bag. `PY_OK`.
- The C replay of the same 1,500 strategies: `REPLAY_OK`, same counts.
- One plain round over the whole family with the binary from before
  the speed work (744bf656, none of worker-2's cuts or orderings):
  `ROUND 1 live=4628646 removed=0`, `PRUNE_FIXED_POINT live=4628646
  root=in rounds=1` (2.9 hours on ten threads); its round file is
  byte-identical to the family file.

The family at a glance: 2,435,255 boards reach height 6, 1,348,776
height 5, 637,698 height 4 and 207,417 stay within height 3; 0 to 52
cells, most often 26 to 30, evenly spread over the five even
residues mod 10; bumpiness 0 to 27 with half the boards between 11
and 14; only 8,990 boards have every adjacent height step at most 1.
It is rough and uses the whole headroom: not a flat core.

At discovery the first 1,500 boards needed 5,161,395 edges (3,441 a
board, before sharing levels off). That suggested billions of edges
for the family, against about 3 million for one literal Bend check.
The [streamed certificate](#seven-piece-family-certificate) now stores
the chosen moves and evaluates them natively.

Lifetimes of the hole-free universes: empty after 4 rounds at height
3, 9 at height 4, 28 at height 5; closed at height 6.

### Winning play on the seven-kind family is not a small rule table (worker-2)

Branch `experiment/w2-rules`, integrated 2026-12-14. The question: can
the strategies of the 4,628,646-board family be written as a small
table from a description of the position to a move? Measured with
`share` on the family, roots taken breadth-first from the empty
board; every strategy replayed (`REPLAY_OK`, up to 1.12 billion order
nodes).

A plain certificate with shared states keeps growing: 5.16 million
edges at 1,500 roots (3,441 a root), 37.75 million at 20,000, 102.62
million at 82,000 (1,252 a root), each new root still adding about
900 edges.

Rule tables, built greedily (a signature keeps its first move; a
state where that move loses is a conflict and needs an exception):

| Signature | Roots | Edges | Signatures | Conflicts |
|---|---|---|---|---|
| kinds left and the ten relative heights | 20,000 | 38.0M | 32.97M | 2.4% |
| number of kinds left and the ten heights | 20,000 | 41.4M | 21.36M | 8.9% |
| ten heights cut at 2 | 20,000 | 48.2M | 1.39M | 44.6% |
| 7-column window at the lowest column, maximum height, hole bit | 10,000 | 30.3M | 2.69M | 39.5% |
| the same with 5 columns | 20,000 | 50.0M | 476,276 | 51.9% |
| sorted height steps, mirror-free | 20,000 | 73.9M | 470,498 | 52.3% |

Fine signatures have few conflicts but nearly one signature per
edge; coarse ones stay small but half their moves need an exception,
and the conflict rate rises with the roots for every one. Of the
(board, kind) pairs met with two or more sets of kinds left, 65.7%
play the same move in all of them; dropping the set from the key
shrinks the table only 1.47 times.

Rerun by the director: the 5-column window rule at 375 roots gives
the same 138,637 signatures and 770,349 conflicts (44.9%) with
`REPLAY_OK`; the plain certificate at 1,500 roots the same 2,458,661
states and 5,161,395 edges; `check`, the height-2 round files, the
reference sample and the five-kind certificate are unchanged. The
larger rows are the worker's.

So none of these descriptions gives a rule that a proof could check
case by case. It does not show that no rule exists: the moves were
the first winning ones the search met, not moves chosen to be
regular.

### Closed families do not shrink: 136,697 boards for six kinds (worker-1)

Branch `experiment/w1-funnel`, integrated 2026-12-13. The question:
how small can a closed family containing the empty board be? It was
asked of the six-kind game without O, where a family of 221,514
boards exists (above), because the Bend check costs about 4 ms per
strategy edge and a strategy has 500 or more edges per board.

The smallest family found has **136,697 boards**, 62% of the full
one. It came from `PRUNE_SHRINK=0.3`: of the 215,278 boards reachable
from the empty board, the 30% used least often as end boards were
taken out and the rest pruned to a fixed point. Confirmed by the
director with a plain prune of that list: `ROUND 1 live=136697
removed=0`, `PRUNE_FIXED_POINT live=136697 root=in rounds=1`. A second
step was still losing 7% a round when the worker stopped it.

Everything else emptied or was cut undecided (worker's runs; the
bumpiness 6 row and the seven-kind row rerun by the director):

| Sub-list of the 221,514 boards | Live per round |
|---|---|
| bumpiness up to 6 (17,526) | 1,193, 26, 0 |
| bumpiness up to 8 | 33,996, ..., 0 |
| adjacent height steps up to 1 (6,625) | 227, 0 |
| at most 8 cells | 173, 0 |
| the empty board and 14 to 22 cells | 87,165, ..., 298, 0 |
| the 16,384 most used end boards | 4,128, 0 |
| adjacent steps up to 2 (115,864) | 93,698, 82,366, 75,155, 69,672, 65,349, 61,339, cut, undecided |
| bumpiness up to 10 | 111,737, cut, undecided |

Growing from the empty board fares no better: the worker's `funnel`
mode reached 212,356 boards and was still growing; the empty board
alone ends a bag on 160 different boards under the most frugal
strategy found; the director's `close -m count` run was cut at
19,057 boards after 691 decided, about 27 new end boards per decided
board.

Seven kinds on a sub-universe built the same way (`gensky 6 2 7`:
even hole-free boards with heights up to 6, steps up to 2, bumpiness
up to 7; 69,211 boards): 11,187, 26, 0, exact for that list only.

What it means. In this game the adversary's choice of order spreads
one board's end boards over a hundred or more boards, and no simple
rule picks a closed core. A closed family for seven kinds, if one
exists among hole-free boards, should be expected to hold at least
as many boards. At 4 ms an edge a family of 100,000 boards is
hundreds of CPU-hours of checking, so a seven-kind witness found by
search will need a cheaper certificate or a much longer, resumable
check before it becomes a Bend proof. This is the main risk on the
current route.

### A certificate for a large family does not fit one check (worker-1)

Branch `experiment/w1-share`, integrated 2026-12-13. `symbolic share`
builds one certificate for a whole closed family with states shared
across boards and orders, counts it and replays it.

| Family | Boards | States | Edges | Edges per board |
|---|---|---|---|---|
| five kinds (mask 103), even hole-free heights up to 2 | 4,808 | 200,220 | 475,283 | 98.9 |
| six kinds without O, the shrunk family above | 136,697 | 17,616,994 | 43,466,501 | 318.0 |

Both rows were rebuilt and replayed by the director with the same
counts (`REPLAY_OK`: 267,516,029 order nodes for the large one, no
missing state, no end board outside the family); the small one also
passes the independent Python replay. Per number of kinds left the
large certificate has 136,697, 654,322, 2,134,149, 4,843,741,
6,458,805 and 3,389,280 states. Sharing does not level off: 3.34
million edges at 5% of the boards, 23.98 million at half, 43.47
million at the end. The three ways of choosing moves differ by about
3% (worker's sample of 1,000 roots, not rerun).

The Bend check costs 3.5 to 4 ms an edge and the final file re-checks
all it imports in one process; the largest run measured verified
326,280 edges in 1,351 CPU seconds at 5.5 GB. Scaled to four hours
that is about 3 million edges if memory allowed it (an estimate, not
measured). The six-kind certificate is 14 times that. A seven-kind
family, with one more kind and more boards, would be further out.

**Consequence for the original search.** The open leaves F1 and F2
ask for later layers and strategy tables. Expanding a seven-kind family
edge by edge appeared impractical at the measured costs. The subsequent
[full replay](#seven-piece-family-certificate) checks the data in native
code. The kernel can represent the entire membership rule as a decision
diagram. Proving its one-bag step remains the difficult part.

### The exact search is 3.7 times faster and far smaller (worker-2)

Branch `experiment/w2-perf`, integrated 2026-12-13, asked for by the
owner: 14 changes to `search-c/symbolic.c`, each kept only if every
reference result stayed identical, worked until five ideas in a row
gained under 3%.

Director's measurement, old binary (744bf656) against new, two
threads, same session (user CPU seconds / peak memory):

| Benchmark | Before | After | Faster |
|---|---|---|---|
| even hole-free heights up to 3, `-n 2000 -r 1` | 28.92 / 250 MB | 7.89 / 26 MB | 3.67 times |
| even hole-free heights up to 5, `-n 2000 -r 1` | 23.69 / 282 MB | 6.02 / 58 MB | 3.94 times |
| one hole within two rows, `-n 300 -r 3` | 4.14 / 528 MB | 1.77 / 48 MB | 2.34 times |

The same boards win in each (422, 399, 14); the states searched fall
from 21.1 to 8.3 million, 17.0 to 6.3 million and 2.11 to 1.30
million.

The changes, with the worker's measurement of each alone when it was
accepted (height-3 sample; not rerun one by one):

| Change | Effect |
|---|---|
| Column cut: empty cells of rows that must clear need one covering interval per piece left | 29% less time, a third fewer states |
| Early reject of a placement that adds too few cells to the rows that must clear | 9% |
| Move hints: a remembered move per kind makes different orders meet in the memo | 25% |
| A hinted placement is tried alone before its kind is generated | 6% |
| Placements ordered by a score (cells, holes, bumpiness, height) | 20% |
| The three hottest functions forced inline | 12% |
| Kinds with many placements tried worst first | 12% |
| A cut skipped on children that already passed it | 4% |
| Memo capped at 8 MiB a thread | 2.5%, and 263 to 28 MB |
| `PRUNE_CHAOTIC=1` (off by default): a losing board leaves the live set at once | 12 to 15% on a whole run when on |
| `share` and `close` use the fast placement code; `share` skips impossible lookups and uses the small memo | `share` 1.79 times faster, 310 to 205 MB; `close` 12% per board |

About twenty other ideas were measured and dropped (under 3% or
worse). `lattice.c` and `complete.c` are unchanged.

Checked by the director with the new build against results of the
build before it: the built-in `check` ends `CHECK_OK`; the height-2
six-kind run gives byte-identical round files (14,182, 2,675, 522,
42, 0); the 1,200-board height-3 sample file and the 300-board
one-hole sample file are byte-identical; the five-kind run gives the
same 4,808-board family; `share` gives 200,220 states and 475,283
edges with `REPLAY_OK`; round 1 of the 355,254-board height-4 list
gives a byte-identical round file (224,891 live); the one-hole
universe within two rows gives 4,030, 18, 0; a `-DCCCHECK` build
re-decided 696,173 and 235,553 positions the column cut rejected on
a hole-free and a one-hole sample and found none that wins.

`PRUNE_CHAOTIC=1` checked by the director: the six-kind game without
O on the even hole-free boards up to height 3 gives the same
221,514-board family byte for byte in 9 rounds instead of 13 (98
seconds on ten threads on a quiet machine), also across three cuts
and resumes; the 355,254-board height-4 list empties in 4 rounds
instead of 6. With slices shorter than a round it never finishes a
round (it decides every live board again after a cut).

What it buys: a round of the height-5 universe that took two hours
takes about half an hour, and `-u sky:6,even` (111 million boards)
comes down to an estimated 40 to 120 thread-hours a round.

### The seven-kind family does not shrink by a simple rule (worker-1)

Branch `experiment/w1-core`, integrated 2026-12-14. The question: is
there a closed seven-kind family, with the empty board, smaller than
the 4,628,646-board family above and inside it? Any closed family of
even hole-free boards up to height 6 is inside it, so pruning a
sub-list to a fixed point answers exactly for that sub-list.

**None was found.** Every sub-list that finished is empty:

| Rule on the family's boards | Boards | Live after each round | Result |
| --- | --- | --- | --- |
| at least 3 empty columns | 747,779 | 24,998, 702, 16, 0 | empty |
| every step between neighbours at most 2 | 454,223 | 176,327, 70,448, 11,107, 128, 0 | empty |
| at most 24 cells | 1,672,942 | 5 rounds | empty |
| bumpiness at most 10 | 923,842 | 9 rounds | empty |
| bumpiness at most 12 | 2,195,725 | 1,903,025, then 1,603,586 after round 4 | cut in round 5, undecided |
| at least 2 empty columns | 2,174,368 | cut in round 1 | undecided |

The director rebuilt the first four lists from the family file with
its own script (byte-identical to the worker's) and reran the first
two in the table layout without `PRUNE_CHAOTIC`: the same round
counts. It also reran the third and fourth with `PRUNE_CHAOTIC`:
empty after five rounds, and empty after eight rounds across 13
cuts of 300 seconds. The last two rows are the worker's runs; a cut
proves nothing, and both resume with the same command.

Greedy shrinking (`PRUNE_SHRINK`) was not run: it needs one stored
strategy per board, a full round over the family.

The part reachable from the empty board (`share`, breadth first, the
first winning strategy at each board; worker's run): 355,516 end
boards after 5,000 roots, 510,114 after 20,000, 631,328 after 50,900
and 695,343 after 83,500, with 611,000 boards still waiting and the
table at 45 million states. It did not close within 6 GiB. So the
family that play from the empty board needs, under these strategies,
has at least 695,343 boards.

The family is not a small diagram either (director's measurement,
`scripts/family-diagram.py`: boards as ten heights read from
column 0, equal sub-diagrams merged): **319,427 nodes**, against
836,147 for a random set of the same size in the same universe.
After four columns 2,228 of the 2,401 possible prefixes lead to
different sets of completions, after five 12,864 of 16,807. The
family does not split into a left part and a right part with a
small interface.

Tool changes: a `-s` cut in `PRUNE_CHAOTIC` mode keeps the running
round's decisions (`PRUNE_STATE4`), and `PRUNE_SKY=2` forces the
compact layout for a hole-free sub-list. Checked by the director on
the merged source: `check` passes; the six-kind height-2 run, the
1,200-board sample (236 win), the five-kind family (4,808) and its
certificate (475,283 edges, `REPLAY_OK`) are unchanged; the six-kind
height-3 family comes out byte-identical (221,514 boards) across 12
cuts of 20 seconds, where the older code never finished a round with
slices that short.

What it means: with the result above on rule tables, neither the
family nor the play on it has a short description of the kinds
tried, and no part of it found so far stands alone. A list of this
size cannot be checked in Bend (see the certificate section above).

### What the checker can evaluate when the check is computed (worker-2)

Branch `experiment/w2-eval`, integrated 2026-12-14 (measurements
only; the generators are now `scripts/eval-bench/`). The question:
if a closure check is computed inside the checker, with no strategy
literal, how large a family can one 4-hour, 8 GiB check cover? The
leanest form was measured: hole-free boards as ten small numbers,
moves that fit the surface exactly, a plain one-bag search.

The checker has no machine words: a `U32` is evaluated bit by bit,
and a small `Nat` steps in constant time. So the heights are ten
`Nat`s, not packed words.

| Measurement | Worker | Director's rerun |
| --- | --- | --- |
| One loop iteration on `Nat` (10^6 iterations) | 22 µs, memory flat | 20.3 µs, 218 MB |
| One loop iteration on `U32` | 320 µs, memory grows | not rerun |
| One hole-free placement on ten heights (10^5 calls) | 37 µs | 37 µs, 200 MB |
| One search node (21 roots, 653,470 nodes, about ten placements a node) | 254 µs | 245 µs, 492 MB |
| The whole 4,628,646-board family as a set literal (prefix trie on seven columns, string leaves) | 16.7 MB of source, 1.5 GB, 164 µs a query | 16.7 MB, 1.6 GB, 100,000 queries in 20 CPU seconds |
| `Tetris/BoardSet.bend`, 1,000 boards | 9.7 ms an insert, 5.6 ms a query | not rerun |

Two things follow. **The family itself is not the obstacle:** all
4,628,646 boards load as one literal in a few seconds, and a
membership test costs a sixth of a millisecond. **The search is:**
one check has time for about 57 million nodes. A plain search costs
35,000 to 108,000 nodes for a board that wins (the measured roots;
their target was any hole-free board up to height 6, weaker than the
family). Even a search that tried the right move first every time
visits 13,700 nodes a board without a memo. That is about 3,300
boards a check at best and about 700 as measured, against at least
695,343 boards needed. One check would cover them only at fewer
than about 80 nodes a board (the worker's extrapolation, an
estimate from the measured rates).

The exact-fit game also loses at once from the empty board: an S or
a Z drawn first has no placement on a flat floor without a hole. So
play from the empty board needs boards with holes inside a bag.

A bridge from this form to `G.play` was assessed, not proven: it
would rest on the frame laws and `fast_play_same`; the hardest
lemma is that solid columns land a piece exactly when the heights
under it fit.

What it means: a computed check does not rescue a family of this
size either. The gap is a factor of several hundred with the
simplest search, not a matter of tuning.

### Play restricted to hole-free boards does not close inside the family (worker-1)

Branch `experiment/w1-flush`, integrated 2026-12-14. The question:
is there a closed seven-kind family when every board, also inside a
bag, must be hole-free? Such a board is ten heights, which would
make both a proof and a check far cheaper.

`PRUNE_INHOLES=K` restricts `prune`, samples and `share` to boards
with at most K holes after every placement (K = 0: hole-free
throughout). It is a restriction of the game, not a cut.

**No.** Inside the 4,628,646-board family the hole-free game has no
closed family: the prune under K = 0 ends empty (worker's chaotic
rounds: 809,967, 96,723, 627, 0; director's rerun: 809,977, 96,739,
631, 0, the counts of chaotic rounds differ with the thread count).
The empty board does not win even one bag: an O, S or Z drawn
first leaves it without a winning placement (director's rerun of
the single root: lost). Hole-free boards up to height 3 are empty
after three rounds.

With one hole allowed (K = 1) the family empties too. The worker's
prune was stopped inside round 4 at 2,613,072, 1,844,952 and
1,400,430 live boards; the director continued it from that state
(`artifacts/director/symbolic/flush/k1`): 1,064,904, 744,888,
381,258, 78,157, 1,890, none, **empty after nine rounds**. So the
play that keeps the family closed needs two or more holes on the
board at some moment inside a bag.

Samples, which prove nothing: 71 of 2,000 even hole-free boards up
to height 7 win one hole-free bag back into that universe; on the
family, 1,387 of 2,000 win one bag with K = 1 and 1,779 with K = 2.

Checked by the director on the merged source: `check` passes; the
reference runs are unchanged with the variable unset (the six-kind
height-2 rounds, the 1,200-board sample, the five-kind family and
its certificate, the sliced six-kind height-3 family);
`PRUNE_INHOLES_CHECK=1`, a plain recursion with no cut and no memo,
agrees with the fast search on 600 sampled roots for K = 0 and 600
for K = 1 (hole-free boards up to height 3, seven kinds).

**Taller boards do not rescue hole-free play at height 7**
(director's run, `artifacts/director/symbolic/flush/sky7k0`, about
six thread-hours): the exact prune of all 395,633,287 even hole-free
boards up to height 7 with no hole allowed at any move ends empty
after six rounds: 6,914,300, 1,644,115, 376,185, 33,408, 72, none
(chaotic rounds). Odd boards were not run; they cannot follow the
empty board.

**Nor at height 8** (director's run, `flush/sky8k0`, about fourteen
thread-hours in slices): the same prune of all 1,206,521,289 even
hole-free boards up to height 8 ends empty after seven rounds:
15,509,616, 4,427,920, 1,608,224, 476,834, 68,516, 422, none.

**Two holes allowed** (`PRUNE_INHOLES=2` on the witness, director's
run, `flush/k2`, about 25 thread-hours in slices): the prune stops by
itself after 26 rounds at 2,723,174 boards with the empty board in
(`PRUNE_FIXED_POINT live=2723174 root=in`). The counts start 3,795,115,
3,379,225, 3,148,953, 3,009,804 and end 2,723,212, 2,723,182, 2,723,174,
2,723,174. The list is `artifacts/director/symbolic/flush/k2/family.txt`.
So 59% of the family is closed under play that never has more than two
holes on the board at any move. This is one program's result (the prune
tool with its chaotic rounds; only the fixed point is exact) and has
not been replayed by the second verifier, which has no hole limit.
It is no smaller certificate: the count is the same order as before.
What it gives is a bound on the boards a model inside the checker has
to carry between moves (at most two holes).

What it means: the family found needs holes inside a bag, and more
than one at a time. A game on ten heights alone has no closed
family up to height 8.

### The seven-kind family verified in full by a second program (worker-3)

Branch `experiment/w3-verify`, integrated 2026-12-15. The 4,628,646
boards came from one program, `symbolic.c`. Before, a second program
had replayed 1,500 of them. Now a second program has replayed
**every one**.

`search-c/verify_family.c` shares no code with the search. It builds
the seven pieces from their cells by quarter turns and has its own
drop, row-clear and loss code. For each board of the family it walks
every position (board, kinds left) that play can reach in one bag,
takes one move per kind left from a stream, and requires that the
move is a legal hard drop, does not lose, and that the seventh piece
ends on a board of the family. The stream is the strategy the search
found (`PRUNE_STREAM`); it supplies the choice of moves and nothing
else. A missing or extra move, a missing or repeated board, or a cut
stream fails.

The worker's full run, in 93 chunks of 50,000 boards: **`VERIFY_OK`**,
4,628,646 boards, 5,719,406,683 positions, 12,225,095,711 moves, no
board ever above 12 rows, about four hours of wall time on a loaded
machine.

Checked by the director on the merged source:

- **Engine.** On 1,000,000 fresh random (board, kind) pairs (seed
  20261215; 756,217 boards with holes, 572,871 with 16 rows or more)
  the set of resulting boards and which drops lose equal those of
  the canonical Rust engine `crates/tetris-game`, through the new
  `examples/drop_sets.rs`: `XCHECK_OK`, 23,137,688 results, no
  mismatch.
- **Negative controls.** On a 300-board stream that verifies, each
  of the six mutations is rejected with its reason: an illegal move,
  an end board outside the family, a dropped move, a dropped board,
  a repeated board, a cut stream.
- **Chunks.** Three chunks rerun from scratch (the first, the
  middle one and the last: 128,646 boards, 355,442,588 moves), all
  `CHUNK_OK`. The director's full rerun of all 93 chunks
  (`artifacts/director/verify`, two threads, resumed once at its
  time limit) ends `VERIFY_OK roots=4628646`: 5,720,356,801
  positions and 12,226,966,699 edges, greatest height 12. The totals
  differ from the worker's by under 0.02% because the generator's
  choice among winning moves depends on thread timing; each run
  verifies the stream it produced.
- **Summary.** `verify_family summary` over the worker's 93 logs
  prints `VERIFY_OK roots=4628646`; it trusts the `CHUNK_OK` lines
  in those logs.
- The search tool's reference results are unchanged, and the Rust
  example passes `cargo fmt --check` and `cargo clippy -D warnings`.

This independently checks closure and entry from empty, the native
counterparts of M2 and M3 in the root AGENTS.md. The 93 C chunks
contain choices for both sides of each mirror pair. The separate
[47-chunk replay](#seven-piece-family-certificate) uses one strategy
per pair, so its move totals differ. That replay checks every selected
move against canonical Rust and uses native Bend for the complete family.
The kernel has checked the generic implications and a concrete opening.
Checking all the data inside the kernel remains open, as do F1 and F2
for the original opening.

### Play that straddles no wall does not close inside the family (worker-1)

Branch `experiment/w1-zones`, integrated 2026-12-15. The question:
does the seven-kind family survive if the ten columns are cut into
zones and no piece may lie across a cut? A family that did would be
close to a product of small per-zone sets, a form a proof could
describe without listing boards. `PRUNE_ZONES=MASK` adds the
restriction to `symbolic prune`, its samples and `share`; bit i is a
wall between columns i and i + 1.

**No split that was pruned to the end closes.** Exact for the
4,628,646 even hole-free boards up to height 6, all rerun by the
director (`artifacts/director/symbolic/zones/`, chaotic rounds, so
only the fixed point is exact and the counts in between depend on
timing):

| Walls | Live per round (director) | Worker's run |
|---|---|---|
| 5\|5 | 1,011,143, 129,715, 2,176, 2, none | 1,011,143, 129,713, 2,174, 2, none |
| 3\|4\|3 | 149,090, 870, none | the same |
| 4\|2\|4 | 194,965, 1,854, none | 194,947, 1,852, none |
| 2\|6\|2 | 131,367, 898, none | 131,369, 898, none |

The empty board is out in every one. A family closed under any
set of walls that includes one of these is empty too, since more
walls only remove moves. Not decided: 2|8 (cut in round one with
4,345,116 boards undecided; an asymmetric split loses the mirror
reduction and one round costs about 2.5 hours), 3|7 and 4|6.

Round-one samples on the family (worker's, 2,000 roots, a sample
proves nothing): one wall keeps 31% to 42% of the boards, two walls
10% to 13%, 1|8|1 keeps 2.9% and five lanes of two keep none.

How the winning play uses the walls (worker's count on the
unrestricted strategy of the first 1,000 boards from the empty one,
3,553,232 moves): each of the nine boundaries is crossed by 12% to
15% of the moves, and every kind crosses every boundary. No boundary
is rarely used.

Checks by the director: with the variable unset the reference
results are unchanged (`CHECK_OK` three times; 14,182, 2,675, 522,
42, 0; won=236; 4,808 with the same family file; `REPLAY_OK`; the
221,514-board family byte for byte). With it set, the brute-force
`PRUNE_INHOLES_CHECK=1`, which tests the walls cell by cell from the
shape words, agrees with the fast search on 2,000 roots each for
5|5 and 3|4|3 with fresh seeds (five kinds, heights up to 3).

What it means: the family does not factor along columns. Its
strategy needs pieces across every boundary, so a proof built from
independent column zones is closed for boards of this kind. This
agrees with the owner's earlier result that column zoning fails by
rate coupling.

### A board form the checker replays at about a quarter of a millisecond a move (worker-1)

Branch `experiment/w1-model`, integrated 2026-12-15. The question:
what does one guided move on a board with holes cost inside the
checker, and is a replay of the whole seven-kind strategy
(2,314,655 records, 6,119,978,143 moves) within reach of it?

Baselines, checker CPU per move on the empty board's record
(worker's measurements, not rerun):

| Form | CPU per move |
|---|---|
| `G.play` on ten `U32` words | about 7,800 µs |
| `Fast.play` on 32 Bools a column (proven equal to `G.play`) | about 1,400 µs |
| One `G.Board` equality | 560 to 800 µs |
| One stream digest (`R.bucket`) | 45,000 µs |

The existing stream verifier needs a `G.play` and a digest per move,
so it would cost 50 ms a move or more in the checker (the worker's
estimate from the two parts; not run as a law).

**The model** (`Tetris/Model.bend`): a column is a unary height and
a falling list of its hole rows; the board also keeps, per row, the
number of empty cells, so a full row is found in one walk up to the
piece. `Tetris/ModelReplay.bend` replays a record: it recomputes
every board, and the record supplies only the move (`Go`), an exact
memo hit (`Hit`, compared for equality) or a family lookup (`End`).

| Measurement (checker CPU, all-in with imports and literals) | Worker | Director |
|---|---|---|
| Empty board's record, 4,015 moves | 389 µs a move | 339 µs (1.36 s; routine budget) |
| Records 0 to 3 of stream 000, 15,242 moves | 261 µs | not rerun |
| Records 0 to 3 of stream 030, 12,970 moves | 271 µs | not rerun |
| Records 6 to 10 of stream 017, 12,805 moves | | 265 µs (3.39 s, 421 MB) |
| Placement alone, 11,000 moves, net | about 100 µs | not rerun |

The worker splits a replayed move into about 100 µs of placement,
70 µs of walk, memo, equality and family lookup, and 58 µs of
type-checking the step literals.

**Agreement with the game is measured, not proven.**
`Examples/RunModelCheck.bend`, compiled natively, plays every piece,
rotation and column on both forms from real strategy positions, from
those positions lifted to rows 17 to 20 and from random boards:
243,190,948 pairs without a mismatch (worker); 18,429,488 pairs from
59,836 lines of stream 017 with the director's own seed, none
(`MODEL_XCHECK_OK`), and 32,220 recorded moves equal to the C
engine's result.

`Proofs/Model.bend` states the bridge as the type `ModelPlaySame`:
on a board that `M.normal` accepts, `M.decode_out(M.play(board,
piece, rotation, column), remaining) == G.play(G.Turn{M.decode(board),
remaining, piece}, rotation, column)`. **It is not proven.** Proven
are `model_width_same` and `model_empty_same`. Open, listed in the
file: invalid moves, column height, landing, placement, full rows,
clear, loss, and that play keeps a board normal.

What it means. At 230 to 270 µs a move the whole strategy is about
390 to 460 CPU-hours of checking (an estimate: moves times the
measured rate; it leaves out loading the family in each shard).
That is 15 times cheaper than `Fast.play` with equality and 200
times cheaper than the stream verifier, and it is the first form in
which a checked replay of the whole family is a matter of weeks of
resumable shards and not of years. It is still not a proof of
anything about the game: the replay law
`Examples/ModelReplayEmpty.bend` speaks about the model only, until
`ModelPlaySame` and a law from a successful model replay to
`F.wins` are proven. The independent `--verdict` kernel ran out of
fuel on the replay example (worker); `make check` uses
`--check-only`, where it passes.

### The bridge from the board model to the game: column facts proven (worker-1)

Branch `experiment/w1-bridge`, integrated 2026-12-15. The goal is
`model_play_same`, the type `ModelPlaySame` in `Proofs/Model.bend`:
on a normal model board every move decodes to the `G.play` outcome.
**It is not proven yet.** Proven so far, each hole-free and passing
the routine check in about one CPU second a file (rerun by the
director; `--verdict` not run):

| Fact | Law | File |
|---|---|---|
| A column word is its cells: bit r of `M.word(col)` is `M.filled(r, col)`, for every column | `model_word_bits` | `Proofs/ModelColumn.bend` |
| Height: `G.height(M.word(Col{h, holes})) == h` on a column `M.col_ok` accepts | `model_height_same`, `model_height_fast` | `Proofs/ModelColumn.bend` |
| Landing distance under one piece column: `Fast.dist(kind, cu(col)) == kK(kind) - h` | `model_dist_same` | `Proofs/ModelPlace.bend` |
| Placed cells: `Fast.put` on the word equals the word of `M.put`'s column, for a landing row at or above the height | `model_put_same` | `Proofs/ModelPlace.bend` |
| Clear, one column: the game's clear steps on the word give the word of `M.clear_col`, for at most four increasing rows below the height that touch no hole | `clear_bit`, `model_clear_same` | `Proofs/ModelClear.bend`, `Proofs/ModelClearWord.bend` |
| `Fast.clear` on a board is ten column clears; its line count is the number of rows | `clear_columns`, `clear_count` | `Proofs/ModelClearWord.bend` |
| Loss on a cleared board: `Fast.is_lost` of ten column words equals `M.is_lost` | `model_lost_same` | `Proofs/ModelLoss.bend` |

**Second part** (branch `experiment/w1-bridge2`, integrated
2026-12-15): **the bridge is proven for every move that clears no
row.** `model_play_dry` in `Proofs/ModelBridge.bend` is
`ModelPlaySame` with one more premise, `dry_move(board, piece,
rotation, column) == True{}` (the model's row walk reports no full
row). It covers columns out of range, top-outs and placements, and
goes through `fast_play_same`. Behind it, all hole-free:

| Fact | Laws | File |
|---|---|---|
| Landing over the piece's window | `cap_dist`, `window_land` | `Proofs/ModelLanding.bend` |
| Window read and write, placed columns | `decode_cu`, `read_cu`, `write_cu`, `put_col`, `window_place` | `Proofs/ModelWindow.bend` |
| Full rows against the per-row empties | `row_full`, `col_row`, `full_empties`; `fill_shift`, `fill_full`, `rows_at`, `pcf_out`, `span_lt`; `cells_same`, `cells_count`; `full_false`, `bit_same`, `full_word`, `mask_same` | `Proofs/ModelRows.bend`, `ModelFill.bend`, `ModelShapes.bend`, `ModelFull.bend` |
| Loss when nothing clears | `wok_put`, `top_same`, `lost_placed` | `Proofs/ModelTopOut.bend` |

All 14 `Proofs/Model*.bend` files pass the routine check, at most
2.1 CPU seconds each (rerun by the director). The independent
`--verdict` kernel was stopped at its 20-second limit on
`ModelBridge.bend` (worker), so these laws are confirmed by the
ordinary checker only.

**Third part** (branch `experiment/w1-bridge3`, integrated
2026-12-15): **`model_play_same` is proven**
(`Proofs/ModelPlaySame.bend`, with `model_play_same_holds :
PM.ModelPlaySame()`). For every model board that `M.normal` accepts
and every piece, rotation and column, the decoded model outcome is
the `G.play` outcome, clears and top-outs included. Behind the
clearing case: `good_placed`, `full_mem`, `wet_board`, `any_settle`
(`Proofs/ModelWet.bend`) and `good_put`, `lower_ok`, `unc_ok`,
`clr_ctop`, `clr_height`, `col_word`, `col_wok`, `asc_fill`,
`cnt_fill`, `allfil_k` (`Proofs/ModelWetCol.bend`). All 17
`Proofs/Model*.bend` files pass the routine check, at most 2.3 CPU
seconds each (rerun by the director). The independent `--verdict`
kernel was killed at its CPU limit on `ModelPlaySame.bend` (worker,
90 seconds), so the bridge is confirmed by the ordinary checker
only.

**Play does not keep `M.normal` as it stands.** `M.normal` checks
the per-row empties on rows 0 to 23 only, so a stray entry further
up is accepted, and a clear moves it into view:
`Examples/ModelNormalGap.bend` has a normal board (`gap_normal`)
whose successor under an upright I in column 0 is not normal
(`gap_played_not_normal`). `M.play` is not affected. The statement
to prove instead adds that the row list has at most 24 entries, and
concludes the same for the played board; a replay from a family
board meets it. Both that law and the law from a successful model
replay (`MR.wins`) to `F.wins` are proven in the next section.

### A checked model replay is a one-bag win of the game (worker-1)

Branch `experiment/w1-replay`, integrated 2026-12-15. Two laws close
the path from the cheap board model to the game's own bag check.
Both are hole-free and pass the routine check (rerun by the
director, all 22 `Proofs/Model*.bend` files, at most 4.8 CPU
seconds each).

- **`model_play_good`** (`Proofs/ModelGood.bend`): with `good(board)
  = M.normal(board)` and at most 24 entries in the row list, a
  played board is good again, clears included. Behind it:
  `fill_rows`, `fill_count`, `rows_ok_step`, `no_full_step`
  (`Proofs/ModelGoodRows.bend`), `emp_placed`, `wok_placed`
  (`Proofs/ModelGoodPlace.bend`), `emp_clear`.
- **`model_replay_wins`** (`Proofs/ModelReplay.bend`): for any board
  test `inv`, any family trie `fam` and a proof that a good model
  board accepted by `fam` decodes into `inv`, a good root with
  `MR.wins(root, steps, fam) == True{}` gives
  `F.wins(~F.every_move, ~inv, 7n, G.State{M.decode(root), 0}) ==
  True{}`. The memo of the replay is proven sound (`insert_sound`,
  `find_sound`, `decode_same`); the 128 bag masks are in
  `Proofs/ModelReplayBag.bend`.

This is the per-board premise of R6 `invariant_plays_forever`.
End to end, `record0_wins` in `Examples/ModelReplayWins.bend` is
`F.wins` for the empty board from its 4,015-move record, into the
boards that record ends on: 6.4 CPU seconds and 1.26 GB, against
173 CPU seconds for the earlier literal proof of the same bag.

The independent `--verdict` kernel does not confirm these (worker's
runs): it passes `ModelReplayBag`, stops on the CPU limit for
`ModelGoodRows`, `ModelGood` and `ModelPlaySame`, and rejects
`ModelReplay` with "no model for Children~lands", a limit on `~`
hypotheses. They rest on the ordinary checker, which is what `make
check` runs.

**What one check can hold** (director's measurement, records of
stream 017 replayed in one file, `--heavy`):

| Records | Moves | Checker CPU | Peak memory |
|---|---|---|---|
| 5 | 12,805 | 3.4 s | 0.42 GB |
| 20 | 53,435 | 10.4 s | 0.88 GB |
| 60 | 157,873 | 27.0 s | 2.25 GB |

That is about 170 µs and 13 KB a move at this size. A file
re-checks all its imports, so the proof of the root is checked in
one process and its replays cannot be spread over separately
checked files. Under the limits for a run (4 hours, 8 GiB), memory
allows about 600,000 moves (some 230 records) and time alone would
allow about 85 million (some 32,000 records, 64,000 boards). The
family has 2,314,655 records.

What it means. The game side is no longer the cost: a record is now
checked 30 to 40 times cheaper than before, with a proven bridge.
What stands between the witness and a Bend proof is the size of the
strategy against one process: a factor of about 70 in time even if
memory were solved. A proof by replay needs a family, or a shared
form of its strategy, about a hundred times smaller; otherwise the
closure of the family has to be proven for sets of boards at once.

Most of that memory is held, not waiting to be collected (director's
measurement, 2026-12-16, same three files with the collector told
the machine has 512 MB, `BUN_JSC_forceRAMSize=536870912`):

| Records | Peak memory, default | Peak memory, tight collector | CPU, tight |
|---|---|---|---|
| 5 | 0.42 GB | 0.39 GB | 3.3 s |
| 20 | 0.88 GB | 0.76 GB | 10.0 s |
| 60 | 2.25 GB (2.21 on this rerun) | 0.96 GB | 141 s (24.6 s default) |

At 60 records the tight run spends six times the CPU collecting, so
what is held is close to that 0.96 GB: some 4 to 6 KB a move, against
33 bytes of source a move. The strategy as written is the cost; a
replay proof would need its moves packed several to a literal, on top
of the factor in time.

### Decision diagrams do not compress the strategy (worker-1)

Branch `experiment/w1-diagrams`, integrated 2026-12-15. After
enumeration was closed by cost, the question was whether one move
could be checked on a whole set of boards at once. The certificate
would hold, for every set U of kinds already used in a bag, the set
L_U of boards that occur under one shared strategy, and for every
kind p and move m the part P(U, p, m) of L_U that plays m; each set
as a reduced decision diagram with one level per column (the symbol
is the column's whole word). A set-at-once check costs about one
step per diagram node, so the measure is edges of the strategy per
node of the parts' diagrams. `SHARE_DIAG=1` on `symbolic share`
builds the diagrams exactly and counts them.

| Family | Roots | Strategy rule | States | Edges | Nodes, sets | Nodes, parts | Edges per part node |
|---|---|---|---|---|---|---|---|
| 5 kinds | all 4,808 | `same` | 204,118 | 475,283 | 116,343 | 621,784 | 0.76 |
| 5 kinds | all | `low` (lowest winning move) | 218,237 | 506,079 | 120,185 | 636,688 | 0.79 |
| 5 kinds | all | `first` | 165,261 | 406,198 | 99,319 | 551,580 | 0.74 |
| 6 kinds | all 221,514 | `same` | 25,281,585 | 63,135,605 | 5,733,651 | 30,504,732 | 2.07 |
| 7 kinds | first 1,500 | `same` | 2,656,224 | 5,161,395 | 1,762,403 | 9,370,960 | 0.55 |
| 7 kinds | first 5,000 (director) | `same` | 6,811,555 | 14,082,155 | 3,533,538 | 18,813,190 | 0.75 |
| 7 kinds | first 20,000 | `same` | 16,589,436 | 37,747,919 | 6,856,631 | 37,672,319 | 1.00 |
| 7 kinds | first 45,000 | `same` | 28,135,649 | 67,364,638 | 10,226,221 | 56,861,290 | 1.18 |

Worker's runs except the marked row; the director reran the first
five-kind row (same numbers, right-to-left order) and the 5,000-root
row. Seven-kind rows are partial: the whole family does not fit
8 GiB (45,000 roots peaked at 7.24 GB).

Other orders and forms change little: on five kinds left-to-right
and right-to-left agree within 1% and centre-out is worse (0.66);
one level per row instead of per column gives 3.97 states per node
for the sets alone; sharing nodes across all parts raises edges per
node to about 2 on five kinds, 4.1 on six and 3.1 at 45,000
seven-kind roots.

The cross-check on five kinds (`SHARE_DIAG_CHECK=1`, rerun by the
director, `DIAG_CHECK`): 1,776 parts expand to 475,283 boards, all
in their set with the stored move, none twice, none uncovered; all
475,283 replayed moves land in the next set's diagram; all 41,611
last moves land in the family.

**The route is closed.** A set-at-once check needs something near a
hundred edges per node to bring 6.1 billion moves within one check.
Column diagrams give about one. The parts of the strategy share too
few column words: which move is played depends on the whole surface,
as the zone result and the rule-table result already said in other
words.

### Shape filters on the family do not leave a closed part

Question: is there a much smaller closed family inside the 4,628,646
boards, picked out by the shape of the board? One check has time for
about 32,000 records, so only a family near 60,000 boards reopens a
proof by replay.

How the family splits (my count over the list):

| Filter | Boards |
|---|---:|
| Neighbouring columns within 1 of each other | 8,990 |
| Neighbouring columns within 2 | 454,223 |
| Neighbouring columns within 3 | 1,882,333 |
| Neighbouring columns within 4 | 3,371,859 |
| No column above height 4 | 844,615 |
| Fewer than 20 cells | 626,527 |

**Smooth boards (within 2) do not close.** The plain prune of the
454,223 boards (all placements, any holes inside the bag, landings
must be in the list) ends empty: 123,163, 16,033, 46, none after four
rounds (`artifacts/director/symbolic/smooth/d2`, `symbolic-d prune -H 20
-k 127` with `PRUNE_CHAOTIC=1 PRUNE_SKY=2` on the filtered list; the
counts between rounds depend on timing, the empty end does not).
Boards up to height 4 and 5 were already refuted as whole universes.

**Nor do the boards within 3.** The 1,882,333 boards whose neighbouring
columns are within 3 of each other end empty after nine rounds:
1,170,522, 846,404, 630,267, 447,196, 258,811, 86,415, 4,676, 2, none
(`artifacts/director/symbolic/smooth/d3`; one round was cut and
resumed). So every closed part of the family has a board with a step
of at least 4 between neighbouring columns.

**The boards within 4 keep a closed part: 2,332,887 boards.** The same
prune of the 3,371,859 boards with steps of at most 4 stops by itself
after 30 rounds with the empty board in (`PRUNE_FIXED_POINT
live=2332887 root=in`, about 60 thread-hours in slices,
`artifacts/director/symbolic/smooth/d4/family.txt`). The counts start
2,921,354, 2,692,999, 2,559,527 and end 2,332,897, 2,332,887,
2,332,887. This is a closed seven-kind family half the size of the
first one (50.4%), found by one program and not replayed by the second
verifier. It is no route to a proof by replay, which needs about
60,000 boards.

**Shrinking that family by use is too slow to decide.** `PRUNE_SHRINK=0.3`
with `PRUNE_SKY=2` on the 2,332,887 boards (`symbolic/shrink/d4s30`,
nine threads, 16 slices, about nine hours): under the stored
strategies 2,307,869 of them are reachable from the empty board
(`SHRINK_OK`), so there is no small reachable core. With the 692,360
least-used end boards taken out, one full round left 1,571,313 and
the next was cut with 1,411,408 of 1,458,048 records undecided. A
round costs about eight hours here and a fixed point takes tens of
rounds, so the run was stopped by decision, undecided. The state is
kept; the same command resumes it.

**Light boards (fewer than 20 cells) do not close either.** The same
prune of the 626,527 boards ends empty after three rounds: 65,327,
1,603, none (`artifacts/director/symbolic/smooth/c20`).

What it means: the two cheapest shape cuts lose nine boards in ten in
the first round. The family leans on its rough and heavy boards, as
the earlier universes by height already showed. Whether removing
little-used boards step by step (`PRUNE_SHRINK`) gets further on seven
kinds than the 62% it reached on six is undecided: that run was
stopped for disk space inside its first round.

### Two long plan-search slices ended without an answer

Director's runs of `search-c/complete.c`, depth first, height limit 8,
logs under `artifacts/director/complete/`. Neither proves anything.

| Game | Class | Slice | Outcome |
| --- | --- | --- | --- |
| Full game (mask 127) | partner plans, two boards per subset | 4 hours, five threads | Stopped by the watchdog at the four-hour limit, past its own 3.5-hour stop, with no output. Resident memory stayed near 1 MB, so it had most likely not finished listing the plans of its first boards. |
| Six kinds without O (mask 126) | partner plans, one board per subset | 3.5 hours, four threads | `TIME_CUT`: 21,059 boards expanded, 21,056 of them ruled out, none confirmed, 22,063 discovered. |

The plan enumeration at two boards per subset is too slow for the full
game in this tool; the time check runs only between boards. The wider
class in `search-c/lattice.c` (worker-1) replaces this run.

### How the table check scales: memory is the limit

Worker-1 generated real strategy tables of rising size and checked them
(its runs; not rerun by me, logs under its worktree's
`artifacts/w1/scale/`).

| Edges | States | Literal | CPU s | Peak memory | ms per edge | Checks |
| --- | --- | --- | --- | --- | --- | --- |
| 3,726 | 1,961 | 0.68 MB | 33 | 0.93 GB | 8.1 | yes |
| 7,266 | 3,804 | 1.36 MB | 65 | 1.35 GB | 8.5 | yes |
| 25,096 | 13,311 | 4.9 MB | 199 | 3.30 GB | 7.8 | yes |
| 55,019 | 28,937 | 10.8 MB | 482 | 8.7 GB | 8.6 | proofs passed, then killed at 8 GiB |
| 55,019, 6 GiB cap | | | 536 | 5.85 GB | 9.6 | yes |
| 108,760, 6 GiB cap | 56,558 | 21.6 MB | 1,207 | 7.0 GB | 11.0 | yes |

CPU is close to linear at 8 to 11 ms per edge. Memory is what stops a
large table: the live heap is small, but the checker's collector lets
resident memory pass 8 GiB at about 55,000 edges. Setting
`BUN_JSC_forceRAMSize` bounds it at a cost in CPU. The parsed literal
itself takes 7 to 9 KB per edge. The worker's projection for one 4-hour,
8 GiB run is 200,000 to 250,000 edges, a tenth of the figure assumed
until now; nothing above 108,760 edges was run.

`scripts/gen-strategy-table.py` now writes each move as a reference to
one small definition, which cuts the literal by 23%; the committed
tables are unchanged. A landing test (`Boards.has`) costs about 5 ms on a
3,876-board set and is about a third of a check; a faster one needs
`insert_has` re-proven.

What that budget buys: about 60 boards with adaptive strategies of 4,000
edges each, or several hundred with fixed-placement plans of 130 to 450
edges each.

### A found family becomes a root proof in one command

`scripts/gen-family-proof.py` turns a family file and its strategy table
into Bend files that end in a hole-free law of type
`Branches.InfinitePlay()`. With `--mirror` the generated proof goes through
`mirrored_layers_play_forever`; without it, through
`layered_family_plays_forever`. No generated statement has a height or
hole cap.

Checked by me on the integration tree:

- Regression on the proven links. The 13 boards of layers 0 to 2 with
  the tables of links 0 and 1 (631 states, 1,966 edges) and the three
  roots of layers 0 and 1: `Proofs/WiringFamily.bend` proves
  `wiring_roots_hand_off` and passes under the heavy budget.
- Complete mode on the same data, all 13 boards as roots. This is false,
  since layer 2 does not fold back. The generated final file fails with
  exactly one error, the roots equation `zzprobe_layer0_hands_off_rooted`
  (expected `False`, observed `True`); the files were not kept.

Not rerun by me: the worker's corrupted-table test, and its variant with
the failing equation turned into a premise, in which the final law
itself checks.

The limit: the final file re-checks every table chunk in one process at
about 6.5 ms per edge, so it stays inside the heavy budget of 330 CPU
seconds up to about 45,000 to 50,000 edges. A larger family needs a
larger budget for that one file or a cheaper certificate (worker-2's
task).

### Width certificates: a cheaper proven bag check

`Tetris/WidthCert.bend` (alias `W`) and `Proofs/WidthCert.bend` (worker-2).
A certificate groups a strategy's boards by the bag mask they occur at.
Each node stores one board and, per remaining kind, a move and the
position of the resulting board in the next group. `W.check` plays each
move once and compares the result with that one stored board; only end
boards get the family test. No hash, no trie, and no height or hole cap.
The laws `width_wins`, `width_closed` and `width_handoff` conclude under
`F.every_move`, in the forms the chain consumes.

Checked by me on the integration tree: the three general files pass the
routine check; `link1_width` in `Proofs/ChainLink1Width.bend` re-proves
the statement of `link1` from a certificate and passes under the heavy
budget; the new negative control (a certificate naming the wrong landing
board) is rejected.

The worker's measurements, not rerun by me:

| Instance | Check | Edges | CPU s | Peak memory | ms per edge |
| --- | --- | --- | --- | --- | --- |
| link 1, whole file | table | 1,438 | 12.7 | 0.61 GB | 8.8 |
| link 1, whole file | width | 1,438 | 7.6 | 0.49 GB | 5.3 |
| p6 | table | 25,096 | 201 | 5.06 GB | 8.0 |
| p6 | width | 25,096 | 92 | 1.22 GB | 3.65 |
| p29, 6 GiB cap | table | 108,760 | 1,207 | 7.0 GB | 11.0 |
| p29 | width | 108,760 | 374 | 2.92 GB | 3.44 |
| p29 three times, 6 GiB cap | width | 326,280 | 1,351 | 5.53 GB | 4.14 |

So one run has verified 326,280 edges, three times the largest table run,
with memory to spare; the width check's own limit was not reached. At
about 530 edges per board for a width-two strategy that is more than 600
boards in one run. Most of the remaining cost is the checker evaluating
`Fast.play` (about 2.3 ms per edge) and `Fast.valid` (about 1 ms per
node). The proven kernel (`--verdict`) ran out of CPU on these files at
the extended budget.

`scripts/gen-family-proof.py` still emits strategy tables; it does not
use width certificates yet.

### What the most used end boards are, and why they do not close

Two measurements on the long grow run's checkpoint (949 solved roots one
bag after the empty board, 466,402 end-board uses, 135,670 distinct end
boards).

Hub test (director, native `table` mode, beam widening to 8, at most two
holes inside the bag): how many of the 949 roots can win
their bag landing only on the K most used end boards:

| K | Won | Finished with a loss | Out of budget |
| --- | --- | --- | --- |
| 1,000 | 0 | 947 | 2 |
| 5,000 | 23 | 918 | 8 |
| 20,000 | 274 | 675 | 0 |

Losses are for that search, not exact. Even a target of 20,000 boards,
a seventh of all end boards seen, serves under a third of the roots.

Anatomy (worker-3, `scripts/analysis/`; I reran `hub_predicate.py`, the
other numbers are the worker's):

| | Top 100 | Top 1,000 | Top 5,000 | Used once |
| --- | --- | --- | --- | --- |
| mean cells | 10.0 | 13.3 | 16.2 | 31.3 |
| no hole | 100% | 96% | 94% | 25% |
| mean height | 1.8 | 2.5 | 3.0 | 5.1 |
| mean bumpiness | 3.4 | 5.1 | 6.5 | 11.3 |

- The most used boards are what a bag leaves when it clears four or five
  rows: low, smooth and hole-free. `holes == 0 and height <= 3 and
  bumpiness <= 6` takes 81% of the uses of the top 1,000 and admits 2,872
  end boards, but only 20% of all uses.
- Each root's end boards span four to five cell counts. The orders that
  allow few clears leave boards of 26 to 36 cells with holes, and those
  are nearly all different: 119,142 surface shapes for 135,670 boards.
- The median root has 15% of its end boards in the top 1,000 and 39% in
  the top 5,000.
- The ranking is inflated by search order: 99.4% of the top 1,000 were
  first used in the first tenth of the run.

So the popular boards are describable, but a strategy cannot stay on
them: the adversary's bad orders push every root onto tall boards that
no other root shares. That is where the size of every family found so
far comes from.

### The proof index covers the newer laws

Worker-2, integrated 2026-12-10: `scripts/proof-index.sh` now also lists
laws whose body is a `def` of the same name in the same `Proofs/` file,
85 laws in 21 files by the worker's count, with their statements; a
query matches name, guarantee and statement. I ran the self-test
(`scripts/test-proof-index.sh`, also `make proof-index-test`): it
passes, and `QUERY=wins_every_move` finds the law in
`Proofs/EveryMove.bend`.

### What the proven kernel accepts

Worker-2 mapped `--verdict` and fixed the "no model" failures; no law
statement or parameter mode changed. Integrated 2026-12-10. I reran
`--check-only` on every touched file, the three chain files, and
`--verdict` on `Proofs/BoundaryFamily.bend`, which now passes in 2.3 CPU
seconds.

The kernel treats each `~` parameter as a constant and needs a value for
it. It takes one from a closed instance of the law elsewhere in the
checked files, or else a default guess (false, the empty list, the empty
set), and those guesses make `Covers`, `Implies`, `Lists` and `Member`
unsatisfiable. One closed instance per file fixes it
(`empty_bank_instance`, `same_test_instance`, `every_move_instance`,
`one_layer_instance`, `empty_table_instance`).

`--verdict` results reported by the worker, CPU seconds:

| File | Result |
| --- | --- |
| `Proofs/BoundaryFamily.bend` | passes, 2.4 |
| `Proofs/FamilyEntry.bend` | passes, 6.1 |
| `Proofs/LayeredFamily.bend` | passes, 13.8 |
| `Proofs/EveryMove.bend` | passes, 14.8 |
| `Proofs/MirrorFamily.bend` | passes, 264 |
| `Proofs/MirrorLayers.bend` | passes, 294 |
| `Proofs/StrategyTable.bend` | passes, 168 |
| `Proofs/TableFamily.bend` | passes, 170 |
| `Proofs/ChainLink0.bend` | passes, 268, after splitting the table check into runs of four entries (`check_take_drop`) to stay under the kernel's fixed fuel |
| `Proofs/Chain.bend` | fails after 559: `out of fuel` in an instance of `layered_family_plays_forever` |

Two limits follow. The kernel evaluates `~` arguments fully but leaves
ordinary arguments as written, so in `Proofs/Chain.bend` two `F.closed`
terms differ by an unevaluated layer and the kernel runs a bag search to
compare them; fixing that needs explicit conversion steps in the layered
laws. And link 0 costs the proven kernel about half a second per table
edge, against 6 ms for the ordinary check. A `--verdict` pass on a root
proved from millions of edges is out of reach at that rate. The goal's
gate is the ordinary check.

### The chain from layer 1 widens and dies

Worker-3 built a layer builder ([Tetris/FamilyLayer.bend](Tetris/FamilyLayer.bend),
mode `layer` of the native search): for a layer it chooses one-bag
strategies by a greedy set cover that minimises new end boards, counting
a board and its mirror once, reusing boards of earlier layers, and
requiring every new end board to win its own next bag; a second pass
tries to merge roots. Its runs from layer 1 (worker's numbers, recounted
by its own independent script, not rerun by me):

| Search limits | Layer | Roots | Tried | No acceptable strategy | New boards | Folded |
| --- | --- | --- | --- | --- | --- | --- |
| end boards height ≤ 6, holes ≤ 2 | 2 | 2 | 2 | 0 | 75 | 0 |
| same | 3 | 75 | 15 | 12 | 479 | 0 |
| end boards height ≤ 8, holes ≤ 3 | 2 | 2 | 2 | 0 | 41 | 0 |
| same | 3 | 41 | 18 | 14 | 460 | 0 |

A layer-2 root that wins adds 115 to 245 new boards; no end board is
shared between roots and the merge pass removed nothing. About four in
five layer-2 roots tried have no strategy whose end boards all win their
next bag. The failed end-board checks finished their search, but at beam
eight, so they are losses for that search and not exact. Folds are
impossible by cell count before layer 6, which was not reached.

Read with the earlier results this is the same trade as before, now
measured on the chain itself. Strategies with few end boards run onto
boards that die within two bags; strategies that keep winning spread
over hundreds of boards per root. The ten-board layer 2 of link 1 was
the minimum without the next-bag requirement on every board; with it the
minimum found is 41 to 75. A chain of small layers from this layer 1 is
not in sight, and each further link would multiply the table by about a
hundred.

### Link 1 is proven

Worker-1, integrated 2026-12-10. `Proofs/ChainLink1.bend` proves `link1`:
both boards of layer 1 win their next bag against every order, under
every rotation at every column, and land on a board of layer 2 or the
mirror image of one. The table has 473 states and 1,438 edges; my rerun
took 13.3 CPU seconds. `handoff_widen_side` widens such a link to a whole
layer list, and `mirrored_chain_from_link1` (director, `Proofs/Chain.bend`,
17.4 CPU seconds with both link tables imported) is the chain law that
starts after link 1.

Layer 2 has ten boards, six reached from one layer-1 board and four from
the other, none shared and no two mirror images of each other. All have
26 cells, height 4 and two holes. How it was chosen (worker's runs):
fixed plans end on two boards per root but all four lose their next bag;
plans with looser end limits give twelve boards of which eight lose; an
unrestricted adaptive search ends on 728 and 555 boards. A greedy
minimiser that reruns the table search with fewer landing boards
converged to the same six and four from every restart. Next-bag check
into height ≤ 6 and two holes: six of the ten win in the exact search
with at most two holes inside the bag; the other four lose there and win
only with unlimited holes inside the bag and height 14.

The frontier still starts after link 0. It moves onto link 1 when the
layer builder has shown that these ten boards can be continued.

Link proofs and the chain file now have their own list in the Makefile,
`CHAIN_ENTRIES`, checked one at a time under the heavy budget by
`scripts/check-chain.sh` as part of `make check`; the routine 20-second
budget is too small for a file that evaluates whole tables.

### Line clears are cheap in the table check

Worker-2, integrated 2026-12-10. `Fast.play` now clears rows with
`Fast.clear`, which removes each full row by one walk per column up to
the mask's lowest set bit, with no `ctz`, popcount, multiply or
subtraction. `fast_clear_same` proves
`Fast.clear(fuel, mask, board, count, done) == G.clear(fuel, mask, board, count, done)`
for every input, with `keep_same` for the keep mask; `fast_play_same`
keeps its statement. I reran the touched files: `Proofs/ChainLink0.bend`
4.9 CPU seconds, `Proofs/Chain.bend` 6.8, unchanged, since only 22 of
link 0's 528 edges clear a row.

The worker's per-edge measurements (96 copies against a baseline, not
rerun by me):

| Edge | Before | After |
| --- | --- | --- |
| no row cleared | 3.6 ms | 2.9 ms |
| one row | 9.7 ms | 2.9 ms |
| two rows | 15.4 ms | 3.7 ms |
| four rows | 28.4 ms | 3.5 ms |
| height 12, three rows | 24.6 ms | 4.9 ms |

So an edge now costs 3 to 5 ms of play whatever it clears, plus lookups.

### Layers up to mirror

[Tetris/MirrorLayers.bend](Tetris/MirrorLayers.bend) and
[Proofs/MirrorLayers.bend](Proofs/MirrorLayers.bend) (worker-3,
integrated 2026-12-10):

- `wins_every_move_mirror`: with a mirror-blind landing test, a state
  that wins under every rotation at every column has a mirror image that
  wins too. Proven by direct induction with `play_mirror` and
  `played_is_candidate`; `F.every_move` does not need to commute with the
  mirror.
- `mirrored_layers_play_forever`: layers, the first holding the empty
  board, each handing off onto a board that is in some layer or whose
  mirror image is, imply `Branches.InfinitePlay()`. `handoffs_cons` and
  `handoff_widen` assemble links.

[Proofs/Chain.bend](Proofs/Chain.bend) now also has `link0_mirrored` and
`mirrored_chain_from_link0`, and the frontier applies the latter. Its
second hole is weaker than before: a handoff may land on the mirror
image of a listed board. The frontier checks in 7.4 CPU seconds with two
holes.

The worker's proof of the main law was correct but made the frontier
exceed its limit when the layers contain a hole: its board list was
written as `ML.all_boards(layers)` where `closed_append` produces the
join that this unfolds to, and converting one `F.closed` term into the
other with concrete first layers runs a bag search. The body now writes
the join explicitly (`sides_cover_joined`). Rule of thumb for this
codebase: two `F.closed` or `F.wins` terms in one proof must be
syntactically the same term.

### Link 0 is proven and the frontier is a chain

Worker-1 and the director, 2026-12-10.

- [Tetris/Chain.bend](Tetris/Chain.bend) holds the layers as literal
  board sets. Layer 0 is the empty board; layer 1 is the two end boards of
  the five-lane opening, each with 18 cells, height 4 and two holes.
- [Proofs/ChainLink0.bend](Proofs/ChainLink0.bend) proves `link0`: the
  empty board wins its first bag against every order, under every
  rotation at every column, and lands in layer 1. The strategy is a
  158-state, 528-edge literal table checked by `T.check`. I reran it on
  the integration tree after the faster check landed: 4.1 CPU seconds.
- [Proofs/Chain.bend](Proofs/Chain.bend) (director): `link0_widened`
  and `chain_from_link0`, which leaves only the handoffs of layer 1 and
  of the later layers as premises.
- The frontier file uses `chain_from_link0`. It checks in about five CPU
  seconds and reports two holes: the later layers and their handoffs.

How layer 1 was chosen (worker's runs, not rerun by me): 17 distinct end
sets of first-bag plans, two to eight boards each, were tested with the
exact search (all placements, at most two holes inside a bag, end boards
within height 6 and two holes). Seven sets passed, ten had a board with an
exact loss for that class, including both other two-board sets. Equal
five-minute walks from three passing sets left 14.0% of processed roots
unsolved for the opening pair, 16.6% for the smoothest four-board set and
12.6% for the eight-board set. A ten-minute walk from the pair alone:
2,586 roots, 479 unsolved (18.5%). These are search results under search
limits; they do not show that layer 1 can be continued forever.

The native search now has a `table` mode that prints a winning strategy
as state, piece, move and successor rows, and
`scripts/gen-strategy-table.py` turns them into the literal trie. Without
a plan hint the search from the empty board ran out of a four-million
node budget before landing exactly on the pair; link 0 was found with the
opening plan as a hint. Plain adaptive strategies end on 400 or more
boards and need tables of about 4,000 edges per root.

### The table check is about three times cheaper

Worker-3, integrated 2026-12-10; no law statement in
`Proofs/StrategyTable.bend` or `Proofs/TableFamily.bend` changed.

- Lookups: a one-pass hash with the same values, a trie walk on the hash
  bits, a bit-count `owed`, and one reply lookup per state shared by its
  pieces (lemma `drawn_key`).
- [Tetris/FastPlay.bend](Tetris/FastPlay.bend) and
  [Proofs/FastPlay.bend](Proofs/FastPlay.bend): `fast_play_same` proves
  `Fast.play(turn, rotation, column) == G.play(turn, rotation, column)`
  for every input, with `height_same`, `lost_same`, `draw_same` and
  `valid_same`. `Fast.play` still calls `G.full_rows` and `G.clear`, so
  an edge that clears lines is no faster.
- `T.check` calls `Fast.play`, and the table laws are re-proven through
  `fast_play_same`.

My reruns on the integration tree: `Examples/StrategyTable.bend` checks
in 4.3 CPU seconds (12.7 before), the joined split example in 5.1, the
lifted example in 4.4. The worker measures 5.7 ms per edge net of
imports, against 18.7. At that rate a 4-hour run holds about 2.5 million
edges of the example's kind; tall boards and clears cost more.

### The search widens step by step and can be exact for a placement class

Worker-2, integrated 2026-12-10. `BEAM` may be `wB`: beams 1, 2, 4, …
up to `B` (`w0`: up to all placements), each stage with the full budget,
first win returned, with a larger memo. `MID` may be `M/I`: `I` limits
the holes of every board entered inside a bag. With `w0` and `M/I` a
finished search with no win is a real "no" for that class (height inside
the bag ≤ M, holes inside the bag ≤ I, end board in the universe).
`sample` now prints `out_of_budget` and `finished_lost` separately. The
old mode is unchanged: I reran the six changed files' checks, and the
worker reports the old beam-4 sample reproduces 28 of 200 exactly.

First-round survival of 200 boards per universe with the exact search
for holes inside a bag ≤ 2 (my runs on the merged code, budget
2,000,000, no root out of budget):

| Universe | Boards | Won |
| --- | --- | --- |
| height ≤ 2, holes ≤ 1 | 127,423 | 9 (4.5%) |
| height ≤ 3, holes ≤ 1 | 4,323,393 | 18 (9%) |
| flat, height ≤ 4, bumpiness ≤ 6, cells ≤ 24 | 341,271 | 15 (7.5%) |
| flat, height ≤ 4, bumpiness ≤ 8, cells ≤ 28 | 2,196,407 | 42 (21%) |
| flat, height ≤ 5, bumpiness ≤ 8, cells ≤ 30 | 3,532,785 | 67 (33.5%) |

The worker's runs on the same flat sample: beam 4 wins 28, `w8` wins 65,
and `w16` and `w0` without a hole limit run out of budget on the other
135. On 200 well boards: beam 4 wins 10, `w8` 26, exact with ≤ 2 holes
26, with ≤ 3 holes 33. So the beam-four numbers understated survival
two to three times, and survival rises with the size of the universe,
but two boards in three still lose their first round in the largest
universe tried. The exact search runs at 12 to 15 roots per second on
eight threads, so a full exact prune of a universe of millions is a
multi-day run.

### Any candidates lift to every move

[Proofs/EveryMove.bend](Proofs/EveryMove.bend) (worker-1, integrated
2026-12-10; I reran both files): `played_is_candidate` shows a move that
plays is one of the forty of `F.every_move`; `wins_wider` lifts a won bag
to any candidate function that lists every playing move;
`wins_every_move` and `closed_every_move` are the case of
`F.every_move`. A link proven with its own strategy table therefore
holds for the frontier's candidate function, and separate links
combine. `Examples/EveryMove.bend` lifts the example table's first-bag
win in 14.1 CPU seconds, the cost of the table check alone.

### Where a table edge's 24 ms goes

Worker-3 profiled the checker on throwaway files (nothing committed;
its numbers, not rerun by me). Per call, checker CPU:

| Step | ms |
| --- | --- |
| `G.play` on the example's low boards, no clears | 8 to 11 |
| of which `place_window` (four `G.height` by `U32.log2`, shifts by up to 28) | 5.3 |
| `G.play` on tall boards or with clears | 22 to 25 |
| `T.lookup` of the move (hash 4.8, trie walk 2.6) | 7.4 |
| `T.has` of the successor | 7.4 |
| `T.owed` of the successor key | 2.3 to 3.0 |
| per state: seven `G.draw` and `P.node_valid`, per edge | about 4.6 |

The play is 35 to 40% of an edge. With unproven prototypes the example
check fell from 15.0 CPU seconds to 11.1 with a faster play alone, 9.9
with faster lookups alone, 5.8 with both and about 5 with one move lookup
per state and bit-level draws: about three times cheaper in all. A
prototype law `height_same: for x: U32 {F.height(x) == G.height(x)}`
checks in 0.7 CPU seconds by splitting the word into its bits, so the
faster play can be proven equal to `G.play`; the `ctz` in `clear` needs a
separate word lemma.

### Layered families: one handoff per layer

[Tetris/LayeredFamily.bend](Tetris/LayeredFamily.bend) and
[Proofs/LayeredFamily.bend](Proofs/LayeredFamily.bend) (worker-1,
integrated 2026-12-10; I reran the three files, each about one CPU
second) let the closed-family obligation be stated layer by layer.

- `L.handoff(~cands, ~into, from)`: every board of `from` wins one bag
  and lands where `into` accepts.
- `wins_mono`, `closed_mono`: a won bag stays won under a weaker landing
  test. `closed_append`, `layer_has`, `handoffs_cons` assemble links.
- `layered_family_plays_forever`: a list of layers, the first holding the
  empty board, each handing off into some layer of the list, implies
  `Branches.InfinitePlay()`.
- `two_layer_family_plays_forever`: the same with the two links as
  separate premises, `step` into the second layer and `fold` back into
  either.

The chain I first asked for, each layer into the next one in a run-time
list, cannot be written: a `~` argument must be closed at compile time,
so a recursive definition cannot hand each link its own next layer. The
delivered premise is weaker (into any layer), so the law is stronger, and
a link proven into one named layer lifts to it by `closed_mono` and
`layer_has`. Exact per-link chains exist only for a fixed number of
layers.

The worker reports that `--verdict` rejects `wins_mono` because the
proven kernel has no model for a `~` proof parameter. Every reduction on
the path (R2, R3) has such parameters. `make check` and `make frontier`
use the ordinary check; whether `--verdict` can ever pass on the root is
open and I have not tested it.

### Table form of the two-hole reduction, cheap hash, and what a split check costs

Worker-1, integrated 2026-12-10; I reran every touched file on the
integration tree.

- `Tetris/BoardSet.bend` now hashes with the shift, add and xor fold of
  the strategy table. The five board-set laws are unchanged. The worker
  measured one `Boards.has` in the checker at about 94 ms before and
  16 ms after; I did not rerun that measurement.
- [Proofs/TableFamily.bend](Proofs/TableFamily.bend):
  `table_closed_family_plays_forever` takes a table and a board set
  `rest`, the flat check `T.check` with the family test of
  `Boards.insert(rest, G.empty())`, and `T.roots` over that family's
  boards, and concludes `Branches.InfinitePlay()`. It composes R3 with
  `table_closed`.
- `check_split` in `Proofs/StrategyTable.bend` joins two half checks into
  `T.check` given `T.entries(table) == List.append(xs, ys)`.

A split check does not make the final file cheaper. Checking a file
re-checks every file it imports: the two halves of the example table
cost 6.9 and 7.4 CPU seconds alone and the file that joins them 12.5.
So the whole closure check is paid in the one process that checks the
frontier file. At the 4-hour run limit and about 20 ms per edge that is
about 700,000 table edges in total, for every state of every member's
bag. Unless an edge gets cheaper, a family must stay in the hundreds of
boards.

### Round 9 gate and the long grow run

`make frontier` on commit 55e075db: 385 entries pass and the gate reports
`FRONTIER OK: 2 open leaves, 2 holes, no other error`
(log `artifacts/director/make-frontier-55e075db.log`). `--verdict` was
not run on the files added in this round.

The minimal-additions grow run (height ≤ 6, holes ≤ 2, beam four, fifo)
was resumed from worker-2's 943-root checkpoint on eight threads and
stopped by the director after 89 minutes to free cores. It processed
3,824 further roots at about 0.7 roots per second. Members rose from
137,190 to about 793,000. New members per root fell from about 300 to
about 125; 464 roots (12%) won using existing members only and 684 (18%)
died. The first run's fall from 481 to 53 new members per root came from
its roots all lying next to the empty board. At this rate the queue
grows without bound in any run this machine can hold.

### Strategy tables: one play per stored edge

[Tetris/StrategyTable.bend](Tetris/StrategyTable.bend) and
[Proofs/StrategyTable.bend](Proofs/StrategyTable.bend) (worker-1,
integrated 2026-12-10) replace the recursive bag search by a flat check
over a hashed trie keyed by state, each key holding one move per
available piece.

- `T.check(~mem, table)` plays each stored move once. A successor with an
  exhausted bag must be a landing (valid, board in the family) and its
  parent must owe exactly one placement; any other successor must be a
  key owing one fewer.
- `table_wins`, `table_entry` and `table_closed` turn a passed check into
  `F.wins` and `F.closed` for the candidate function `T.moves(table)`.
- `check_append` joins checks of two entry lists, so a table can be
  checked in several files.
- `table_family_plays_forever` feeds these into R2.

Keys are normalised (an exhausted bag is stored as a full one). The
worker corrected my brief: "successor is a key, or is exhausted" would
have let an exhausted non-landing pass, so the check counts owed
placements per edge.

I reran the three files on the integration tree: all check, the example
in 12.9 CPU seconds. The example is a first-bag strategy from the empty
board with an accept-all family test: 196 keys and 620 edges, about
20 ms per edge with both lookups. The same bag as a tree is 13,699
plays, and the every-move search took 207 CPU seconds.

Two costs the worker measured and I have not rerun: the multiplying hash
of `Tetris/BoardSet.bend` costs about 45 ms per hash in the checker, and
a table built by `T.from_list` is rebuilt in every template instance, so
tables must be written as literal tries. The board-set hash is still the
multiplying one and will dominate a family test at each landing; it
needs the same shift-and-xor replacement before F2 is evaluated.

### Entry follows from closure: two holes left

[Proofs/FamilyEntry.bend](Proofs/FamilyEntry.bend) (worker-3, integrated
2026-12-10 with two proof steps rewritten by the director) proves

- `wins_same_draws`: two states with the same validity bit and the same
  seven draws win the same positive depths;
- `fresh_bag`: `State{board, 127}` and `State{board, 0}` win the same
  positive depths, since `G.draw` refills an exhausted bag;
- `closed_member_wins`: a closed list gives a won bag for each listed board;
- `closed_family_plays_forever`: for any board set `rest`, closure of
  `Boards.insert(rest, G.empty())` under any candidate function implies
  `Branches.InfinitePlay()`. No entry and no covering premise.

The frontier file now has two holes: `rest` and `closed`. The first bag of
the new game is the empty board's row of the closure check.
`make frontier-only` reports two open leaves and two holes.

The worker's first proofs of `fresh_bag` and of the entry step were
correct but made the frontier check run past 330 CPU seconds. The checker
re-checks a law's body for each template instance, here with the concrete
candidate list. A `{==}` across two `F.wins` terms, or a `%` rewrite inside
one, then normalises a whole bag search. Both steps now compare the states
through their draws on abstract states and chain with `Equal.trans`; the
frontier checks in under two CPU seconds.

### Mirror symmetry of the game up to a won bag

[Tetris/Mirror.bend](Tetris/Mirror.bend), [Proofs/Mirror.bend](Proofs/Mirror.bend)
and [Proofs/MirrorFamily.bend](Proofs/MirrorFamily.bend) (worker-3,
integrated 2026-12-10) prove, for every board, piece, rotation and column:

- `play_mirror`: `P.play_move(M.turn(turn), M.move(M.current(turn), move)) == M.outcome(P.play_move(turn, move))`,
  with no fit hypothesis. The older reflection laws mapped a column that
  does not fit to column 0 and needed the placement to fit; `M.move`
  keeps such a column, so both sides are `Invalid`.
- `draw_mirror` and `valid_mirror` for `G.draw` and `P.node_valid`.
- `wins_mirror`: `F.wins(~cands, ~mem, depth, M.state(s)) == F.wins(~cands, ~mem, depth, s)`
  at every depth, when the candidate lists commute with the mirror in
  order (`Commutes`) and the family test cannot tell a board from its
  mirror (`Invariant`).

All three files pass the routine check on the integration tree
(`./scripts/check.sh FILE --check-only`), and `make frontier-only` still
reports three open leaves. The worker reports that `--verdict` on
`Proofs/MirrorFamily.bend` hit the 20-second CPU limit; I have not rerun
it with a larger budget.

Not yet done: `F.every_move` is one fixed list, so it does not satisfy
`Commutes`; a candidate function built from a strategy table can. No law
yet turns "one board of each mirror pair is checked" into
`F.closed` for the whole family. That wiring waits for the strategy
table.

### Board set with proven lookup

[Tetris/BoardSet.bend](Tetris/BoardSet.bend) is a persistent set of boards:
a binary trie over the bits of a 32-bit hash of the ten columns, with one
board per leaf in the usual case. Every lookup ends in an exact ten-column
comparison, so the hash affects speed and never the answer.
[Proofs/BoardSet.bend](Proofs/BoardSet.bend) proves `has_sound` (a positive
lookup implies linear `P.member` of the exhausted-bag state among the
stored boards), `has_member`, `insert_has`, `insert_keeps` and
`from_list_has`, for every value of the type. A general converse of
`has_sound` is false for hand-built tries and is not claimed.

The three entries pass the routine check in at most two seconds each on
the integration tree. The worker reported, and I did not rerun, a native
benchmark on one thread: at one million boards about 600 thousand inserts
and 440 thousand lookups per second, 212 MB peak, about 210 bytes per
board. `make board-set-bench` reruns it.

### Certified move selection and phase policies

The full and reduced catalogs return the same successful outcomes,
including the complete successor and cleared-line count. The
short-circuit horizon oracle agrees with the original full-catalog
operator at every horizon under canonical admission. The placement
certificate checks one successful depth and failure one step deeper
across the whole reduced catalog. Its theorem covers every legal move.
A separate law establishes that a move into a checked closed family
satisfies every finite horizon under canonical admission.
The horizon simulation theorem, reflection equivalence and full-versus-
exhausted bag equivalence preserve finite survival under their
respective admission premises. The 35-layer policy checker verifies
each handoff, the wrap to the first layer, and a separate entry plan
when supplied. A concrete inhabited cycle remains open.

The native four-row, two-hole opening comparison used a ceiling of ten
future placements after the visible drop. It agreed across all seven
first pieces. S and Z have an exact value of nine future placements.
The full turn checker accepted the S-first placement at nine.
The other five pieces reach the ceiling. Each root query can expand
multiple future states. In the tested run, the descending reference
made 60 root queries, the hinted interval search made 82 with a hint
of nine, and the orbit-filtered reference made 56. The alternate hint
increased work on this panel. Orbit filtering removed four queries
for T. The reference and orbit runs took roughly 83 to 87 CPU seconds,
with no observed runtime gain. See the reference for reproducing
the runs and interpreting the ceiling.

The ordinary proof checker and its negative controls cover the new
entries. Optional BendTT runs for action coverage and the phase policy
reached the 90-second CPU cap, leaving those independent verdicts open.

### Renewal bounds and exact phase elimination

The fixed-suffix checker transports an impossibility result to the exact
online horizon. A legal I-then-O shaft example exercises a positive
refutation. A deliberately absent first reveal exercises the inconclusive
path. For all 17 S-opening representatives in the four-row, two-hole
arena, one ten-draw suffix exposed to the player found zero refutations.
The adaptive oracle refuted all 17 at the same depth. The fixed check
used under 0.01 reported user CPU seconds and the adaptive run used
20.71 user CPU seconds. The two checks answer different questions.
The bag-subset theorem checks through the last draw of the smaller
remaining bag for arenas whose admission is preserved by that change
of mask on the same board.

The checked seven-drop deficit law rejects every clean destination
from a start whose overhang rows have more than 28 missing cells. A
synthetic admissible residue-eight board with six rows and two holes
exercises the cutoff. Across the 629 archived residue-eight draw-seven
starts, the maximum deficit was 11 and the filter rejected zero. A
deterministic prefix of one million archived height-six, one-hole
residue-eight records had maximum deficit 45 and rejected 179,818
against any clean destination. The prefix is preserved under
artifacts/safety-proof and has SHA-256
a6fc3ab330bebaa176457e05ca37c47f688e2a9ce677fb3d78308b2fdb9dc289.
Its native scan took 2.48 seconds wall, 2.43 seconds CPU and about
2.34 MB peak RSS. The existing exact inverse into the six historical
residue-six anchors already eliminates that fixed handoff. A geometric
explanation covering its low-deficit starts stays open.

The exact phase solver passes the one-row phase-zero fixture, which
includes both raw fresh-bag representations of empty and eliminates
both at period 35. A separate two-entry fixture requires a second
elimination pass after the first removes a destination. The laws
prove stabilization, closure, maximality, and the consequence of an
empty result within any supplied catalog. Catalog coverage and
tractable exact passes for the wider six-row, two-hole envelope remain
open.

The ordinary Bend checks pass. The optional BendTT kernel reports
unsupported proof dependencies for the fixed-suffix and bag survival
entries. The handoff budget and exact phase entries reached the
90-second CPU cap without a verdict.

### Ranked boundary certificates

The [loss-rank law](Proofs/LossRankLaws.bend) checks a finite
adversarial bound from one legal reveal per state and strictly
descending ranks on every admitted reply. Under four rows and two
holes, Bend and Rust replayed the same rank-11 empty-board loss
certificate covering 115,041 states. Both replays rejected a missing
reply and an invalid piece. The final certificate is
`artifacts/boundary-proofs/loss-4-11-final.txt` with SHA-256
`caebb61935b0df536dcc5e116b1dd4e8b92bac95ee64a40863e39c38cf0dacfd`.

At six rows and two holes, the 35-placement query from empty reached
a 90-second wall cap in Bend. The canonical memoized check reached
20 million expansions in 38.20 seconds wall and 33.58 seconds user
CPU, with 3,433,512,960 bytes peak RSS. Both outcomes are unknown.
The existing checked policy guaranteeing 30 placements still stands.

The [buried-gap laws](Proofs/HandoffBarrierLaws.bend) prove that a
covered hole blocks its own row from clearing on the next drop.
A floor gap with an occupied cell immediately above it persists
through a successful clear-free history. When rows do clear, the
covered hole survives and shifts down by the number of clears beneath
it. This also checks against the actual successful successor. In the
historical inverse layers into the six residue-six anchor classes,
the state after L and J has O, I, S, Z and T remaining. Across the
974 distinct boards with a successful first reply into the
four-draw layer, the five reveal supports are pairwise disjoint.
They contain 20, 86, 198, 198 and 472 boards respectively. Therefore
each such board can sustain exactly one possible next reveal toward
this target. The [two-reveal law](Proofs/LossRankLaws.bend) transfers
pairwise incompatibility to the finite horizon. The archived reverse
layers agree between Bend and Rust. Among the 960 distinct skylines,
only two appear in more than one reveal support. They are mirror
images. On one, moving the single hole from the sixth column to the
first changes the supported reveal from S to T. The mirrored case
changes Z to T. A standalone shape classification explaining the
disjoint supports remains open. The audit receipt is
`artifacts/boundary-proofs/anchor-reveal-overlap.log`.

The [recovery-rank law](Proofs/RecoveryRankLaws.bend) certifies bounded
arrival at a target set under one selected response per available
draw. A [literal certificate](Examples/RankedRecovery.bend) checks
the final I recovery into the empty bag boundary. A separate law
requires spending at least one placement before returning to a core.
The literal empty target passes the entry test at depth zero and fails
a one-drop renewal check. An actual recurring core and universal entry
from empty remain open.

The [cross-engine panel](Examples/RunBoundaryBridge.bend) matched
all 896 bag-mask/reveal cases and all 162 legal placement
representatives on each of 260 boards. It compared 42,120 resulting
placements, including 3,016 top-outs and 25 successful placements
that cleared lines. The placement cases check complete successor
boards and masks, including final draws and refills. The bridge uses
the existing mapping for the vertical J rotations. General transition
correspondence remains open.

The ordinary Bend entries pass. The independent BendTT backend does
not handle the ranked entries' proof dependencies. The geometric entry
reached the optional 90 CPU-second limit.

### Return branches for the infinite-play proof

The earlier opening formulation put the actual new game into the core
and checked entry by membership. Its opening row needed a positive-length
return. The
[branch composition](Proofs/ReturnBranches.bend) handles a core state
one reveal at a time, assembles the checked branches into the existing
return bank, and proves that one assembled bank covers every finite
prefix given checked renewals and entry. A
[literal branch](Examples/ReturnBranches.bend) from the
search places the last I vertically, clears four lines, and lands in the
exact exhausted-bag target. The horizontal mutation fails.

A six-row, two-hole inverse experiment used the archived residue-zero
target with 37 reflection classes (74 oriented boards, SHA-256
`4daa74d81685a34a082bf3e995edfac3ced730433cfb907b185def73f0538afe`).
The complete six-reveal layer had no state at masks 63, 95, or 125.
An adversarial first J, L, or I respectively leaves one of those masks,
so no bag-boundary start can guarantee this one-bag handoff to the
fixed target within the envelope. Expanding to the 40-class archive
(80 oriented boards, SHA-256
`a1178eb4a7e54472e82fe010b9157ff870a5e23b607baf24474bc3c2f2f00dd3`)
increased the six-reveal layer from 222 to 236 states and left all
three masks empty. Given the saved five-reveal layers for the
37-class target, an independent Bend run re-enumerated the physical
predecessors for the three missing masks and found zero that covered
every available reveal. The earlier inverse layers came from the
native search.

Conditioning on O instead gave 20 boundary sources and eight distinct
afterboards. Independent Bend and Rust replay on the six-draw
continuations matched all 1,288 decisions and both exact target
endpoints. A two-bag query from packed source `(12739,17567808)` into
the wider 1,945-class residue-eight target reached 25 million
expansions without a verdict. From the actual empty board, conditioning
on I or T gives a safe first bag into that 1,945-class residue-eight
target. The canonical search resolved all seven first reveals. I and
T supplied policies with 850 and 798 decisions and 60 and 42 exact
endpoints respectively. Bend and Rust independently replayed their
six-draw suffixes and matched every endpoint. Bend checks both first
placements from the actual initial state. The first O, S, Z, L and J
cannot force this handoff within one bag under the six-row, two-hole
cap. All five also fail for the archived 2,064-class residue-eight
target. The two-bag O, S and L queries from empty into an archived
48,264-board residue-six target stopped at 12 million expansions
each. The two-bag handoffs and recurrence remain open.

Each five-row, two-hole query at
horizons 14, 17, 21, 28 and 31 reached its six-million-expansion cap.
The searches remain inconclusive. Receipts are in
`artifacts/infinite-core-search.bbxi8M`.

### Two endpoints after the first bag

The [opening](Proofs/BagOpening.bend) assigns separate columns to Z/T,
I, S, O and L/J. The two shared groups choose a placement from the
revealed piece and the remaining bag. Every legal order stays within
five rows and two holes. Of the 5,040 orders, 2,520 reach each of the
following column vectors with an exhausted bag. The two endpoints
depend on which of Z and T arrives first.

| First of the pair | Settled columns, left to right | First adversarial reveal in the rank-12 certificate |
| --- | --- | --- |
| Z | 15, 6, 7, 2, 1, 1, 1, 1, 7, 1 | T |
| T | 6, 15, 7, 2, 1, 1, 1, 1, 7, 1 | J |

BendTT also verifies the multiplicities from `Game.init()` using a
[weighted population at each draw](Examples/OpeningPopulation.bend).
It checks all seven steps and rules out a 2,519/2,521 split even though
that split would preserve the total. For an arbitrary continuation draw,
the first-loss numerator from empty is exactly 2,520 times the sum of
the two endpoint numerators. Each endpoint can use its own online
continuation. BendTT checks that the combined tail series vanishes at
every offset exactly when each endpoint policy survives every legal
suffix. The general [transfer proof](Proofs/FirstLossOpening.bend)
and the concrete certificate run with `make verify-first-loss-opening`.

Native Bend and canonical Rust agreed on all 528 distinct opening
decisions. An independent Bend return-tree replay accepted the exact
target and rejected a one-cell mutation. Ordinary Bend checked the
first-bag entry to the two endpoints. The
independent BendTT kernel checked the 528 successful transitions and
the unavailable draws at all 160 internal states in batches. Its direct
check of the full recursive lemma exhausted its reduction fuel.
The same two game engines checked
9,459 decisions for a full next bag from both endpoints and agreed on
all 1,954 ending boards. The layout was selected after testing 120
orders of the five column groups for a second-bag continuation.

Of those 120 layouts, 37 gave positive canonical searches from both
endpoints for the second bag. For each of those 37, a separate exact
horizon search found at least one endpoint losing within 12 more
pieces at six rows and two holes. Each of the other 83 already had a
losing endpoint within seven more pieces. Thus reordering these five
groups alone caps the universal guarantee at 18 pieces. The selected
layout attains that bound.

At six rows and two holes, canonical adversarial search accepts 11 more
pieces from each endpoint. A separate replay enumerated all legal draws
and reconstructed the physical moves for 222,330 and 198,619 decisions
in the two surviving policies. Each endpoint also has a rank-12
refutation. Bend and Rust
verified all legal in-envelope replies in the respective 1,505- and
7,281-state certificates and Bend rejected each certificate with its
root deleted. Thus the best guarantee with this opening and these caps
is exactly 18 pieces from empty. The fixed opening restricts only the
first seven moves. The refutations cover every later placement.

The two endpoints also admit a smaller second-bag handoff. The
48,264-board archived residue-six target failed for both endpoints.
Searching among boards reached by the opening instead gave the following
results under the same six-row, two-hole cap.

| Second-bag target | Exact boards reached | Checked second-bag decisions | Four more draws from every board |
| --- | ---: | ---: | --- |
| Initial policy | 1,954 | 9,459 | Unchecked for the full set |
| Trim for handoff alone | 34 | 2,431 | 14 pass, 20 fail |
| Trim for handoff and four more draws | 53 | 3,260 | All 53 pass |

Rust and native Bend independently replayed both smaller policies. Both
engines checked all four-draw suffixes on the 53-board target. Removing
any individual board from that target breaks the second-bag guarantee
from at least one of the opening endpoints. Canonical search and a separate
exhaustive hard-drop replay agreed on all 53 deletions. The [subset
law](Proofs/PhaseSearchLaws.bend) extends each refutation to every smaller
subset. Thus this set is inclusion-minimal for this handoff. The least
number of boards among all alternative targets is unknown. The receipts
are in `artifacts/bag-opening.Cdc6Vg/compact-strong`.

Changing either cap improves the bound. Canonical search found 14 more
placements from both endpoints with seven rows and two holes and also
with six rows and three holes. These are finite search results. The
[open theorem](Proofs/InfinitePlay.bend) uses the standard game and
still needs a recurrent family safely reachable from both endpoints. Evidence,
search tools, policies, and loss certificates are under
`artifacts/bag-opening.Cdc6Vg`.

The [composition law](Proofs/ReturnGraft.bend) allows each opening
endpoint to reach the recurring core at a different time. The [period
law](Proofs/BoundaryReturnPeriod.bend) shows that a return between either
pair of these 18-cell endpoints consumes a multiple of five bags. Its
specialization to the two endpoints also passed the independent kernel.
The [reflection law](Proofs/ReturnSymmetry.bend) reduces seven reveal
responses to five where the source equals its mirror and the target is
closed under reflection. Neither endpoint mirrors to either member of
this pair. The ordinary Bend checker accepted all three proof modules
and their examples. Independent checking of composition exhausted kernel
fuel in a choice lemma, and the reflection proof uses a higher-order
premise outside the exporter’s supported fragment. The top-level
infinite-play statement reports exactly the four outstanding
[witnesses](OBLIGATIONS.md).

### Bag-boundary families with independent holes

A deterministic sweep tested 1,672 distinct four-board families at
six rows and two holes. Six had a common one-bag policy and passed
separate replay of all 5,040 bag orders on every variant. For example,
the asymmetric residue-six family has fixed column masks
`1,0,0,0,0,0,0,1` and independent choices of 5 or 6 in each of the
last two columns. None of its four boards are horizontal mirrors of
another member. The shared solve and replay for this family is
recorded in `artifacts/bag-family/asymmetric-one.log` at 0.11 wall
seconds, 0.11 user CPU seconds and 3.08 MB peak RSS on Apple Silicon.

None of the six families had a shared two-bag plan, including when
the variants could clear different rows. The synchronized one-bag
search also found no policy merging all four variants into an
identical board at the end of every order. These are results about
common placements across the four variants. Strategies observing
the concrete board can use different placements. The separate two-bag
search hit its 45-second family cap in all six cases. Reachability
from empty and recurring family closure remain open.

The landing, independent-row, and common-mask column product laws
pass ordinary Bend and the optional BendTT kernel. A literal horizontal-I counterexample
shows that moving a single buried hole with an unchanged skyline
can change which rows clear. The native search still enumerates
the four boards. Full-bag symbolic transport and measured runtime
savings remain open. The final sweep and follow-up receipts are
`artifacts/bag-family/final-sweep.tsv` and
`artifacts/bag-family/final-followup.tsv`.

### Native value learner

The initial [value learner](REFERENCE.md#learned-value-model) implemented a
residual F32 MLP, explicit backpropagation and Adam, ordered gradient accumulation,
chance-aware PUCT, parallel CPU actors, and checkpoint resume. The independent
scalar reference matched all 22,145 gradients to 1.09e-8 maximum
absolute error and the weights after two updates to 2.59e-8.
Fixed-batch loss fell from 0.694090 to 0.605942, with a theoretical minimum of
0.605939. A split batch matched the unsplit update exactly. Changing microbatch
width across a checkpoint and resume produced byte-identical learner state.
A 432-sample actor round also produced identical checkpoints at microbatch
widths 7 and 1,024.
Four serial and parallel actors produced identical complete replay records.
The new laws passed the independent BendTT kernel for both training proof entries.

On the M1 Pro, the sparse first layer preserved the numerical reference,
paired training checkpoints, and search receipts. Across three runs of
576 fixed-turn evaluations on one CPU thread, median user time fell from
2.99 s to 1.18 s against the initial dense first layer. Two paired one-thread
search runs with four actor seeds, a 24-piece cap, 32 simulations per turn
and depth four used 7.62–8.06 s dense versus 3.98–4.08 s sparse in user time.
Peak RSS for those search runs was 2.54 MB dense and 2.59 MB sparse.
The 48-evaluation Metal smoke matched the eight-thread CPU checksum.
It took 12.27 s wall time versus 0.07 s on CPU. The 288-evaluation Metal run
hit its 45 s trial cap. Search and training use CPU workers.

On four held-out seeds starting at 470310 with a 64-piece cap, 48 simulations
and depth four, untrained PUCT averaged 25.5 placements. PUCT after four
heuristic warm-up rounds averaged 25.0, and direct heuristic play averaged
63.25. The learned policy has yet to improve on the heuristic. The exact
verifier rejected an incomplete score-selected support. No checkpoint has
supplied a closed support with new-game entry.

#### Actor waves and 256-piece episodes

Actor waves make the games per Adam update independent of the number of
concurrent actors. A matched M1 Pro trial used four waves of eight actors,
a 256-piece episode cap, 48 simulations per turn, depth four and microbatches
of 32 samples. Its 32 games produced 843 samples and 38,928 simulations.
Replacing per-coefficient continuations in the dense and sparse dot products
with direct tail calls reduced one-thread wall time from 49.98 s to 4.46 s
and user CPU time from 49.12 s to 4.35 s. Peak RSS was 10.5 MB before and
10.6 MB afterward. The episode receipts and checkpoints matched byte for byte.

On the same 32 games, 32 waves of one actor took 4.54 s on one thread.
Configurations with two, four and eight runtime threads took 12.14 s,
11.20 s and 10.41 s with two, four and eight actors per wave, respectively.
All configurations produced identical receipts and checkpoints. These are
single timed trials on a shared M1 Pro. The comparison used the same
checkpoint, seeds, cap, simulations, depth and optimizer settings.

The continuation used a 256-piece cap and 64 games per update across
eight waves of eight actors. It advanced from step 16 to step 32 in
217.71 s of training wall time while other checks were running. The 1,024
games yielded 26,125 samples and 1,204,848 simulations. On the same 16
held-out seeds at that cap, mean survival was 26.50 at step 16, 23.69 at
step 24 and 23.31 at step 32. This run used the existing chance-aware PUCT
targets and model architecture.

#### Extra residual layer and guided PUCT

A 64-unit ReLU layer inside the residual block increased the parameter count
from 22,145 to 26,305. The ReLU runner's legacy checkpoint upgrade
initialized the extra layer as an identity and preserved the original play
receipts. The independent
reference matched all 26,305 gradients with maximum absolute error 8.77e-9,
and the fixed fixture loss fell from 0.694086 to 0.606031. The theoretical
minimum for those fixture targets is 0.605939.

The backward pass now carries coefficient and activation reads through a
direct loop and skips rows with zero adjoints. On the M1 Pro, one matched
32-game heuristic update accumulated 2,480 samples in 0.74 s wall time,
down from 11.24 s with the original backward loop on the same deeper model.
The resulting checkpoint and episode receipts matched byte for byte. Peak
RSS was 11.7 MB before and 12.0 MB afterward.

Heuristic training used 64 games per update, a 256-piece cap and microbatches
of 32. On 2,240 fixed held-out positions from separate heuristic episodes,
cross-entropy went from 0.60161 at the starting checkpoint to 0.56364 after
eight updates and 0.56451 after sixteen. The four-layer control reached
0.56523 after sixteen updates with identical training episodes. The sixteen
updates took 11.04 s of training wall time for the deeper model.

With the final teacher checkpoint and the same 48 simulations per turn
and depth four, guided PUCT averaged 116.625 pieces on 16 fresh seeds at a
256-piece cap. Uniform PUCT averaged 27.063 pieces with the same weights and
budget, and the direct heuristic averaged 77.438. Guided PUCT's height-and-holes
prior directs exploration toward cheaper boards. Its training targets use
observed discounted episode returns.

Eight guided self-play updates collected 54,780 samples from 512 games.
Against 1,633 fixed targets generated by the frozen teacher checkpoint,
cross-entropy was 0.63419 at step 32, 0.63109 at step 36 and 0.62962 at
step 40. Mean survival on the 16-seed evaluation was 116.63, 118.56 and
115.31, respectively. A separate 32-seed evaluation at the same cap
gave 73.19 pieces for direct heuristic play and 99.75, 100.72 and 95.22
for steps 32, 36 and 40. Step 36 had the strongest mean play in both sets.
Step 40 had the lowest fixed-target loss.

Enumerating occupied feature indices directly also reduced the CPU cost of
an eight-game, 41,664-simulation guided evaluation. Paired runs used 2.90–3.05 s
of user CPU time before and 1.87–1.92 s afterward, with identical receipts.
The first-layer checkpoint comparison also matched across 2,480 teacher
samples. A matched 32-game guided update with 3,202 samples and 152,208
simulations fell from 13.14 s to 8.88 s wall time. The checkpoint, receipts,
and 12.0 MB peak RSS matched.

#### Single-head quality reward

Starting from the round-36 checkpoint, two quality-guided updates used
32 games each, a 256-piece cap, 48 simulations per turn, depth four,
and microbatches of 32. They accumulated 6,583 samples in 15.78 s of
training wall time. Fixed-target cross-entropy on 2,341 held-out samples
went from 0.69196 to 0.68869 and then 0.68531.

Round 38 reached 256 placements on held-out seed `950034`, and a
single-actor replay reproduced the identical episode receipt. It was one
cap hit in a fresh 32-seed set averaging 98.72 placements. This satisfied
the run's stopping rule after two updates. Training also hit the cap on
seed `2618` during the second update.

On the original 32 held-out seeds, the starting checkpoint under the
quality policy averaged 107.09 placements and hit the cap once. Round 37
averaged 84.56 and round 38 averaged 95.31, both with zero cap hits on that
set. Among the 21 paired games where both the starting and round-38 models
reached 64, the mean raw quality of their first 64 boards fell from
0.69214 to 0.65416. This run lowered prediction loss on fixed targets.
The measured placement quality and paired survival screen both favored
the starting checkpoint.

#### Mean at the 256-piece cap

Four more updates of the original quality mode used 32 games each. Mean
survival on the fixed 32-seed development set ranged from 108.06 to 130.31,
with one to three cap hits per checkpoint. Round 42 averaged 117.00.

Using the Dellacherie placement prior with the round-42 weights raised the
development mean to 256 at the same 48 simulations per turn and depth four.
The confirmatory update then used seeds `340000–340031`, disjoint from the
archived training receipts. It accumulated 8,192 samples from 32 capped
games in 14.33 s. The resulting round-43 checkpoint reached the cap in all
32 development games and all 32 fresh games on seeds `978000–978031`.
Fixed-target cross-entropy on 2,048 samples from a frozen policy decreased
from 0.70631 to 0.70472.

The stronger prior reached the development target before the confirmatory
update. The one-update comparison measures a lower fixed-target loss.
The evaluations at the cap leave survival differences beyond 256 unresolved.

#### Matched SwiGLU trial

The experimental residual block used its two existing 64-wide projections
as parallel value and gate branches. Their product used a SiLU gate with
unit slope parameter, followed by the existing linear projection and skip.
The input projection kept ReLU. Both models had 26,305 parameters.

Three paired runs started from fresh weights using two initialization
seeds. Each arm trained for 16 updates with 32 Dellacherie teacher games
per update, a 256-piece cap, and width-32 microbatches. The paired episode
receipts matched, including the shaped replay target digests. The fixed
validation set contained 4,096 positions. Mean cross-entropy at step 8 was
0.66653 for ReLU and 0.66795 for SwiGLU, and at step 16 it was 0.66088 and
0.66011, respectively. SwiGLU's independent reference matched all gradients
with maximum absolute error 6.05e-8. The scoped BendTT checks passed.

Both models reached 256 in all 32 evaluation games in each run under the
Dellacherie prior. Both also reached 1,024 in all eight games of the longer
probe. With the height-and-holes prior, mean survival across the paired
runs was 86.31 for ReLU and 71.21 for SwiGLU. On one M1 Pro thread, matched
training took 19.92 s for ReLU and 20.75 s for SwiGLU across all three runs.
The longer probe took 11.77 s and 11.75 s, respectively. The SwiGLU
prototype and its architecture-specific checkpoints were preserved as
separate experiment artifacts. The runner now uses SwiGLU.

#### Active SwiGLU and three optimization passes

The runner uses the `TKSG` checkpoint format. It rejects the older ReLU
formats, whose weights have different meanings even at the same parameter
count.

1. Evaluate the value and gate projections together, sharing the input read
   while keeping each dot product in coefficient order.
2. Add the first-layer skip before storing each residual row and return the
   final dot product directly as the logit.
3. Skip input-layer weight and bias gradient updates for rows whose adjoint
   is zero after the ReLU derivative.

Matched one-thread M1 Pro runs measured the three changes together against
the initial SwiGLU build. Eight Dellacherie PUCT games each reached the
256-piece cap at 48 simulations per piece and a depth of four. Median CPU
time fell from 2.985 s to 2.215 s. Two warm-up updates used 128 teacher
games and accumulated 9,265 samples at microbatch width 32. Median CPU
time fell from 0.770 s to 0.620 s. A full quality-Dellacherie self-play
update generated 2,048 samples from eight games, and its median CPU time
fell from 3.145 s to 2.305 s. Game receipts and updated checkpoint bytes
matched in every comparison. Sparse projection inputs, cached gate
sigmoids, wordwise successor comparisons and the continuation-based residual
loop stayed in the experiment artifacts.

The optimized runner matched all 26,305 gradients in the independent
reference within 6.05e-8. Fixed-fixture loss went from 0.694092 to 0.606008.
The step-16 SwiGLU checkpoint reached the cap in all 32 games on seeds
985744–985775 at 256 pieces and all eight games on seeds 985812–985819
at 1,024 pieces, using the Dellacherie prior at the same search settings.

#### Deferred self-play expansion

The first search visit checks for a successful canonical hard drop and
evaluates a live leaf before building its candidate list. The list and its
prior weights are built only on a later descent through that leaf. The
[independently checked liveness law](Proofs/TrainingSearchLaws.bend) shows
that the early check succeeds exactly when full expansion would have an
edge, including successor deduplication.

A matched eight-game Dellacherie run used 98,304 simulations and completed
2,048 placements. Median inference CPU time fell from 2.255 s to 1.915 s.
A full self-play update on eight games dropped from 2.325 s to 1.995 s.
Game receipts and the updated checkpoint matched byte for byte. Teacher
warm-up, which uses no PUCT simulations, stayed near 0.63 s.

The SwiGLU checkpoint then ran eight Dellacherie self-play updates at 512
pieces, 48 simulations per turn and depth four. Each update accumulated
16 actors in two waves with microbatches of 32. All 128 training games on
seeds 460512–460639 reached the cap, contributing 65,536 samples.
Cross-entropy on 4,096 frozen-policy targets from separate held-out seeds
fell from 0.562710 at step 16 to 0.517296 at step 24. Both checkpoints
capped all eight fresh Dellacherie games at 1,024 pieces. Raw mean quality
went from 0.88508 to 0.88705. In eight height-and-holes games, mean survival
went from 79.50 to 63.12, so the Dellacherie gains did not carry over to
that evaluation.

A six-update follow-up alternated height-and-holes and Dellacherie
self-play. Relative to step 24, step 30 reduced cross-entropy on 668 frozen
height-and-holes targets from 1.414360 to 0.972733. Mean survival across 16
fresh height-and-holes games was 95.56 at step 24 and 94.69 at step 30. On
4,096 fresh frozen Dellacherie targets, cross-entropy rose from 0.521533 to
0.528992. All eight Dellacherie games at each step reached the 1,024-piece
cap. Step 24 remains the Dellacherie checkpoint, and step 30 is preserved
with the mixed-prior evidence.

#### Counterexample replay pilot

Three updates from the step-200 checkpoint found and replay-confirmed
top-outs at 136, 121, and 200 draws under the same 48-simulation,
depth-four Dellacherie search. All three yielded an alternative move
that survived both repair continuations. The updates accumulated 624
counterexample samples alongside 6,144 ordinary samples. Immediate
post-update replay survived two of the three original traces. At step
203 the policy also survived all 136 draws of the first trace, which
had still failed immediately after step 201.

The pilot and its parent each reached the 512-piece cap in eight fresh
games. Mean board quality was 0.89838 for the parent and 0.89601 for the
pilot. Cross-entropy on the same 2,048 frozen targets fell from 0.89262
to 0.77823. These are finite measurements from one pilot.

#### Probe budget pilot

A matched four-update comparison from step 456 used 8 games per update,
a 256-piece cap, 48 simulations per turn, and depth four. One probe per
update found no failures and reproduced the ordinary-only checkpoint
byte for byte. Four probes per update found three distinct replay-
confirmed failures and injected 635 samples. All three passed immediate
post-update replay. The ordinary-only and four-probe checkpoints both
survived those three traces when retested at the end.

All model variants passed 19 saved held-out traces. On 16 fresh probes
with the same search seeds, the starting, ordinary-only, one-probe,
and four-probe checkpoints had 9, 5, 5, and 4 top-outs respectively.
The one-probe and four-probe arms took 12.45 and 40.50 seconds wall time
on the shared machine. This pilot measured wider mining and its cost.
The fresh-probe results leave the relative training benefit uncertain.

#### Parallel and mixed counterexample mining

Four probes now run on independent model snapshots and combine in seed
order. In a matched 256-piece training update with eight actors, the
median of two trials per build fell from 9.186 seconds with sequential
probes to 5.258 seconds with parallel probes. Episode receipts, repair
results, and updated checkpoint bytes matched. Peak RSS was about
20.6 MiB and 22.1 MiB, respectively.

Screening each bag by the best one-move board cost had different effects
on the two initial seed blocks. Three-candidate screening found six
top-outs on the first block and zero on the second. Two-candidate
screening found zero and four. Exhaustive search found one and five.

On two fresh eight-seed blocks from checkpoints 536 and 520, the mixed
schedule produced eight replay-confirmed top-outs in 22.36 seconds.
Exhaustive probing produced five in 29.99 seconds. The timings include
full-production replay confirmation and use one CPU thread for the
miner. The two-update mixed training pilot found and repaired five
failures in eight probes. The resumed four-probe run records mining
and repair time separately from ordinary rollout and learning time.

#### Constrained value training

The trainer can cap settled height and total holes after canonical clears.
A four-move worst-case teacher labels the current turn by how many placements
it can guarantee against every legal draw in its horizon. From step 664,
136 updates under height at most four and at most two holes increased mean
survival from 49.74 to 57.18 pieces across 256 separate evaluation seeds
(1,456,203,001 through 1,456,203,256). Evaluation used plain Dellacherie PUCT
with 48 simulations, depth four and a 1,024-piece cap. Every game ended
before the cap.

A separate native finite-horizon feasibility search found an online
response to all legal prefixes through ten draws under those caps.
Starting with S, an adaptive adversary could force failure by draw eleven.
A second Bend search used its own height and hole checks. An independent
search using the canonical Rust engine confirmed both results. Each of the
seven opening pieces has a response preserving ten draws, and none of the
17 distinct legal S placements preserves eleven. Relaxing either the height
cap to five or the hole cap to three admitted all eleven draws.
The twelve-draw checks reached their resource limits for both relaxations.

Two matched trials kept the four-row, two-hole caps. Continuing the
four-move teacher for 24 updates lowered held-out target loss from
0.16147 to 0.15932 and reduced mean survival from 53.41 to 52.09
placements across 128 fresh seeds. A second trial used exact
placement preferences at early turns. The resulting checkpoint
ranked 57 of 84 held-out pairs correctly, up from 55, and failed
the same fully replayed sequence on draw eight. A matched
six-update control using ordinary teacher samples averaged 62.71
placements across a separate 256-seed confirmation set, compared
with 57.37 for its parent. All 16 adversarial probes still found
failures per checkpoint. The exact check found two alternate
placements of L on draw two that preserve the ten-placement
guarantee after the observed S placement.

Six further four-move teacher updates from step 806 produced step 812.
Across 128 fresh matched Dellacherie PUCT games, the parent averaged
50.43 placements and step 812 averaged 50.25. The paired 95% bootstrap
interval for the change was −7.83 to +7.73 placements. A state-only
check covered all 5,040 first bags for step 812 and replayed its loss
on draw eight on `S L T Z I J O S`, the same order that stopped the parent.

A fresh strict-cap canonical check reproduced the ten-draw guarantee
and the eleven-draw loss after S. Bend and Rust replayed all 8,267
first-bag decisions, and the native Bend checker verified three
further draws from each of the 1,131 reached boards.

Distilling exact labels for play through draw ten improved the
first-ranked placement on a 141-turn holdout from 107 to 110 safe
choices, and reduced the total ranked checks from 206 to 194. On 64
matched PUCT games the fit averaged 46.61 pieces versus 49.03 for its
reference, with a paired interval of −15.28 to 9.78 pieces.

The next fit targeted the learned policy's early choices. It
preserves the ten-draw guarantee on all seven first reveals and on
37 of the 42 second reveals reached by those choices. Both engines
replayed a draw-ten policy that starts with all seven learned moves.
It contains 8,223 first-bag decisions and 1,141 checked three-draw
suffixes. Used on its own with greedy selection, the fit guarantees
four draws and first fails on draw five. On 64 other matched PUCT
games the fit averaged 55.86 pieces versus 59.58 for the reference,
with a paired interval of −16.78 to 9.08 pieces. The reference
remains the whole-game checkpoint.

A focused fit then preserved the ten-draw guarantee on all 42
ordered pairs of first and second pieces. Both engines replayed
a continuation that starts with those 49 learned choices. It
contains 8,166 first-bag decisions and 1,045 independently checked
three-draw suffixes. On the learned third turn, 166 of 210 moves
retain the ten-draw guarantee. Its first possible greedy loss
is still draw five. On a third matched 64-game PUCT panel the fit
averaged 42.34 pieces versus 51.17 for the reference, with a paired
interval of −20.17 to 2.53 pieces. The fit remains an opening
experiment. Three follow-up fits on the 210 third-reveal turns
each regressed at least one already-covered second reveal. The
next fit protected all 49 earlier successors with explicit ranking
constraints. It kept all 49 and raised draw-ten-preserving choices
on the same 210 third-reveal turns from 166 to 175. Both engines
rechecked the first two learned moves and their continuation.
The greedy policy still first loses on draw five. Across another
64 matched PUCT games the guarded fit averaged 47.52 pieces versus
51.19 for the reference, with a paired interval of −15.92 to 7.64.

Under height five and two holes, step 800 averaged 233.13 placements across
128 new seeds at the same evaluation settings. The original step 664
averaged 161.02 and step 832, after 32 further updates in the relaxed
envelope, averaged 186.53. All 16 adversarial probes of step 800 found a
legal sequence that stopped it within 11 to 39 draws. Closure remains open
for both relaxed envelopes.

#### Memoized renewal experiments

Under the height-five, two-hole cap, exhaustive native search ruled out a
guaranteed first-bag endpoint at height one or two. A separate candidate
passed replay of every legal first-bag draw and reached height at most
three, with 9,546 distinct and consistent visible-turn choices. Its 1,708
reachable boundary boards include eight at height one. Among 120 boards
tested in low-cost order, four were already low and none of the remaining
116 could force a return to height one in one more bag. That particular
opener cannot furnish a two-bag low return. Other openings and closure
remain open.

Using verified within-bag returns as the sole scalar target reduced
held-out loss and reduced mean survival. Blending 8% of the return signal
with the exact four-move survival target produced 91 low boundaries in
96 held-out games versus 63 for step 800. Mean survival was nearly level
at 199.0 versus 200.1 pieces. An experimental exact late-bag move selector
raised the count to 125 and mean survival to 211.7. All three policies
still lost all 16 adversarial probes. Step 800 remains the reference.

#### Boundary catalog and deterministic policy

All 1,708 exhausted-bag endpoints of the verified 5×2 opener were
checked for a forced low return in the next bag. Each search completed
without a return. A separate exhaustive catalog covered all 511
height-one boards with even occupancy, the parity preserved by
placements and clears from empty. No board in that catalog can force a
return by the end of one further bag under either 5×2 or 6×2. The
two-bag checks on the 45 eight-cell floor boards under 5×2 exhausted
their work limits.

Under 6×2, step 812 averaged 605.9 placements in 96 matched random
games. The same seeds gave 538.8 after eight five-move teacher updates
and 555.7 when one eighth of the training games also used the legal
draw with the fewest in-bounds placements. All checkpoints lost all
16 adversarial probes. The random-game reference remains step 812.

A test policy derived its search seed solely from the visible turn.
Exhaustive checking at 6×2 covered the first bag for frozen step 812.
The eight-, nine-, and ten-draw jobs reached their wall limits. A
separate adversarial run replay-confirmed the 17-draw failure
SIZOLJTLJSTIZOTOZ. The policy is still missing a repeatable closed region.

The row-budget filter reduced expanded states from 80.9 million to
8.0 million across the same 511 exact 5×2 queries, with agreement on
every outcome. The unpruned 6×2 cross-check completed 144 queries
and agreed on those outcomes. The remaining unpruned queries hit
their per-shard wall cap.

In a deterministic replay trial, a small training batch mined verified
repairs and injected zero samples because of the replay cap. With larger
batches and matched ordinary-training controls, the replay arm received
531 samples. Both arms fixed the 17-draw trace and passed the
exhaustive deterministic first-bag check at 6×2. The ordinary-training
arm also fixed a 29-draw trace that still stopped the replay arm. On
16 fresh mixed adversarial probes per checkpoint, the mean failure
draw was 15.5 for step 812, 64.8 for the ordinary arm, and 30.3 for the
replay arm. All probes found failures, with three, four and three
distinct strings respectively. In the matched random games the ordinary
arm averaged 533.5 pieces and the replay arm averaged 590.0, versus
605.9 for step 812. The ordinary step 815 is a separate candidate for
deterministic evaluation.

Exhaustive checking of frozen step 815 at 6×2 reached 1,317 distinct
exhausted-bag boards. Of those, 1,240 could guarantee another seven
placements and 77 could be forced to lose within that horizon.
The guided opener reached 1,196 distinct boards, and an independent
native replay checked every legal draw of a second-bag continuation
from each one. This establishes fourteen placements from empty under
the cap. A shared visible-turn policy across second-bag continuations
and renewal remain open.

A matched six-update trial added 60 exact repair labels to the ordinary
training samples. Both updated checkpoints repaired one of eight held-out
trapped prefixes and reached a newly trapped board on one of 24 sampled
previously viable prefixes. Both increased held-out cross-entropy.
Frozen step 815 remains the comparison checkpoint.

Two matched exact-target trials trained under 6×2 with seven-draw
labels at bag boundaries. The opening-only step 831 left 64 of 1,350
first-bag endpoints without a guaranteed second bag, compared with
77 of 1,317 for step 815. Expanding the curriculum to post-second-bag
positions reduced held-out loss on those failure labels. Mixed step 831
averaged 704.9 placements across 32 matched random games, compared with
626.6 for step 815. All sixteen matched adversarial probes still found
failures. Their mean failure draw fell from 66.8 to 38.5, so step 815
remains the adversarial reference.

The shortest mixed-step failure reached a first-bag board that could
guarantee draw fourteen and could be forced to lose by draw sixteen.
Five different placements at draw six could guarantee draw sixteen.
No choice at draw seven could recover that guarantee. A separate
exact search found no one-bag return to height one from any of the
1,196 endpoints of the verified two-bag opener. Longer renewal
remains open.

A wider first-bag catalog at 6×2 contained 1,831 boards whose
nine-move continuations passed independent replay. A redesigned opener
was checked on every legal draw and reached only 1,185 of those catalog
boards. Their composition gives an online strategy that survives the
first sixteen draws from empty. A globally shared visible-turn policy
and closure remain open.

A matched eight-update trial from mixed step 831 used exact targets
through either draw fourteen or draw sixteen at the same opening
positions. The longer-target checkpoint reduced distinct opening boards
without a nine-move guarantee from 123 of 1,338 to 105 of 1,322. The
shorter-target checkpoint reached 112 of 1,318. The longer arm
survived all six recorded parent failures and the shorter arm survived
five. Fresh adversarial probes found failures for all checkpoints.
The shorter arm had the strongest mean failure draw in that probe
batch, and the longer arm had the latest earliest failure.

Exact continuation checks found first-bag boards of the sixteen-draw
opener that cannot guarantee eleven more moves. An initial repair
yielded eighteen placements for all continuations after an opening J
or T. The final repaired opener passed every first-bag order and
reached 1,057 distinct boards. The checker replayed a full second bag
from every endpoint and independently validated four further moves
from every resulting boundary board. This establishes eighteen
placements from empty under 6×2. Infinite closure remains open.

A matched step 847 trial added eleven-move targets on opening
positions. Neither arm improved held-out loss on proven failure
positions or improved mean survival against fresh adversarial
probes. The previous checkpoints remain the references.

Third-bag search identified two proven obstructions among the
reachable first-bag boards of the eighteen-draw opener. A revised
opener avoids both and reaches 1,055 distinct boards. Every legal
opening order passed replay. The independent third-bag checks have
covered only part of those endpoints. The exact low-return search
ruled out a height-one return within one bag for 4,795 tested
boundary boards of valid third-bag continuations.

A matched six-update trial used certified placement preferences at
the end of bag two. Pairwise step 845 ranked 80 of 100 held-out
comparisons correctly versus 76 for step 839. Across 32 matched
random games, mean placements rose from 448.2 to 639.6. In the
matched adversarial probes the mean loss draw rose from 46.5 to 53.4
while the earliest loss fell from draw 23 to draw 18. The checkpoint
remains a training candidate.

The third-bag search can reuse independently verified terminal
boards. On twelve matched entry-board queries it reduced CPU time
from 183.82 to 141.04 seconds. Scanning only representative,
horizontally fitting placements in the short-horizon checker
preserved all 512 comparison verdicts and reduced median CPU time
from 3.78 to 2.51 seconds.

An expanded third-bag scan exposed five more complete-search
obstructions, each confirmed by the original solver. The revised
entry strategy avoided all seven and passed
first-bag replay to 1,047 distinct boards. As of this scan, 174 of
those boards had checked continuations directly and eight by
reflection. A separate opener targets only independently checked
continuations. The inverse lookup for the final move of the bag
matched all 520 forward comparison queries. It helped select a J
opening response with 46 boundary boards, of which 11 needed new
continuation checks. All eleven passed. The combined opener uses one
response per visible turn. Its independent verifier replayed 720
legal opening orders for each of T, S, Z, J and L. This establishes
21 placements conditional on those five first pieces. The
previous full-opening certificate covered eighteen placements.

The backward layer search reconstructs legal predecessors with the
exact hard-drop kernel and joins the responses for every piece still
in the bag. It reproduced the fixed-catalog opening verdicts. A
costed variant minimizes the count of draw histories ending at
unverified targets. Its zero-cost layers matched the corresponding
certified layers on every state. It reduced the I candidate's
pending endpoints from 98 to 13, all of which passed. The combined
opener passed independent replay for T, S, Z, J, L and I, with 720
opening orders per piece. The O candidate encountered four further
obstructions in complete placement scans.

The O-specific backward search excludes O from all draws after the
initial placement. Its final repaired opener reached 89 distinct
targets. Only one needed a new third-bag certificate, and that
continuation passed both checks. The independent combined verifier
replayed all 5,040 first-bag orders using one choice per visible
turn. All reached targets have checked continuations for two more
bags. This establishes 21 placements from empty across all seven
opening pieces under the six-row, two-hole caps.

Seven of eight sampled first-bag endpoints from the combined opener
have continuations checked through draw 22. The remaining endpoint
failed the complete placement scan. A later backward search from
30 checked physical targets found a first-bag policy for S and Z.
Independent replay covered 720 orders per piece, reached only
verified draw-22 continuations, and rejected an omitted response.
The combined opening policy passed all 5,040 orders, through draw 22
for S and Z openings and draw 21 for the other initial pieces.

Of 44 sampled boards at the end of bag two, 23 have checked
continuations through draw 28. The original solver agreed with
all 21 negative verdicts. The all-order empty-board guarantee
remains at 21.

Every one of the 5,219 distinct third-bag endpoints from the initial
fourth-bag pilot failed the one-bag return query to height one. A
separate height-two target succeeded on one of 60 tested third-bag
endpoints. A revised policy from that board passed independent replay
for all 5,040 orders of the next bag and reached 281 distinct boards
at height two or lower. All 281 independently passed the next
seven-draw check. This gives a low return at draw 28 and survival
through draw 35 from that one third-bag board. A separate scan of
24 of the 281 endpoints checked survival through draw 42 with a
height-three return at draw 35 for 18 boards. Six failed that
target, so the original witness does not compose with this rule.

A revised two-row witness excludes the known draw-42 failures.
Independent replay checked all 5,040 bag orders and rejected one
omitted response. All 273 distinct endpoints independently passed
the draw-35 survival check. Prioritizing endpoints by replay count
raised coverage of the fixed witness from 1,294 to 2,997 of 5,040
orders through draw 42, with 70 of its 273 endpoints verified. Among
the continuation witnesses, all 31,729 distinct end-of-fifth-bag
boards in the checked catalog failed the one-bag height-one return
query.

A later scan settled all 273 endpoints of that witness as 217
positive and 56 negative for the draw-42 target. A new policy
restricted its targets to independently checked continuations.
Independent replay covered all 5,040 bag orders, rejected an omitted
response, and reached 192 distinct boards. Every endpoint has a
checked continuation through draw 42, with height at most three at
draw 35. The next-bag policy has one action per visible turn across
all 192 roots. A separate replay covered all 967,680 legal
root-and-order pairs and checked their draw-35 targets. This
extends the conditional guarantee from that one third-bag board. All 74,462 distinct draw-35 endpoints in this
composition failed the one-bag return to height one. Two native
searches also excluded a one-bag height-one return from all 511
possible even-occupancy floor boards. The all-order empty-board
guarantee remains 21 draws and infinite closure remains open.

The eighth-draw ranking trial compared last-piece placements that
each guarantee a full following bag. The preferred board also
survives the eighth draw for the same revealed next piece. Both
checkers agreed on the paired labels. The six-update candidate's
held-out loss fell from 0.6382 to 0.6352, with 32 of 50 correct in
both cases. In 96 matched games its mean survival was 497.9 pieces,
compared with 612.6 for step 839. Its earliest adversarial loss moved
from draw 23 to draw 27. The two-update candidate averaged 536.9
pieces and still lost as early as draw 23, although its 16
adversarial failures took 94.4 draws on average, up from 47.8. Step
839 remains the reference.

The follow-up trained only on placements the reference actor actually
chose when a witnessed alternative preserved the low target. Its
six-update candidate improved held-out rankings from 38 to 41 of
70. Both models chose a checked low return on 49 of 59 held-out
turns. The candidate averaged 618.3 placements in 96 matched random
games, versus 612.6 for step 839. It survived all 16 of step 839's
recorded adversarial traces under matched replay, and lost as early as
draw 15 in fresh mining, versus draw 23 for step 839. Step 839 remains
the reference.

A phase-specific value trial added the two independently verified
draw-42 training comparisons to the actor supervision. It used
the resulting weights only when the current piece opened a new
bag and occupancy was two modulo ten. From empty, the first matching
value evaluation is after 28 placements. With the four-ply search,
the first 24 decisions used the reference values. All 48 fixed
traces matched on those actions and search RNG states. On one of
the two targeted turns, the trained player chose a different move
with a checked draw-42 continuation. Its choice on the other turn
was unchanged. In two blocks
of 96 matched games, mean survival moved from 612.6 to 640.5 and
from 557.8 to 579.5, respectively. The fresh paired interval still
included zero. Using the same rebuilt miner, both variants first
lost at draw 15 in both probe blocks. Step 839 remains the reference.

For earlier training, the trace audit found 15 exact comparisons
at draws 8 through 11. A specialist trained on five earlier
comparisons and dropped mean survival when applied across the
early bag. Applying it only at heights five and six raised matched
mean survival from 612.6 to 620.9 and from 561.4 to 594.6 in a fresh
128-game block. The fresh interval included zero. The earliest
loss increased in three probe blocks and stayed at draw 10 in
the fourth. Direct replay of the exact training and holdout turns
found no corrected decision among the 17 examined. Step 839 remains
the reference.

An exhaustive backward search at height six and two holes checked
every even-occupancy one-row target from every admitted bag-boundary
board. For targets with two or eight cells, opening the bag with O
prevents a guaranteed return. For four or six cells, opening with I
does the same. A separate inverse scan using another required draw
confirmed each decisive empty layer. The occupied-cell residue at the
next boundary is fixed by the starting board, so the adversary can
select the obstruction for that bag. Together with the empty-target
obstruction below, this rules out guaranteed one-row renewal at any
positive number of bags. Closure using boards above one row remains open.

The dense seven-draw training trial used 580 balanced exact labels from
two native checks and evaluated on 660 disjoint high-board positions.
After twelve updates, held-out cross-entropy fell from 0.7118 to 0.6769
and threshold accuracy fell from 400 to 392 correct. In 96 matched
games, mean survival fell from 612.6 to 541.3. The candidate survived
23 of 32 saved failure sequences. Two fresh probe blocks still found
32 failures, with the same earliest losses at draws 8 and 11. None of
the 17 audited PUCT choices changed. A one-step score based on the
worst legal next draw chose two of the known alternatives both before
and after training. Step 839 remains the reference.

A paired training trial ranked each move by the minimum value over
all its legal next draws. Its first labels came from a checked
draw-42 continuation. It chose 156 of 336 held-out moves inside that
continuation after 32 updates, up from 146. Routed PUCT moved from
153 to 155 and mean survival fell from 612.6 to 584.3 across the same
96 random games. Every fresh adversarial probe found a failure.

Replanning confirmed that 19 of 32 tested moves outside the original
witness still admit a new policy into the same verified targets.
Four of the other 13 satisfy the broader target of a height-three
boundary at draw 35 followed by seven more placements. Both native
solvers rejected the remaining nine moves for that target. Across
91 training and nine held-out rejected moves, the solvers agreed
on all 600 legal next reveals and found a specific forcing reveal
for every rejected move.

Ten updates comparing preferred and rejected moves on the same
checked forcing reveal lowered ranking loss from 1.0220 to 0.8872
on 24 held-out comparisons, with nine correct versus four. The
routed model selected 152 of 336 witness moves versus 153 for step
839 and averaged 603.9 placements versus 612.6. The paired interval
included zero, and all fresh probes still found failures. Direct
worst-draw root selection averaged 283.0 and 230.1 with the
reference and the new weights, respectively. Step 839 remains the
reference.

A separate fit added exact unplayable turns to the training batch.
A full game-action scan confirmed all 1,782 training and held-out
labels and rejected a flipped label. After 20 updates, held-out
cross-entropy fell from 1.3468 to 0.6133. Unplayable turns at
logit two or higher fell from 153 to 12 out of 203. The candidate
averaged 616.4 pieces versus 612.6 across 96 reused seeds. The two
fresh 96-seed blocks gave 654.8 versus 518.5 and 539.2 versus 559.2.
Under adversarial play started directly at 48 verified bag-boundary
boards, the reference lost in 45 trials and the candidate in 46,
with the earliest loss on draw nine in both arms.

The local closure loss rewarded a checked successor when its
worst-reveal value met the parent board's worst-reveal value.
After four updates the mean positive gap fell from 0.797 to 0.674
on 48 held-out roots. Every root still had a positive gap, and
sampled survival fell to 513.4 pieces in the matched evaluation.
Neither candidate supplies a closed policy.

A boundary-training trial replayed failures from 144 training roots
and 48 held-out roots. The native searches agreed on 270 distinct
training comparisons and 95 held-out decisions where another move
could preserve the guarantee through the observed failure draw.
Two rounds of dense training used the exact verdict for every
possible next reveal after each legal placement on those turns.
The second round mined new failures from the first trained model.
On a fixed 1,200-label holdout, cross-entropy fell from 0.7666 for
step 839 to 0.7593 and then 0.7472. In two fresh 96-game blocks the
second model averaged 597.3 versus 518.5 and 603.4 versus 559.2.
Both paired intervals included zero.

On 25 additional checked bag-boundary roots, the fresh adversarial
probe averaged 32.2 draws with the second dense fit versus 25.6
with step 839. The earliest observed loss moved from draw eight
to draw fifteen. Exact checking of a state-only version still
found losing orders within eight draws. Independent replay covered
all eight-draw orders at nine roots with step 839 and seven with
the second dense fit. One of the seven is a root where step 839
loses on draw eight. The trained policy covers all 35,280 eight-draw
orders from that root, and a separate search confirmed a loss on draw nine.
The all-order guarantee from empty remains 21 draws.

A nine-draw training experiment used a state-only policy from checked
draw-28 boundary boards. Two native solvers agreed on 9,406 conditional
outcomes. The specialist's nine turn phases are determined by occupancy
residue and remaining-bag size. At the same routing, the incoming weights
had confirmed losses on 24 of 25 held-out roots and one unresolved case.
After six updates, independent forward replay covered every nine-draw
order at two roots with confirmed losses under that control. The
sixteen-update fit and the later teacher-distilled fit each covered
one of those same roots. The six-update policy has a replay-confirmed
loss on draw ten from each of its two positive roots. A trained policy
still has a replay-confirmed loss on draw nine from empty.

Solver-guided training on 128 late trajectories reduced held-out
cross-entropy from 0.7792 for the incoming model to 0.7114.
At a separate positive control root, exact safe-root selection
over the late moves covered all nine draws following the early
model's choices. Depth-first and forward-layer checks agreed.
Infinite closure and entry remain open.

At the two verified nine-draw roots, two exact recurrences agreed on
which reachable boards could still guarantee the tenth draw. At the
first root all 3,537 boards after draw eight remained viable. One
board after draw nine became nonviable. At the second root all 731
boards after draw five remained viable, and one of 1,023 boards
became nonviable after draw six. Keeping the learned opening and
selecting exact safe moves on draw nine for the first root and draws
six through nine for the second covered all 1,058,400 ten-draw orders
per root. The depth-first and forward-layer checks both passed.

At the same ten-turn routing, six learned updates lowered held-out
cross-entropy from 0.7482 to 0.7264. A separate fit with a derived
distance-to-target feature reached 0.7218. The ordinary fit and the
feature fit chose exact safe alternatives on two and six of 25
held-out failure turns, respectively. Exhaustive checks found
losses with both fits. The nine-draw checkpoint remains the learned
reference for those two roots.

A separate scorer used the settled board and remaining bag after
each legal placement. Two native recurrences labeled 1,200 new
training turns. The fit used 6,132 balanced afterstate labels and
2,400 same-turn safe-versus-unsafe comparisons. The fitted scorer
selected a safe placement on 48 of 56 held-out turns with both
safe and unsafe options, up from 38 for the incoming weights in
the same encoding. A short hard-example fit also selected 48.
The learned options all had replay-confirmed losses within ten
draws on each of the 25 held-out boards.

Two recurrences checked the transition from ten to eleven draws
under the previous exact selectors. From the first root, all 3,537
boards after draw eight still admit an online strategy through
draw eleven. Six of the 16,814 boards after draw nine lose that
property. From the second root, all 332 boards after draw four
remain viable through eleven. Two of the 731 boards after draw
five become nonviable. This locates the first required change
to each frozen continuation.

Both roots then passed the eleven-draw continuation checks. The
first keeps the frozen actor through draw eight and the second
through draw four. The learned scorer ranks placements that
pass the exact remaining-horizon check. Independent depth-first
and forward-layer traversals covered the prescribed policy through
draw ten. They then used separate implementations to verify a
legal placement for every final reveal from every reached state.
The deterministic final rule can place the first legal move.
Each result covers 4,233,600 legal eleven-draw orders from its
starting board. A trained policy without the exact check still
has losing orders. Entry and infinite closure remain open.

The two draw-28 roots can both reach height three or lower after
one bag while maintaining the six-row, two-hole cap throughout.
The second root can also reach height two or lower. Independent
direct-placement checks agreed on all four root-and-target
verdicts. The three positive return trees were replayed on every
bag order. A second return under the same boundary cap was
verified for 76 of 390, one of 250, and 107 of 573 distinct
endpoints, respectively. Seven of the height-two obligations
reached their work budgets.

Training on exact next-bag return labels improved held-out
ranking AUC from 0.859 to 0.961. In a later search of disjoint
boards, 374 of 384 model-prioritized roots passed the exact
three-row return check, compared with 236 of 384 uniformly sampled
within the same height and occupancy strata. An independent scan
agreed on all 32 checked samples from those cohorts.

A combined registry contained 970 directly verified return
targets. Adding the reflected candidates expanded it to 1,937
boards. Both exact searches ruled out guaranteed entry into
that particular registry from either starting board. After the
first reveal, only O admits an in-registry continuation from the
first root. No first reveal does from the second. Direct two-bag
searches for repeated three-row returns reached their work
budgets. The ranked ordering and its matched control both
reached that limit.

The prior eleven-draw policy was also replayed to the end of its
first bag. Of 64 sampled distinct endpoints per root, 22 and 52
respectively cannot guarantee the next three-row return. A
direct-placement recurrence agreed on one failing prefix per root.
On 16 replayed failing prefixes, changing the last placement
could preserve the return on five turns. The longer fit and the
incoming scorer each ranked a preserving move first on four
of those five turns. The other eleven prefixes require a change
before the last placement.

A packed cache with full board, bag and deadline keys resolved
both two-bag queries. The separate constructive solver also
found and replayed both policies with a height-three boundary
after each bag and the six-row, two-hole envelope throughout.
It checked 725,298 and 1,056,281 distinct state-and-depth keys,
respectively. Each result covers all 25,401,600 legal ordered
bag pairs from one draw-28 root. This extends the verified
continuation from eleven to fourteen draws for both roots.

The fifth- and sixth-draw audit found 49 preserving placements
on held-out turns. Independent constructive checks agreed with
20 sampled positive and 20 sampled negative labels. Calibration
improved in the short fit, and the original return scorer still
ranked at least as many preserving choices first. On 80 fresh
matched six-draw prefixes, the frozen actor preserved the
two-bag objective on 64. Replacing its two early choices with
the incoming, short-fit, or hard-fit scorers preserved it on
46, 47, or 50 prefixes, respectively.

The two-bag replays exported 97,769 and 135,102 distinct final
boards. A third-bag check of 72 endpoints from each root proved
23 and 24 further three-row returns, respectively. It also
proved losses from 49 and 48 endpoints. A separate direct
recurrence agreed on the sampled positive and negative controls
for each root. A short fit on labels from the first root improved
held-out third-return ranking AUC on the second root from 0.839
to 0.891, with exact and reflected overlaps excluded.

A fresh draw-42 search matched 320 ranked and 320 sampled
endpoints by height, occupancy, and holes. It verified 205 and 173
third-bag returns respectively. A direct recurrence agreed on all
32 checked labels. After 24 further updates, held-out ranking AUC
increased from 0.818 to 0.860 and cross-entropy fell from 0.696 to
0.519. Threshold accuracy fell from 85 to 80 of 112. On fresh
matched boards prioritized by only one scorer, the new checkpoint
found 114 of 185 verified targets compared with 81 of 185 for its
parent.

Retaining move choices in the packed cache produced complete
serialized two-bag policies. The canonical replay covered 1,252,143
and 1,842,041 visible turns. A separate executable independently
replayed all decisions from the binary exports and rejected
truncation, duplicate turns, and missing decisions.

A two-bag trace from the second root reaches an independently
checked losing third-return endpoint. Every alternate placement on
the last three turns also fails with the preceding moves frozen.
Moving the O to zero-based column six on turn eleven preserves the
return. The constructive checker covered all 30,240 ways to complete
the partial bag and play the following bag from the repaired state.
The original O placement fails the same finite objective.

Both full 21-draw queries reached a native runtime fault in a
single process. The resumable search ran 600 million search
transitions per root without fault, using six fresh processes
and serializing pending branches between them. Both queries are
still open and remain at the first S placement.

A late-bag scan found 25 turns where the frozen placement lost
the following low return and another placement preserved it.
In a matched follow-up on 48 fresh boards with a preserving move
for every legal reveal, training against the worst reveal covered
24 complete boards, and uniform reveal sampling covered 25.
The respective scorers recovered 19 and 17 of 33 individual
frozen-policy misses. The worst-reveal fit had lower held-out
cross-entropy, while uniform sampling covered more complete boards.

Independent replay checked four 15-draw continuations, two
16-draw continuations, and three 17-draw continuations through
draw 56 under the six-row, two-hole envelope and three-row bag
boundaries. The 17-draw roots follow different 11-draw prefixes
from the second draw-28 anchor. Each covers all 152,409,600
remaining piece orders. A single shared policy covers four
related roots with 1,518,468 distinct visible decisions, compared
with 6,073,821 in their separate certificates. The guarantee
remains conditional on reaching one of these roots.

The four-board target consisting of the two draw-28 anchors and
their reflections has no guaranteed one-bag predecessor under
the six-row, two-hole envelope. The backward layer with six
remaining pieces excluding J is empty. An independent inverse
enumeration and all-draw check agreed, so a bag starting with J
prevents a forced return to this proposed renewal target.

The shared later continuations reach 163,595 distinct draw-56
boards. Exact next-bag checks labeled 4,698 sampled endpoints,
with 2,024 returns and 2,674 losses. A separate solver agreed on
61 stratified checks. The mixed-phase fit improved held-out
within-geometry AUC from 0.636 to 0.779. With two placements
left in the bag, the scorer covered both legal reveals on 36
of 80 fresh boards, compared with 28 for the frozen policy.
Independent replay checked eight learned repairs through the
following bag. Three selected draw-56 roots have separate
independently replayed two-bag continuations through draw 70.
Two return registries compressed to 74 and 165 checked targets
from 403 and 416. Both solvers replayed all legal first-bag orders
into the smaller sets. The 74-board registry serves only one of
the 210 possible four-cell floor boards. The combined 239-board
registry has the same sole positive.

The clean two-row boundary carrier has 29,013 normalized
even-occupancy boards. The one-bag check leaves 712 survivors
over the five occupancy phases. Both implementations agree on
the 38 phase-zero survivors among all 8,953 phase-zero boards.
Every one of the 156 phase-two survivors fails the return into
that terminal set. The unpruned solver agrees on all 156.
Full inverse enumeration also found no predecessor layer with
the six remaining pieces after a J opening. This excludes an
indefinitely maintained clean two-row boundary under the
six-row, two-hole move-by-move envelope.

At draw 70, a phase-specific value fit improved held-out
accuracy from 1,101 to 1,240 of 1,471 out-of-family endpoints.
The two-move lookahead using those weights covered both legal
reveals at 55 of 99 boards, versus 49 for the frozen policy.
Exact placement search also found 55 feasible boards.
Independent replay checked five of the earlier repairs
through the following bag.

Three reached draw-70 boards have verified two-bag policies
through draw 84. Two reached draw-84 boards have verified
two-bag policies through draw 98. A standalone verifier
replayed ten serialized policies with 16,328,569 decisions
using the canonical Rust engine. Its adapter translates the
vertical J rotation codes, and all 28 shape controls match.
This establishes the Rust replay of the finite policies.
An all-moves correspondence theorem and infinite closure
remain open.

The actual empty board has a verified two-bag opening under
the six-row, two-hole move limit and a three-row limit at both
bag boundaries. Independent Bend and Rust replays checked
2,484,279 decisions and all 25,401,600 orders of the two bags.

The two-row boundary carrier is also excluded with up to two
holes. The complete canonical Rust census of 155,388 boards in
the two decisive occupancy classes produced the same 154
phase-zero survivors as the one-hole carrier, and 719 phase-two
survivors. Every one of the 719 fails the direct join to the
154-board set. The unpruned Bend solver agreed on all 60
additional phase-two candidates. Any perpetual policy under
the six-row, two-hole move limit must allow a taller bag
boundary.

The draw-84 replay fit covered both legal next reveals on 42 of
76 tested boards with two placements left in the bag, versus
29 for the frozen policy. Exact search finds 42 feasible boards.
An opening-specific fit raised coverage on a separate draw-14
repair sample from 33 to 34 of 78, compared with 35 for the
draw-70 scorer. The canonical Rust solver synthesized a two-bag
continuation from a reached draw-91 state through draw 105.
Both engines replayed all 1,114,719 decisions. Guaranteed
entry into a closed policy remains open.

The clean three-row boundary census checked 173,978 boards in the
phase-zero and phase-two occupancy classes under the six-row, two-hole
move limit. Of the 80,653 phase-zero boards, 18,227 guarantee another
clean three-row boundary. Exact joins into that registry found 1,347
phase-two continuations up to reflection. Both engines replayed six
reached draw-98 roots through draw 112 with clean three-row boundaries.
A reached draw-91 root has a three-bag continuation through draw 112.
The deduplicated Rust replay checked 15,720,466 decisions, including
the clean three-row boundary test. Independent Bend and Rust replays
also checked the two-bag prefix and all 81 final-bag groups across its
7,602 endpoints. These runs count 30,796,134 decisions including
overlap between groups. The three-bag result applies to that root.
The corresponding three-bag query from empty is still open. A separate
three-bag policy from a reached draw-91 root allowed four-row boundaries.
Both engines replayed its two-bag prefix and all 433 final-bag groups.
Together the independent replays checked 122,969,112 decisions, counting
overlap between groups, and reached 88,027 distinct draw-112 endpoints.

The next clean predecessor scan found 86 phase-four candidates up to
reflection. The complete phase-six scan found no predecessor to this
registry among 2,244,675 normalized three-row boards up to reflection.
This includes all zero-, one-, and two-hole boards. Independent physical
counts checked coverage, and Bend agreed on 776 phase-six samples.
The height-six, two-hole move limit therefore excludes a perpetual
three-row boundary policy that permits holes only at phase six.
The full clean phase-six scan still fails when phase four may
contain one hole and the subsequent boundaries stay clean. A
different phase-two relaxation found 38 winning reached boards
with holes. Both engines checked one concrete return into the clean
phase-zero registry. Those additions yielded no new phase-four
winners across 147,009 tested roots. Other boundary hole arrangements
and greater heights remain open.

Allowing a clean fourth row at phase six yielded no return to the
height-three phase-four registry in 362,760 mirror classes. The
matching four-row phase-four scan found 15 positives into the
phase-two registry. Both engines replayed a concrete one-bag policy.
Allowing the fourth row at phase zero widened the phase-two registry
by 320 oriented boards in a bounded scan. Two reached draw-98 roots
previously excluded under the clean three-row boundary rule now have
two-bag policies through draw 112. The Rust and Bend replays checked
308,052 and 1,052,947 decisions. Both policies use some four-row
boundaries at draw 105 and return to clean three-row boards by draw
112. The completed height-four phase-zero census found 14,947
one-bag winners among 415,881 normalized mirror classes. Their
orientations enlarge the known phase-zero registry from 18,227 to
48,119 boards. That complete catalogue widens the clean phase-two
predecessor to 3,823 mirror classes and the clean phase-four
predecessor to 484. No clean three-row phase-six board among 56,945
classes reaches the phase-four catalogue in one bag. All 116,215
reached draw-14 boards with up to three rows and two holes also fail
this query. At phase six, permitting a clean fourth row gives six
winners among 362,760 mirror classes. Bend confirmed all six and
both engines replayed 780 decisions from one root into the phase-four
catalogue. Each resulting board has the subsequent finite return.
The empty-board entry query exhausted 35 million expanded states
without a verdict. Infinite closure remains open.

From phase eight, none of the 39,557,100 normalized mirror classes with
at most four rows and two holes guarantees a one-bag return to these
six phase-six anchors. The in-bag limit stays at six rows and two holes.
A necessary row check skips a branch when the original row masks cannot
fit inside the endpoint after the required number of line clears.
Independent Bend checks agreed on 11,500 row comparisons and 64
sampled complete search verdicts. The same query rejected all
10,661,860 clean five- and six-row mirror classes and all 38,594,235
five-row classes with one hole. The 88,813,195 cases cover a fixed
anchor catalogue. The later six-row, one-hole scan rejected all
203,210,850 additional classes.

A backward computation from the same six anchors eliminates the
whole one-bag route under the six-row, two-hole move limit. The two
engines independently agreed on every predecessor set through five
remaining draws. No board with O, I, S, Z and T remaining can force
a return to the anchors. An adversary can draw L and J first, so no
phase-eight board can force entry into this catalogue in one bag.
The obstruction applies to the fixed anchors. The first two layers
into the wider phase-four registry contain 82,918 and 951,721
states. The next layer exceeded the experiment's input budget.

On the same target, three value checkpoints visited 3,116 phase-six
bag boundaries in 192 fresh capped games, with zero anchor visits.
A targeted fit improved coverage of all three legal reveals from 22
to 33 of 105 held-out late-bag boards. Opening decisions on the actual
anchors remained the bottleneck. The parent chose safe moves for 31
of 84 opening reveals. Two fits on exact opening-action labels chose
30 and 29. None covered all seven opening reveals for any orientation.
The parent remains the reference.

An exact census resolved all 116,215 reflected classes of terminal
boards from the earlier two-bag opening. Of those, 94,556 can
guarantee another complete bag and the following first draw.
A revised two-bag policy from actual empty reaches only exact-search
targets, with height at most three at its two bag boundaries.
Rust and Bend both replayed its 2,025,278 decisions and identified
108,183 distinct draw-14 endpoints. Both engines independently
checked all 1,127 suffix groups, including every first reveal of the
fourth bag. Across the prefix and suffixes they replayed 531,155,359
stored decisions, counting overlap across groups. This certifies
survival from empty through draw 22 under the six-row, two-hole move
limit. A receipt audit matched every group to the exact prefix
endpoints and checked the serialized policy digests.

A stronger tail query resolved all 78,951 reflection classes of the
draw-22 candidate's draw-14 endpoints. Of these, 75,405 can force a
full third bag and both first draws of the fourth bag. A new opening
from empty reached only those targets. Bend and Rust replayed all
1,957,389 decisions in that two-bag prefix, with 100,598 distinct
endpoints. Independent Bend and Rust replay now covers all
100,598 draw-14 endpoints, for every legal sequence through draw
23 from empty under the six-row, two-hole limits. The 1,170
suffix batches contain 486,421,300 checked decision records
and exact checks of both subsequent draws. The final audit
matched every endpoint and verified every serialized policy hash. The two engines independently confirmed eight full sampled
suffix policies through draw 23 and agreed on a board that survives
one next draw but fails the two-draw requirement.

A closure check replayed sampled finite policies into a graph of
5,117,938 complete states across all 35 phases, joining occurrences
of the same board and remaining bag. The graph includes 8,503,433
distinct checked transitions. Repeatedly removing states missing a
response to some legal draw removed the entire represented graph.
This leaves open closure using moves or states outside the archive.

Adding every legal placement between the same 5,117,938 states
raised the number of distinct edges to 10,371,376. The closure
remained empty, with the same forced exit on draw 15 from the
empty start inside this graph. Bend found legal moves for all
2,193 tested missing reveals at the nominated frontier. After
adding verified one-bag policies from 297 frontier roots and
checking all placements between the enlarged 6,301,333-state
pool, the empty-board exit rank stayed at 15. The newly selected
missing replies are different states at the same bag boundary.

The phase-four catalogue now includes 104,519 oriented boards
that can guarantee one bag and the next reveal under the move
caps. It was derived from an exact census of 130,097 distinct
reflection classes reached by the new frontier witnesses.
The earlier narrow catalogue gave zero matches among the 114
tested phase-six roots. The enlarged target admits 85. Both
engines replayed these bridges. From one actually reached
draw-14 root, both engines also checked a second bag and the
next reveal through draw 29, replaying 1,794,393 decisions
from that root. This is a conditional continuation. Restricting the
draw-14 endpoint to the 155 oriented roots supported by these
bridges does not admit an opening from empty, even when the first
bag boundary can use all six rows.

The broader censuses resolved 373,169 mirror classes. Both engines
replayed 268 bag bridges covering all five bag-boundary residues.
Only 206 of their 150,376 distinct endpoints already have an
outgoing bridge in those certificates. Adding the new policies to
the all-moves graph increased it to 7,730,476 complete states and
15,144,759 distinct edges. The sampled graph still has no closed
subset. Both engines verified a return from the newly selected
draw-14 frontier board into the expanded phase-four catalogue.

A controlled-predecessor sweep rules out a closed policy contained
in these five sampled boundary catalogues, including the empty board.
One full bag advances occupied-cell residue by eight modulo ten.
Each search tests every possible next reveal and retains a board
when some legal response to each reveal forces a return to the next
catalogue. Every work-limited case is retained. The contracted
phase-six upper bound has 1,796 oriented boards. Searching the
remaining 4,377 phase-eight mirror classes against it leaves 20
oriented boards, including six unresolved mirror classes. All
19,116 phase-zero mirror classes fail against even that upper
bound. Both engines replayed 12 positive phase-four return
policies and all four exact positive phase-eight return policies
from this contraction. The sampled catalogues leave other
six-row, two-hole states available for further search. An additional
Rust run without the sparse target index confirmed all 19,116
losses. Bend independently confirmed 36 of 64 sampled losses,
with 28 work limits. Both engines also replayed six newly
discovered phase-eight returns. None of the 19,116 original
phase-zero classes or 20,000 additional sampled shapes could
force a return into the enlarged 32-board phase-eight target.

Training on exact conditional return labels improved adversary
ordering. The fitted value put a losing reveal first on 234 of
300 held-out losing boards, compared with 221 for the reference
checkpoint. It reduced search expansions by 3.9% on the
450-board comparison without changing any verdict. The wall-time
comparison showed no incremental speedup from the fitted order.
The direct one-reveal search reduced median time on that panel
from 20.87 to 17.19 seconds with identical expansion counts.
A fit across three boundary phases was then used to prioritize
previously unsampled phase-six boards. The exact solver found
177 returns among the top 4,000 scored boards and 41 among
4,000 disjoint sampled controls. Work limits affected 10 scored
boards and three controls. Both engines replayed policies for
64 of the newly discovered phase-six classes. The next pass
checks phase-eight returns into the enlarged 1,924-board
phase-six target.

A complete inverse search strengthens the phase-eight obstruction.
For the 32-board target, the canonical Rust solver found no
winning six-piece suffix after an initial I, J or L. The native
Bend inverse agreed on all layers through three pieces and on
every remaining layer restricted to the six pieces after I.
This rules out forcing a full bag into that particular target
from any board under the six-row, two-hole limits. Adding a
newly replayed mirror pair gave a 34-board target and preserved
all three missing suffixes in Rust. Bend independently updated
its complete inverse receipts for the I suffix and agreed at
every layer, including the empty final layer.

Bypassing membership at the intermediate phase-six boundary
gave five independently replayed two-bag returns from phase
eight to phase four. Their first extraction reached 72 distinct
phase-six boards already in the expanded catalogue. Preferring
unseen waypoints gave a second replay covering four roots, with
six new oriented phase-six boards. The other root reached the
search work limit under that order. Both engines also replayed
returns for the remaining 154 exact positive phase-six classes
from the ranked census. The enlarged phase-six target now
has 2,238 oriented boards. The sweep against it found no new
phase-eight returns, with 16,288 exact losses and 30 work limits.

Both engines checked 413,742 visible decisions from 72 reached
draw-14 roots, including all legal continuations through draw
24 from those roots. They rejected a terminal board that can
guarantee two more draws but fails the third. The continuation
census and search for an opening from empty remain in progress.

A three-draw fit reduced conditional loss on the tuning sample
from 2.8733 to 0.4673. The held-out greedy placement coverage
fell from 287 to 273 of 343 mixed decisions. Training on grouped
placement preferences matched 287 of 343 and covered all
reveals on the same 17 of 40 feasible boards. The multiphase
checkpoint remains the reference for placement ranking.

An adversarial-reveal repair expanded the phase-eight target
from 40 to 66 oriented boards. Bend and Rust confirmed the
40-board I obstruction. In that target the closest boards after
I preserved at most two of the six legal next reveals. A
targeted search found one six-draw suffix whose target
enlargement could be reduced to 13 new mirror classes. Both
engines replayed the resulting policy. The full predecessor
then found four phase-zero boards that force every legal bag
into the 66-board target, and both engines replayed all four
policies. Both inverse checks exclude any full-bag return to
those four phase-zero boards because the final S, Z and T
suffix has no winning board. None of the 26 added orientations
forces a return to the contracted phase-six target.

The post-I action fit was audited on 432 independent reveal
checks. It selected 315 of 363 safe placements on mixed
held-out decisions, compared with 314 for the multiphase
parent. Its production PUCT actor averaged 596.38 pieces in
48 matched, capped games, compared with 587.73 for the play
reference. The paired interval included zero, and all 12
adversarial probes topped out.

The 88,955-board draw-24 target admitted five of the seven
initial reveals under the three-row bag-boundary cap. S and Z
were exact losses. With a wider target and six-row boundaries,
both engines independently replayed an S-opening prefix
covering 242,929 decisions into 19,943 checked continuation
candidates. Two full opening prefixes from empty then passed
Bend and Rust replay. The smaller endpoint family contains
85,287 draw-14 boards and covers 2,330,543 visible decisions.
Its suffix replay is complete through [draw 24](#verified-opening-through-draw-24).

The six-board phase-zero target removed the S, Z and T
obstruction. Two new boards came from checked ten-draw
continuations into the broader phase-eight catalogue. The
inverse of the six-board target left three missing suffixes,
after O, J or L. Two more mirror classes repaired the O case.
The full inverse of the resulting ten-board target found all
six-piece suffix masks represented, but no single board could
respond to all seven first pieces. The native final predecessor
pass found only one supported reveal for each of its 742
candidate boards.

A targeted search did find a previously uncatalogued phase-two
board that forces a full bag into a broader phase-zero set.
Both engines replayed the policy and a reduced form that needed
only four additional mirror classes beyond the 733-board
phase-zero return catalogue. The checked reduced policy
reached 11 distinct boards. All four stronger two-bag searches
from the added classes reached their work limits. A separate
inverse check ruled out guaranteed entry into the phase-two
board and its reflection from the preceding phase. Bend and
Rust agreed that a legal bag ending with O, S, L and J
has no winning suffix into that target.

The phase-zero value fit chose a safe move on 442 of 747
decisive held-out mixed turns, versus 433 for the parent.
Focusing training on the weakest two reveals per board raised
this to 447. The parent covered all seven reveals on two of
80 eligible held-out boards. Each new fit covered one.

Independent draw-24 replay now has a proof-preserving
optimization. Both engines replay every archived placement.
They share exact three-draw terminal results only for identical
packed boards checked under the same caps and bag phase.
On three fixed replay groups, combined elapsed time was
60.69 seconds with reuse and 102.89 seconds without it.
A separate shard uses this method while ordinary replay runs.

Adding the checked new return and opening policies gave an
induced graph of 8,282,154 complete states and 16,653,901
distinct checked legal transitions. It still has no closed
subset. The earliest forced exit from the represented graph
remains draw 15 from empty.

At the phase-two entry cut, all 117 nominated O/S/L/J
suffix roots failed against the 3,383-board return catalogue.
Twelve passed against the wider phase-two catalogue. One
additional mirror class sufficed for a replayed repair, and
subsequent exact repairs handled the five- and six-piece cuts.
The inverse of the resulting 29-board target has candidates
for each six-piece mask, with an empty full-bag predecessor.
Of 114 nominated phase-two waypoints, 59 could force the next
bag into the broader phase-zero target. The four tested I
suffixes still failed when restricted to those onward returns.

An enlarged search found 85 phase-four roots that force a
complete bag into the original phase-two catalogue. Both
engines replayed policies for 15 roots. The same 1,006-root
panel yielded zero returns into either the smaller phase-two
return catalogue or the selected set with onward continuations.
An expanded screen found 285 more phase-two mirror classes with
an onward return. All 15 replayed phase-four roots still failed
against the combined target.
The newly added phase-two board independently survives 15
draws under the caps. It cannot force a two-bag return into
the earlier wide phase-eight target.

Bend and Rust independently replayed eleven-draw suffixes
from 12 reached draw-14 roots through draw 25. A paired
terminal fixture survives three further draws and fails the
fourth. The complete draw-24 replay from empty is described
[below](#verified-opening-through-draw-24). The previous full Bend test
run passed 330 entries and rejected both negative controls.

The follow-up replayed all 85 phase-four witnesses into the
broad phase-two target. Screening the newly used endpoints
added 309 onward phase-two mirror classes. None of the 85
could force a return into the enlarged onward target.

A separate scan of the existing phase-four catalogue yielded
18 exact two-bag return candidates after screening all 52,276
mirror classes by target inclusion and 48 residual exact queries.
The nested phase-two target has 1,186 oriented boards. Bend and
Rust replayed the full two-bag returns for 15 phase-four roots
through all 380 phase-two waypoints into the phase-zero target.
Both engines also replayed two new phase-four roots harvested
from already checked draw-24 branches outside the catalogue.
The enlarged 44-board phase-four upper bound still has no
five-piece predecessor after an opening I and J. The native
and canonical inverse layers agreed all the way to the empty
O/S/Z/T/L set. This obstruction applies to that upper bound.

The direct query past I and J then admitted one of 16 tested
roots without fixing the intermediate phase-four catalogue.
Both engines replayed the 12-draw continuation into all 50
phase-two endpoints and independently checked the next bag
back into the phase-zero catalogue. The resulting 19-draw
guarantee is conditional on that post-I/J root. Twelve of the
other tested roots failed exactly and three reached the budget.
One new mirror class expands the upper-bound panel to 46 oriented
boards. The canonical inverse now has states for every six-piece
remaining mask, with zero full-bag predecessors from 306 such states.

A phase-two reveal fit reduced exact search expansions on 271
held-out roots from 24,728,124 to 24,100,086 with identical
verdicts. Its mean in a fresh 32-game six-row, two-hole panel
fell from 681 to 545 pieces against the play checkpoint.
A second fit retained the play checkpoint's scores on 18,842
previously replayed turns. It lowered held-out conditional
cross-entropy from 0.60062 to 0.49652. Its fresh matched panel
averaged 628 pieces, versus 539 for its parent and 630 for
the play reference. All tested checkpoints still failed fresh
adversarial probes.

A separate phase-four fit ranked the two newly reached
return boards 268th and 368th out of 2,482 held-out boards,
up from 426th and 550th. All 1,863 states in its first fresh
discovery panel failed against the current return target.
The checked `value_keys_append_closure` law allows batches to
depend on the same full admission support while verifying
their own source turns. That law does not supply a concrete
closed support or entry from empty.

Checking the opening reveals separately at phase six gave
37 exact losses, two exact positives and 59 work limits.
The two positives were already supported by the 46-board
phase-four target. Recertifying the older phase-two targets
against the onward phase-zero catalogue added 100 mirror
classes. The wider target still retained the same 18
phase-four return classes across the original catalogue.

Both engines replayed a new continuation through draw 30
from the reached draw-14 root with packed board
`(0, 51118083)`. The replay checked 1,714,361 decisions
and all two-draw continuations from 295,721 terminal boards.
This root failed the forced two-bag return even after
119 more phase-two mirror classes were added from its
natural endpoints. The direct three-bag query reached
its work budget and remained unresolved.

The induced graph grew to 9,051,511 states after adding
the last return policies and independently replayed
replies for 13 frontier boards. Its first forced exit
from empty remained draw 15. Connecting the independently
checked draw-23 opening and its first two suffix placements
raised the graph's first forced exit from empty to draw 17.
The resulting 12,738,778-state graph had no closed subset.

Exact phase-six reveal supervision ranked a supported
reveal first on 54 of 192 held-out boards, versus 33 for
the parent. The same checkpoint played shorter fresh
games than either play reference. A separate fit on
legal placement pairs from the graph chose the longer
graph-supported continuation on 366 of 600 held-out
pairs, versus 362 for its parent.
In fresh games that fit averaged 538 pieces, versus 621
for its parent. Both specialized fits remain search aids.

The new critical frontier in the connected graph was found
in a checked draw-23 suffix after I and O, at draw 16. Both
engines verified its continuation through draw 32. The
replay checked 236,846 policy decisions and every legal
four-draw suffix from 42,819 terminal boards. The direct
twelve-draw query into the onward phase-two target failed
for that same board. A subsequent continuation from that board
passed independent Bend and canonical Rust replay through draw 33.
Both checked 228,938 policy decisions and all five-draw continuations
from 40,160 distinct terminal boards.

Training on exact two- and three-draw continuation labels improved the
greedy learned selector under the six-row, two-hole caps. Across all
5,040 first-bag orders its survival increased from 3,356 to 4,875.
Across all 35,280 eight-draw orders it increased from 21,988 to 32,789.
The earliest cap violation moved from draw three to draw five. Bend
computed the labels and the canonical Rust engine independently matched
700 stratified checks. Controllers that checked two or three future draws
before ranking legal placements covered all first-bag orders. They covered
34,936 and 35,224 eight-draw orders, respectively. Their earliest cap
violation was draw eight. The four-draw controller covered all 35,280
eight-draw orders and 211,404 of 211,680 nine-draw orders. Its first
cap violation occurred at draw nine.
Across 32 matched fresh games capped at 1,024 pieces, the two- and
three-draw fits averaged 373.78 and 347.91 pieces. The whole-game
reference averaged 568.59 pieces and remains the reference for play.

An opening-only four-draw check kept the whole-game PUCT weights and
reconsidered their placements when a stronger continuation was available.
Across 96 matched fresh games capped at 2,048 pieces, the guarded actor
averaged 785.13 pieces versus 781.82. The paired interval was −39.75 to
49.66 pieces. A separate fit on exact draw-25 placements selected a
viable option on 61 of 102 held-out turns, compared with 63 for its parent.

The draw-25 opening audit reconstructed all 85,287 draw-14 leaves from
the archived placements. Both engines replayed a patch to 261 final
placements and checked eleven-draw continuations from all 259 replacement
leaves. A targeted search found usable alternatives for 429 of the 5,905
affected visible turns and exact losses for every alternative at 1,140
turns. Backing up one placement supplied a conditional guarantee through
draw 25 from 26 reached draw-12 boards. Both engines checked the two-draw
prefixes and all 27 eleven-draw continuation roots.

On matched samples of actual draw-28 endpoints from the checked draw-16
continuation, learned priority found 51 one-bag returns to the phase-zero
target on 1,100 candidates. Matched sampling found 18. Both engines
replayed returns from 12 boards. The original draw-16 root could not
force entry into the 134 orientations of the discovered return boards
within twelve draws. The new and existing rankers each found 88 positives
in fresh panels of 700 nominations. After adding the newly found
returns, all five legal reveals at the original draw-16 root still
failed exactly against the expanded 312-board target.

##### Verified opening through draw 24

The checked opening from empty now guarantees 24 placements for every
legal 7-bag draw order under the six-row, two-hole caps. Bend and canonical
Rust replayed the fourteen-draw prefix with 2,330,543 decisions and
85,287 distinct boundary boards. The suffix receipts cover every one of
those boards through another full bag and three further draws. The
composition audit matched the complete boundary set, checked archive
digests and both engine reports, and accounted for every shared
three-draw terminal obligation. A mismatched policy digest was rejected.
This establishes a finite guarantee from empty. A closed policy remains
open.

The compiled rollout actor can now use the verified opening. Its sorted
index preserves all 2,330,543 prefix decisions and assigns all 85,287
boundary boards a checked archive shard. After the stored first 21
placements, a three-draw controller chooses only moves that preserve
the remaining opening guarantee. In two matched 2,048-piece panels,
PUCT guidance at those last three turns averaged 793.42 and 749.25
pieces, compared with 805.40 and 757.08 for ordinary PUCT. The paired
intervals include zero. Canonical Rust replayed 9,984 opening placements
across the three panels. The archive reader adds runtime overhead.

An exact action-label pass from reached draw-12 boards found routes
through draw 25 for both legal reveals on 111 of 315 selected boards.
Bend and canonical Rust independently replayed twenty of these roots.
An exact-reply value fit chose 42 of 57 viable held-out placements,
compared with 40 for its parent. A fit on placements at the draw-24
handoff chose the best known horizon on 18 of 29 held-out turns,
compared with 20 for its parent. The established checkpoint serves as
the whole-game reference.
An empty-board opening search into 63,620 draw-25 continuation candidates
reached its work and wall budgets. Partitioning a wider opening search by
the first observed piece gave independently checked thirteen-draw prefixes
for all seven openings. Their 63,065 distinct draw-14 endpoints lie in the
exact-search registry for draw 25. The combined receipt audit
has independently verified 16,088 of those suffix roots so far.
A separate seven-draw extension from
draw 21 passed on 93 of 128 sampled reached boards. Both engines
replayed a continuation through draw 28 from sixteen of those boards.

The split draw-25 verifier replays the archived seven-draw portion
in Bend and Rust and compares the complete set of physical endpoints.
Both engines check four further draws on each fresh endpoint. An
identical board at that same bag phase can reuse a checked result.
On the same 216,240-decision archive, the split check took 39.40
seconds compared with 80.35 seconds for the full replay and checked
26,930 fresh boards out of 38,553 endpoints. The complete draw-25
suffix replay remains in progress. Loading checked four-draw results
into the exact solver reduced expansions across three matched batches
from 7,373,775 to 5,557,902 and produced byte-identical policies.
Total wall time rose from 40.02 to 43.32 seconds, so suffix search
continues without this extra cache load.

A sorted index of the same checked four-draw obligations reduced
the same three search batches from 7,373,775 to 4,706,562 expansions
and from 41.06 to 16.86 seconds of total user CPU time. All policies
were byte-identical. Median peak resident memory rose from about
321 MiB to 338 MiB. Both engines independently replayed the first
indexed policy, and a low-partition pilot uses the index with the
same independent verification.


The low indexed partition completed 477 suffix roots. Exact
search ruled out a thirteen-draw entry into the audited physical
boards from the archived first S and first L placements. The
same two placements failed when the destination was widened to
23,137 orientations using reflection.


The second-bag policies can still be improved within individual
observed turns. The first-S prefix used 153 checked substitutions,
reducing the remaining physical draw-25 obligations from 9,527
to 3,932 under the same frozen destination audit. Repeating the
substitutions for all seven initial reveals cut their combined
unverified physical endpoint set from 37,890 to 19,605 under a
later frozen audit. Both engines replayed every revised prefix.
Grouping mirror-equivalent obligations leaves 14,832 classes.
Bend and Rust independently replayed the reflected replacements
for the first S and J branches, reducing the chosen opening
family to 12,351 pending mirror classes. With newer suffix receipts
and a checked reflection of the first-S policy for Z, 11,691
classes remained at that audit. A subsequent repair pass tried exact
substitutions one to six draws before the draw-14 boundary. Against the
same frozen target, the first-S obligations fell from 1,190 to 101
physical endpoints. The next audit and eighteen additional independent
suffix checks covered every endpoint of that branch. Bend and Rust
now verify survival through draw 25 from empty when the first reveal is
S. Reflection extends that result to Z, whose opening prefix passed both
engines. Repairs up to nine draws before the boundary also reduced the
pending O, I, T and L branches. Both engines replayed the unified policy
from empty for all seven first reveals again. The prefix has 1,711,431
decisions and 31,388 physical draw-14 endpoints. The frozen suffix audit
leaves 1,351 distinct endpoints up to reflection. The next audit
includes 18,772 physically verified suffix roots and reduces the
unified policy's worklist to 1,322 additional mirror classes.

##### Verified opening through draw 25

Bend and canonical Rust verified all 1,322 remaining classes.
The unified opening from empty has 1,711,431 decisions in its
fourteen-draw prefix. Its 31,388 physical endpoints form 17,343
mirror classes. An independent composition audit matched every
class to an eleven-draw suffix, inherited or newly replayed. It
also detected a deliberately omitted class. This guarantees 25
placements from empty for every legal 7-bag order under the
six-row, two-hole caps.

The draw-26 follow-up sampled 56 recently checked draw-14 roots.
Bend and Rust verified the extra draw from 51, and exact canonical
search ruled it out on five. Across the unified opening those five
classes occur as seven physical endpoints. All seventeen final
turns that reach them have no move into the retained draw-25
targets. The two-turn search ruled out all 29 affected reveals
even after widening the draw-25 target to 37,122 orientations.
Three of the 22 affected reveals have checked repair policies
three draws before the boundary. Both engines replayed the patched
opening. Its 1,711,421 decisions reach 31,385 draw-14 boards, four
of which still match the previously proved draw-26 losses. The
patch preserves the universal draw-25 guarantee.

The next sample covered 88 additional draw-14 classes reached by
this opening, including 81 with independently verified draw-26
continuations. The seven exact losses occur in eight physical
orientations, bringing the known losing endpoints to twelve.
A new search repaired affected turns up to four moves before the
boundary. Both engines replayed the resulting 31,380 endpoints
and confirmed that all retain draw-25 coverage. The revised prefix
reaches eight of the twelve known draw-26 losses. Extending the
repair to six moves before the boundary left just three known
losses among 31,362 independently replayed endpoints. Checking
the entire second bag left the same three blocked refill turns
against the fixed draw-25 endpoint catalogue. The universal
guarantee from empty remains draw 25.

Replanning the first bag found a route into the 505 of 508 previous
draw-seven boards that can force a second bag into the repaired
draw-25 catalogue. Bend and canonical Rust replayed 1,730,991
decisions and matched all 33,539 physical draw-14 endpoints.
Every endpoint retains an eleven-draw continuation and the new
opening avoids all twelve previously proved draw-26 losing classes.
Its 18,125 endpoint classes still require draw-26 classification
and composition. The census reuses 101,057 independently checked
five-draw tails. On 48 matched roots, the indexed and unindexed
searches agreed on every verdict. Expanded positions fell from
21,560,769 to 14,100,694.

A separate draw-26 route requires the draw-21 board to enter the
checked five-draw catalogue. The targeted search classified all
18,125 current draw-14 classes and accepted 7,678. Both engines
replayed entry into those candidates from 89 reached draw-seven
boards. Empty cannot force entry into that reflection-closed set
of 148 orientations. The census without a required draw-21 target
continues to find new draw-26 losing classes.

Bend and Rust checked the full composition from four reached
draw-seven boards through draw 26. Their replay discharged 1,014
draw-14 mirror-class obligations and reached 170,957 orientations
with inherited checked five-draw continuations. Two direct searches
of ten selected draw-seven boards reached every root's work limit.

The next repair excludes all 58 draw-26 losses found in a frozen
1,356-class census snapshot as well as the original twelve. Both
engines replayed 1,659,459 decisions covering 33,102 physical
draw-14 endpoints. Every endpoint retains draw-25 coverage.
Continued classification found eleven more losing classes reachable
by this repaired opening. The universal guarantee remains 25 draws.

Independent five-draw replay added 26,850 mirror classes from an
earlier draw-21 archive, raising the indexed total to 127,907.
The expanded target accepted 8,448 draw-14 classes and increased
the number of reached draw-seven boards with replayed entry to 108.
Empty still cannot force entry into the resulting 180 orientations.
The exact per-reveal check accepts only a T opening for both
fixed catalogues.
The newer repaired opening has only two draw-14 mirror classes outside
the earlier census. Both independently replayed through draw 26.

A further repair based on 2,364 classified roots excludes 110
newly identified draw-26 losses plus the original twelve. Bend and
Rust agreed on 1,629,834 decisions and all 32,917 physical endpoints.
Their inherited suffixes still guarantee 25 draws from empty.
The same census subsequently found 18 losing classes reached by
this opening. A separate exact check found one additional loss among
its five classes outside the earlier census. Both engines verified
the other four through draw 26.

An early draw-26 guide fit used 1,519 exact reveal labels from
217 training boards. The checkpoint selected on tuning
cross-entropy reduced held-out cross-entropy from 0.993 to 0.158
over 385 reveal labels on 55 mirror classes. The same five losing
boards took 20 reveal checks to identify with the fit and 18 with
the reference. On the same 55 boards, exact search used 21,407,935
expansions with this fit and 21,359,253 with the reference, with
identical verdicts. The fit does not replace the reference.

The first actual placement audit classified every legal afterboard
on 88 reached turns whose archived moves lose before draw 26.
Forty turns have a safe alternative. The other 48 require an
earlier decision change. Bend and Rust independently checked
all 40 replacements and preserved the 25-draw opening. Scanning
one move earlier found a two-draw solution from 42 of 90 reached
states, with a response after either reveal. Six states were
ruled out and 42 remained open under the tested work limits.
The composed two-engine repair preserved the 25-draw guarantee
and reduced known losing endpoint orientations from 197 to 194
under the same snapshot of classifications.

Direct action training used 777 exact reveal labels and 24
cross-board preferences. On a separate set of 145 losing turns,
62 had a safe immediate move. After excluding one turn that shared
a soft training anchor, the value fit chose a safe move first on
35 of 61 turns, compared with 44 for the reference. The
broader reveal-order fit also needed 2.37% more native search
expansions on its 59 held-out boards despite lower held-out
cross-entropy. The replacement moves above were selected with
exact continuation checks and received independent replay.

Training only on reference placement mistakes, and keeping the
reference targets for correctly ranked turns, produced a separate
checkpoint. It tied the reference on 21 internal held-out turns.
On 52 independent repairable turns it selected a safe move first
34 times versus 31, using 80 rather than 84 ranked checks.
Across 32 fresh matched games capped at 1,024 pieces, the
fit averaged 559.66 and the reference averaged 581.59. The paired
95% bootstrap interval was −214.91 to 170.16 pieces. All eight
fresh adaptive probes defeated each checkpoint. The earliest
loss was draw 13 for the fit and draw 15 for the reference.
The reference stays in use for whole-game play.

Bend and canonical Rust now certify draw 26 from empty for either
an initial O or an initial T. The combined policy checks all
first-bag reveals, and its two certified branches reach ten
draw-seven boards and cover 3,021 draw-14 mirror-class
obligations. All suffixes in this composition replayed in both
engines. The universal guarantee across all first reveals is
25 draws. Enlarging the checked five-draw index to 185,710 classes
and adding the separate target-free wins produced 25,746 physical
draw-14 targets. Initial I, S, Z, L and J could not force entry
into this particular target.

Across two disjoint geometry-stratified panels of actual draw-21
handoffs from the O and T branches, Bend and Rust agree on all
21,021 classes. Of these, 17,032 permit six further draws and
3,989 lose within that horizon. The resulting bank contains
34,036 physical orientations. The predecessor search accepted
and independently replayed 142 of the 3,021 reached draw-14
classes into this bank. All ten reached draw-seven boards
failed the one-bag entry query into those 142 classes.

A broader guide fit used 13,132 exact six-draw reveal labels and
942 within-board preferences. On 37 held-out reached placement
turns with a safe move, it picked a safe move first 25 times,
compared with 23 for the reference. Finding the first safe move
needed 65 ranked checks with the fit and 60 with the reference.
Cross-entropy fell from 1.878 to 0.615 on 558 other held-out boards,
while the number of reveal checks needed to find a losing reply
rose from 605 to 706. The fit remains experimental.

The draw-26 search isolated the missing second-bag obligations
for initial I, S and L. Targeted classification closed all 13
requested draw-seven classes for the S candidate. The expanded
pool also supports an L candidate. Both candidate first bags
replayed in Bend and Rust. The first S and L candidates shared
1,955 distinct target-free draw-14 obligations. Choosing a target
separately for each second-bag reveal reduced the shared set to
855, including 64 independently verified under the first route.
Both engines also replayed the additional fixed-tail obligations
for the revised route. After I, conditioning on the second reveal
reduced the requested draw-seven set from 31 to nine. Those
additional obligations occur after an S or L second reveal. Five
of the nine can force entry into the current draw-14 candidate
set. New target-free labels from reachable draw-14 boards accepted
one of the remaining four draw-seven roots.

Under the six-row, two-hole envelope, both engines checked
all 279 remaining draw-14 suffixes for the L opening. The composed L
policy guarantees draw 26. Both engines also replayed the J first bag
into 20 boards covered by the L policy and its reflection.

An expanded catalogue of 316,435 independently checked five-draw
mirror classes covered all three previously missing post-I reveals.
Replaying an I first bag with a smaller terminal set reduced the
draw-seven handoff from 72 boards to 22. Both engines checked 5,093
first-bag decisions. The continuation has one draw-seven board with
reveal-specific policies and 21 with ordinary second-bag policies.
The resulting draw-14 handoff includes 3,956 already verified
classes. Both engines replayed all 526 fixed-target suffixes and
confirmed 370 of the 672 additional exact suffixes. A separate
policy chooses the second-bag continuation per reveal on the seven
boards with outstanding obligations. Both engines replayed all 70
remaining suffixes for that route, completing draw 26 after I.
The compact S first bag reaches 17 boards, down from 31. Sixteen
already had independently checked continuations. Both engines
replayed the remaining board's reveal-specific witnesses and all
35 additional draw-14 suffixes. Both engines also replayed the
Z first bag into the S support and its reflection.

The seven initial-reveal certificates compose into a guarantee of
26 draws from the empty board under the six-row, two-hole envelope.
The policy selects a branch on the first revealed piece and then
follows the checked online decisions. The all-reveal draw-27
composition and infinite closure remain open.

On 126 reached draw-14 classes outside the original fixed six-draw
target's predecessors, the target-free draw-27 search found 122
exact wins and four exact losses. Both engines replayed eight sampled
positive roots through draw 27. The cached and uncached native
controls agreed on all fourteen verdicts. Using the independently
checked six-draw index reduced the matched work from 22,724,695
to 22,064,825 expansions.

Twenty additional draw-14 suffixes reached by the candidate O second
bag replayed in both engines through draw 27. Their checked handoffs
contributed 15,536 six-draw mirror classes. The enlarged catalogue
contains 41,990 checked mirror classes, and both engines replayed
470 of the 937 O draw-14 classes into it. Choosing a target separately
for each of the 21 second-bag reveals from the O opening reduced
the unclassified suffixes from 630 to 229. A further 97 exact
positives required independent replay at staging.
The expanded catalogue also gave checked continuations for 1,347
of the 2,426 T draw-14 classes. None of the seven actual T draw-seven
boards can force entry into the combined checked O and T targets.

The next O entry used 182 exact positive suffixes awaiting
independent replay. Growing the checked six-draw catalogue to
62,213 mirror classes and selecting a target per second-bag reveal
reduced that number to 84. Both engines verified all 84. A single
two-bag policy reconciled 54 overlapping choices. Both engines
replayed its 11,420 decisions and matched all 677 draw-14 boards
to the checked suffixes. After a first O this guarantees draw 27
for every legal later reveal. Across all first reveals the
guarantee from empty remains draw 26.

Reusing the O suffixes expanded the checked T support to 2,116
of its 2,426 reached draw-14 classes. Two of the seven T draw-seven
boards now have a full checked continuation. On the other five
boards, 26 of the 35 next reveals can already reach a checked
suffix. The nine other reveals have candidate second-bag policies
with 63 previously unclassified suffixes at staging. Exact search
found 62 wins and one loss. A revised T policy avoids that loss
and reaches only exact positive suffixes, with 37 independent
replays outstanding at staging.

Both engines then replayed all 37 T suffixes. The composed two-bag
prefix reconciles 35 overlapping choices, replays 32,878 placements,
and matches all 2,474 physical draw-14 endpoints to checked
suffixes. An initial T now guarantees draw 27 for every legal later
reveal, as does an initial O. The guarantee across all openings
remains draw 26.

The shared O and T continuation bank contains 129,891 checked
six-draw mirror classes. Both engines joined 4,141 additional
draw-14 classes from the S, L, and I opening candidates to that
bank. A second-bag policy can already guarantee entry to a checked
draw-27 suffix at 4 of the 17 S handoffs, 6 of the 29 L handoffs,
and 11 of the 22 I handoffs. At staging, preserving the existing
draw-26 fallback left 1,128 distinct draw-14 suffixes to classify.

An exact full-bag scout tested 288 reached draw-21 classes from
the O and T branches. It found 269 that could survive the fourth
bag. Both engines independently verified 24 of those continuations
in 126,768 placement decisions. These checks extend the guarantee
through draw 28 from the tested starting boards with checked
continuations.

The destination-free Rust census tested all 627 mirror classes at
the end of the published two-bag O policy and found a draw-28
continuation from each. A matched T panel had 71 exact positives
and one loss among 72 classes. Both engines replayed four complete
draw-28 continuations per opening, checking 21,921,879 decisions.
The census covers the O boundary in Rust. The independent replays
cover the sampled starting boards. The induced graph with these
eight archives has 29,274,566 complete states and an empty fixed
point. Its earliest forced graph exit from empty remains draw 17.

The S, L, and I suffix census found 1,070 exact positives and 58
losses across all 1,128 prior obligations. Five formerly unresolved
reveals reached the checked draw-21 target in two bags. The other
two occur at the same S draw-seven board. A revised S first bag
avoids that board, and both engines replayed the composed two-bag
prefixes for S, L, and I. The three prefixes reach only exact-positive
draw-14 suffixes. At composition, 733 distinct suffixes still needed
independent replay, including 159 for S.
The S continuation is now fully checked. Both engines replayed the
155 additional draw-14 policies still needed at execution and checked
56,005 distinct new six-draw tails. The checked Z first bag enters
the S draw-seven family up to reflection. O, T, S, and Z therefore
guarantee draw 27. The uniform guarantee remains draw 26 while the
L, J, and I continuations are checked.

The remaining L and I continuations are now checked. Their two
engines verified 88,549 and 66,771 additional six-draw classes,
respectively. The J and Z two-bag prefixes were also replayed to
checked L and S continuation classes. The combined empty-board
policy reconciles 1,411 overlapping choices and checks 355,656
placements in the first two bags. All 7,442 draw-14 classes have
checked suffixes. This gives a uniform guarantee through draw 27
under the six-row, two-hole cap.

Replaying six additional O continuations as two seven-draw
obligations required 27,813 checked prefix choices and classified
4,829 new fourth-bag handoffs in both engines. The independent O
coverage grew to ten draw-14 classes. Adding the critical frontier
repairs, new prefixes, and two-bag bridges to the induced graph
brought it to 30,058,086 states. The fixed point stayed empty, and
the first forced graph exit stayed at draw 17 but moved to board
`(17043520, 52195393)` with bag `93`.

Grouping the exact earliest-exit paths found 3,519,867 distinct
rank-one endpoints in that induced graph. The diagnostic keeps ties
among both earliest-exit draws and longest-delay placements. Adding
396 shared second-bag policy archives and the later prefix
archives grew the graph to 35,658,539 states and reduced the tied
frontier to 3,322,563 endpoints. The earliest graph exit and the
empty fixed point stayed the same.

The expanded independent fourth-bag bank joined 429 new O and
1,540 new T draw-14 classes, taking coverage to 493 of 627 O
classes and 1,585 of 2,053 T classes. In the 403-board tested
draw-seven family, two boards can force entry into the combined
draw-28 bank. None of the seven initial reveals can force the
first bag to end in those two classes. The larger direct search
reached its work limit on all seven reveals.

The enlarged six-draw index gave the same verdicts on 24 matched
O-opening queries and reduced state expansions from 36,657,551
to 34,182,297.

A six-row value fit trained against the verified draw-26 handoff
set. The first-ranked placement moved from one to four supported
first reveals, and focused first-turn fits reached all seven.
Bend and Rust replayed one combined first bag using the model's
selected first moves. It has 3,315 decisions and reaches 112
boards with checked draw-26 continuations. The model currently
selects a supported second move on 13 of those 42 next reveals.
It averaged 407.48 placements on 48 matched PUCT games capped at
512 pieces, versus 383.92 for the entry experiment's reference.
The paired interval was −34.90 to 81.10 pieces. The fit remains
an experimental opening checkpoint.

Exact second-move supervision improved this checkpoint from 13 to
36 supported choices out of 42. A focused follow-up reached all
42 while preserving the seven first moves. Bend and Rust replayed
all 49 learned choices as part of a 3,430-decision first-bag policy
with 112 checked handoffs. The learned first two moves followed by
that checked continuation guarantee draw 26. In 64 matched PUCT
games capped at 512, the 42-choice fit averaged 384.25 placements
against 353.17 for the 36-choice checkpoint. The paired interval
was −26.38 to 89.45 pieces.

The next fit improved from 112 to 156 supported choices across
200 distinct third-move turns and preserved all 49 earlier choices.
Bend and Rust replayed the resulting first-bag policy with exact
choices on the other 44 third-move turns. Both engines checked
2,962 placements and 94 handoffs to the draw-26 continuation.
Focusing the next fit on those 44 turns raised coverage to 196
out of 200, preserving the first two moves and all 156 learned
third-move successes. The hybrid replay with four exact third-move
choices checked 2,775 placements and 86 handoffs in both engines.
Across 64 fresh matched PUCT games capped at 512, the focused
fit averaged 416.75 placements versus 399.59 for the earlier
third-move fit. The paired interval was −37.44 to 72.89 pieces.
Training on the final four turns with 48 exact labels reached
all 200 third-move choices while preserving all 49 first and
second choices. Both engines replayed the 249 learned choices
within a 2,747-decision first bag and checked all 84 handoffs.
Using the three learned moves followed by that continuation
guarantees draw 26.
On another 64 matched PUCT games, this opening checkpoint
averaged 355.97 placements versus 394.22 for the 196-choice
checkpoint. The paired interval was −95.30 to 22.00 pieces.
The 200-choice checkpoint remains an opening checkpoint.

The next training panel has 528 distinct fourth-draw turns. The
three-move checkpoint covers 396 of them. Reconciliation after exact
supervision raised this to 478, and a focused pass reached 495 while
preserving all 249 earlier choices. Both engines replayed 2,576
placements and 73 checked handoffs with exact choices on the
remaining 33 fourth-draw turns. The composed guarantee remains
draw 26. In 64 fresh matched PUCT games the intermediate 478-choice
fit averaged 384.34 placements versus 400.48 for its parent, with
a paired interval from −72.88 to 40.56 pieces.
The 495-choice fit averaged 333.64 against 365.34 for the
478-choice checkpoint on 64 fresh matched games. Its paired
interval was −92.36 to 27.63 placements. A later focused fit
reached 503 fourth choices and still preserved all 249 earlier
choices. Bend and Rust checked its 2,582-decision first bag and
73 handoffs with exact choices on the other 25 fourth turns.
A further fit reached 514 of 528 fourth moves and retained the
249 earlier choices. Both engines checked the same first-bag policy,
now using learned choices on eleven additional turns and exact
choices on only 14. The focused weights are used for the checked opening.

Two further fits reached all 528 fourth-move choices without
changing any of the earlier 249. Both engines then verified
all 777 learned choices against the stronger draw-27 continuation,
with 2,578 placements in the first-bag witness and 73 handoffs.
On 64 fresh 512-piece PUCT games, the final four-move checkpoint
averaged 341.58 versus 310.92 for its parent. The paired interval
was −19.67 to 82.17 pieces. A fifth-move specialist improved
coverage from 637 to 748 of 807 positions while using the
previous checkpoint for the first four moves. The specialist's
draw-26 witness uses 59 exact fifth-move choices.
The same fifth-move choices checked against the draw-27 handoff
set. Training on the remaining exact labels brought the fifth
specialist to 797 of 807 positions. Its first-bag replay combines
the 777 earlier model choices and 797 fifth choices with exact
fallbacks on ten turns. Both engines replayed 2,500 placements
and 65 handoffs into the draw-27 continuation.
The fifth-move specialist reached 806 of 807 checked choices. Separate
sixth- and seventh-move specialists reached 665 of 672 and 229 of 229
on the corresponding first-bag turn sets. Bend and Rust replayed the
combined first-bag policy through 2,485 placements and 62 handoffs into
checked draw-27 continuations. One fifth-move choice and seven sixth-move
choices use exact fallbacks.

The 341.58 versus 310.92 PUCT comparison above loaded the archived
opening checkpoints with the raw-board encoder. Corrected evaluation of
the final four-move fit and its parent used their training encoder and
64 matched seeds at a 512-piece cap. The means were 272.05 versus
262.38 pieces, with a paired 95% interval of −46.05 to 67.28. Both lost
all 16 adaptive probes under the training caps. The fit's earliest
failure was draw 11, and its parent's earliest failure was draw 13.
The opening certificate replays used the matching encoder throughout.

Tracing all 16 failures of the final four-move fit found 15 with an
earlier PUCT move that left the verified first-bag handoff despite
an available safe alternative, ten of them on draw four. Bend and
Rust replayed continuations for eleven distinct alternative
afterstates across the fit and its reference. Training on seven
distinct turns changed three of thirteen training replay decisions
and one of four held-out replay decisions to safe handoffs. The fit
averaged 265.45 pieces on 64 fresh paired games versus 253.98 for its
parent. The paired 95% interval ran from −50.08 to 72.22. Both lost
all 16 fresh adaptive probes, so the parent remains in use for
whole-game play.

A different T first-bag policy reaches five boards whose full
continuations through draw 28 are known. Bend and Rust replayed 283
placements after the opening T and another 9,307,578 placements in
the five second- and third-bag witnesses. Their draw-21 endpoints
all have checked seven-draw suffixes. Both replayers rejected a
copy of the T prefix with an out-of-bounds placement.
Screening 60 additional first-bag board classes independently added
21 continuations. Entry searches for I, L, and S failed against the
expanded 62-orientation target. Minimizing unresolved handoffs
reduced the work to 12 classes for I, two for L, and one for S
within that target search. Follow-up searches independently checked
one of the two L continuations and two alternative S continuations.

A root prior weighted by the model's weakest next-reveal prediction
decreased mean survival from 283.72 to 207.22 placements across 64
matched 512-piece games. A separate exact filter kept every root move
that protects against all legal next reveals whenever such a move
exists. The one-reveal filter averaged 330.77 placements against
268.64 for ordinary PUCT on a different matched panel. Its paired
95% interval was 0.86 to 123.47. Both actors still failed all 16
adaptive probes on that panel. After twelve counterexample updates
with the one-reveal filter, loss on 1,797 frozen targets fell from
5.02949 to 1.53656. On 96 fresh games, mean survival rose from 273.99
to 295.00 with the same filter, with a paired interval of −27.57 to
65.50. The model still failed all 16 fresh adaptive probes. Its
earliest failure stayed at draw 12 and the median advanced from
draw 15 to 18.5.

Both arms continued for 72 further updates with fresh training seeds.
The final guarded checkpoint reached the 512-piece cap in 54 of 96
new random games and averaged 387.81 placements. The standard arm
reached the cap in 51 and averaged 386.20. With the same one-reveal
filter and 32 fresh adaptive probes, the guarded fit increased the
median failure draw from 16 to 22 and the earliest from 11 to 12.
All 32 traces still forced failure and replayed successfully. Ordinary
PUCT with those final weights also failed every probe, with an earliest
failure on draw 11 and a median of 24.5.

Greedy selection with the final guarded weights retained 510 of 777
safe archived opening turns, compared with 777 for the opening fit.
The certified opening therefore still uses its independently replayed
policy. Reintroducing the checked opening preferences recovered 753 of
777 safe choices on the same archived turns. On 16 fresh adaptive probes,
the anchored fit reduced median survival from draw 20 to draw 12.5.
Every probe still forced failure for both checkpoints. On 64 matched
random games, mean survival fell from 393.59 to 189.42 placements.

Factoring 29 independently replayed policies at draw 14 recovered 5,087
verified cut classes. The shared target then certified 29 more first-bag
continuations. An unrestricted destination search resolved 14 of 16 local
draw-14 gaps, and an alternate cut supplied the remaining three positive
obligations used by new L and S opening policies. Bend and Rust independently
checked 8,118 fresh final-bag classes across the two passes. The composed
first bag now reaches checked draw-28 continuations for O, S, Z, T, L, and
J. The selected I first-bag policy required ten missing handoffs. Eight
were independently verified after checking 25,540 additional final-bag
classes. Two I handoffs still lack a verified continuation.

Keeping targets from 128 real self-play games during the opening fit
recovered 715 of 777 static opening choices with nearly unchanged random
survival on 96 matched games. Median failure fell from draw 24 to draw 15
in 32 fresh adaptive probes, so the candidate remains experimental.
Rechecking archived checkpoints with their raw-board encoder found that
the shorter step-839 model averaged 668.69 placements at a 1,024-piece cap,
versus 543.20 for guarded afterstate step 1652 on the same 96 seeds. The
paired 95% interval was 25.28 to 221.86. Lower-rate counterexample training
from raw step 815 reached 668.71 on a separate panel, but fresh adaptive
failures moved earlier, from draw 15 to draw nine.

With step-815 weights fixed, deriving the PUCT seed from the visible state
produced identical frame traces under two supplied search seeds for all 32
replayed sequences. Bend and Rust verified all 6,586 first-bag decisions from
the resulting actor. Eleven of the 1,324 distinct first-bag boards enter the
current draw-28 continuation bank. On the ordinary adaptive panel, 32 runs
against the state-derived actor yielded two distinct failures. When each
probe started with a different first bag, the sampled and state-derived
actors both failed all 128 probes with median failure at draw 32. Earliest
failures were draw eleven and draw ten, respectively. The 219 distinct
first-bag boards reached by starting the state-derived actor with I supplied
29 more verified draw-28 continuations, while entry from I still failed
against that enlarged target. Direct search of the two residual I roots
reached wall limits.

A matched 48-update training run started each batch of four adaptive probes
with distinct legal first bags. Its two stages each recovered 96 distinct
failing orders, compared with 29 and 35 for ordinary adaptive starts. Every
checkpoint failed all 128 fresh stratified probes on the final comparison.
Exhaustive enumeration under the state-keyed policy and Rust replay of the
Bend-selected moves established survival through draw eight for the parent
and both final fits. They reached 12, five, and three stopped visible turns
on draw nine for the parent, ordinary fit, and stratified fit, respectively.
The exact one-reveal root filter left nine stopped turns for the parent
and one for the stratified fit. Both still have a losing order on draw nine.

Learned continuations nominated 2,286 draw-14 boards for the I opening.
Bend and Rust verified continuations for 1,225 of these boards and for 51
additional first-bag classes. A new I opening reaches three remaining
unverified first-bag classes. The certificate from empty still covers 27
draws under every legal order and 28 for six of the seven first reveals.

With the final stratified checkpoint held fixed, the exact two- and
three-reveal filters survived every legal opening through draw nine.
Both first failed on draw ten. The four-reveal filter survived every
opening through draw ten. Canonical Rust checked the 679,500 next turns
at its draw-ten frontier and found 60 without a legal capped placement.
Bend replayed an order that reaches one of them on draw eleven.

Exact fixed-endpoint checks found that the one-reveal actor could avoid
its first known draw-nine failure with a different draw-seven move.
The two deeper filters could avoid their shared draw-ten failure with
a different draw-six move. The two engines agreed on nine avoidable
departures in the examined frontier. The resulting fine-tunes lowered
their training loss, but each one-reveal fit still had a draw-nine
failure on exhaustive replay.

The discounted minimax target took the best placement after minimizing
each successor over all legal reveals. Unplayable revealed turns had
value zero. An independent Rust enumeration and scalar evaluation
agreed with the Bend target on 30 cases within 9.1e-8. Sixteen updates
reduced mean absolute residual against frozen targets from 0.04790 to
0.04614 on 800 held-out turns. The one- and two-reveal actors still
first failed on draws nine and ten, respectively. On 64 matched
random games with a 1,024-piece cap, mean survival was 629.17 versus
606.92 for the parent. The paired 95% interval ran from −97.02 to
139.47 placements. The direct max-min selector failed on draw four
with both the parent and fine-tuned weights.

For the three remaining first-bag I handoffs, an I reveal at the start
of the second bag ruled out entry into the current verified draw-14
bank in all three cases. Other reveals also obstruct some handoffs.
Targeting those missing reveals with learned rollouts proposed 1,246
additional draw-14 classes and independently verified 252 continuations.
None of the three first-bag roots joined the expanded bank. Two direct
searches reached wall limits and the third reached its work limit.

The certified draw-27 policy supplied 7,933 visible training turns
and 1,125 alternate placements leading to a checked next-layer state.
Bend replayed a sample of 768 canonical successor records. A
ranking-only fit on 3,077 pairs increased held-out greedy selection
of certified successors from 801 to 978 of 1,988 turns. The same fit
increased guarded PUCT selection from 626 to 628 of 1,024 held-out
turns. Direct scalar selection with a two-reveal guard increased its
exhaustively checked opening from six to seven draws. With four-reveal
guarded PUCT, both checkpoints survived all legal openings through
draw ten and failed on draw eleven. On 64 matched ordinary PUCT
games, mean survival was 556.83 versus 567.41 for the parent, with a
paired 95% interval of −129.66 to 107.80.

Conditioning the outstanding I continuation on the second-bag opening
reveal verified two of its three remaining first-bag handoffs through
draw 28. At the residual class `(17563713, 253497795)`, six of the
seven second-bag opening reveals can enter the checked draw-14 bank.
At that stage only I remained unresolved at the handoff. This pass
certified 42 draw-14 continuations and added 12,542 distinct checked
final-bag classes. Independently replaying the other nominated opening
boards certified 16 additional first-bag classes. Two conditioned
searches with free intermediate destinations exhausted 74 million
expansions each.

A set-valued backward search found 539 candidate one-board repairs
across the two remaining conditional branches. Bend and Rust checked
continuations for six of the first twelve candidates and replayed the
restored I opening. The composed first bag checked 2,727 placements
and 65 handoff boards across all seven first reveals. Each handoff
has a checked continuation through draw 28. The complete factored
audit covers 65 first-bag, 11,379 second-bag and 371,638 third-bag
handoff boards with reflections included. Rust also replayed the
24,891,310 placements in the flattened 21-draw prefix. The flat
file exceeded Bend's one-file budget. The independent Bend replays
remain in the checked per-bag batches.

The selective root guard checks the chosen placement at a deeper
horizon when one or two unrevealed pieces remain in the bag. It
reruns root selection over the stronger candidates only when the
chosen move fails that check and a stronger alternative exists.
With the reference checkpoint held fixed, exhaustive canonical
replay advanced the guaranteed opening from ten to eleven draws.
Rust checked all 1,383,696 next turns and found 270 without a legal
capped placement. Bend independently replayed a draw-twelve failure.
An eight-update selective-guard training run lowered loss from
0.70910 to 0.67907 and averaged 241.17 placements at a 256-piece cap.
The matched ordinary run lowered loss from 0.70184 to 0.67628 and
averaged 228.02 placements. The trained selective checkpoint retained
the eleven-draw guarantee. Of 1,346,928 legal next turns, 240 had no
capped placement. Bend replayed `IJSTOLZTIOLS` as a draw-twelve failure.

In a matched 768-turn timing sample, the fixed four-reveal guard
took 7.25 seconds, the selective guard took 8.15 seconds, and a
further one-reveal escalation took 9.28 seconds at the median of
three runs. Both selective variants changed one placement on that
sample. The further escalation survived the checked draw-twelve
counterexample on replay. Exhaustive rechecking found an earlier
draw-eleven failure on `OSZTJLIISOZ`.

The draw-29 pilot extended 107 of 128 sampled draw-21 boards with
checked seven-draw continuations. Bend and Rust replayed their
seven-draw prefixes, then Bend checked all next reveals at the
123,065 reached terminal boards. These are candidate continuations
for a longer opening certificate.

The larger draw-29 audit admitted 5,000 of the 5,010 height-one or
height-two mirror classes in the checked draw-21 bank. Bend and Rust
replayed the seven-draw prefixes, and Bend checked the next reveals
at 2,679,691 terminal boards. The audit and pilot together supplied
5,099 classes. Composition from those targets verified 706 draw-14
classes. Each of the 173 tested draw-7 classes lost against that
restricted target. The unconditional opening guarantee was 28 at this stage.

The fixed T opening supplied seven draw-7 handoffs. The draw-14
bank initially covered one of their 49 next-reveal cases. At the
handoff `(51122240, 118239431)`, a set-valued backup enumerated
31 single-class additions that would cover the second-bag O reveal.
Two of 18 tested additions acquired independently replayed draw-29
continuations. Their seven-draw prefix checks led to 1,023 new
draw-21 classes with eight guaranteed reveals. Twelve tests lost
within the supplied terminal carrier and four reached the work limit.

Minimizing the provisional terminal cuts isolated nine draw-14
obligations across the four remaining reveals for that handoff.
All nine passed their draw-29 replays, with 4,936 additional
checked draw-21 classes. Both engines replayed the unified
second-bag policy from `(51122240, 118239431)`. A T-first opening
can enter either that verified draw-7 board or one other mirror
class, `(16777408, 50331715)`. All 16 additional draw-14
obligations for the second class passed. Bend and Rust checked
the second bag and the T-first prefix to both handoffs. The
new draw-21 continuations covered 8,473 mirror classes and
verified the final reveal at 4,206,961 reached boards. This
proves a 29-draw guarantee when the first piece is T.

The O-first route gained a certified draw-seven handoff at
`(262208, 17043523)`. Allowing any in-bounds final-bag start
resolved the remaining I reveal there. Both engines replayed
the new continuation, including the last reveal from 1,346,938
boards. Two further draw-seven handoffs are required by the
current checked O-first prefix. The latest tail expansion
covered three of their fourteen conditional reveals. An
S-first search split by the first placement produced 116 new
candidate single-board handoffs. Every candidate lacked an
approved continuation for all seven second-bag reveals.

A further search replayed 16 new draw-fourteen continuations
from 28 tested candidates. The independent final-reveal pass
checked 3,961,067 reached boards. Five conditional reveals
across the two O-first handoffs remained uncovered.
Testing eighteen new draw-fourteen candidates found four with
a continuation. Two supplied the three outstanding reveals from
`(50332099, 51130567)`. Independent replay covered 698
additional draw-21 classes and checked the final reveal at
631,481 reached boards. Both engines accepted the second bag
from that handoff. A second set of eighteen candidates
supplied the S reveal at the last handoff, independently
checking 409 additional draw-21 classes and the final reveal
at 381,847 reached boards. Canonical replay accepted the
conditional second-bag policy into 27 ending boards.
Five additional draw-fourteen classes supplied the remaining
I reveal. Both engines replayed their continuations from
2,723 new draw-21 mirror classes and checked the final reveal
at 1,881,279 reached boards. The completed second-bag policy
let both engines check the O-first opening through five
draw-seven handoffs. This certifies 29 draws when the first
piece is O. A sweep of 167 other archived draw-seven classes
found no additional predecessor into the new draw-fourteen
target. The enlarged target certifies O and T starts. The
all-sequence guarantee from empty was 28 draws at this stage.

The selected S/Z handoff still lacks five second-bag reveals.
Two previously untested single-target additions both failed
the unrestricted fifteen-draw check. Multi-target queries
into the older provisional bank and the expanded draw-29
bank failed for all five reveals after removing known losing
targets. A separate search allowed any in-bounds intermediate
boards, with 22 draws remaining. All five queries reached
55 million expansions. Those unrestricted verdicts remain
unknown.

A follow-up added the archived draw-28 continuation bank
to the draw-14 targets for this same S/Z handoff. Canonical
search resolved all five queries against each of two target
sets, with 5,621 and 7,117 mirror classes. None of the five
reveals could force entry into either set. This leaves the
unrestricted draw-29 opening result unknown.

The corrected selective guard preserves the prior choice whenever
the deeper search finds no stronger move. At the fixed step-871
checkpoint the guard still cleared eleven draws, and the number of
failing draw-twelve turns fell from 240 to 86. Another 12 updates
advanced both matched training runs to step 883. At a 512-piece
cap, the guarded and control variants averaged 412.99 and 359.86
placements across their respective 96 training games. The guarded
run reached the cap 61 times and its update loss moved from 0.58523
to 0.57290. The control reached the cap 43 times and its loss moved
from 0.60389 to 0.65273.

The step-883 guarded checkpoint kept the eleven-draw guarantee.
Its canonical frontier contained 80 failing draw-twelve turns out
of 1,355,373. Bend replayed `OSZTJILTIJLZ`. A seven-reveal guard on
the fixed step-871 checkpoint left 449,425 reachable states after
draw eleven. Both engines found an in-bounds placement for every
legal next reveal. Bend ruled out a two-reveal guarantee at 283
of those states. The model's draw-twelve placement replay was
stopped after this last-reveal support audit.

Rust and Bend independently checked all 562 states that the fixed
step-871 actor reaches after four draws. Every state can survive
the next nine reveals with the exact selector. After following
the same actor through draw five, eight of 1,336 states already
lose that guarantee. Exact action replays found 46 avoidable
departures across the sampled ancestors. The strongest ranking
fit increased exact-safe decisions from one to two on the
11 held-out cases under the same placement search.

A guarded step-871 actor guarantees the first 13 draws. Its first
967 decisions were replayed through draw four, leaving the same
562 boards and bag masks. For a state in the exact `k`-draw survival
set, every legal reveal has an in-bounds placement into the
`k - 1`-draw set. For each draw from five through thirteen the actor
keeps the model's selection if it meets that obligation and otherwise
takes the first exact eligible placement. This fallback also applies
when PUCT returns no decision. The occupied-cell residue and the
remaining bag count uniquely identify these turns modulo 35, so
the selector requires no hidden draw history. Inducting from the
checked draw-four set establishes the thirteen-draw bound. The
fallback also passed 238 forced zero-simulation cases across all
nine activation turns, with canonical Rust move replay and Bend
checks of the remaining guarantees.

The same guard establishes thirteen draws for step 883. Its
verified draw-four frontier shares 483 states with step 871.
Rust and Bend both verified the nine-draw continuation on all
79 changed states.

A longer guard establishes fourteen draws for step 883. Rust
and Bend agreed that 560 of its 562 draw-four states admit ten
further reveals. The two other states came from two visible
decisions, with seven and three verified alternatives
respectively. The revised actor starts the fallback at draw four.
The composed audit checked the full four-draw cut across 708
fourth-draw turns, reusing proved safe decisions and independently
checking the two replacements. Six native control games completed
all fourteen draws.

A phase-gated seven-reveal selector uses the remaining bag count
and the occupied-cell count modulo ten to identify the target
turn. On a matched 192-turn sample at draw five, it reproduced
every placement from the repeated guard. At draw twelve it
reproduced the lower-horizon guard and differed from the repeated
guard on five turns. Across three repeats the draw-twelve median
child CPU time fell from 5.70 to 1.49 seconds. This measurement
covers the sampled turn selection.

The guarded step-883 model averaged 758.14 pieces on 64 fresh seeds
with a 1,024-piece cap and the same evaluation actor. The preceding
checkpoint averaged 675.98 and the matched training control averaged
640.98. The guarded-versus-parent paired 95% interval ran from
−44.03 to 207.42 pieces. A subsequent matched run saved both variants
at steps 887, 891 and 895. Its six-reveal and phase-gated variants
averaged 436.93 and 425.22 pieces respectively across 96 training
games each at a 512-piece cap. On a fresh 64-seed test the
step-883 checkpoint averaged 708.02 pieces. The step-895
variants averaged 661.77 and 624.50 under the same actor and
1,024-piece cap. The next rollout-cap experiment starts from
step 883.

The matched rollout-cap experiment ran 12 updates per arm from
step 883 at caps of 512 and 1,024 pieces. The resulting checkpoints
averaged 917.66 and 917.81 placements on 64 matched fresh seeds
with a 2,048-piece evaluation cap. Their parent averaged 866.78.
The paired interval for the longer-cap fit against the parent
ran from −180.23 to 279.81 placements.

An exact late-game curriculum audited 924 sampled turns after
draw 35. It identified 171 selected successors that fell short
of a tested survival horizon between five and nine draws. Of
those turns, 35 had an independently checked alternative. A
moderate fit to 27 corrections chose two safe moves across eight
episode-disjoint cases. The parent chose zero. On the same 64
fresh evaluation seeds, the fit averaged 936.59 placements,
with a paired interval of −171.41 to 308.33 versus the parent.
The moderate fit also passed the fourteen-draw retention check.
Its draw-four frontier included 70 new boards. Both engines
agreed on two losing choices at the ten-reveal horizon and
verified a replacement for each.

Twelve matched self-play updates after the late-game fit and
an anchor-only control reached step 919. The fit averaged
998.83 pieces on 64 held-out seeds with a 2,048-piece cap,
versus 846.17 for the control. The paired 95% interval ran
from −43.89 to 343.94 pieces. Step 919 also retained the
fourteen-draw guarantee with the exact guard. Rust and Bend
agreed on all 72 new draw-four states and verified replacements
for the four choices that lacked ten-reveal continuations.

Rust and Bend subsequently checked eleven more draws from all
574 states in that corrected draw-four frontier. Both engines
accepted all 574 and rejected four known losing controls. This
extends the audited opening followed by its exact continuation
to 15 draws. The playable guard replayed the first three layers
in full, all four corrected fourth-draw choices and six complete
15-draw control games.

The canonical engine also checked a 16-draw continuation. Three
states in the prior draw-four frontier lacked the extra draw.
Eight fourth-draw decisions were replaced. Bend and Rust checked
all eight replacements, and canonical replay covered all 724
fourth-draw turns. The independent checker now covers all 574
original frontier states and four negative controls. It agrees
with the canonical verdict at every state, including eight
checks recovered by rerunning expired packets individually.
The executable guard now stops checking alternatives at the
first verified move in the same order. Its replay covered
every first-, second-, and third-draw turn, eight corrected
fourth-draw turns and eight unchanged controls. Both engines
accepted its eight actual replacement successors. Three
complete sixteen-draw control games passed. The original
selector exceeded 220 seconds on one four-turn packet. The
short-circuit selector completed its four packets in
74–149 seconds with concurrent research jobs running.

Two training arms resumed the qualified step-919
checkpoint with two accumulation waves, 16 games and four
counterexample probes per update. Both reached step 931 after
12 updates, using training caps of 1,024 and 2,048 pieces.
On 64 fresh matched seeds with a 2,048-piece evaluation cap,
step 919 averaged 1,025.55 pieces. The two step-931 checkpoints
averaged 906.20 and 835.47. Their paired 95% intervals against
step 919 were [−344.50, 112.14] and [−434.61, 49.38] pieces.
Step 919 remains the reference. A new matched four-update run
compares Adam rates of 0.00025 and 0.0000625 from that checkpoint.
Both runs reached step 923 with identical first-update losses of
0.45257. The current-rate arm averaged 1,023.27 training pieces
and ended at a batch loss of 0.44065. The smaller-rate arm
averaged 803.48 pieces and ended at 0.50911. Both mined 16
distinct counterexamples. The fresh-seed evaluation is separate
from these training summaries.
On 2,159 frozen worst-case targets, the current-rate checkpoint
lowered loss from 0.28380 to 0.25644. The smaller-rate checkpoint
reached 0.27733. On a separate frozen quality panel, the three
losses were 0.59910, 0.60564 and 0.60039, respectively.

The current-rate step-923 checkpoint also qualified for the
fifteen-draw guard. Its fourth-draw frontier included 31
previously unseen states, and both engines accepted all 31
for eleven more draws. Four choices still reached known
losing states. Rust and Bend agreed on a replacement for
each. Canonical replay checked all 716 fourth-draw turns.
On the matched 64-game panel, this checkpoint averaged
1,091.95 placements versus 938.45 for step 919. The
smaller-rate checkpoint averaged 1,028.45. Twelve fresh
adversarial probes against each checkpoint all found replayable
losses. The earliest failure moved from draw 22 to draw 40,
and the median moved from draw 30 to draw 64. A new capped
counterexample-training block continues from step 923.
The paired mean gain was 153.50 pieces, with a 95% interval
from −95.03 to 406.14. On a separate panel of 32 fresh seeds
with a 4,096-piece cap, step 923 averaged 1,221.03 placements
and step 919 averaged 1,355.34. The paired difference was
−134.31 pieces with a 95% interval from −672.53 to 406.38.
Step 919 remains the reference for ordinary survival.

The continuation from step 923 reached step 927 and averaged
935.58 placements across its 64 training games. Both engines
verified twelve more draws from all 33 previously unseen
draw-four states and checked a replacement for each of the
eight fourth-draw choices that lacked a continuation.
The exact guard therefore retains the sixteen-draw guarantee
for step 927. Canonical replay covered all 712 fourth-draw turns.
Step 927 averaged 945.22 placements on 64 fresh games capped at
2,048 pieces. Step 919 averaged 911.47 and step 923 averaged
818.97 on the same seeds. The paired difference from step 919
was 33.75 pieces, with a 95% interval of −186.98 to 256.58.
Across twelve matched fresh probes of the ordinary search,
the earliest failures for steps 919, 923 and 927 were draws
22, 40 and 13. The corresponding medians were 30, 64 and 52.
The playable guard completed sixteen draws from two legal
extensions of the draw-thirteen failure prefix.

Replaying more counterexample samples was tested from step
923 at the same seed, training cap, and Adam rate as the
control. Raising the batch limit from one tenth to one fifth
increased injected samples from 6,688 to 12,471 across four
updates. Both runs mined sixteen distinct counterexamples.
Their training averages were 968.03 and 816.22 placements,
respectively. In 48 fresh 2,048-piece games, the control
averaged 1,014.27 placements and the denser replay variant
averaged 1,023.62. The paired difference was 9.35 pieces,
with a 95% interval from −246.48 to 261.21. In twelve fresh
probes per arm, median failure moved from draw 52 to draw 64
and the earliest failure stayed at draw 13.

An opening fit trained on six of step 927's checked
fourth-draw repairs and held back two. Neither fit changed an
unsafe choice in either group under ordinary PUCT. Both
learned fits also ranked fewer safe moves first by their
minimum next-reveal value, three of eight versus five for
step 927. The learned fits remain experimental.

A two-update continuation from step 923 reached step 925.
On twelve fresh probes, its median failure moved from draw
64 to 84 and its earliest failure moved from draw 40 to 13.
Steps 925 and 927 share the failing prefix `ZJOTILSILOSJT`
and lose the eight-draw continuation at the same draw-five
I placement. Every earlier afterboard retained a continuation
to draw thirteen. Both engines verify a legal replacement on
the same visible turn. A local fit used that checked choice
and nearby boards. The ordinary PUCT actor continued to
choose the losing placement. Selecting by the minimum
next-reveal value alone made the fitted model prefer a
different placement that both engines verified for eight
more draws. Both the original and the anchor-only value
models preferred a losing placement under the same ranking.

An experimental selector used the lower of the two next-reveal
values when exactly two pieces remained in the bag. With the
draw-five fit it chose a move with a positive eight-draw
search result on all 26 targeted turns, including the
replacement checked in both engines above. Canonical replay
survived the original thirteen-piece sequence. In 32 fresh
games capped at 2,048 pieces, the fitted selector averaged
269.81 placements. The standard selector averaged 852.72
with the same fit and 854.44 with step 927. All eight
adversarial probes found replayable losses for every tested
combination. The standard selector remains the training actor.

Two matched updates from step 923 accumulated four rollout
waves per update and used four counterexample probes each.
The standard and smaller Adam rates averaged 903.73 and
875.52 placements across their 64 training games. In twelve
fresh adversarial probes per checkpoint, the earliest
failure was draw 40 for step 923, draw 13 for the standard
rate continuation and draw 29 for the smaller rate
continuation. The respective medians were 64, 84 and 29.
In 32 matched games capped at 2,048 pieces, mean placements
were 896.47, 1,023.09 and 843.50, respectively. The standard
rate continuation gained 126.63 pieces on average, with a
95% paired interval from −258.03 to 480.38.
Step 923 remains the reference for early adversarial failure.

The step-923 actor also lost on the thirteen-piece sequence
from a later checkpoint when that sequence was supplied
directly. Its longer failures in the earlier probe panel
describe the sequences the miner found. Canonical replay
checked six new traces and both engines verified four distinct
avoidable placements, including the draw-five choice and a
draw-33 choice on the forty-piece trace.

A paired fit trained on exact replies from two of those
traces and held out two complete traces and their board
families. The milder fit survived both held-out traces and
chose a verified replacement at one of the two fixed training
turns. It still failed the thirteen-piece replay. Over 32
fresh games capped at 2,048 pieces, the mild and strong fits
averaged 971.56 and 696.13 placements versus 1,108.72 for
step 923. Their earliest losses across eight fresh probes
were draws 15 and 33 versus draw 40 for step 923. An exhaustive
enumeration independently replayed all legal prefixes of
the mild fit and step 923 through draw nine. Reusing the
checked frontier, canonical replay verified all 228,990
step-923 decisions at draw ten. On the resulting 166,131
states, Bend found an in-bounds placement for every legal
next reveal. All 664,524 actual step-923 choices at draw
eleven then passed canonical replay. Draw twelve was the
first failing layer. The checked trace `SITOZJLIJSTZ` loses
on its last piece. Across the 452,506 end states from
draw eleven, Bend identified 352 with a legal next reveal
that has no in-bounds placement. Canonical replay confirmed
a second draw-twelve failure, `OZJSLITSIJZL`.

An experimental eight-draw guard replaces the existing
six-draw check when the bag has exactly two unrevealed pieces.
Both engines accepted its replacement at the draw-five
failure. The original move retains six- and seven-draw
continuations and loses the eight-draw continuation. The
guard resolved the thirteen-piece replay with both tested
checkpoints. In three matched passes over 212 fixed turns,
the median runtime was 3.55 seconds versus 1.06 with the
six-draw guard. On sixteen fresh games capped at 512 pieces,
the means were 377.25 and 365.06. Both arms first failed at
draw 64 in eight seeded probes. The deeper guard remains
experimental.

Two matched self-play updates used each guard to generate
16 games per arm. The six- and eight-draw training arms
averaged 391.25 and 372.19 placements, respectively.
Both resulting checkpoints failed all four saved sequences
when evaluated with the six-draw guard and survived three
with the eight-draw guard. The advantage on those sequences
came from the evaluation guard.

The tall-board guard uses the eight-draw check only when
the current board is at least four rows high. It reproduced
all three saved repairs and still failed both newly found
twelve-piece sequences. In six shuffled passes over the
same 468 turns, median child CPU time was 3.06 seconds
for the six-draw guard, 6.68 for the full eight-draw guard,
and 6.52 for the tall-board guard.

Both draw-twelve failures expose an avoidable move just
before the end of the first bag. The refill guard checks
six draws with one piece left and five draws when the bag
is exhausted, in addition to the tall-board check. Both
engines checked the two new replacements. The guard
survived five of the six saved losing sequences, including
both twelve-piece sequences. It still failed the
sixty-four-piece sequence. Its median child CPU time was
6.60 seconds on 468 matched turns versus 2.75 for the
original guard in the same comparison. In sixteen matched
games capped at 512 pieces, mean placements were 397.31
versus 333.44. The paired difference was 63.88 pieces with
a 95% interval from 4.38 to 133.75. Both arms failed on
draw 64 in eight fresh probes. In a separate sixteen-game
panel capped at 2,048 pieces, the refill guard averaged
1,032.69 placements versus 880.88. The 95% paired interval
was −238.69 to 539.50 pieces. The earliest failures in the
longer panel's eight probes were draws 36 and 40, respectively.
Canonical replay covered every reachable refill-guard turn
through draw nine. The next layer has 231,095 turns and
exceeded the remaining enumeration budget.

The two-update continuation with a 1,024-piece training cap
completed at step 925 for both actors. Training averages
were 654.13 for the refill guard and 594.38 for the
original guard. Under the refill guard, both resulting
checkpoints survived the same two of four saved sequences
and failed earlier on the eighty-four-piece replay than
step 923 did with that guard. The new checkpoints remain
experimental.

The complete opening check found that the refill guard
passed all 231,095 reachable draw-ten turns and failed
on draw eleven. Both engines verified the cause on
`SITLJZOISTZ`. At draw five the actor discarded an
available six-draw continuation when the eight-draw
target was unavailable. The original actor preserved it.

Two guard variants retain the original fallback before
trying a deeper requirement. The carry guard also decreases
its horizon by at most one at each move between its
mid-bag checks. Bend checked the schedule law and
rejected a shortened countdown. On step 923, the carry
guard survived all seven saved losing sequences. Both
engines checked a six-draw continuation from all 1,331
boards actually selected after draw five. Canonical replay
covered the actual actor through draw eleven, including
all 667,760 reachable turns at draw eleven. The first
failure remains draw twelve. The carry guard reduced the
reachable boards with a physically impossible next reveal
from 352 to three. Both engines replayed the three failure
turns. One shortest losing sequence is `SITLJZOOZILS`.
Both engines verified a replacement at draw four on that
sequence that retains an eight-draw continuation.

The three earliest carry failures share the same first avoidable loss.
On draw four, the chosen board cannot guarantee eight more placements,
and both engines found five legal alternatives with that guarantee.
The experimental guard checks for eight remaining draws when three
pieces remain in the bag. At step 923 it repaired all three losing
sequences and retained the six other saved replays. Rust and Bend
agreed that all 567 boards it selected after draw four have an
eight-draw continuation. On 468 matched turns, median CPU time was
11.86 seconds versus 8.40 for carry. Across fourteen fresh distinct
first-bag orders, each guard lost all fourteen games. The earliest
failure was draw fifteen for both, and the median was 34.5 with the
earlier guard versus 32.5 with carry. All 28 losing traces passed
canonical replay. The guards shared the shortest failing order,
`JLTIZOSILOJZTSZ`. Both kernels found that the placement on
draw ten loses a five-draw guarantee and verified an alternative
that preserves it.

Restricting the draw-four check to its opening occupancy phase
gave the same complete draw-four transition layer. The phase
guard was canonically replayed through draw eleven, including
667,680 turns on that draw. Both engines found a legal next
placement for every reveal from all 453,407 reached states.
Eleven of those states lack a two-draw continuation. A fixed
replay of `SITJOLZJLIOSZ` confirmed a draw-thirteen failure.
The independent next-reveal check establishes that this opening
admits a legal twelfth placement from every reached state.

For the draw-thirteen witness, both engines verified a draw-four
placement that maintains a nine-draw continuation. The experimental
guard now checks that horizon explicitly and retains the eight-draw
fallback. It passed all eleven reconstructed draw-thirteen sequences
and the three earlier draw-twelve sequences. The complete replay
through draw eleven reached 452,510 states. Both engines found
a two-draw continuation from every one of them and a three-draw
continuation from 452,369. A sampled set of 32 of the 141
three-draw losses all failed on draw fourteen under the actual
nine-draw guard. The shortest checked order in that set is
`ISZOJLTIJSOZTL`.

The two draw-four selections that lacked a ten-draw continuation
each had a verified replacement. Installing those two replacements
in the previously checked fourth-turn table gave 716 canonical
transitions into 567 independently verified ten-draw continuations.
This supplies a fourteen-draw policy when followed by exact
continuation choice. The experimental successor guard starts with
ten draws and checks the descending requirement using
the visible bag count and the board's occupied-cell residue. Bend
checked the countdown and rejected the schedule against a
one-draw-longer deadline. Replay using the recorded executable
passed all 46 saved sequences and every reachable fourth-turn
transition. Rust and Bend agreed that all 567 boards actually
selected by the new guard have a ten-draw continuation. On 468
matched turns, median CPU time was 18.35 seconds
versus 13.86 for the nine-draw guard. A fresh stratified panel gave
draw 15 as the earliest failure and draw 31 as the median for
both the carry and ten-draw guards. The shared shortest loss,
`ZTSJOILSJILTZOZ`, remains avoidable. Both kernels verified a
draw-eight replacement that preserves seven more safe moves.
A contrast fit on that placement and a draw-eleven failure
corrected the first trained turn and survived the corresponding
15-piece replay. It also survived one held-out 64-piece replay.
The second trained sequence and the other held-out sequence
still failed. On sixteen fresh 1,024-piece games the soft contrast
fit averaged 763.19 placements, against 763.63 for step 923.
Fourteen stratified attacks moved the first failure from draw 17
to 27. A second panel of 28 unused first-bag orders moved the
first failure from 15 to 16 and the median from 42.0 to 31.5.
The fit survived nine of the parent's twelve shortest losses in
that panel, and the parent survived seven of the fit's twelve.
A weight interpolation using 12.5% of the fit survived fourteen
of those 24 selection traces. Across sixteen fresh random games
the blend lost 225.06 average placements, with a 95% paired
interval of −381.31 to −69.56. Its fourteen fresh adversarial
probes failed as early as draw 23 versus draw 16 for the parent.
The blend remains experimental.

Four matched self-play updates continued from step 923 and the
late contrast fit using the same actor and seeds. The results
reached steps 927 and 943 respectively. Across sixteen fresh
games, means were 770.81 for step 923, 860.50 for the frozen fit,
740.25 for the continued step-923 control, and 879.31 for the
continued fit. The last paired difference was 108.50 pieces
with a 95% interval of −93.81 to 321.13. The continued fit passed
all four saved sequences. Step 923 passed two of four. In 28
fresh stratified probes per arm, the continued fit's earliest
loss was draw 16 and its median loss was draw 38. The frozen
parent's corresponding results were 18 and 35.5. The continued
control lost 26 times, with earliest failure on draw 17 and
median failure on draw 42. It reached the 128-piece cap twice.
The recovered first-bag assignments include both capped trials.

Two further exact mid-bag examples trained the step-943 model.
Both fits survived the two training traces and two held-out
replays. At the original labeled turns, the fitted actors still
chose placements that lost the exact horizon. The full replays
demonstrate changed trajectories through those openings.

A separate guard asks for seven future draws when a high board
has covered holes. It preserves the weaker fallback when no
seven-draw placement exists. On a 468-turn workload, median
placement CPU rose from 8.30 to 9.57 seconds. In 21 matched
first-bag probes with step 943, the guard moved median failure
from draw 33 to 50 while the earliest loss stayed at draw 18.
With the soft repair fit, the median among failures moved from
36 to 44, with one cap hit under either search. Both training
arms completed four updates on 32 games each. The guarded arm
averaged 781.78 pieces and reached the 1,024-piece cap 15 times.
The comparison arm averaged 580.44 and reached the cap nine
times. Each arm found losses in all 16 targeted probes.
With one fixed actor across 16 fresh matched seeds, the parent,
comparison fit and guarded fit averaged 691.94, 603.63 and
727.50 pieces. For the guarded fit the paired 95% interval
against the parent was −203.44 to 262.06 pieces.

Across 21 matched adversarial openings using the same actor,
the guarded fit moved the median failure draw from 36 to 43
and the earliest failure from 17 to 15. The parent reached
the 128-piece cap twice and both fits lost all 21 games.
The comparison fit had a median of 38 and first lost at draw
18. Rust replayed the losses. In the guarded fit's earliest
loss, both engines verified that the selected draw-eight
placement still preserved seven further draws. On draw ten
only one of the four distinct legal placements preserved the
remaining five draws. The guarded actor selected that
placement at the same turn and completed the 15-piece replay.
The earlier shared 18-piece replay still stopped both actors.

Both engines found that every legal choice on draws six
through eight of the earlier shared eighteen-draw loss fails
to guarantee survival through draw eighteen. On draw five,
they independently confirmed two replacements that preserve
thirteen further draws.

A new draw-five curriculum labeled 1,026 placements across 63
visible turns for a thirteen-draw continuation. The comparison
held out mirrored board families and removed their successor
shapes from training. The fixed-pair fit and the fit that
refreshed the least-valued reply both ranked a safe placement
first on 16 of 19 held-out turns, matching the parent. The
actor with a fixed search budget chose a safe placement on all
19 turns for every fit and the parent. Bend confirmed all
12 sampled labels, including one after an isolated longer
replay. Both ranking fits survived the saved draw-15 trace
without the additional search guard. Both made the verified
repair at the same draw-ten turn. On the shared draw-18 trace,
both selected the same draw-five placement as their parent.
It loses the guarantee for thirteen further draws. A targeted
fit added exact targets for both available next reveals at this
one turn. Neither weight changed the selected placement. The
higher-weight fit lost the saved sequence four draws earlier.
In 16 fresh matched games at a 2,048-piece cap, the fixed-pair
and refreshed fits averaged 1,152.75 and 1,241.69 against
1,312.13 for their parent. The paired 95% intervals for the
changes were −670.63 to 363.13 and −670.06 to 520.44 pieces.
Both fits increased the shortest game from 19 to 97 placements
and survived the 20-piece prefix that stopped the parent.
In 21 new matched adversarial probes, all runs lost. The median
failure advanced from draw 37 to 43 for both fits. The earliest
loss stayed at draw 14 for the fixed-pair fit and advanced to
draw 15 for the refreshed fit. Rust replayed all 63 losses.

At the shared draw-five turn, the earlier focused fit moved
another losing successor to the top of the value ranking.
Canonical search labeled the forcing reveal for each of the
seven losing placements. Both complete-label fits kept the
same losing move. A 48-simulation audit found zero visits to
either verified safe placement under the geometry prior.
Sampling every eligible root edge once with the same budget
also kept the losing move. It chose a safe placement on 60 of
63 exact turns, compared with 61 for the original search.
In 16 fresh matched games at a 1,024-piece cap, root coverage
averaged 872.06 pieces versus 799.50. The paired 95% interval
for the change was −63.88 to 238.38.

Both continued-training arms reached step 951. With the same
actor across 16 fresh games at a 1,024-piece cap, the parent,
standard fit and root-coverage fit averaged 630.44, 849.56
and 658.38 pieces. Their paired 95% intervals against the
parent were −24.38 to 445.63 for the standard fit and
−161.56 to 230.31 for root coverage. On 21 fresh adversarial
openings, the parent first failed at draw 17 with median 38
among its 20 failures. The standard fit first failed at draw
16 with median 44. The covered fit first failed at draw 21
with median 38. Both fits lost all 21 probes. Canonical replay
checked all 62 losses. On the covered checkpoint's shortest
trace, both engines located the loss of the draw-21 guarantee
at draw fourteen. Only one alternative preserves seven further
draws. Extending the guard for the final reveal of a bag from
six to seven selected that same move and completed the saved
21-piece replay. The other four saved replays retained their
losing outcomes. On a separate panel of 144 last-reveal
turns, both guards selected the same moves. Exact search
checked a seven-draw continuation after 96 of those moves.
Across three matched passes, median placement CPU went from
3.06 to 4.41 seconds. The seven-draw guard remains experimental.

A matched continuation from the covered step-951
checkpoint doubles the repaired examples from the earliest
replayed failure in each batch. It keeps four probes per
update, the one-tenth mixed-batch limit, and the 32-copy
limit per example. The native smoke check verifies that
duplicate and unverified probes cannot set the priority. The
first update used 556 replay examples with the new weighting
and 452 with uniform weighting. The comparison therefore
includes a change in replay volume.

Both arms finished at step 955. Across 32 training games per
arm, uniform and earliest-repair weighting averaged 776.91
and 664.19 placements, respectively. With a common evaluation
actor, the step-951 parent, uniform continuation and
earliest-repair continuation averaged 757.94, 667.25 and
610.88 placements across the same 16 fresh seeds at the
1,024-placement cap. Both paired 95% intervals included zero.
In 21 fresh adaptive probes per checkpoint, the shortest
failure was draw 17 for all three. The median failure draws
were 33, 34 and 36, respectively. Canonical replay confirmed
all 63 failures. All three checkpoints played the same moves
on the shortest sequence. Their draw-ten placement gave up
the seven-draw guarantee. Canonical search found two
alternatives, and an independent Bend search confirmed that
one preserves the guarantee.

Two more matched updates from step 951 compared 48 and 96
training simulations per placement. Across the same 24 fresh
games at a 1,024-placement cap and with a common 48-simulation
actor, the parent averaged 813.33 placements. The two
step-953 continuations averaged 762.00 and 643.63, with
paired 95% intervals of [−241.29, 131.08] and [−361.46,
26.96] pieces against the parent. The earliest failure across
21 fresh adversarial probes per checkpoint moved from draw 17
to 18 and 24, respectively. The medians were 45, 37 and 38.
Canonical replay checked all 63 failures. Step 951 remains the
reference.

An experimental third-reveal guard checks a seven-draw
horizon on ceiling-height boards with a hole. The local guard
and a variant that carries the check across the next reveal
both repaired the shared draw-ten decision. From that visible
turn, both actors survived every one of the 5,040 legal
seven-draw continuations. The unmodified actor failed 40.
Canonical replay checked all transitions in the three
prefix trees. The two guards reached the same 245 complete
draw-17 states. Across 220 archived turns, the local and
carried guards replaced two and four losing finite-horizon
choices, respectively. Placement CPU medians were 2.97
seconds for the control, 3.93 for the local guard and 4.19
for the carried guard.

Checking the selected afterboard for height and holes also
repaired the diagnosed turn and passed all 5,040 complete
suffixes. On the same 220 turns, a separate matched timing
pass gave CPU medians of 2.81 seconds for the control, 3.72
for the local guard and 3.61 for the afterboard guard. Both
guards changed two losing choices into finite-horizon
winners. A new matched continuation tests whether self-play
with the afterboard guard improves the scalar model when
evaluated with the original actor.

Of the 245 guarded draw-17 states, 22 can force entry to a
42,797-class draw-21 bank with eight further verified draws.
Rust and Bend replayed every positive four-draw handoff.
Canonical search found no policy to that fixed bank through
either of the two draw-ten repairs, even with different
intermediate placements. Entry to other draw-21 banks
remains open.

An unrestricted check found that the two draw-ten repairs
guarantee seven and nine further placements, respectively.
Rust and Bend agreed on each longest guarantee and the loss
one draw later. Tracing back to draw six found an earlier
decision with two replacements that each preserve survival
through draw 23. Both engines replayed their prefixes to
draw 21, covering 581,704 and 1,818,466 decisions. Bend
checked the last two draws from all 103,026 and 302,317
reached boards. The first replacement loses the draw-24
query in canonical search. The other hit the initial
20-million work cap. Reordering moves with its draw-23
witness found a draw-24 policy after 14,846,729 expansions.
Rust and Bend replayed 1,666,535 choices through draw 21,
and Bend checked the last three draws from all 249,497
reached boards. Using that policy to order the next
search extended the same replacement through draw 25.
Both engines replayed 1,600,130 prefix choices. Bend
independently checked four more draws from all 223,447
reached boards. None of the 12 legal moves on this specific
draw-six turn could force entry to either archived
draw-14 bank for draws 28 and 29.

The guided unrestricted draw-26 attempt reached its wall
limit. Rust and Bend then checked 512 geometrically
stratified draw-21 states from the draw-25 witness outside
the previously verified eight-draw bank. They agreed on
382 five-draw continuations and 130 losses. Classifying
188,490 additional terminal classes gave 141,675 positive
verdicts. Their union with the verified eight-draw bank
contained 184,472 classes. With that destination the
search found a draw-26 continuation after 19,293,099
expansions. Rust and Bend replayed 1,380,373 prefix choices.
Bend checked the additional five draws on all 97,001
newly used terminal classes. A later query went directly
to the verified final-bag bank, bypassing the earlier
draw-14 cut that excluded both repairs. It established
survival through draw 28 from the same draw-six repair.
Rust and Bend replayed 1,151,117 choices through draw 21
and reached 91,966 oriented boards in the checked bank.
A stratified pilot checked 640 of those boundary classes
outside the existing eight-draw bank. Canonical search
found 466 possible extensions and 174 losses. The
follow-up expands the destination for a draw-29 query and
replays any newly used tails independently.
A guided rerun reached exclusively the existing 42,797
verified eight-draw classes. Both engines replayed
733,518 choices through draw 21 into 38,308 oriented
boards, establishing the draw-29 continuation from the
draw-six repair. Adding its checked draw-seven handoff
to the existing draw-29 bank did not add a first reveal
with a guaranteed route from empty. A second route from the same
repaired state produced 35,487 newly verified eight-draw tail
classes. Rust and Bend replayed 1,042,552 prefix choices, and
Bend independently accepted the last reveal on all 10,605,697
reached boards in the new tail certificates.

The enlarged draw-21 bank also supplied candidate
continuations when I or J is revealed at the selected
S/Z second-bag handoff. Guided reruns into the existing
verified eight-draw bank established both replies
independently. Rust and Bend replayed 253,922 choices
for I and 147,755 for J. The same enlarged candidate
bank gave exact losses for the O, S and Z reveals.
Those three unrestricted obligations remain open.

The nine-draw destination screen classified 35,487 newly checked
eight-draw classes and found 33,415 canonical nine-draw positives.
The enlarged 73,073-class candidate bank left a direct O-first
draw-30 query at its 90-million-expansion limit. Factoring at
draws 14 and 7 found a T-first candidate. Both engines replayed
205 first-bag choices, 5,029 second-bag choices, and 1,055,854
third-bag choices in the separate packets. Joining the packets
produced one visible-turn policy with 940,864 reachable choices
through draw 21 and no conflicting moves. The independent
memoized verifier accepted all 69,781 reached boards for nine
further draws. This verifies T-first survival through draw 30.
The supplemental Bend search agreed on 7,760 complete checks
before compute moved to the O-first candidate.

Restricting the draw-21 boundary to height four retained the
T-first candidate. The screened height-two and height-three
destinations failed to admit any of the six supplied draw-seven
classes. A ten-draw suffix screen classified all 49,901 mirror
classes at the original draw-21 boundary and kept 45,467.
Widening the earlier handoffs admitted 5,168 draw-14 classes
and 198 draw-seven classes, with no T-first entry into that
cut. An exact single-board repair search found 243 T-first
candidates. Three had an exact route into the draw-14 cut,
and adding them admitted T from empty. Rust and Bend replayed
the three prefix layers. The canonical replay of the unified
prefix checked 7,262,730 placements through draw 21 and reached
87,410 physical boards. Their 45,363 reflection classes all
have exact ten-draw receipts. The independent Bend and memoized
Rust checkers agreed on 32 sampled physical orientations drawn
from winning and losing classes. This verifies T-first survival
through draw 31.

The restricted O-first query failed against the original
intermediate sets. The wider draw-28 catalogues supplied
5,255 additional draw-14 candidates and gave 133 surviving
draw-seven classes. The revised cut admitted O and T in
the first-reveal check. Rust and Bend independently replayed
all three O-first bag layers through draw 21, reaching 134,494
boards. The merged policy selected 8,050,366 visible placements
with no conflicts. The canonical Rust replay matched the layered
boundary. An additional monolithic Bend replay hit its wall limit.
The memoized verifier accepted 65,215 new nine-draw suffixes and
reused 69,279 checked T-first suffixes with identical boundary
states. This verifies O-first survival through draw 30.
The other five first reveals failed against this particular
destination. The follow-up evaluated 4,103 additional draw-seven
mirror classes from learned openings, proof replays and later
phase-matched rollout boards. It found 162 new candidates into
the same draw-fourteen cut. The resulting 295-class family still
admitted only O and T as the first reveal. A two-bag query allowing
draw-seven boards outside these catalogues hit 44 million expansions
for each of the five other first reveals. Those outcomes remain open.

A wider draw-29 search checked 120,214 additional draw-21 mirror
classes from the earlier universal draw-28 archive. It found
84,163 new eight-draw continuations. This enlarged the terminal
target to 157,236 mirror classes and supplied 841 more draw-14
handoffs. Retesting 3,941 additional learned draw-seven boards
supplied 39 new handoffs. Even with the resulting 362-class cut,
only O and T passed the first-reveal query. This is an exclusion
for that cut. A full-bag single-board repair search completed
for I, S and L and found 11, 276 and 27 unused handoffs,
respectively. Their reflected cases also cover Z and J.
The compact set representation agreed on all 539 nominations
of the archived partial-bag controls. All 314 new handoffs
failed against the assembled draw-14 target. A direct query
allowing any in-bounds draw-14 waypoint ruled out ten of the
eleven I-first handoffs for the current draw-21 target.
The remaining handoff, `(52171215, 17039553)`, reached
16 million expansions in the combined search. Splitting by the
next reveal supplied all seven continuations. Rust and Bend
replayed the component policies. The canonical replay of the
unified I-first policy checked 18,893,099 placements through
draw 21 and reached 280,635 physical boards. The eight-draw
audit covered their 153,392 reflection classes, including
718 fresh queries. This certifies draw 29 when I comes first.

A learned ordering prioritized the one-board repair candidates for
L and S. It found two unrestricted work limits among the 27 L
nominations and among the first 48 S nominations. Splitting the
L candidate `(119304655, 251663303)` by the next reveal resolved
all seven cases. Rust and Bend replayed the layer policies and
the canonical Rust check accepted the unified L-first policy and
its reflected J-first policy through draw 21. Each reaches
283,598 physical boards in corresponding orientations. The
eight-draw audit covered their 151,272 reflection classes,
including 779 fresh queries. This certifies draw 29 for both starts.
The reflection, bag, placement and training envelope checks passed. A
separate Bend replay agreed on 40 positive and negative orientations
across 20 sampled eight-draw reflection classes.

The complete S census produced 274 losses and two work limits.
A split query found a decisive next reveal against each of the
two remaining handoffs for this draw-21 target. Adding the
successful I and L handoffs and their reflections still left
both S and Z unanswered by the resulting draw-seven cut. A
direct S-first search into the wider draw-21 family allowed
any intermediate board and reached 110 million expansions. The
29-placement question for S and Z remains open. The previous
and current eight-draw banks together contain 158,251 classes.
Using the larger bank left all five previously decisive replies
unchanged. Splitting immediately after the same S placement
produced checked 29-draw continuations when the second reveal
is O or Z. All four other replies reached the 78-million-state
work limit. Adding 1,933 verified orientations to the intermediate
draw-14 target supplied a second O response. The other four
replies each reached that query's 35-million-state limit.
Reordering those four searches using the checked S-then-O and
S-then-Z policies reached 84 million expansions per reply.
Step 961 ranked a different initial S placement first among
the placements with exact twelve-draw coverage. All six
29-draw reply searches for that alternative reached their
60-million-expansion limit.

The new draw-31 witnesses supply 201 reflection classes at a
bag boundary with occupied-cell residue eight. Each can force
the next bag into the residue-six handoff family and then another
bag into the exact ten-draw target at residue four. A 35-placement
return to that target would visit residues four, two, zero, eight
and six in order.

A complete inverse found 296,486 residue-zero orientations that
can answer L then J and finish the bag in the 201-class target.
Factoring both orders and checking their reflected equality gave
140,597 orientations in the intersection, or 70,304 mirror classes.
The full seven-reveal query ruled out all 70,304 classes under
the six-row, two-hole cap. An independent memoized solver agreed
on 64 sampled exclusions and correctly accepted 16 known returns
into the next target. This excludes a renewal policy that uses
only this family at residue eight. Exact search of 33,590
additional residue-eight classes found 342 with a one-bag
return to residue six, bringing the target to 543 classes.
None of the 6,273 sampled residue-zero positions could force
entry into the wider target. The independent solver accepted all
684 physical orientations of the added classes. At the wider cut,
exact S-first and O-first queries from empty both failed to force
entry by the end of the first bag.

The complete inverse of the 543-class target retained 201,429
residue-zero mirror classes after intersecting the L,J and J,L
necessary domains. Exact forward search found nine one-bag
returns and rejected the other 201,420 classes. Bend and Rust
both replayed 12,753 moves from the 18 physical orientations
of the nine returns, reaching 98 boards in the target. A second
complete inverse, into these nine classes, retained two
necessary residue-two classes. Exact search rejected all seven
reveals for both, and an independent solver rejected all four
orientations. This rules out a five-bag renewal through this
543-class residue-eight target. A geometry-matched
follow-up queried 1,536 novel one-cell relocations near known
returns and 1,536 near known losses. It found ten returns in
the first arm and two in the second. Bend and Rust replayed
71,668 decisions from all 24 orientations. Into the 555-class
target, the complete inverse and census tested 203,076
residue-zero mirror classes and recovered the same nine
one-bag predecessors. The packed nine-class target is byte
identical, so the preceding residue-two exclusion still applies.

The next census resolved all 12,120 previously untested
hole-free one-cell neighbors of that 555-class family. It found
269 returns, versus zero in a separate sample of 2,048 neighbors
with holes. Bend and Rust replayed 1,790,269 decisions from
all 538 physical orientations of the additions. The resulting
824-class target retained the nine known residue-zero returns
and added none among their 3,279 one-cell neighbors. Exact
S-first, Z-first and O-first opening queries also failed to reach
that target under all remainders of the first bag. The complete
necessary domain contained 261,179 mirror classes. Exact
search found 15 residue-zero predecessors. Both engines
replayed 21,750 decisions from their 30 orientations, reaching
214 target boards. The full inverse into these 15 classes
still left only two necessary residue-two classes. Both lost
on every first reveal, with an independent solver rejecting
all four orientations. This rules out five-bag renewal through
this 824-class target.

A separate expansion targeted the next bag downstream. On
2,073 residue-six nominations per arm, step 961, eight-probe
step 966 and the geometry control found 441, 444 and 357 exact
returns into the same residue-four target. The arms shared
some roots, for 586 distinct positive classes across 3,201
queries. Bend and Rust replayed 2,268,404 moves from the 477
orientations of 240 new classes, growing the residue-six
target to 5,408. Querying 3,774 archived residue-eight classes
against that target added ten independently replayed classes,
bringing the earlier 824-class target to 834. An independent
replay pass admitted the remaining 346 residue-six positives,
growing that handoff to 5,754 classes. Exact search of the
remaining 33,238 archived residue-eight classes found 178 new
returns. Bend and Rust replayed 1,359,023 decisions from their
356 orientations, bringing the residue-eight target to 1,012.

The incremental suffix inverse reconstructed every archived
layer of the 555-to-824 enlargement, including both forced
prefix extensions, with exact row-for-row agreement. The
1,012-class target's suffix delta took 24.26 seconds, and the
two forced extensions ran concurrently in 3.81 seconds each.
The updated necessary domain contained 328,172 residue-zero
classes. The complete forward census found 25 returns.
Bend and Rust replayed 42,075 decisions from all 50
orientations. The preceding residue-two inverse still returned
only the same two necessary classes. Both exact solvers rejected
all four orientations, ruling out a five-bag renewal through
this target. Exact S-first, Z-first and O-first entry queries
from empty also failed into this particular set. A target-free
check with both engines showed the adversary can force a loss
before the next bag boundary from either of the two surviving
inverse candidates.

A new search screened 658 residue-zero boards drawn from
replayed earlier policies. Three could force the 1,012-class
target after two of the possible first reveals, 24 after one,
and 631 after zero. Six direct two-bag queries into the downstream
5,754-class target reached 30 million expansions each while
allowing arbitrary intermediate boards. The guided S-first and
O-first queries each reached 65 million. A partial exact cache
for the second bag reused 1,012 positive and 33,060 negative
boundary results for that same target. Cached and plain searches
agreed on nine control queries, including unlisted boards.
The cached positive control exported a 3,618-move policy that
both engines replayed. The eight larger cached queries also
reached their work limits.

A complete physical enumeration found 46,740 mirror classes
of settled hole-free residue-eight boards through height
three. An independent column-height count agreed. With the
same wider residue-six destination, the remaining 38,887
previously untested classes yielded 258 exact positives.
Bend and Rust replayed 1,405,825 decisions from all 515
physical orientations, growing the return target to 1,270
classes. A complete predecessor census checked 375,890
residue-zero candidates and found 29 winning mirror classes.
Both engines replayed 50,967 moves from the 58 physical
orientations. The next inverse left two necessary residue-two
candidates. Exact forward search ruled out both for this
particular return target. The next clean-board census counts
790,875 physical residue-eight boards at height exactly four
with no holes. All 389,070 previously untested mirror classes
returned definite verdicts. The eight-, eighteen- and
twenty-eight-cell strata added 4, 447 and 57 one-bag returns
into the same downstream set. Both engines replayed 2,555,663
decisions from all 1,016 physical orientations. The resulting
1,778-class catalogue has 409,349 necessary residue-zero
predecessor candidates, including 33,459 new candidates.
The complete forward census recovered the same 29 winning
classes. Both engines replayed 53,431 moves from all 58
orientations. The preceding inverse again retained two
necessary residue-two boards, and exact search rejected
both.

A wider residue-six destination kept all 5,754 earlier
classes and contained 24,156 classes in total. Exact
search found 81 one-bag returns among 512 previously
losing clean height-four boards one cell relocation
from an old return. Bend and Rust replayed the first
bag for 24 of those classes in both orientations. Adding
them to the residue-eight target raised it to 1,802
classes. The two forced-order inverse checks admitted
1,849 additional residue-zero candidates. Exact forward
search rejected all 1,849 for this destination. It also
rejected 6,144 previously losing candidates retested
against the wider target. Checking every first reveal
separately on the 96 most expensive previous losses
found one board with six winning reveals and another
with five. All four known winning controls passed all
seven reveals. The six-reveal board fails on I first.
The direct two-bag handoff to residue six hit the
32-million-expansion cap on all three blocking
reveals across the two boards. Target-free searches
found two-bag survival on every first reveal for both
boards. Independent first-bag replays on the first-I
branch identified the reached midpoints from two
policies. Bend and Rust replayed 17 new one-bag
returns from those midpoints into residue six. The
six-reveal board still failed the exact I-first test
into the enlarged 1,819-class residue-eight target.
Of all 15 legal I placements, one covered five of the
six remaining reveals. Only J failed from that placement.
A set-valued search at the I-then-J turn found 1,119
single-board additions that would complete the handoff.
Four also had an exact one-bag return to residue six.
Bend and Rust replayed those returns, then replayed
9,119 decisions covering all seven first reveals from
both orientations of the repaired residue-zero board.
This adds a 30th checked residue-zero class. The inverse
into those 30 classes admitted 853 additional residue-two
candidates, for 855 in total. Exact search rejected all
855 for that set. Four of the new candidates could force
a return after O first. No new candidate could force a
return after any other first reveal. Target-free search
found two-bag survival for all four of those boards
regardless of the first reveal. A direct handoff test lets
the intermediate bag boundary lie outside the 30-class
residue-zero set. Three of the four two-bag handoff
tests proved losses. The other reached its work limit.

A second residue-zero board originally covered five
first reveals. Exact placement checks nominated new
destinations for its O- and I-first branches. Three
distinct new midpoint classes also could return to
residue six. Bend and Rust replayed those returns and
verified all first reveals from the repaired board in
both orientations, adding a 31st residue-zero class.
The inverse into that set added 52 residue-two
candidates. Exact search rejected all 907 in the
expanded predecessor domain. Three further boards
then acquired returns on six of their seven first
reveals. All three still failed when I was revealed
first. Their partial checks added 32 independently
replayed residue-eight return classes. On one of those
boards, completing the I-then-Z branch required two
further checked destinations, found by separating the
remaining reveals after the selected Z placement. Both
engines replayed 9,408 decisions from its two physical
orientations, adding a 32nd residue-zero class. Its
preceding-bag inverse added 225 candidates. Exact
search rejected all 1,132 candidates for that target. Checking the 225 additional
candidates by reveal found no winning first reveal.
Among the 907 prior candidates, only five could return
after any first reveal. Four covered O and one covered
S. Examining placements for their 30 other first
reveals found at most one winning second reveal per
placement.

The wider inverse combined 1,945 replayed residue-eight
classes and added 68,756 necessary residue-zero
candidates. Exact search finished all 68,756 tests and
found two new returns. Bend and Rust replayed 3,109 decisions
from their four physical orientations, taking the
residue-zero family to 34 classes. Retesting 552 old
candidates one cell relocation from a verified return
found one further return. The 552 geometry-matched
controls found none. Both engines replayed that return,
bringing the family to 35 classes. The preceding-bag
inverse still yielded 1,132 necessary candidates and
exact search rejected them all. The complete check
classified the remaining 408,120 old residue-zero
candidates for that same target. It added two returns,
bringing the complete family to 37 classes. Exact
search again rejected all 1,132 candidates for entry
into those 37 boards. A policy that could force a
two-bag return to the 1,945-class residue-eight bank
from residue two would have to force a first-bag
handoff into one of the 37 predecessors. Thus this
specific residue-eight bank cannot serve as the return
set of a closed five-bag policy within the caps.

Matched trajectories from the ordinary and specialist
learners supplied 330 additional residue-eight board
classes. Exact search found 119 one-bag returns into
residue six. Bend and Rust replayed all 119, growing
the residue-eight bank from 1,945 to 2,064 classes.
The new inverse added 24,968 necessary residue-zero
candidates. Exact search rejected all of them for the
wider target. All 354 residue-zero boards sampled
directly from the matched trajectories also failed.
Two placement-conditioned searches from a residue-two
board tested 2,105 possible destinations after I then
S or Z. None could return into the widened
residue-eight bank.
The complete follow-up rechecks the inherited inverse
domain under the 2,064-class target. Earlier losses
can change when the terminal family grows.
The follow-up found a new return at packed board
`(274435, 790593)`. Bend and Rust agreed on all 3,225
placements from its two physical orientations, reaching
111 boards in the residue-eight target. The verified
residue-zero family now has 38 classes. The preceding-bag
inverse into those 38 classes still has 1,132 necessary
candidates, and exact search rejected every one. The next
two returns brought the family to 40 classes. The replay
covered 9,425 placements from the six orientations of
the three additions. The expanded inverse admitted one
new candidate, and exact search rejected all 1,133.
Full first-reveal checks found just five boards that
can handle one initial piece, with none handling two.
Bend and Rust replayed all five successful branches.
The complete inverse classified all 503,073 necessary
residue-zero candidates and found exactly these 40
returns into the 2,064-class bank. With no full-bag
residue-two predecessor, that bank cannot close the
five-bag cycle.

Of the repaired opening's 1,469 first-bag endpoints, 106
were already in the return catalogue. Exact search found
seven more return classes, and both engines replayed 42,045
decisions from their ten physical orientations. From empty,
I and T can force the end of the first bag into the earlier
1,331-class catalogue. Both engines replayed 1,453 decisions
on the two conditioned openings, then 297,660 decisions from
all 74 reached boards into the residue-six target. The
combined 1,779-class catalogue still excludes entry after
each of the other five initial reveals. This exclusion
applies to that catalogue. Direct two-bag searches into
residue six reached 65 million expansions each for O, S
and L even with 1,778 positive and 460,816 negative exact
intermediate verdicts cached.

An exact last-draw inverse into the 5,754-class residue-six
target contains 930,020 board-and-piece records. Native Bend
independently regenerated every record from the 11,494
physical target boards. The forward checker and Bend also
agreed on 42 winning and 42 losing last-draw controls.
Using the exact inverse, the direct two-bag search from empty
proved losses for O-first and S-first after 40.58 and 39.54
million expansions. These queries allow every in-bounds
intermediate board. L reached the 65-million-expansion cap.
Combining the depth-one inverse with the depth-seven
verdict cache also reached the cap on L. The cache
composition passed its winning and losing controls.
Sampling 224 O- and S-first trajectories nominated 150
new residue-six roots. Exact search found 64 additional
returns into residue four. Both engines replayed 724,508
moves from their 128 orientations. The 5,818-class target's
last-draw table grew by 9,688 records, with exact agreement
from an independent Bend rebuild of the added boards.
Both first reveals still lose the exact two-bag entry
query. Of six previously selected residue-zero roots now
queried with unrestricted residue-eight intermediates,
three were exact losses and three reached the work cap.

Every one of the nine O placements has a decisive S or Z
second reveal. Z defeats sixteen of the seventeen S
placements, and T defeats the remaining placement.
Independent Bend enumeration matched all 26 first
afterboards. In a matched collection of 416 traces
starting from those exact afterboards, the decisive
second reveals produced 20 O and 39 S new return classes,
versus 23 and 20 for a different second reveal. The union
contains 99 classes. Both engines replayed 1,056,930 moves
from their 198 orientations. The resulting 5,917-class
target still fails the unrestricted two-bag entry query
after O or S. Native Bend reproduced the 24,964 new
last-draw records relative to the original target.
From the exceptional S placement, Z allows a return and
T still prevents it. Both engines replayed 8,149 moves
for the Z-conditioned policy, reaching 466 residue-six
boards. At the rightmost O placement, both S and Z
prevent the return.

The clean three-row residue-six census completed against
the same residue-four destination. It covered 113,730
physical boards. The exact checker found 817 new six-cell
returns, 15,861 new sixteen-cell returns and two new
twenty-six-cell returns. The six-cell additions alone
still leave O-first and S-first as exact two-bag entry
losses. With all strata included, the O-first entry
policy reached 3,495 oriented endpoints in canonical
replay. All of those endpoints now have an independently
checked return into the residue-four target through draw 21.
The final check covered the 2,174 orientations of the
remaining 1,087 reflection classes and replayed 9,550,912
placements. The unrestricted S-first and L-first queries
each reached a limit of 65 million expansions. Fixing the
previously obstructed S placement and revealing T second
gave a two-bag entry policy. The two engines replayed
22,809 placements and reached 1,929 candidate endpoints.
For that same S placement, every second reveal except L
now has a two-bag entry policy into the expanded candidate
catalogue. The exact check for L ruled out the return after
16,745,565 expansions. Two checkpoints ran 384 fresh
traces from that visible prefix. Canonical replay checked
4,990 placements. Exact screening found 11 returns among
182 new classes. Bend and Rust replayed 116,203 placements
from all 22 orientations of the new returns.
An exact last-draw inverse added 1,500 previously absent
predecessors. With these returns included, the S-then-L
query still proves loss for this particular destination.
Bend and Rust agreed on all 17 legal L placements after
that S opening. Exact tests resolved 84 of 85 third-reveal
queries and found a refuting reveal for every afterboard.
Two placements each had just one refuting reveal, T for
placement 0 and Z for placement 4. Replaying 512 seeded
traces through those replies nominated 226 additional
return classes, of which 12 passed exact search and
independent replay. Both placements still lost with the
new classes included. Enumerating every legal final move
from 274 turns along the same traces supplied another
512 trial boards and 12 independently replayed returns.
The two placement queries still lost against the expanded
catalogue, which gained 1,352 last-draw predecessors.
Removing the terminal catalogue changed the result. The
canonical engine found 12-draw survival from 13 of the
17 afterboards and ruled it out from the other four.
Both single-refutation boards passed the unrestricted
16-draw query. The direct search from those two boards to
the draw-21 catalogue allows every draw-14 board and
uses verified one-bag verdicts as a partial cache. Both
queries reached 35 million expansions. A target-free
19-draw comparison also reached its 30-million work
cap per board.
The 16-draw claim was verified by factoring each policy at
draw 14. Bend and Rust replayed all 273,659 prefix moves
across the two policies. Bend independently accepted four
more draws from all 41,914 reached boards. The two direct
checks for 17 and 18 draws reached their wall limits.
The verified prefixes then guided searches into the
158,251-class draw-29 bank from both of these placements.
The smaller draw-21 target is already contained in that bank,
so its exact winning draw-14 cases can be reused. Both guided
searches reached the 78-million-expansion limit.
Screening the verified draw-14 endpoints found 27,199
of 38,170 reflection classes with five more guaranteed
draws. The enlarged terminal bank let both afterboards
reach a 17-draw guarantee. Bend and Rust replayed
137,046 prefix moves and independently verified five
draws from all 15,464 reached endpoints. Screening the
same bank for a sixth draw and reusing the stronger
known returns retained 43,376 classes. Both afterboards
reached this target. Bend and Rust replayed 126,561
prefix moves and checked all 13,192 endpoint orientations
for six more draws, establishing 18 from each afterboard.
The seven-draw screen kept 42,535 classes. Bend and
Rust replayed 122,793 prefix moves from the two
afterboards and checked a full bag from all 12,828
reached draw-14 boards. Both routes now guarantee
19 more draws. Both engines linked those afterboards to
the actual empty-board S-then-L opening, certifying draw 21
under that opening condition. Bend rejected a deliberately
invalid L placement in the entry packet. A separate eight-draw
census kept 39,185 terminal classes, with independent
checking of the resulting twenty-draw candidates underway.

The two draw-21 policies furnished 5,232 previously
unclassified draw-14 classes for the separate draw-29
target. Canonical exact search found 1,302 one-bag
connections into that target and ruled out the other
3,930 classes. A prefix restricted to the expanded
draw-14 set still lost from both afterboards. The direct
search reused those exact results as a partial cache and
allowed other draw-14 boards. Both direct queries reached
78 million expansions. On the 5,232 exact return labels,
geometry ranked 62 returns in the top 64, versus 43 for
each of steps 1017, 1019 and 1020. Geometry ordered the
next nominations, which use legal draw-14 alternatives
from the verified prefixes. Exact screening found 222
returns in 3,568 new classes. Neither of the two earlier
placements can force this enlarged draw-14 target.
Testing the other 15 L placements against that enlarged
target found one candidate, the afterboard `(71, 34344960)`.
All 16 other placements lose against this target.
Bend and Rust replayed the empty-board S-then-L choices
and all 38,527 subsequent choices through draw 14.
They checked the third bag from all 3,330 reached boards.
The final eight-draw audit covered 146,150 reflection
classes at draw 21, including 1,361 new exact checks.
This certifies the S-then-L opening through draw 29.

The I, J and T replies to the same opening S also passed.
The J and T prefixes reused the S-L continuation for
shared draw-14 boards. The other 3,737 starts required
18,215,544 replayed choices. For I, splitting the reveal
by placement found two prefix candidates. The selected
move reused previously checked continuations for 2,964
of its 7,141 draw-14 boards. Bend and Rust replayed
20,637,318 choices from the other 4,177 boards. The
remaining tail audit added 152 new exact checks after
reusing verified eight- and nine-draw results.

The joined draw-29 certificate covers all six second
reveals after the same S placement. Reflecting the S
policy covers Z first. The current Bend checks passed
for bag reflection, placement, game outcomes, and the
training envelope. The joined certificate reuses the
earlier checked I, J, L, O and T openings. This verifies
29 draws from an empty board under every legal order.

The draw-30 check reconstructed the draw-14 board sets
from the certified opening policy. The first-I and
first-L cases contribute 1,724 draw-21 reflection
classes outside the S-opening census. Of these, 237
already had a verified nine-draw continuation. Exact
search found another 1,190 nine-draw wins and proved
297 losses under the six-row, two-hole caps. The
first-I policy reaches 229 of those losing classes and
the first-L policy reaches 243, with overlap. Both
opening policies need different earlier placements
to guarantee draw 30. The complete S-opening census
classified 82,520 additional draw-21 reflection classes.
Of those, 68,481 can survive nine more draws and 14,039
lose. All six S-first prefixes were replayed through
draw 14 against the repaired handoff set. I-first and
L-first could also reconnect through the 69 physical
boards from their checked first bags. Bend and Rust
replayed 347,265 second-bag choices from those boards.
Across the repaired branches, Bend and Rust replayed
121,532,884 third-bag choices from 26,321 physical
boards. The 273,581 reached endpoints form 142,387
reflection classes. Of those, 72,040 already had
independent nine-draw receipts. The canonical engine
confirmed all 69,441 new memoized positives, and the
independent memoized search confirmed 906 historical
canonical positives. A control panel agreed on all 128
nine-draw results. The joined audit checked the
third-bag trace coverage and the opening receipts,
including the existing O and T policies and the checked
J/L and S/Z reflections. This verifies 30 draws from an
empty board for every legal order under these rules.
The draw-31 pilot sampled 128 of the reached draw-21
reflection classes. The independent memoized search
and canonical engine agreed on every result. Of those
classes, 114 survive ten more draws and 14 fail. The
draw-30 placements therefore need different handoffs
for draw 31. The census includes the O and T branches'
separately attested draw-21 boards, for 142,415 classes
in total. The draw-seven and draw-14 candidate cuts
have been prepared from the checked opening policies.
A focused O-first pilot reused 45,467 ten-draw
positives from the earlier T-first search. The memoized
census agreed with all 7,910 overlapping verdicts in
the snapshot and supplied 13,890 additional positives.
The 59,357-class candidate target admitted 29 more
draw-14 boards. None of the five remaining O-first
draw-seven boards in the checked draw-30 opening
could reach that cut. The opening still failed under
this subset of ten-draw targets. Testing another 176
archived draw-seven boards added two more handoffs,
for 203 in total. The exact first-bag search found no
single additional handoff board that would complete
the O-first opening into that cut.
Conditioning on the second reveal exposed more specific
obligations. The best two O placements could force the
first bag into the current draw-seven family only after
T. For the top three placements, exact single-board
searches on the failing second reveals nominated 27,317
distinct draw-seven handoffs. None could force the
following bag into the current draw-14 cut.
The centered O followed by I admitted 29 possible
single-board repairs at draw seven. None of those
boards could force entry into the current draw-14
cut even with a fixed first reveal in the second
bag. On eight sampled boards, a further exact check
found no single additional draw-14 board that would
repair the O-first branch of that second bag.

A later snapshot of the draw-31 census expanded the
O candidate cut to 70,840 ten-draw reflection classes.
The two searches agreed on all 16,355 shared verdicts.
The larger cut admitted 71 of 257 additional draw-14
boards and one of the five remaining draw-seven boards.
Bend and Rust replayed the next two full bags from
both orientations of that board, reaching 102,474
physical draw-21 boards. The independent checks of
their ten-draw continuations are in progress. The
combined O, I, and L candidate cut contains 213
draw-seven classes. Of nine legal O placements on
empty, five handle one second reveal each and four
handle none under that candidate cut.

The separate I and L search admitted 676 of 2,149
additional draw-14 boards and 10 of 33 additional
draw-seven boards. Neither opening could force
entry into that family. Single-board repairs for
the first bag nominated seven additional handoffs
for I and 26 for L. All 33 failed to force the
following bag into the tested draw-14 target.

With 64,896 census classes classified, 11,000 new
ten-draw positives expanded the joint target. The
retest admitted 274 of 1,485 remaining draw-14
candidates and two of 87 draw-seven candidates. The
nine O placements contained two that handle two of
the six possible second reveals each, up from one
reveal per placement. The exact O, I, and L opening
queries still failed into this candidate cut. The new
handoffs still require independent continuation replay.

A separate masked suffix lookup matched the previous
forward verdict for all 473 control roots, including 25
positives. The masked and plain searches used 24,598,372
and 24,854,726 expansions, respectively. The check also
verified that a different remaining mask falls through to
ordinary search and independently replayed a cached witness.

A step-966 specialist used 3,584 exact piece-reveal labels from
512 residue-six boards to predict one-bag membership in the
fixed residue-four target. On 775 disjoint archived boards,
116 had a complete return. The specialist placed 55 of those
116 among its top 64, versus 28 for step 966 and 28 for a
rehearsal-only control. Boundary ranking AUC rose from 0.792
to 0.853. A new exact nomination panel gave the specialist,
step 966 and the geometry control 116, 116 and 82 returns
out of 480 nominations per arm. Both engines replayed the
197 distinct positive classes in their union. On the same 72
archived adversarial seed and sequence pairs, the specialist
survived 57, versus 36 for step 966 and 33 for the rehearsal
control. In 28 fresh probes per checkpoint, the earliest loss
was draw 15 for the specialist and steps 966 and 969. Median
losses were draws 29, 34.5 and 37, respectively. The specialist
and step 969 each reached the 128-placement probe cap once.
Canonical replay verified the other 82 outcomes.

An exact audit of four short probe losses found three avoidable
decisions. In the shared step-966 and step-969 draw-15 failure,
Rust and Bend verified a replacement on draw four that keeps
every legal continuation playable through draw 15. A relocation
panel around the diagnosed turns labeled 1,881 choices,
including 117 turns with both a winning and a losing placement
at their tested horizons. A fit trained on 80 decisions
and held out 36 reflected board families. Scalar ranking
accuracy across 765 held-out pairs rose from 77.39% to
81.44%. The common PUCT actor selected a safe successor on
34 of 36 turns, versus 33 for the parent and rehearsal
control. On 28 fresh adaptive probes per checkpoint, the
fit moved the earliest loss from draw 16 to draw 23.
The rehearsal control also first lost on draw 16. Median
failures for the parent, rehearsal and fit were draws
44, 50.5 and 37.5. Canonical replay confirmed all 83 losses.
On 70 common adversarial streams excluding the diagnosed
first-bag orders, the fit survived 60, versus 33 for its
parent and 45 for step 972. The fit begins its own self-play
continuation at optimizer step 993, with eight probes per
update and fresh training seeds. Steps 994 through 996
averaged 1,084.13, 875.81 and 1,236.38 placements on their
16-game training batches, with four, three and four of
the eight mined failures passing post-update replay. In
28 fresh adaptive probes, the earliest losses for steps
969, 993 and 996 were draws 16, 16 and 19, with medians
of 43.5, 34 and 46.5. A matched two-update comparison from
step 996 gave the ordinary and worst-reveal learners the
same training seeds. On another 28 probes, the parent
and two fits first lost on draws 17, 22 and 20, with
medians of 35, 32 and 38.5. The three survived 28, 31
and 27 of 77 shared failure sequences, respectively.
The ordinary step-998 checkpoint resumed on fresh training
seeds. Steps 999 through 1001 averaged 1,371.81, 1,223.88 and
1,254.63 pieces over their 16-game batches with a 2,048-piece
cap. Step 1001 reached the cap in five games and cleared
0.39748 lines per piece. Post-update replay survived five,
two and three of the eight mined failures, respectively.
Step 1002 averaged 1,082.63 pieces on 16 fresh training
games and reached the cap four times. It cleared 0.39661
lines per piece and survived one of eight post-update
counterexample replays. Steps 1003 and 1004 averaged 1,305.88
and 977.31 pieces with the same batch size and piece cap,
and survived six and two post-update replays, respectively.
Matched training runs from step 1004 compare the original
actor and the bag-completion guard on the same new seeds.
At step 1005 the guarded and baseline batches averaged
1,139.75 and 939.31 pieces, with loss 0.38883 and 0.41126.
The post-update checkpoints survived three and two mined
failures out of eight, respectively. On the next matched
batch, the guarded and baseline averages were 821.63 and
907.50, with four and three post-update replay successes.
The guarded checkpoint continued on new seeds. Steps 1007
through 1009 averaged 1,454.63, 954.56 and 1,268.56 pieces
with losses of 0.37314, 0.43173 and 0.38110. They survived
six, three and four post-update replays, respectively.
Training resumed from step 1009 with a 3,072-piece cap.
Steps 1010 through 1012 averaged 875.56, 1,395.63 and
1,186.63 pieces. They survived five, five and two of eight
mined failures on replay, respectively.
Separate evaluation used a common guard and 16 fresh matched
games per checkpoint. Baseline step 1006, guarded step 1006
and guarded step 1007 averaged 1,142.31, 1,285.94 and
1,205.88 pieces at a 2,048-piece cap. Both paired intervals
against baseline step 1006 included zero. In 21 fresh probes
per checkpoint, the first losses were at draws 18, 18 and
25. The median was 44 for all three. Canonical replay
checked all 63 failures. On 66 shared legal failure
sequences, guarded steps 1006, 1007 and 1011 survived
21, 14 and 49, respectively. Step 1012 survived 46 on
the same panel. In a separate set of 21 fresh adaptive
probes per model, steps 1007 and 1011 both first lost on
draw 16. Their medians were draws 42 and 34. Step 1007
reached the 128-placement cap once. Canonical replay
checked the other 41 outcomes.
On 16 further matched random seeds at a 3,072-piece cap,
steps 1007 and 1011 averaged 898.50 and 1,299.50 pieces
and reached the cap once and twice, respectively. The
paired 95% interval for the difference was −153.50 to
950.63 pieces.
A new three-update stream from step 1011 completed its
first update with a mean of 1,171.31 pieces, loss 0.39097,
and 0.3964 lines per piece over the 16 training games.
One of the eight mined failures passed post-update replay.
The second update averaged 1,408.38 pieces, with loss
0.36602 and 0.3970 lines per piece over 16 new games.
Three of eight mined failures passed post-update replay.
Fresh adaptive evaluation of step 1013 and its step-1011
parent used a separate matched seed. In 21 probes each,
the earliest losses were at draws 20 and 16, and the
medians were 36 and 37, respectively. Canonical replay
confirmed all 42 losses. Bend and Rust verified three
replacement placements that extended the guaranteed horizon
in the two shortest step-1013 failures. Labels from their
neighborhoods covered 135
turns. The exact-horizon fit ranked 62.21% of 172 held-out
pairs correctly, compared with 62.79% for both controls.
All three actors chose a safe placement on 12 of 16
held-out turns. Training continued from the ordinary
step-1014 checkpoint on fresh seeds. That checkpoint
averaged 1,174.75 pieces before its update and survived
four of eight mined failures after it.
Steps 1015 and 1016 averaged 1,177.25 and 1,392.31 pieces
on their 16-game training batches, with losses of 0.37822
and 0.35942. Each survived three of eight mined failures
on post-update replay. On a new matched panel of 21
adaptive probes per model, the earliest losses of steps
1013 and 1015 were draws 24 and 22. Both medians were 45.
Canonical replay confirmed all 42 losses.
Both step 1013 and step 1015 completed every first-bag
order. They reached 1,279 and 1,285 boundary boards. Of
these, 14 for each actor lost a seven-draw continuation.
For eight more draws the counts were 53 and 55, and for
nine they were 94 and 99. Independent checks found four
safe moves on draw six along their common losing order
`LJZTOIS`, with none remaining on draw seven after the
original move. On `ISZJOLT`, changing the seventh move
also preserves an eight-draw continuation.
Step 1017 averaged 1,218.88 training pieces, with loss
0.37143 and three of eight mined failures passing replay.
On 66 archived failure streams, steps 1013, 1015, 1016
and 1017 survived 48, 48, 49 and 52, respectively.
A matched experiment from step 1016 compared eight and
sixteen probes on the same 16 seeds and 3,072-piece cap.
Both arms averaged 939.00 placements on their shared
pre-update games. Losses were 0.42555 and 0.42274, with
three of eight and four of sixteen mined failures passing
after the update. Fresh evaluation includes both fits and
the ordinary step-1017 checkpoint. All three uncovered
the same earliest losing order at draw 15 and had median
failure at draw 32 in 21 probes each. Canonical replay
confirmed all 63 failures. The ordinary learner continues
from step 1017 on new seeds. Step 1018 averaged 1,099.44
pieces with loss 0.38455 and three of eight mined failures
passing the subsequent replay. Step 1019 averaged
1,216.19 pieces with loss 0.38192 and seven of eight
passing replay. In the matched fresh comparison both
steps 1017 and 1019 lost as early as draw 15. Their
medians were 48 and 33.5. Step 1019 reached the 128-piece
cap once. Canonical replay confirmed the other 41 outcomes.
Step 1020 averaged 1,450.19 training pieces with loss
0.35041 and two of eight mined failures passing replay.
A matched training update compares the original and
screened late-bag guards from step 1017 on the same
new seeds. The original and screened guards averaged
1,705.88 and 1,451.44 pieces in the 16 matched training
games, with losses of 0.35169 and 0.36594. Both updated
checkpoints survived four of eight mined failures on replay.
The ordinary learner resumed from step 1020 on two new
batches.
Step 1021 averaged 1,352.25 pieces with loss 0.37244
and five of eight failures passing replay. Step 1022
averaged 1,807.06 pieces with loss 0.33546 and four of
eight passing replay. Training continued on fresh seeds.

Steps 1023 and 1024 averaged 1,041.25 and 973.19
pieces on their separate fresh training batches, with
losses of 0.39750 and 0.42076. The updated checkpoints
survived two and three of their eight mined failures
on replay, respectively. On 16 matched fresh seeds
with a 4,096-piece cap, steps 1020 and 1022 averaged
1,171.94 and 1,773.94 pieces. They reached the cap
once and twice, respectively. The paired mean change
was 602 pieces, with a 95% bootstrap interval from
−218 to +1,358 pieces. On 21 new adaptive probes per
checkpoint, step 1020 lost 21 times and step 1022 lost
20 times. The earliest losses occurred on draws 16 and
19, respectively. The same actor reproduced all 41
losses. Cross-replay of the 41 shared seed and sequence
pairs gave 11 survivals for step 1020 and 13 for step
1022. Step 1025 averaged 1,181.31 training pieces with
loss 0.37417 and four of eight counterexamples passing
replay. A separate continuation from step 1022 uses
new seeds and the 4,096-piece cap. Its first update
averaged 1,367.5 pieces over 16 games at loss 0.37008.
Four of eight counterexamples passed replay.
The second higher-cap update averaged 1,610.31 pieces
with loss 0.33730 and two of eight counterexamples
passing replay. The third update averaged 1,165.56
pieces with loss 0.38708 and three of eight passing
replay. The higher-cap learner continued on fresh
seeds. Step 1026 averaged 1,229 pieces at loss 0.39062,
with two of eight mined failures surviving replay.
Step 1027 averaged 1,367.19 pieces at loss 0.35476.
Three of its eight mined failures survived replay.
Step 1028 averaged 1,257.81 pieces at loss 0.36607,
with two of eight surviving replay. The main learner
continued at the same cap. Step 1029 averaged 1,201.5
pieces at loss 0.38509, with two of eight mined failures
surviving replay. Step 1030 averaged 1,499.31 pieces
at loss 0.32671 and cleared 0.397 lines per piece. Four
of its eight mined failures survived replay. Step 1031
averaged 1,365.06 at loss 0.37205 with three of eight
surviving replay. The next run resumed step 1031
under the same limits and cap with disjoint seeds.
Step 1032 averaged 1,437.88 at loss 0.34446,
with two of eight surviving replay.
Step 1033 averaged 1,656.06 at loss 0.34191,
with two of eight surviving replay.
Step 1034 averaged 1,327.00 at loss 0.36865,
with three of eight surviving replay. The next run
kept the same caps and moved on to fresh seeds.
Step 1035 averaged 1,867.69 pieces at loss 0.33365
and 0.398 lines per piece. Three of its eight mined
failures survived replay.
Step 1036 averaged 1,495.00 pieces at loss 0.34757,
with four of eight mined failures surviving replay.
Step 1037 averaged 1,413.56 pieces at loss 0.37959,
with three of eight surviving replay. The next batch
resumed the same run on fresh seeds.
Step 1038 averaged 1,501.63 pieces at loss 0.34729,
with four of eight surviving replay.
In 21 fresh adaptive probes per checkpoint, steps
1028, 1030 and 1031 lost 21, 20 and 21 times by the
128-draw cap. Canonical replay checked all 62 losses.
The median failure draws were 32, 33 and 37. All three
failed on draw 15 against `SITJOLZZLOJITSZ` and chose
the same avoidable J placement on draw four. The
chosen placement guarantees eight more draws.
Both exact checkers ruled it out at nine and
confirmed an alternative through eleven more
draws. There is exactly one surviving placement at
each of the nine-, ten- and eleven-draw cutoffs.
The canonical replay checked all 640 distinct
draw-four turns reached by step 1032. The exact
eleven-draw labels identified 586 turns with both
a surviving and a losing move. The step-1032 actor
chose a surviving move on 582 of those turns.
Step 1033 made the same four mistakes on the fixed
panel. Bend agreed with 32 sampled action labels.
The targeted fit kept the four reachable mistakes
in the holdout. It trained on 26 avoidable mistakes
from 224 nearby turns, excluding the reflection
families of all held-out boards and candidate
afterboards. Bend agreed with 16 sampled fitting
labels. The fit fixed one of the four errors on
188 held-out mixed turns and added no new errors.
The parent and rehearsal control each chose
184 surviving moves. The fit chose 185, while its
value ranking accuracy fell from 61.1% to 56.5%.
It still lost the shared 15-draw replay. On 16 new
probes per checkpoint, the parent and rehearsal each
lost all 16 games. The fit lost 15 and reached the
128-draw cap once. Its earliest and median losses were
draws 15 and 34, versus 22 and 42 for the parent and
24 and 43 for rehearsal. Canonical replay checked all
47 losses. The main training continues from the
ordinary checkpoint.

Starting after the exact J correction on draw four,
the ordinary step-1033 model and the targeted fit
kept the remaining draw-15 guarantee through draw
eight on every reachable reveal. At draw nine, they
gave up that guarantee on two of 42 and four of 84
visible turns, respectively. Both exact engines
checked the losing placements and a surviving sibling
on each of the six turns. A six-draw gate for that
bag phase repaired both ordinary choices. On a
matched 84-turn panel it changed only those two
placements. On the continued branch it found
two more avoidable losses at draw ten, where five
further draws were needed. Adding that five-draw
check for the next bag phase preserved the full
eleven-draw continuation after the J correction for
every legal reveal. Canonical replay and an independent
coverage audit checked 11,393 visible turns and
reached 6,223 distinct states at draw fifteen. This
test starts from the corrected board on draw four.
From empty, the ordinary and extended guards generated
identical piece sequences and losses on all 16 matched
adaptive probes. Both had an earliest loss on draw 16
and a median of 52.5. A separate matched training
update used 16 games at a 512-piece cap and eight probes
per arm. The ordinary and extended guards averaged
416.75 and 427.44 pieces during training. Both updated
models and their parent chose 184 surviving moves on
188 held-out turns under the ordinary actor. On 16
fresh matched games at the same cap, the ordinary
and guarded fits averaged 378.31 and 372.81 pieces,
and the parent averaged 432.19. The paired 95%
interval for the guard-trained fit relative to the
ordinary fit ranged from −43.81 to 31.00 pieces.

A second matched update began at four checked turns
where the guard changed the selected placement. Each
turn supplied its already revealed piece, followed
by four independently seeded rollouts per arm. The
ordinary and guard-trained models averaged 127.25
and 120.63 pieces at the 128-piece training cap.
After the update both models picked one surviving
move at the four training turns and 185 on the 188
held-out turns under the ordinary actor. The parent
chose zero and 184, respectively.

A new set of 20 adaptive probes all defeated step 1035.
Canonical replay checked every loss. The earliest
was draw 15 and the median was 38.5. The graded
curriculum traced 16 of the sequences and measured
the exact worst-case survival length, capped at eight
additional draws, on 349 distinct afterboards from
80 turns. An independent Bend check agreed at the
survival thresholds on eight sampled turns.
On 22 turns from five excluded trajectories, the
ordinary actor chose a maximum-horizon move on 19
turns for the parent and graded fit, and on 17 for
the binary fit. Relative to the best available move,
the average guarantee surrendered was 0.23 draws
for the parent, 0.27 for the graded fit and 0.50
for the binary fit. Both fits used the same 39
training turns, 330 revealed-turn labels and 24
updates. Each checkpoint lost all 16 fresh
adaptive probes, with every loss replayed in the
canonical engine. The graded fit lasted longer than
its parent on 12 of 16 matched seeds. The earliest
and median failures were 22 and 56.5 for the graded
fit, 15 and 48 for the binary fit, and 17 and 39.5
for the parent. Ordinary games and a second adaptive
seed panel checked transfer. In 24 additional adaptive
probes, the graded fit lasted longer on 14 seed pairs,
tied on one and lost earlier on nine. Its earliest
failure was draw 29 versus 22 for the parent, and it
reached the 128-piece cap once. The paired mean gain
was 5.88 draws with a 95% interval from −3.88 to
17.50. On 16 matched ordinary games at a 1,024-piece
cap, the graded fit averaged 790.25 pieces versus
728.06 for its parent. The paired interval ranged
from −173.31 to 302.69 pieces.

Extending the exact label cap from eight to twelve
further draws separated formerly tied best actions
on 14 of the 80 sampled turns. Of the 99 afterboards
that passed the shorter bound, 61 passed the longer
bound. Two of the actor's previously tied choices no
longer ranked first. Bend verified the sampled
thresholds for three boards and reached its wall
limit on a fourth. The canonical Rust verifier
independently confirmed twelve draws on that board.

A direct Rust query gives the same capped survival
length per reveal without exporting every candidate
reply to the Python grading pass. On 78 training
afterboards at the eight-draw cap, every response
matched over three paired timing rounds. The median
baseline-to-direct ratios were 2.03 for wall time and
2.50 for child CPU time. The existing move and whole-
board horizon outputs were byte-identical on the
compatibility workload. On 16 distinct afterboards at
the twelve-draw cap, all results matched again and the
ratios were 2.31 for wall time and 1.99 for child CPU
time. These were end-to-end labeling measurements with
both implementations built using the pinned Rust
toolchain at `-O`. The longer curriculum uses the
direct query and checks the minimum across reveals
against each previously measured board horizon.
On the same 22 held-out turns at the twelve-draw
cutoff, the eight-draw graded fit chose 19
maximum-horizon moves and the twelve-draw graded fit
chose 18. Their mean horizon shortfalls were 0.50
and 0.55 draws. The parent was at 19 and 0.41.
On 16 fresh adaptive probes per model, all three
checkpoints had an earliest failure on draw 15.
Median failure draws were 41 for the parent, 36 for
the eight-draw fit and 42.5 for the twelve-draw fit.
The eight-draw fit reached the 128-piece cap once.
Canonical replay checked all 47 losses. A matched
continuation transplants just the eight-draw fit's
weights, preserving the parent's optimizer moments
and step number. The transplant preserved all 478
checked raw network predictions from the fit.
The transplant and ordinary parent each completed
one update with the same seed, 16 self-play games,
a 1,024-piece cap, and eight adaptive probes. The
graded and ordinary arms averaged 870.63 and 851.81
pieces, respectively, and replayed one and five of
their eight mined failures successfully. Their losses
were 0.45935 and 0.45655. In a fresh panel of 16
adaptive probes per arm, the graded and ordinary
checkpoints had median failures on draws 47.5 and 32
before training and draws 32.5 and 37.5 afterward.
Their earliest failures were draws 22 and 19 before
training and draw 19 for both afterward. Canonical
replay checked all 63 losses. The main 4,096-piece-cap
run reached optimizer step 1,043 with a mean of
1,229.56 pieces, a loss of 0.36408, and seven successful
replays of eight mined failures. A new batch resumed
from the checkpoint with a fresh seed.

The four warm-start checkpoints were then replayed
against the same 57 distinct seed and piece-sequence
pairs mined across those arms. Rust checked 9,792
placements against the Bend traces. After the
ordinary update, the graded checkpoint went from
32 completed sequences to 25, repairing eight and
losing 15 previously completed sequences. The
ordinary arm went from 33 to 31, repairing six
and losing eight. All changes in pass or fail status
had their first different placement after the first
bag. A midpoint along the graded checkpoint's
weight update, with its updated optimizer state
retained, completed 33 sequences on that same panel.
In 16 fresh matched adaptive probes, the midpoint
had a median loss on draw 55 and reached the 128-piece
cap once. The original graded fit, full graded update,
and ordinary update had median losses on draws 44.5,
46.5, and 46.5. All four first lost on draw 16.
Canonical replay checked all 63 losses. A second matched
training round averaged 704.00 placements from the
midpoint versus 830.50 for the ordinary arm. In a fresh
16-probe panel, the full and half steps from the midpoint
both first lost on draw 22, versus draw 16 for the
ordinary arm. Median losses were 34.5, 39, and 42.5
respectively. Canonical replay checked all 46 losses.

At the first differing move in the 15 fixed-sequence
regressions of the graded arm, a 12-draw exact search
found three smaller, eight tied, and four larger
worst-case horizons after the update. The two searchers
agreed on the distinguishing threshold in all 17
ranked comparisons across the changed outcomes of both
arms. Direct per-reveal horizons agreed with the
minimum in every case. All eight tied graded
regressions reached the cap on both sides for every
legal reveal. Extending the 13 tied regressions from
both arms to fourteen draws separated one ordinary-arm
decision. Its before and after horizons were at least
14 and exactly 12, respectively. The independent Bend
checker confirmed the separation at draw 13.

The half-update checkpoint and step 1,041 both topped
out on draw 16 of the same fresh sequence. Rust and
Bend verified a shared avoidable O placement at draw
10. The selected afterboard fails the six-draw query
when the next reveal is I or J. Another legal O move
guarantees all six draws. Training on that example
left the main checkpoint's choice unchanged, and the
rehearsal-only arm made the same mistake. In 14 fresh
adaptive probes per checkpoint, the targeted fit
first lost on draw 20, versus 23 for the parent and
25 for rehearsal. Rust checked all 42 losses.

An experimental search guard checks six future draws
when four pieces remain and there are at most three
legal choices. With the original weights, it selected
the verified O move and reached the end of the
16-piece sequence in canonical replay. It selected the
same moves as the baseline on 128 sampled turns and
37 qualifying turns. Median child CPU ratios were
1.00 and 1.93, respectively, over three paired passes.
A separate build skips checks on forced moves and
preserves the known repair. Its measured CPU ratios
were 1.01 and 2.10 on the same two panels. The baseline
and original guard produced identical traces on 14
fresh adaptive seeds, and Rust replayed all losses.
The main trainer retains the original actor.

A state-keyed exhaustive replay counted all 1,008
six-draw suffixes after the draw-ten O. With seed zero
per visible turn, the baseline survived 990 and the
guard survived 981. Starting both actors after the
verified O move produced 981 survivors in each arm.
The one-time guard protects an existential continuation;
subsequent model decisions can leave that continuation.
Carrying a single deadline through the choices preserves
the same obligation with one fewer draw at every step.
The deadline-aware actor survived all 1,008 suffixes
from the fixed draw-ten O turn. Canonical replay
verified every transition for the resulting policy.
Exactly two visible-turn choices differed from the
baseline on this reached graph, at the O placement
and at a following I placement. A native actor using
those two recorded rules, with the same model for
every other turn, reproduced every canonical
transition byte for byte across all 1,008 suffixes.
The packed rules occupy 24 bytes. This certificate
starts at the fixed O turn and ends at draw 16.

A matched Adam update kept the incoming optimizer
moments and used 3,137 identical ordinary self-play
samples in each arm. The binary and graded arms each
added 330 exact samples. All three updated models
selected the same actions on 22 held-out turns,
including 18 maximum-horizon moves. The pre-update
parent selected 19. The main run remains on ordinary
training.

A native Bend pilot trained from eight independently
verified bag-boundary boards. It matched the starting
weights, seeds, cap and optimizer to the empty-board
control, reaching the 192-piece cap on seven of eight
training episodes versus eight of eight. On eight
held-out verified boards at the 384-piece cap, the
parent averaged 384 pieces, the verified-start fit
332.13, and the empty-board fit 334.00. On the same
eight seeds from empty, the means were 342.75, 344.75
and 344.75.

Exact diagnosis of six recent adversarial losses
independently verified eight decisions with a
surviving alternative. The neighborhood search found
122 turns with both a surviving and a losing placement.
A 24-update fit used 89 preference pairs from 91 turns.
The 31 held-out turns came from two distinct failure
trajectories, with their reflected boards and
afterboards excluded from training. An independent
Bend audit agreed with all 16 sampled labels. Under
the same search, the fit, step 1030 and the rehearsal
control each chose a surviving placement on 29 of the
31 turns. Held-out pair accuracy fell from 70.6% for the
parent and control to 62.9% after the fit. The main
continuation uses the ordinary checkpoint.

Matched evaluation uses common fresh seeds for the
starting checkpoint and both training caps. Across 16
matched fresh seeds at the 4,096-piece evaluation cap,
the parent averaged 1,193.94 pieces. The checkpoints
trained with the 3,072 and 4,096 caps averaged 1,436.13
and 1,312.38 pieces. Both paired confidence intervals
against the parent included zero. The earliest adaptive
loss was draw 17 for all three models. Their median
failure draws were 32, 32 and 41, respectively.

A separate fit used 627 action pairs from checked bag
returns and held out 314 turns from different starts.
It excluded reflected held-out board families and
their afterboards from training. Under the same PUCT
actor, the exact-return fit chose a successful handoff
on 262 turns. Both the parent and the rehearsal-only
control chose 257. Pair accuracy rose from 70.9% to
71.9%. Fresh adversarial games test whether this
change carries over beyond the checked handoff task.
The fit lost on all 21 new adaptive probes, with median
failure at draw 45. The parent lost on 20, with median
failure at draw 49.5 among those losses. On 55 shared
seed and sequence pairs, the fit survived 32 versus 22
for the parent and 19 for rehearsal. On the 21 sequences
mined by rehearsal, the fit survived 19 and the parent
survived four. These checks retain the specialist as a
separate training branch for fresh adversarial updates.
Its 16-probe update averaged 706.88 pieces with a
1,024-piece cap. Six of the 16 mined failures passed
replay after training. A fresh comparison with the
main learner used 21 fresh scheduled openings per
checkpoint. Steps 1026, 1028 and 1042 all lost every
probe. Their earliest losses were draws 22, 15 and 19,
with median losses at draws 41, 47 and 44.

An exact-return fit used 501 labeled S-L late-second-bag
turns and held out separate S-J and S-T prefixes,
excluding reflected training and test families from
each other. The common actor matched the parent on
S-J at 220 of 251 safe decisions and selected 212
of 253 on S-T, versus 213 for the parent. The ordinary
checkpoint remains the training parent.
`make value-check` passed on the tracked Bend sources,
including the configurable board limits, exact replay
validation, and checkpoint resume with gradient accumulation.

Both checkpoints complete every first-bag order under
the same guard. The reached boundaries contain 12 of
1,475 and 10 of 1,254 boards that lose the seven-draw
continuation, respectively. For eight further draws the
loss counts are 50 and 49. For nine they are 102 and 93.
These are exact boundary queries from each frozen
actor's own reachable first bag.

Both shortest fresh probe losses trace to the same
draw-eight placement. A replacement preserves eight
further draws. An experimental guard carries this longer
horizon across the next refill at a residue-eight bag
boundary. Both frozen checkpoints selected the verified
replacement and completed their sixteen-draw failures
with the extended guard. Canonical Rust replayed all
32 moves. A separate benchmark checks how often the
longer guard preserves eight more draws on reached
refill turns and what it costs.

The frozen state-keyed fit and step 969 both completed every
reachable opening through draw eleven. Their eleventh
layers covered 672,796 and 679,808 decisions, respectively.
A canonical legality pass found zero unplayable reveals on
the fit's 1,379,343 reachable draw-twelve turns, and three
on step 969's 1,390,473. Independent replay confirmed
`SITLOZJOZILS` as a draw-twelve loss for step 969 and a
twelve-placement survivor for the fit and step 996. The
exact audit locates the same draw-four decision diagnosed
in a separate probe. Its checked replacement preserves
all legal continuations through draw twelve.

Exact two-draw search found a continuation from each of the
459,781 boards reached by the fit after eleven placements.
Of the 1,379,343 visible turns at draw twelve, 263,540 had
a placement that could leave an unplayable next reveal.
Every turn had a placement that kept the next draw playable.
The frozen actor's Bend teacher independently accepted the
two-draw horizon for all 459,781 boards. Canonical search
found 104 of those boards have no policy for three more
draws, and the same Bend teacher rejected all 104.

The legal order `ISZJOLTIJSOZTL` led to a loss on draw
fourteen for the frozen fit, step 996 and steps 999 through
1001. The audit found a draw-eight move that preserves
all legal continuations through draw fourteen, and both
engines checked the six further draws from its successor.
The corresponding neighborhood contains 92 mixed turns
among 136 distinct labeled turns. In a 24-update fit from
step 1001, held-out pair ordering rose from 69.78% to 71.96%.
The rehearsal-only control reached 70.72%. All three actors
chose verified moves on 31 of 36 held-out turns and still
lost the original sequence on draw fourteen. A separate
search variant extended the guard to five remaining draws
on the second placement of each bag and six on the first.
With frozen step-1001 weights it selected the verified
draw-eight replacement and survived the original fourteen
draws. Canonical Rust replay checked all fourteen moves.
On 28 matched fresh probes per actor, the guarded variant
moved the first loss from draw 14 to 15 and the median from
37 to 39. Both engines replayed all 56 failures. On 16
fresh matched streams, the guard averaged 971.44 pieces
versus 786.88 for the baseline and hit the 2,048-piece cap
three versus two times. Mining time rose from 98.48 to
108.33 seconds. Reusing the original filtered placements
preserved every result on 267 visible turns and left median
CPU time essentially unchanged. Trying the first verified
alternative in geometry order preserves the required
horizon on the tested early-bag turns. On 92 mixed-risk
refill turns, median CPU time fell from 1.381 to 1.098 s
and two choices changed. On 208 reached early-bag turns,
choices were identical and CPU time was effectively
unchanged. Over 16 matched games with fixed step-1007
weights, the first-verified variant averaged 1,221.44
pieces against 1,196.25 with full reranking. The paired
95% interval was 0 to 75.56 pieces. Both variants lost
all 21 matched probes, with first loss at draw 18 and
median at draw 40. Every loss reproduced in canonical
replay. Matched training uses the same step-1007 starting
weights and a 3,072-piece cap. Both actors averaged
1,330.13 placements on their first 16 games and survived
five of eight mined failure streams after the update.
On the second batch, full reranking and the first-verified
variant averaged 1,647.50 and 1,600.06 placements. They
survived two and four of eight mined streams after the update.
An eight-draw guard on the refill phase shared by the
two draw-16 failures selected safer placements on both
known streams. On 40 reachable refill turns, the extracted
choices with an exact eight-draw continuation rose from
37 to 39. The deeper guard changed three choices and
increased median CPU time from 0.583 s to 4.424 s.
Seven draws could not distinguish the two choices in the
shared draw-16 failure. The eight-draw experiment also
discarded one available six-draw continuation when the
longer check could not find a replacement. A revised guard
preserves the original floor first. It kept the six-draw
continuation on all 40 tested turns and retained an
eight-draw continuation on 39, including the failure turn.
Canonical Rust replayed all 40 revised choices. One timing
pass used 4.534 s of CPU. The training stream keeps the
existing guard.

A separate guard extends the last two turns of residue-zero
bags to eight draws, retaining the previous choice if the
deeper search finds no safe move. On 32 reached late
first-bag turns it changed two placements, both from the
independently reproduced losing paths. Canonical replay
accepted all placements and found eight-draw continuations
for 31 choices versus 29 before the change. One timing pass
used 4.032 s of CPU versus 0.993 s. The exhaustive
comparison on frozen step-1015 weights reduced the number
of first-bag boundaries losing the next seven, eight and
nine draws from 14, 55 and 99 to 8, 34 and 81.

A board-shape screen checks the eight-draw horizon only
when the chosen afterboard is six rows tall or has at least
one hole. In the held-out subsets, it retained the checks
that would have caught all ten observed losses. On a
64-turn native timing panel drawn from the held-out first
bag, it preserved every selected move and retained both
known repairs. Median CPU fell from 7.253 to 3.311 s over
three paired runs. A separate uniform 64-turn sample from
all 4,179 late first-bag turns again preserved every choice.
Median CPU fell from 7.190 to 4.364 s. In the fresh adaptive
panel the screened and original guards both lost as early
as draw 22 and had median failure at draw 40.

The guarded actor covered every first-bag order and reached
1,479 boards. Exact search identified nine from which the
adversary could stop the second bag. Their 15 incoming
turns included three with a safe draw-seven replacement.
Working backward exposed three avoidable choices on draw
four. The repaired opening changes nine choices from the
frozen actor. Independent native Bend and canonical Rust
replayed all 7,526 first-bag decisions and agreed on all
1,477 boundary boards. Both rejected a policy with one
missing first reveal. Both engines checked a full further
bag from every reached boundary. Forty of those boards
failed the eight-draw query, which also checks the first
reveal of the third bag. Bend agreed on eight positive and
eight negative controls at that horizon. Tracing the forty
losses back through the opening found one required change
as early as draw four. A second repair changes 45 further
visible turns. Independent Bend and Rust replayed the new
7,526-decision first bag and agreed on 1,469 reached
boundaries. Both engines verified eight more draws from
every boundary, establishing survival through draw fifteen
from empty for this opening policy with exact continuation.

A fit using the nine checked repairs and their neighbors
labeled 3,026 choices. The lesson fit improved held-out
pair ordering from 76.95% to 81.44%. The rehearsal model
matched the parent at 76.95%. All three actors chose a safe
successor on 24 of the 26 held-out turns. On the nine
witness turns, none of the three guarded actors selected a
placement that retained the full checked horizon. The fit
remains experimental.

Bend enumerated 29,849 legal moves across all 2,076 last
turns of the repaired first bag. Canonical Rust replayed
each move. Screening 23,436 new afterboard classes against
the fixed residue-six target found 16 more one-bag returns.
Both engines replayed 106,201 choices from their 32
orientations. Keeping the first six moves of the opening
leaves a verified return placement at 251 of the last
turns. A fit from step 1007 trained on 129 such mixed
turns and ranked a verified choice first on 44 of 68
held-out turns, versus 41 for both controls and 51 for
geometry ordering. On the untouched half of a second
comparison, a blend took 54 exact checks for 36 turns,
compared with 55 for geometry alone. Geometry remains
the reference. Full enumeration of the earlier frozen
actor's draw-twelve choices is still running.

Training on 560 turns from six of the replayed residue-zero
returns labeled 6,132 distinct choices across those turns.
On 2,073 comparisons between guaranteed and failing afterboards,
the fit raised scalar ordering accuracy from 79.16% to 84.47%.
The common PUCT actor chose guaranteed afterboards on
137 of 176 held-out turns, versus 140 for the starting checkpoint
and the rehearsal control. The fit remains experimental.

The afterboard-guard training and its control both reached
step 953. The parent, control and guarded fit averaged
768.25, 663.29 and 747.17 placements across the same 24 fresh
games with a 1,024-placement cap. Both paired intervals
against the parent included zero. Across 21 fresh
adversarial probes per checkpoint, the earliest losses
were draws 22, 25 and 22, respectively. The control reached
the 128-placement probe cap once. Canonical replay confirmed
the other 62 losses. Step 951 remains the reference.

Exact draw-six labels supplied 11 mixed turns among 48
archived positions, with unresolved actions excluded from
the training labels. A 20-update ranking fit used seven
turns and held out four reflected board families, including
the diagnosed draw-six turn. Under a common actor, the
parent, anchor-only fit and ranking fit each preserved the
draw-20 guarantee on three of the four held-out turns.
They all repeated the original losing move on the diagnosed
turn. A separate audit compared the parent actor against a
draw-23 witness at 80 visible turns. The actor retained the
required finite guarantee at 76 turns and gave it up at four.
A second witness supplied 128 turns and three departures
for a separate evaluation. Training on the four departures
from the first witness repaired one of the three held-out
decisions from the second. Rust and Bend replayed 79,088
choices before checking two more draws from all 15,087
reached boards. The other two choices retained their
losing verdicts. With one evaluation actor across 24 fresh
games, the parent, anchor-only control and witness fit
averaged 825.75, 791.42 and 643.79 placements. The witness
fit's paired 95% interval against the parent was
[−383.92, 24.92] placements. On 21 fresh adversarial probes
per checkpoint, the earliest losses were draws 22, 22 and 20
and the medians were 37, 38.5 and 45, respectively. One
anchor-only probe reached the 128-placement cap. Canonical
replay verified the other 62 losses. Step 951 remains the
reference. A new fit used 1,800 rehearsal states from
32 current step-951 rollouts with 13,209 total placements.
Under the same actor it repeated all three known losing
choices on the small held-out witness panel.

Risk-stratified witness screening labeled 61 training
departures and 35 held-out departures from step 951. Five
training and six held-out departures lost their finite
guarantee. One training query reached its work limit.
The resulting ranking fit and its anchor-only control
both retained all six held-out failures.

Screening the reference's early moves against the archived
draw-seven handoff bank measured where it loses a route
to the checked draw-28 policy. One of seven reference
first moves could force entry into that bank. At draws
two through four, the counts were eight of 42, 32 of 180
and 78 of 574, respectively. Across the 49 visible turns
at draws one and two, the canonical solver classified
970 distinct legal successors. Rust and Bend replayed a
replacement for every possible first piece into the
draw-28 handoff bank. They also checked O and T starts
against the smaller bank that continues through draw 29.
These entry verdicts are scoped to the two archived banks.

A 24-update fit used 145 exact reveal labels and 16 ranking
pairs. On ten held-out second-draw turns, pairwise accuracy
rose from 0.621 to 0.761. The default actor still selected
four bank-preserving second moves and one of seven
bank-preserving first moves. With root sampling at the
first two reveals of a bag, the fitted checkpoint selected
two of seven bank-preserving first moves. The reference
kept one. Both selected eight of 42 bank-preserving second
moves on the frozen panel.

Full visible-turn enumeration verified both step 951 and
the original witness-ranking fit through draw ten from
empty. At draw ten it canonically checked 232,920 selected
moves for step 951 and 231,770 for the witness fit. A
separate canonical scan found a legal placement for every
reached draw-eleven turn, covering 675,260 and 672,020 turns,
respectively. The scan establishes legal placement
availability.

The complete actor replay then checked 675,260
draw-eleven turns for step 951 and 672,020 for the witness
fit, with every placement accepted. At the next draw a
canonical scan found nine unplayable turns out of 1,378,458
for step 951 and two out of 1,371,786 for the witness fit.
Bend replayed one complete losing prefix per checkpoint.
Both first failures are therefore at draw 12. The two
replayed paths share a draw-four L placement that loses
the eight-draw guarantee. Canonical search found five
replacements. Bend independently confirmed the failed
move and two of the safe alternatives. None of the five
could force entry to either archived draw-seven handoff
bank. The strongest alternative passed unrestricted
canonical search through draw 19 and failed the draw-20
query. A separate factored witness verified the draw-19
continuation. Both engines replayed 15,873 prefix choices
through draw 14, and Bend checked the remaining five
draws from all 3,023 reached boards.

Two guarded fourth-turn actors checked for eight further
draws and carried the required horizon across the first
bag boundary. They fixed the saved draw-12 failure and
independently preserved the eight-draw guarantee on all
720 reached fourth-turn choices. The baseline preserved
719. CPU time for the same panel was 1.39 seconds for the
baseline, 3.85 seconds with the geometry gate and 49.09
seconds with the full check. An independently replayed
hybrid policy from the learned first four moves checked
8,144 further choices and verified all 2,205 reached
draw-seven boards for five more placements. This
establishes draw 12 from empty for the hybrid.

The next check found two losses of the nine-draw
guarantee. Both arose at the same visible board and bag,
after an L or J reveal. Giving those high, holed turns
the longer check retained nine-draw coverage for all
720 fourth-turn choices. The equivalent hybrid repeated
8,136 prefix choices and covered all 2,186 draw-seven
boards for six more draws, establishing draw 13. Two
of its 574 distinct fourth-turn states failed the
draw-14 suffix test.

At six rows and two holes, exact checks found two fourth-turn
replacements that preserved ten further draws. Rust and Bend
replayed 8,134 continuation choices and independently checked
all 2,162 reached draw-seven boards for eight further draws.
This verifies the amended hybrid opening through draw 15 from
empty. At draw 16 the solver found three losing successors
among the 574 fourth-turn states. Both engines confirmed an
alternative at each of those visible turns. The corrected hybrid
now guarantees 16 draws. The check reused 12,251,642 prefix
placements, replayed 38,400 new placements in both engines, and
independently verified the final two draws from all 1,235,420
draw-fourteen boards in Bend. The draw-17 screen found two
losing successors and 572 candidate continuations. Both engines
confirmed a replacement at each of the two turns. Rust and Bend
replayed 8,122 choices from all 574 fourth-turn states to a
draw-seven cut. A separate memoized verifier accepted the
ten-draw suffix on all 2,084 reached boards, establishing
the hybrid's draw-17 guarantee. The original direct Bend
checker independently accepted the same 2,084 boards. A geometry gate also preserved
ten further draws on all 720 fourth turns in the same opening
panel. Narrowing the gate kept that coverage and reduced measured
panel CPU time from 37.63 to 24.60 seconds in single runs.

A matched training continuation with the eight-draw geometry
gate reached step 954 in both arms. Across 24 training games,
the guarded and control arms averaged 855.92 and 821.79
placements, with last-update losses of 0.45777 and 0.46312.
On 24 fresh matched games at a 1,024-placement cap, the
step-951 parent, ordinary continuation and guarded continuation
averaged 749.08, 815.46 and 690.38 placements under the same
actor. Both paired 95% intervals included zero. On 21 fresh
adaptive probes per checkpoint, the earliest failure moved
from draw 17 to draw 21 in both continuations. Canonical
replay checked all 62 failures. Step 951 remains the reference.

A 24-update fit on exact survival labels for horizons eight
through eleven improved held-out value ranking accuracy from
66.35% to 71.88% across 2,386 pairs. The fit ranked an
eleven-draw-safe move first on 44 of 52 held-out turns, up
from 41. The fixed-budget actor kept 50 safe choices in both
runs. On 24 fresh matched games at the 1,024-placement cap,
the ordinal fit averaged 797.83 pieces, compared with 784.50
for rehearsal alone and 808.83 for step 951. The ordinal fit's
paired 95% interval against step 951 was [−208.79, 181.83].
Both fits then completed four matched counterexample updates
to step 979, with 32 training games and 16 scheduled probes
per fit. The ordinal and rehearsal-only arms averaged 738.72
and 728.16 training placements. On 32 matched fresh games they
averaged 799.53 and 691.25, compared with 725.34 for step 951.
The ordinal arm's paired 95% interval against step 951 was
[−99.25, 246.56]. All 21 adaptive probes per checkpoint found
canonically replayed failures. The earliest failures for step 951,
rehearsal and ordinal were draws 22, 15 and 22, respectively.
Their medians were 43, 40 and 33. Step 951 remains the reference.

A model-guided first-bag policy keeps 1,729 of 2,922 exact move
codes proposed by step 951. The two engines replayed all choices
into 76 reached boards in the checked draw-28 handoff set.
Canonical search identified a forcing reveal or a missed
bag-boundary target for each of the 1,189 model proposals that
produce a different successor. The
handoff fit used 384 mixed training turns and held out reflected
board families and their successor shapes. Across 128 held-out
correction turns, pairwise value accuracy rose from 25.78% to
35.94%. With the same actor, the fit preserved handoff entry on
one of the 128 turns, compared with zero for both the reference
and rehearsal-only control. Rust and Bend independently
replayed the fitted move's continuation into the verified
handoff set. On a separate 128-turn retention panel, step 951
kept every handoff. The fit and rehearsal control each kept
127. The handoff fit remains experimental.

Labeling all legal actions at 445 turns yielded 6,146 move
labels. The next fit used a reflected-family holdout of 161
turns and improved scalar ranking accuracy from 77.33% to
82.22% on 2,677 pairs. Its top-ranked value choice retained
entry on 66 of those turns, compared with 60 for step 951.
The common PUCT actor retained entry on 75 versus 74.
Step 951 remains the reference. On 16 fresh matched games
with an 8,192-placement cap, step 951 averaged 1,157.13,
step 979 averaged 895.81, and the all-actions handoff fit
averaged 1,486.63. None reached the cap. The fit's gain over
step 951 was 329.50 placements, with a paired 95% interval
of [−327.19, 911.56]. Its longest game reached 3,333 placements.
The retry reused 16 games from waves that finished before the
original wall limit. Canonical Rust replay confirmed all 35 fresh
adaptive failures per arm. For both step 951 and step 979, the earliest
failure was draw 17 and the median was draw 39. For the all-actions fit,
the corresponding draws were 15 and 37. Rust and Bend checked a
replacement for the fit's draw-ten L placement that preserves the next
five draws against every legal continuation from that turn.

A matched curriculum compares height caps 4, 5, 6, 6 against
four updates at height six. Both arms start at the same
step-979 ordinal checkpoint, use a two-hole cap, and schedule
the same eight game seeds and four probes per update.
The curriculum's first three updates averaged 49.50, 250.25
and 782.25 training placements at their respective caps.
Both arms completed step 983. The last six-row update averaged
691.25 for the curriculum and 899.63 for the fixed-height arm.
On 24 fresh matched games at six rows and two holes, the
parent averaged 1,268.79 placements, the curriculum 1,178.58
and the fixed-height arm 953.67. The curriculum's paired
advantage over the fixed-height arm was 224.92 placements,
with a 95% interval of [−197.63, 646.25]. The parent remains
the reference for this trial.

A separate scratch build changed just the quality reward's
headroom denominator from 20 rows to six. Executable checks
accepted the expected reward values for empty, three-row and
six-row boards. Two matched updates reached step 981 in both arms.
With the common evaluator on 16 fresh games, the six-row fit
averaged 955.50 placements and the original fit averaged 941.56,
versus 900.19 for the parent. Both paired intervals against the
parent included zero. With the same parent weights and seeds,
changing the reward in the actor reduced the mean from 752.00
to 666.06 placements. The original reward remains in use.

A later fit labeled 7,218 afterboards across 713 turns for
three, five and seven further draws. The data include ordinary
and adaptively challenged games. The original Rust and Bend
checkers agreed on 128 sampled all-reveal decisions. Bend also
agreed on 72 individual reveal obligations. After 24 fitting
updates, the scalar alone chose a seven-draw continuation on
130 of 181 reflected-family holdout turns, versus 129 before
training. With the common PUCT actor that coverage moved from
151 to 150. The fitted checkpoint remains experimental.

The next paired self-play trial compared ordinary quality targets
with exact short-horizon worst-case targets. Both arms started
from step 951 and reached step 953 under the six-row, two-hole caps.
They played the same 32 seeds, 16 per update, with a 384-placement
cap. Training means were 350.78 for the ordinary arm and 336.78
for worst-case targets. On 16 fresh seeds with a 1,024-placement
cap and the common evaluator, the parent averaged 824.00, the
ordinary fit 725.31 and the worst-case fit 751.44. Both paired
intervals against the parent included zero. Step 951 remains
the reference for this trial. Both step-953 checkpoints completed
the same three-update adversarial schedule at six rows and two
holes. Each replayed four of its twelve mined counterexamples
successfully after the updates. In 21 fresh adaptive probes per
checkpoint, the earliest failures were draws 15, 15 and 18 for
step 951, the ordinary warm start and the worst-case warm start.
The medians were 38, 47 and 52. Canonical replay confirmed all
63 failures. On 16 fresh random games capped at 1,024 placements,
the corresponding means were 487.25, 701.69 and 636.81. Both
paired intervals against step 951 included zero. A fixed replay
of the seven shortest failures mined for each checkpoint found
that the worst-case warm start survived two step-951 traces and
two ordinary warm-start traces.

The I-first handoff labels cover all 536 checked first-bag
decisions and 8,995 legal afterboard choices across those turns. The new fit raised pairwise ranking accuracy from
83.72% to 86.44% on 3,157 held-out comparisons. On the 170
reflected-family holdout turns, the scalar chose 92 moves into
the checked handoff family versus 81 from step 951. With the
common PUCT actor the corresponding counts were 126 and 124.
The new fit remains experimental. The worst-case warm-start
checkpoint reached step 961 after five updates and 40 self-play
games capped at 1,024 placements, with four probes per update. All 20 training
probes found failures, of which five passed replay after their
updates. On a fresh 28-probe panel, the earliest losses for steps
951, 956, 958 and 961 were draws 15, 15, 15 and 17. The medians
were 30.5, 39.5, 30 and 43. Canonical replay confirmed all 112
failures. On 16 fresh matched random games at a 4,096-placement cap, steps
951, 956, 958 and 961 averaged 963.88, 1,400.88, 1,517.94
and 1,327.56 placements. Steps 958 and 961 reached the cap in
three and two games, respectively. Every paired interval against
step 951 included zero. Three more updates from step 961 each
used 16 new self-play games, four adaptive probes and a separate
checkpoint, with a 1,536-placement cap. Steps 962 through 964
averaged 760.19, 1,105.75 and 919.06 placements on their own
training batches. All 12 probes found failures. Three passed
post-update replay at step 963. On 28 fresh adversarial probes
per checkpoint, the earliest losses for steps 961, 963 and 964
were draws 16, 19 and 17, and the medians were 34, 32.5 and 32.5.
Canonical replay confirmed all 83 losses. Replaying the 72
distinct offending seed and sequence pairs under all three
checkpoints gave 23, 17 and 24 survivors, respectively. All
three selected checked successors on 753 of the same 845
late-third-bag turns. On 16 matched fresh games capped at
4,096 placements, those checkpoints averaged 1,285.94,
1,332.06 and 1,007.25 placements. Both paired intervals against
step 961 included zero.

A separate eight-probe continuation from step 963 averaged
1,067.13, 907.63 and 1,177.38 placements across three fresh
16-game training batches. All 24 probes found failures.
Five, four and four sequences passed post-update replay.
On the same 72 archived seed and sequence pairs, the three
new checkpoints survived 23, 34 and 36, versus 17 for their
parent. The step-966 checkpoint gained 21 and lost two of
the paired outcomes relative to the parent. The archive
combines sequences mined against older actors. On another
28 adaptive probes per checkpoint, the earliest losses for
step 961, step 963 and the eight-probe step 966 were draws
14, 14 and 16, with medians of 40, 42.5 and 38. Every probe
found a failure, with all 84 confirmed by canonical replay.
On the 16 matched 4,096-placement games used for steps 961,
963 and 964, step 966 averaged 1,626.44 placements. The paired
mean difference from step 963 was 294.38 placements, with a
95% interval from −235.81 to 805.38. Continuing from step 966,
steps 967 through 969 averaged 996.88, 1,039.00 and 1,219.19
placements on their own 16-game training batches, with
two, one and one successful post-update replays of the eight
failures mined per update. The checkpoints survived 38, 41
and 44 of the fixed 72-stream replay panel, versus 36 for
step 966. That panel selected step 969 for the next training
run, with fresh training seeds and a 2,048-placement cap.
Steps 970 through 972 averaged 1,014.94, 971.94 and 942.38
placements on their respective 16-game training batches.
One, two and three of the eight failures mined per update
passed post-update replay.
The current-source `make value-check` passed, including
configurable caps, gradient accumulation and checkpoint resume.

A step-961 fit labeled 7,191 legal actions on 560 reachable turns
from the checked S-then-Z prefix. The labels measure entry to
that policy's draw-14 handoffs. On 3,579 held-out comparisons,
scalar ranking accuracy rose from 79.85% to 82.17%. The scalar
selected a checked successor on 130 of 188 held-out turns,
compared with 122 for step 961. The common PUCT actor selected a
checked successor on 163 turns with either model. A separate
evaluation used 845 late-third-bag turns from the verified T-first,
I-first and S-then-O policies. It excluded shared board-reflection
families with the fit data. The common actor selected a checked
handoff on 753 turns with step 951, 751 with step 956, 753 with
step 961 and 750 with the supervised S-then-Z fit. The new fit
remains experimental.

The memoized verifier implements the same universal-draw,
existential-placement recurrence with complete board, bag and
horizon cache keys. It matched the original Bend executable
on 37,592 transitions and 252 survival queries, including 27
losses. A separate local geometry check matched 194,080 valid
moves across all capped skyline tuples in each shape window.
The 252-query panel took 7.82 seconds in the new verifier and
85.70 seconds in a three-worker run of the original checker
under shared load. The completed T-first memoized audit also
provides shared suffix checks for the O-first route. A cache
variant stores the longest checked win and shortest checked
loss for each board and bag. It reproduced all benchmark
verdicts. On the mixed-depth workload it reduced median
expansions from 46.30 million to 34.20 million and median wall
time from 48.59 to 47.26 seconds. On the ten-draw workload
median wall time rose from 75.77 to 82.79 seconds. The
fixed-depth checker remains the default.

A separate exact countdown filtered the available placements
at each turn by the remaining finite guarantee, then ranked the
survivors with the unchanged scalar model. Canonical replay
checked all 42 placements across three legal suffixes from the
same draw-five turn, including the original losing sequence.
The identical visible turns received identical placements.
The suffixes covered both possible next reveals. Bend
independently verified the selected successor for thirteen
further draws and both following successors for twelve.
This establishes a finite continuation from the specified turn.

A separate label fit used all 716 turns at draw four to build a comparison
panel. The canonical solver labeled 11,313 moves, with 631 visible
turns admitting both safe and unsafe moves for nine further draws.
The fit used 192 contrast pairs and excluded reflected held-out board
families and their afterboards from training. Bend independently
confirmed 16 positive and negative pairs. On 215 mixed held-out turns,
the value ranking put a safe move first in 207 cases, compared with
199 for the parent. The fixed-budget actor chose safe moves in 213
cases with either checkpoint. On sixteen fresh matched 1,024-piece
games the parent averaged 709.50 and the fit averaged 642.69. The
95% paired interval was −289.00 to 163.56 pieces. In fourteen fresh
stratified probes, the earliest failure moved from draw 22 to draw
15 and the median from 32.0 to 43.5. The parent remains the
reference.

A separate height-gated check retained all nine saved openings.
On the same 468 turns, the matched CPU medians were 9.20 seconds
for carry, 13.03 for the full draw-four check, and 11.95 for the
height-gated check. Adding a five-draw check on ceiling-height
boards with four pieces remaining made the expected draw-ten
replacement in `JLTIZOSILOJZTSZ`. It passed that replay and the
other nine saved sequences. Across another fourteen fresh first-bag
orders, the earliest failure moved from draw fifteen with carry to
draw eighteen with the five-draw addition. The medians were 43.0
and 46.5 respectively. All 28 traces ended in losses and passed
canonical replay. These remain experimental actors.

The carry and draw-four training arms each took two fresh updates
from step 923 to step 925. Each update used eight games and four
counterexample probes at a 1,024-piece cap. Training means were
586.00 and 584.69 placements respectively. A common draw-four
actor averaged 729.00 placements for step 923, 688.25 for carry
training, and 555.13 for draw-four training across sixteen
fresh matched seeds. Both paired intervals included zero. The
parent passed nine saved replays and each update passed eight.
Step 923 remains the reference for this comparison.

Four later matched updates reached step 927 with both carry and the
ceiling-height guard. Training-game means were 699.00 and 788.13.
With the ceiling-height guard held fixed on sixteen fresh seeds,
step 923 averaged 751.13, carry training averaged 746.19, and
ceiling-height training averaged 769.50. Its paired interval was
−135.50 to 177.13 pieces, and it passed eight saved replays where
the parent passed nine. Step 923 remains the reference pending
stronger generalization evidence.

The carry guard averaged 809.44 placements versus 604.31
for the original guard in sixteen matched 1,024-piece
games. The 95% paired interval was −72.06 to 458.69 pieces.
Across eight fresh probes, the earliest failures were
draws 36 and 40, respectively. On 468 matched turns the
carry guard used a median 8.37 CPU seconds versus 2.77
for the original. Trying the stronger check first preserved
every tested output and made no material timing difference.

Two matched updates with the carry guard reached step
925. Its training games averaged 782.13 placements
versus 543.50 for the original actor. Both resulting checkpoints
survived the same seven saved sequences under the carry guard.
With that guard held fixed on sixteen fresh games, the carry-trained
checkpoint averaged 528.63 placements versus 551.25 for step
923. The earliest losses in eight adaptive probes were draws
86 and 64. The training improvement remains experimental.

The frozen probe now has an experimental variant that
uses the training miner's distinct first-bag ranks.
Fourteen openings span all seven first pieces per checkpoint.
All 42 losing traces were distinct within their respective
arms and passed canonical replay. Under the common carry
guard, earliest and median failures were 21 and 36.5 for
step 923, 22 and 40 for standard training at step 925, and
22 and 43 for carry training at step 925. The broader
opening panel found much shorter failures than the
unstratified probes.

A separate fit trained on the two new draw-twelve mistakes.
The stronger fit survived one of those sequences and two
held-out sequences. It topped out at draw sixteen of the
held-out eighty-four-piece sequence. The other twelve-piece
sequence still stopped both fits.

An exact one-bag return curriculum replayed 30 alternative moves
independently in both engines. An initial fit recovered none of
the seven corrections held out by board. A broader fit used
420 labeled turns across the five bag phases. On 105 separate
held-out turns, its strongest variant's policy found 77 moves
with a verified return to the supplied family, versus 75 for
step 919 and the anchor-only control. Value-only selection
improved from 49 to 55. These tests measure return into the
supplied family within one bag.

A separate test used 336 turns on 48 three-row boards outside
that training corpus. The test used targets from the larger
height-three families and covered the first two bag phases.
Step 919 found 273 exact one-bag returns. Each step-931
checkpoint found 272. The strongest return fit found 274,
correcting five of step 919's choices and losing four returns
that step 919 preserved. All chosen successors received a
definite canonical verdict. Step 919 remains the reference
for this target.

A third fit trained against the smaller phase-zero target
using 78 avoidable failures on sampled phase-four starts.
The fit used 663 exact turn labels and 1,600 anchor examples.
On 126 turns across 18 held-out boards, both versions found
98 guaranteed returns, compared with 97 for step 919 and the
anchor-only control. Each fit lost three net returns on the
294 training turns.
Grading the choices against three nested return targets yielded
102 corrections and 911 scalar labels. The graded fit and the
binary fit each found 35 moves that returned to the tightest
target on the same 126 held-out turns. Step 919 and the
anchor-only control found 34.

The independent final-reveal checker replayed the same 65,536
terminal boards in three paired timing rounds. Increasing its
input batch from 512 to 16,384 boards reduced median wall time
from 2.21 to 0.55 seconds and median child CPU time from 1.18
to 0.41 seconds. All runs produced identical verdict bytes.

A one-bag closure check tested 240 learned candidate mirror classes
in each of the five exhausted-bag cell-residue phases. Every exact
predecessor query failed against the next phase's sampled target
family. This rules out closure within those five sampled families.
An expanded audit included 9,311 mirror classes from observed games
and checked opening cuts. Its first exact predecessor pass retained
one class in each of two phases and zero in the other three. The
expanded candidate universe also contains no nonempty closed family.
A further audit included every hole-free settled board of height
at most two in the five exhausted-bag residue classes. Joining
them to the previously expanded families gave 21,749 mirror classes.
The first exact pass retained 45, 99, 188, 192 and 133 classes. The
second pass eliminated all five restricted families. Every
predecessor query returned a definite verdict.
The 657 first-pass survivors were also tested for a two-bag
return with unrestricted in-bounds midpoint boards. Every
query reached its work limit, leaving that test unresolved.
A complete census through two rows and one hole enlarged the
mixed family to 70,878 mirror classes. Its second one-bag
predecessor pass left zero, eight, one, two and zero classes in
phase order. Every tested predecessor returned a definite
verdict. Because the phases cycle, a nonempty closed family
cannot exist within this census and the supplied higher boards.
A follow-up census includes both allowed holes in the two-row
family and adds taller boards seen in the latest capped games.
Its starting family contains 146,242 mirror classes across
the five phases. The first pass retained 168, 540, 912, 800
and 487 classes. The second pass retained zero, sixteen, four,
two and zero, with a definite verdict for every tested root.
Any one-bag closed family entered from empty must therefore
include a board of height at least three at a bag boundary.

The next one-bag closure audit starts from 376,892 mirror classes,
including every settled, hole-free board through height three.
The initial families contain 82,025, 77,044, 70,037, 70,368 and
77,418 classes in phase order. This census also includes all
boards of height at most two under the two-hole cap and observed
taller boards.
The first complete pass returned definite verdicts for all
376,892 classes. It retained 9,923, 12,336, 13,047, 10,680 and
8,431 classes in phase order.

A separate simultaneous sweep reduced the same five families
to 2,554, 3,674, 2,988, 2,053 and 1,550 classes after two
passes, then to 179, 123, 105, 103 and 56 after three. The
fourth pass ruled out all 566 remaining classes. Every tested
root had a definite result in each pass.

The first phase's initial predecessor pass retained 9,923 of
82,025 classes, all with definite verdicts. A reverse-order
sweep immediately propagated that smaller target into its
preceding phase. This elimination order preserves every
possible closed subset of the original families because each
replacement uses an exact predecessor test against a superset
of any such subset. Budget-limited roots stay in the pool.
Using the 12,336 surviving classes from the next phase as a
target reduced phase zero again to 2,554 classes, including
the empty board. All 9,923 second-pass verdicts were definite.
This is a two-bag bound within the supplied families.
The next reverse pass reused the first scan's exact losses.
Restricting the phase-four target to the surviving phase-zero
classes reduced phase four from 1,550 to 56 classes. All
10,680 possible phase-three predecessors failed into those
56 classes. These definite reductions rule out a nonempty
closed family within the original 376,892-class census.
An infinite policy under this envelope must sometimes end a
bag with a hole at height three or a board at least four rows
high.

The new O-opening certificate contributed 1,686,616
draw-28 mirror classes outside that original census. A
stratified sample tested 2,112 classes across eleven
height and hole combinations. One three-row, one-hole
board returned within a bag to the 2,554 retained phase-zero
classes and passed independent replay. An additional 1,536
phase-three classes lacked a one-bag return into that single
new phase-four board.

The full witnessed panel of 40,808 three-row, one-hole
boards outside the census contained ten phase-four
predecessors of the retained phase-zero family. Both
engines replayed all ten, reaching 98 distinct phase-zero
mirror classes. Adding all ten to the 56-class phase-four
target left the same two phase-three orientations in the
complete canonical first-bag inverse. For the one-board
expansion, Bend independently agreed on all six layers
after an initial I and ruled out the other 88 of 90
possible first-I parents. A fit trained on
seven of the new predecessors. On the 21 legal first
reveals of the three held-out boards, the fitted policy
found nine verified returns, versus ten for step 923 and
its anchor-only control.

An independent set of paired trajectories supplied
additional boards at all five bag phases. The coupled
screen combined these with the earlier second-pass
survivors and the ten replayed phase-four returns. The
reverse sweep retained 114 classes at occupancy residue
two, then two at residue four, then none at residue six.
The preceding stage had 3,599 candidates at residue six.
The combined bank therefore has no closed subset. A
complete inverse also found that no board can force a bag
into those two residue-four classes. Rust and Bend agreed
through the required four-piece suffix, whose final
inverse layer is empty.

An independent count matched the complete native census of 235,415
height-three residue-two mirror classes with a single floor hole.
Excluding ten already known winners, the exact return search found
167 new predecessors of the same 3,162-class residue-zero bank.
Rust and Bend replayed twelve of the new routes. The 281-class
expanded residue-two bank retained the same two residue-four
classes among the 2,702 tested candidates. All 3,599 tested
residue-six roots still failed. The target bytes for that last
query match the independently checked empty global inverse into
the same two residue-four classes.

The complete Rust inverse into the enlarged 281-class residue-two
target produced exactly the same three global residue-four
predecessors as the former 114-class target. The new return
outside the sampled family was independently replayed. The
existing complete Rust and Bend inverse into these same three
classes remains empty at the required four-piece suffix.

The complete height-three residue-two slice with one middle-row
hole has 104,945 mirror classes. The slice with two holes below
the top cell of a single column has 131,070. Exact search found
zero returns from either slice to the fixed 3,162-class
residue-zero bank. A fresh trajectory comparison between step 923
and step 943 added 133 taller residue-two classes and 221
residue-four classes. Every new class failed its corresponding
return query. All 1,136,500 classes with two holes in different
columns also failed. The complete census through three rows
covered 1,683,940 residue-two mirror classes. The remaining
two-row and clean height-three slices each yielded one new
return, independently replayed in Bend. Adding those two
to the earlier 281 classes produced a 283-class return bank
into the same fixed residue-zero target. The complete inverse
of the 283-class bank produces the same three residue-four
predecessor classes, with the same packed target digest for
the independently checked empty four-piece inverse. A complete
native census and independent count covered 395,570 clean
height-four classes at residue two. All 395,567 new queries
resolved, with 143 additional return classes. All 143 have 22
occupied cells. Bend independently replayed twelve of the new
returns. The complete inverse into the resulting 426-class
bank gives the same three predecessor classes. A matched test
of 1,536 one-hole neighbors of returns from the first six blocks
and 1,536 neighbors of losing boards found zero returns in
either arm into the fixed residue-zero bank.

Checking clean height-five neighbors of the height-four
returns found two further returns in 1,551 classes. None of
1,551 geometry-matched controls returned. Bend independently
replayed both positives. Another 2,218 nearby clean height-five
and height-six classes all failed. The full inverse into the
428-class bank again produced the same three classes.
The incremental inverse exactly reproduced membership on all
eight layers of both the 283-to-426 and 426-to-428 expansions.
The latter completed in 1.23 seconds using the archived layers.
The complete recomputation spent about 318 seconds in its
reverse layers. These measurements describe this fixed bank
and two additions. See the [incremental calculation](REFERENCE.md#reusing-an-inverse-after-target-additions).

A separate destination contains 10,427 residue-zero mirror
classes with independently replayed onward routes. Screening
the 311 remaining narrow-bank roots and 2,304 additional clean
height-four boards gave 285 new residue-two returns to this
destination. Both engines replayed all 285 and checked 79
more from 2,850 matched neighbors. Widening the residue-two
bank from 1,619 to 1,991 classes raised the valid after-I
continuations from 880 to 895 and the full residue-four
returns from 183 to 184. The widened residue-four bank
retained 88 necessary residue-six parents. Bend independently
matched all six inverse layers and the complete necessary
domain. Both engines ruled out a full-bag return from every
one of the 88 parents for this fixed destination.

A return-specific value fit trained on 4,550 exact reveal
labels. On 78 geometry-held-out boards, the board-minimum
AUC fell from 0.586 to 0.565. In a separate nomination test
with 768 boards per arm, the parent found five returns, the
fit found four and uniform selection found two. Both engines
replayed the eight distinct returns in their union.

Training the scalar value on exact per-piece obligations for
those one-bag returns used 1,442 labeled turns and 719 matched
ranking pairs. Held-out well positions supplied 128 boards and
896 turns. Per-piece discrimination rose from 0.432 to 0.508 AUC.
The top half still contained 28 winning boards, unchanged from
step 923. This fit has not improved candidate selection at the
measured cutoff.

The complete inverse of the 114-class residue-two
target found three residue-four predecessor classes.
Both engines replayed the additional class into the
target and verified another full bag from all its reached
classes. Rechecking the 3,599 residue-six roots against
the three-class target still found no predecessor in the
assembled bank. Rust and Bend agreed on the complete
four-piece suffix inverse into those three residue-four
classes. Its final layer is empty.

The same trajectory catalogue gave 398 canonical
one-bag returns to height at most two across its five
phases. Both engines replayed five independently queried
roots per phase. The canonical search from the empty
initial board ruled out a height-two ending after one bag
and after two bags, allowing any in-bounds intermediate
boundary in the two-bag query. The three-bag query reached
90 million expansions and remains unresolved. Factored three-,
four-, and five-bag searches found no guaranteed height-two return via
the assembled intermediate banks. Their exact backward passes stopped
with no predecessor among 4,267 residue-eight classes for the first
two deadlines and 3,599 residue-six classes for the five-bag deadline.
The excluded families require the policy to visit the tested banks at
the intervening bag boundaries. For the fixed third-bag return
bank of 138 classes, a five-piece suffix led to 374 oriented
predecessors. Forcing the complementary I and J to be drawn first
in either order reduced the unrestricted middle-bag question to
28,610 mirror classes. The canonical solver rejected every class
for entry into that bank. The independent Bend inverse matched
the complete five-piece suffix and two-piece forced-prefix layers.
Requiring a single I placement to handle all four tested second
reveals reduced the cut to eight after-I boards and 62 oriented
starting boards. All eight after-I boards also pass S and Z.
Every one of the 62 candidate roots loses against any non-I first
reveal in the canonical solver. This exclusion concerns the fixed
138-class target bank.

Both kernels replayed two-bag escapes to height two from five
height-three boards. Four residue-six starts reached 2,107 distinct
height-two-or-lower classes, via eight intermediate classes. One
residue-four start reached 345 classes via one intermediate class.
The exact inverse into the four residue-six starts was empty on
the five-piece suffix left after L and J are drawn first, with
agreement across all five Rust and Bend layers. This rules out
a guaranteed one-bag entry into that fixed set from any predecessor.
Direct two-bag height-two return queries from fifteen low starts
reached the work limit and remain unresolved.

One-cell vertical perturbations produced one-hole neighbours
at heights three and four. None of 320 sampled neighbours
returned within one bag to the reduced phase-zero family.
An unrestricted control accepted 47 of 48 of those boards
for one bag with any in-bounds ending. The two engines
replayed complete unrestricted policies from 16 such starts
and found 20,772 distinct terminal mirror classes. Of 320
novel classes tested against the reduced phase-one target,
two acquired independently verified one-bag continuations.
Adding them to the phase-zero target left all 16 source boards
without a guaranteed one-bag return to the enlarged set.

A constructive composition checked 4,568 phase-three classes
against 873 phase-four classes that could return to the reduced
phase-zero family. Five retained two consecutive bag returns.
The next test found no predecessor among 4,800 sampled
phase-two classes. A separate stratified screen added 68
confirmed phase-four predecessors from 3,200 classes that
the ordered sweep had yet to test. A wider composition using
these additions retained 21 phase-three classes. All seven
first reveals lacked a continuation to those 21 targets on
128 sampled phase-two boards. The full wider test found
no predecessor among 8,000 phase-two samples. Every verdict
in these two tests was definite.
An additional search independently replayed sixteen phase-two
policies, obtaining 5,636 phase-three ending classes. None of
960 novel endings tested could guarantee entry to the supplied
phase-four family. The result applies to these tested targets.

A direct two-bag query allows every in-bounds intermediate
phase-three board and targets 1,550 confirmed phase-four
classes. It reuses exact one-bag verdicts tied to the same
target bytes. Three of twelve phase-two roots were exact
losses. The other nine reached 36 million expansions apiece.
An exact two-draw inverse for that target produced 3,529,357
states and a 31,764,213-byte lookup table. The two inverse
layers took 82.69 seconds before packing. On three previously
settled roots the table reduced expansions from 22.40–34.75
million to 1.69–2.84 million, with identical results. All
nine previously unresolved roots then returned exact losses
within the same expansion limit.

An exact inverse extends the sampled exclusion of the
21-class phase-three target to every board in the six-row,
two-hole envelope. The canonical and Bend inverse layers
for the six pieces remaining after an initial I matched at
2,140, 14,570, 24,736, 9,528, 462 and zero states. Since an
initial I is a legal reveal from any full bag, no board can
force a one-bag return to that destination.

The full canonical inverse of the 56-class phase-four
destination found two orientations of a single three-row,
one-hole board outside the original census. Bend and Rust
replayed one-bag policies from both orientations. An
independent inverse of that two-board target is empty when
S and Z are the last two reveals. Bend independently inverted
the six draws after I and found 90 possible first-I parents.
It verified a losing first reveal on the 88 excluded parents.
Together with the two positive replays, this certifies that the
56-class target has no two-bag predecessor anywhere in the
six-row, two-hole envelope, even with unrestricted intermediate
boards.
The unrestricted two-bag query into the 2,554-class phase-zero
target independently replayed 5,721 decisions from the new
phase-three control. All 21 previously nominated phase-three
roots were exact losses into that target.

Two wider geometry panels sampled 256 previously unlisted
mirror classes per phase and per geometry. Into the
first-pass targets, one of 1,280 three-row one-hole boards
and three of 1,280 hole-free four-row boards had an exact
one-bag return. Both engines replayed each of the four
positive policies.

A draw-17 value fit used 4,004 exact labels and 662 preferences.
The selected checkpoint ranked 101 of 134 eligible held-out moves
first, against 99 for the reference. On the sampled tied graph
frontier, it ranked 70 of 85 safe moves first against 71. As an
exact-search move guide it used 8,927 expansions on the same 24
roots where the reference used 8,658 and native ordering used 8,766.
All three gave identical verdicts. The reference remains in use.

A six-draw nomination fit used 15,211 exact reveal labels and 203
afterboard preferences. On a fresh matched nomination panel it
found 104 safe handoffs in 112 nominations versus 103 for the
reference and 99 for the geometry-matched control. The reference
remains in use.

A reveal-order fit learned from 353 exact search-cost comparisons.
On 160 additional boards, all orders gave the same exact verdicts.
The fit expanded 122,128 states with a warm cache and 122,444 with
a cold cache. The reference expanded 122,004 and 122,325. The
reference ordering stays in use.

Six-draw placement labels from draw-21 handoffs trained a guide for
draw 22 only. The fit chose 266 of 284 viable held-out placements,
compared with 263 for the reference. In 96 matched fresh games using
the same whole-game checkpoint, the fit changed seven draw-22 choices
and averaged 758.76 pieces versus 739.92. The paired interval was
−85.26 to 118.03 pieces. Both engines also verified a full additional
bag from 170 actual draw-21 boards, with 985,929 policy decisions and
203,777 distinct terminal boards. The longer guarantee applies to
those reached boards.

The enlarged induced graph has 14,382,326 complete states and no
closed subset. Exact search ruled out play through draw 33 from
the reached draw-16 board `(17567744, 324035)` with bag `103`.
The canonical run without row-budget and reflection pruning gave the
same verdict. The archived predecessor had 22 distinct options after
the observed T reveal. An alternative placement reaches
`(8640, 324035)` with the same remaining bag. Both engines replayed
43,639 decisions through draw 28 and checked five further draws from
all 7,703 endpoints. This gives the repaired branch a guarantee
through draw 33.

Both engines also checked the reached draw-15 predecessor
`(0, 324035)` with bag `119` through draw 33. The policy gives a
response to all six legal reveals. The engines agreed on all 492,923
decisions in the thirteen-draw prefix and its 71,577 distinct
terminal boards. Bend and four canonical Rust batches independently
checked every five-draw suffix obligation.

A longer exact query from the repaired draw-16 board
`(8640, 324035)` with bag `103` ruled out survival through
draws 34 and 35. The direct draw-34 query from the reached draw-15 board
reached its wall limit. An induced graph with the newer checked
policies contains 15,267,189 states and has no closed subset.
Its first forced graph exit from empty is still at draw 17.
The exposed board `(17043520, 17064391)` with bag `93` cannot
guarantee survival through draw 31. Canonical search confirmed
that loss without the row-budget and reflection pruning.

Both engines verified the alternate T placement to `(0, 393155)`
through draw 34. They agreed on 96,357 prefix decisions and checked
six further draws at all 12,663 boundaries. Exact search also
constructed a continuation for each of the other five reveals at
the draw-15 predecessor. Both engines verified the composed
policy's 429,205 decisions and all 60,734 boundary boards
through draw 34. The six-draw check reused the 12,663 verified
T boards and completed all 48,071 fresh obligations. The
guarantee applies to this reached board and its remaining bag.


Both engines verified all six legal next reveals through draw 35
from that reached draw-15 board. The composed visible-turn policy has
423,522 decisions through draw 28 and reaches 59,804 boundary boards.
The independent seven-draw receipts cover each boundary board. A
sorted index of verified full-bag endpoints produced byte-identical
policies on a matched forty-root pilot.

Bend and Rust then agreed on all reveal labels for a 650-board
eight-draw panel, including 125 boards that can guarantee seven
draws and fail the eight-draw query. The indexed producer rejected
a known seven-safe, eight-draw-losing board, exercising refill.
Both engines verified the I continuation through draw 36 from
that reached draw-15 state. The audited policy includes 49,146
prefix decisions and checks all 6,418 draw-28 boundary boards
for eight further draws. For the T continuation, factoring the
search at draw 21 found nineteen positive waypoints and two
exact losses. A revised five-draw prefix avoided both losses.
Both engines checked the 81,001 conditional prefix decisions and
the eight-draw suffix from all 10,058 boundary boards. For L, the
five-draw patch avoided the one losing draw-21 waypoint. Both
engines checked 62,512 conditional decisions and the suffix from
all 9,833 boundary boards. For J, they checked 103,011 conditional
decisions and the suffix from 16,032 boundary boards. For S, they
checked 140,542 conditional decisions and all 21,889 boundary
boards. For O, they checked 93,448 decisions and all 13,853
boundary boards. The composed visible-turn policy reconciles
two overlapping choices and has 296,290 verified decisions
through draw 28. Every one of its 41,167 reached boundary boards
has an independently replayed eight-draw suffix. The composer
rejected a policy with one missing first reveal. This guarantees
draw 36 for every legal continuation from the specified reached
draw-15 state.

The eight-draw fit used 10,549 exact training labels. Held-out
cross-entropy fell from 2.085 to 0.900 on 443 boards. In the
first independently generated action panel, the fit chose a safe
afterboard on 90 of 97 feasible held-out turns. The reference
chose a safe afterboard on 91. An additional fit used 175 exact
preferences between afterboards from the same turn. Its three- and
seven-update candidates covered 90 and 89 of the same 97 feasible
turns.

A larger action panel supported a new paired fit. A disjoint
tuning split selected its three-update checkpoint. It chose a
safe afterboard on 876 of 919 feasible held-out turns, compared
with 869 for the reference and 872 for the earlier teacher. On an
exact search benchmark the new move order used 769,491 expansions
against 722,682 for the reference, with the same legal verdicts
on 196 cases. On 32 fresh matched games capped at 1,024 pieces the
fit averaged 575.47 placements and the reference averaged 513.63.
The paired 95% interval for the gain was −143.69 to 271.38.
The reference remains the guide.


The next induced graph includes sixteen additional independently
replayed policies and 15,613,133 states. The fixed point is
empty. The graph's first forced exit from empty remains draw 17
at the same exposed frontier.

Admitting more independently replayed prefixes grew that archive
to 16,984,717 states. The fixed point stayed empty and the earliest
forced graph exit remained draw 17. At the exposed board
`(17043520, 17064391)` with bag `93`, both engines verified
continuations through draw 27 after O and J. Exact search proved
that S prevents the same horizon. All three incoming turns in the
graph have independent replacement replays, two through draw 31
and one through draw 27. Admitting those and five further checked
responses moved the critical board to `(17567744, 50598343)` with
bag `47`. That archive has 17,238,944 states, no closed subset,
and the same earliest forced exit. Both engines subsequently
checked the four missing replies at the new critical board
through draw 27.

Bend enumerated 33 other legal afterboards for the three incoming
turns represented in the graph. Canonical search found nine that
can guarantee draw 31. Both engines replayed one of those alternatives,
`(17625152, 17047745)`, checking 64,773 decisions and the three-draw
obligations of 12,733 boundary boards.

At the 203,777 newly checked draw-28 endpoints, a learned ranker found
52 one-bag returns into the phase-zero target among 1,400 nominations.
Geometry-matched sampling found 21. Both engines replayed 55,115
decisions for twelve of the returns. These are conditional
continuations into the phase-zero catalogue.

A fit on 3,633 exact training labels scores each visible reveal for
a one-bag return from draw 28. Held-out cross-entropy fell from 0.416
to 0.263. The fit gave a losing reveal the lowest score on 115 of 122
held-out losing boards, up from 113. Exact search on 139 held-out
boards used 6,897,761 expansions with the fitted order, 6,955,665 with
the reference order, and 7,462,657 with the fixed order. All verdicts
matched. This checkpoint was tested as a search-order guide.

Exact action surveys on 490 geometry-stratified draw-28 boards
found 397 that can guarantee one more full bag. Bend and
canonical Rust independently checked all 397 obligations
at their reached physical orientations. Bend also agreed on
70 sampled six-draw placement labels.
A five-update placement fit chose a surviving placement on
572 of 652 mixed held-out reveals, compared with 566 for its
reference. It covered every reveal on 61 of 87 eligible boards,
compared with 57. The trained placement order used 416,088
expansions across 112 exact held-out starts, compared with
411,864 for the reference order and 389,066 for fixed order.

A paired actor test changed only the first placement on 48 held-out
turns. Both choices were replayed independently before the test.
With reference PUCT for the subsequent moves, capped at 768
pieces, the fitted-afterstate runs averaged 457.73 future pieces
and the reference-afterstate runs averaged 454.40. The paired
interval for the difference was −111.58 to 118.31 pieces.
The reference remains the whole-game checkpoint.

Both engines checked ten newly found one-bag returns into the
phase-zero catalogue, covering 45,139 decisions and 3,377 distinct
terminal boards. From those terminal boards the learned ranker found
15 exact next-bag returns into an 8,740-board phase-eight catalogue,
compared with four for a geometry-matched sample of the same size
(126 boards per group). Both engines replayed 55,719 decisions from
twelve of the 19 roots. A census of all 2,889 mirror classes in the
new phase-zero endpoints found 160 exact returns and 2,729 exact
losses. Both engines independently replayed twelve more positive
roots. None of the ten draw-28 roots could force entry into the 160
return classes in one bag. Direct two-bag queries allowed
intermediate boards outside this list and reached the expansion
limit on all ten roots.

A second fit used 2,814 exact phase-zero reveal labels. Held-out
cross-entropy fell from 0.940 to 0.659, and the first reveal was a
losing one on 68 of 100 boards, up from 64. Average precision at
nominating winning boards fell from 0.456 to 0.415. The reference
checkpoint remains the phase-zero nomination model.

From 48 newly verified draw-28 roots, both engines replayed
283,059 decisions into 62,800 distinct draw-35 endpoints.
A new pass found three onward returns among 1,151 learned
nominations and one among 1,151 geometry-matched candidates.
Both engines checked all four. The expanded phase-zero return
target contains 327 orientations. None of the 48 starting
roots can force a one-bag return into that target.


Both engines replayed a further bag into the phase-six catalogue
from twelve reached draw-42 roots. The learned nomination found
203 returns and the geometry-matched sample found 100 of 561
per group. Seven and five candidates, respectively, remained
unclassified. A follow-up fit lowered held-out cross-entropy
from 0.551 to 0.495 and improved average precision from 0.645
to 0.668. On a new archived source the fitted model found 46
returns among 142 nominations, compared with 50 for the reference
and 19 for the geometry-matched control. A blend selected on the
tuning split found 30 returns among 99 further fresh nominations,
compared with 35 for the reference and 13 for the control.
The reference remains the phase-eight nomination model.

A one-bag contraction of the archived boundary catalogues left 228
phase-four orientations. Of the underlying mirror classes, 101 had an
exact continuation and 13 remained unresolved. Every one of 6,910
phase-six mirror classes failed to reach that phase-four target. The
same classes failed when the target was widened to 244 orientations
with newly found and earlier candidates. The exclusion concerns the
chosen catalogues and a one-bag return. Forty unpruned checks confirmed
the sampled losses. A separate two-bag test that allowed an unlisted
intermediate board reached its expansion budget on all 112 roots.

The same phase-four target was tested from 978 fresh draw-14 mirror
classes, split evenly between learned nomination and geometry-matched
sampling. All 978 were exact losses. Separately, none of 170 sampled
reached draw-21 classes could force return to the 162 orientations of
the new phase-two target. Searches without row-budget pruning or
reflection agreed on 48 draw-14 and 24 draw-21 losses. A direct
nineteen-draw query from the repaired draw-16 board into the
19,067-board phase-zero target reached its expansion limit.


A complete canonical inverse rules out any one-bag return into
the 244-board phase-four catalogue under the six-row, two-hole
limits. After an initial I, the six-piece predecessor set is
empty. A separate upper bound from the first two reveals
I then J, J then I, I then L, and L then I retains just 347
oriented boards. Forward exact search rejected all 176 mirror
classes in that intersection. Searches without pruning agreed
on 28 sampled losses. Bend matched the suffix inverse through
three remaining draws and both forced two-piece preimages.
The intersection of after-I boards that can answer both J and L
contains 40 boards. The independent Bend forward check rejected
all 40. Bend subsequently agreed on the last two inverse layers,
containing 23,002 and 370 boards.

The closest two after-I boards can answer four of the six
remaining reveals against the 244-board catalogue. Bend enumerated
22 legal placements for their missing reveals. Exact search ruled
out a two-bag continuation from all 22 into both the original
4,149-board phase-two target and the enlarged 4,173-board target.
The three-bag bypass searches allow both intermediate boards to
fall outside the existing catalogues. Splitting two unresolved
queries by legal reveal proved an O loss at one root against the
retained phase-zero target. The other root's O query and the later
reveals remained unresolved at their work or wall limits. All 22
placements also failed the two-bag query into the wider 8,538-board
phase-two destination.

A separate predecessor query widened the phase-four target from
244 to 1,171 orientations. Requiring the same first-I placement to
cover both J and L leaves 261 possible after-I mirror classes.
Both engines agreed on all of them, including 55 with a response
to each of the six remaining draws. Combining their I predecessors
with the necessary forced-order bounds reduced the full-bag
query to 241 phase-six classes. Exact search retained ten, and both
engines independently replayed their one-bag policies into the
widened phase-four target. All 140 reached phase-four orientations
then passed a second bag into the 8,538-board phase-two target.
The composed two-bag policies reach 6,962 distinct physical
phase-two boards from the ten representative starts.

Bend and Rust then independently derived the complete reverse
layers for the 20 orientations of those ten phase-six roots. No
board with O, I, S, Z and T remaining can force entry into them.
An adversary can draw L and J first, so no phase-eight board has
a guaranteed one-bag return into this phase-six set. This rules out
the corresponding two-bag route to the 1,171-board phase-four
target. Five partial positions with a single supported reveal
can occur after a legal L and J from archived phase-eight roots.
Four targeted bypass queries into the broader phase-two target
found one exact loss and three work limits.

The 1,171-board phase-four catalogue contains 586 mirror classes.
Both engines checked one-bag entry to the 8,538-board phase-two
target for another 421 classes, bringing the total to 582. Exact
canonical search excluded four classes for that particular target.
The three work-limited bypasses also failed the eleven-draw query
into this checked phase-four subset. Retrying the direct
eighteen-draw query with the enlarged checked seed still reached
48 million expansions on each case.

A separate scan of 814 reached phase-four classes outside the
original catalogue found two new returns in the learned arm and
one in the geometry-matched arm. Both engines replayed all three.
Together the checked handoff catalogue contains 1,169 orientations.

The full phase-two census classified all 4,275 mirror classes in
the 8,538-board target against the 19,067-board phase-zero
catalogue. Bend and Rust independently matched complete replay
endpoints for the 1,353 winning classes. Their reflected policies
cover 2,700 phase-two boards and collectively reach 19,041
phase-zero boards. Using that checked intermediate set, both
engines verified a two-bag route from 93 of the 585 checked
phase-four mirror classes into the phase-zero catalogue. The
composed routes use 1,941 intermediate orientations.

A backward query from the same 2,700 verified phase-two
orientations retained 2,897 possible after-I classes that can
answer both J and L. Both engines verified all six remaining
reveals from 672 of them. Requiring an answer to I first and
to both ordered prefixes J then I and L then I left 3,395
phase-four starting classes. Exact search classified them all.
Independent replay certified 145 classes, including 52 outside
the previous phase-four handoff set.

The widened 290-board phase-four handoff still leaves only one
possible post-I mirror class that answers both J and L. It passes
the six remaining draws. Taking preimages of its two orientations
leaves 88 phase-six mirror classes. Canonical search and Bend
rejected every one for the complete bag. Bend also confirmed
that O as the first reveal defeats all 88 remaining candidates.
This excludes a
three-bag route from phase six through the chosen phase-two and
phase-zero catalogues. A direct two-bag query from ten previously
checked phase-six starts allowed any phase-four intermediate
board. It reached the same target on none of the ten within its
budget, with six exact losses and four unresolved cases.

Outside the original phase-two catalogue, 1,854 fresh reached
classes all failed the one-bag search into the phase-zero target.
A separate batch found 79 new phase-zero anchors with independently
checked entry to the original phase-eight catalogue. The model
nominated 58 of these in 916 attempts and the geometry-matched arm
found 21 in 916. This added 158 phase-zero orientations. All 1,854
sampled phase-two classes still failed after that widening.

Widening the phase-zero destination to 166,689 candidate boards
changed 196 of those 1,854 losses into independently verified
one-bag returns. Their policies reached 79,938 phase-zero boards,
of which 63,782 needed an onward check. The canonical census of
all 31,902 new mirror classes against the original 67,432-board
phase-eight target found 941 onward routes. Rechecking the earlier
phase-two failures against the resulting 21,103-board phase-zero
target added 266 phase-two classes to the audited family, including
three from the 1,854-board sample.

The expanded phase-two family contains 3,231 orientations. Bend
and Rust independently checked every reached phase-zero waypoint
for a further bag, reusing 1,018 class receipts and adding 9,409.
The resulting two-bag policies use 20,837 phase-zero boards, with
a combined phase-eight endpoint set contained in the 67,432-board
target. A separate 16-root direct search into that same phase-eight
target allowed any intermediate phase-zero board. It ended with
one exact loss and fifteen expansion limits.

For the 3,231-board destination, the complete canonical inverse
left 3,822 relevant after-I classes at phase four. Both engines
checked the six remaining draws from 880 of them. The necessary
first-piece tests retained 4,617 phase-four starting classes.
Independent replay verified 183, which adds 38 to the earlier
family. Of the two remaining after-I classes at phase six, only
one can force the rest of the bag into the 366-board phase-four
target. Bend and Rust independently matched all five reverse
layers and rejected all 88 possible parents for a whole bag.
The 67 draw-21 waypoints used by the checked
draw-36 policy also failed the expanded return query. Trying all
six legal next pieces at its draw-15 root found no alternate
six-draw entry into that phase-four family.

A reveal-order fit on the wider destination used 4,487 exact
training labels. Across 190 held-out phase-two boards it reduced
cross-entropy from 0.382 to 0.342 and expansions from 4,175,013
to 3,998,983. A separate fit used 450 actual final-piece turns
and their 5,756 distinct successor classes. The fit chose a
safe handoff on 76 of 80 held-out turns, versus 70 for the
whole-game reference and 72 for the wider reveal guide.
Independent replay checked all 71 distinct safe afterboards
chosen by the fit. On 128 later turns disjoint from the fit panel,
the selected checkpoint chose 119 safe placements, versus 115
for the reference. The paired interval includes zero. Across 96
fresh games at a 2,048-piece cap, the fit averaged 735.54 pieces
versus 731.41, with a paired interval from −145.61 to 158.16.
Both models lost all 16 separately replayed adaptive probes.
Median failure advanced from draw 16.5 to draw 33, and the
earliest failure stayed at draw 11. The whole-game reference
remains in use.

A destination-free check of the 88 phase-six candidates agreed
in Bend and Rust on all legal O afterboards. O forces loss
inside the first bag from 82 candidates and within the next bag
from two more. The other four have checked O continuations
through 14 draws. Both engines replayed 7,400,632 decisions
from twelve O afterboards to 1,252,417 distinct phase-two
boards. One of the four parents has a separately checked
forced loss when the adversary opens with Z. The backward L,J
calculation for returning to the four candidates retained 4,423
possible phase-eight classes. The exact forward census rejected
all of them. Repeating the check with just the three remaining
candidates also found no full-bag predecessor. These candidates
therefore cannot serve as the entire phase-six return family. A sample of 708 actual phase-two endpoints from
the target-free O witnesses found two additional one-bag returns
by learned nomination and none in the matched control. Both
engines then checked all 874 phase-zero class obligations for
the two new routes into the phase-eight target.

The direct 21-draw queries from the three O survivors reached
their expansion limits. Factoring each after the first bag gave
3,162 reached phase-four mirror classes. A one-bag query into
125,558 phase-two orientations with checked seven-draw suffixes
verified two further bags from 688 of those classes. A separate
phase-four sample added 285 checked classes, 175 found by the
learned nominations and 110 by the geometry-matched arm. Including
the earlier checked handoffs yielded 2,300 phase-four orientations.
None of the three original starts forces entry into that family.
Independently replaying another 4,062 phase-two orientations
recovered one more earlier phase-four loss. All three starts
still fail the one-bag entry query.

A separate exact search without a required terminal board found
14-draw continuations from 357 of 938 sampled phase-four classes.
It ruled out another 402 and reached work limits on 179. A wider
handoff calculation added 220 newly classified positive classes to
the existing target. The resulting 2,741 physical orientations
still yielded no one-bag entry from the three original starts.

The complete necessary phase-six predecessor search against the
2,300-board phase-four target retained 6,050 mirror classes.
Independent replay verified 77 three-bag starts. Eleven of the
154 oriented boards occur among the patched opening's draw-14
endpoints. A separate complete phase-eight predecessor search
classified the 4,812 classes allowed by its forced L,J and J,L
tests. Bend and Rust matched every reverse layer. All candidate
classes failed the one-bag return into the new phase-six family,
as did all 403 actual draw-7 mirror classes. This
excludes the tested four-bag route through those catalogues.
Allowing more phase-four boards that had only one checked bag
remaining yielded 155 new candidate classes from the existing
draw-14 opening. Both engines replayed all obligations for their
union with the already verified classes. All 485 resulting
phase-six orientations guarantee at least two further bags.
None of the 403 actual draw-7 mirror classes can force entry
into that enlarged family.

A reveal-order fit trained on the phase-six census reduced
expansions from 3,230,264 to 3,014,262 on 188 held-out boards
with unchanged verdicts. Average precision for nominating
a three-bag start rose from 0.187 to 0.313. In a small actual
draw-13 placement panel with disjoint training and tuning
afterboards, the fit chose a verified handoff on four of
sixteen turns, compared with two for the reference.

The separate full-bag fit used 8,253 exact training replies
without a required destination. Bend agreed on 283 native
controls. Held-out cross-entropy fell from 1.422 to 0.833
on 731 boards, while exact-search work stayed near the
reference. All three tested checkpoints chose a safe
placement on every one of 164 actual later turns with
both safe and unsafe legal moves. This sample found no
placement gain for the full-bag fit.

A phase-two fit used 910 exact reveal labels from 130 training
boards. It lowered cross-entropy from 0.561 to 0.405 on 34
held-out boards while increasing exact-search work from 5,257,918
to 5,380,508 expansions. A second fit added 69 comparisons based
on the cost of trying different losing reveals first. The
cost-trained order used 5,325,261 expansions on that panel. On
256 separate mirror classes, it reduced expansions from
35,250,415 to 34,412,398 with identical verdicts. The paired
95% interval over the eight matched batches was a reduction of
1,005 to 5,675 expansions per root. This measures the phase-two
root ordering.

A whole-game scalar fit blended the phase-two return labels with
retained survival targets. The selected fit averaged 588.59 pieces
across 32 fresh matched seeds at a 1,024-piece cap, versus 588.84
for the reference. The paired 95% interval was −160.31 to 159.69
pieces. All 16 fresh adaptive probes per checkpoint found a losing
trace that independently replayed with the same checkpoint and
search seed. The earliest loss moved from draw 15 to draw 10.
The fit survived 9 of 16 traces mined from the reference, and
the reference survived 11 of 16 traces mined from the fit. The
reference remains the whole-game checkpoint.

The after-I reveal fit used 7,632 exact training labels. On
held-out boards produced by a legal I move from reached draw-49
positions, cross-entropy fell from 0.332 to 0.208. Average
precision stayed near 0.31. Exact search on the 305 held-out
positions with at least one safe reveal used 5,234,594 expansions
with the fitted order, compared with 4,853,329 for the reference.
The reference remains the search guide.

Both engines verified one more bag from 46 reached draw-49
starts, reaching 62,895 draw-56 boards. All 3,412 fresh
phase-four nominations failed against the 4,149-board phase-two
target. Continued play from 22 of those draw-56 roots reached
32,555 draw-63 boards. The specialist found five new phase-zero
returns among 1,211 nominations, versus one in the matched group.
Both engines replayed all six. Adding their phase-two starts
widened the target to 4,161 oriented boards. None of the 22
draw-56 roots could force a one-bag return into that widened set.

A phase-four fit raised held-out board-ranking AUC from 0.66808
to 0.82696, and raised the number of viable candidates among the
top 64 from 45 to 57 on the matched held-out set. On a separate
fresh sample of 2,048 boards both models recovered all
128 top-ranked candidates. PUCT chose 232 safe moves on 252
held-out exact decisions, versus 235 for the parent. The parent
remains the reference for play.

A fit against exact labels for whole placements used the soft
minimum over remaining reveals. With per-reveal calibration, the
fitted PUCT actor chose safe moves on 218 of 235 held-out mixed
decisions, compared with 216 for the parent. The paired interval
included zero. In a separate 64-game panel, a pointwise calibrated
candidate averaged 587.20 versus 540.44 placements. Its paired
interval also included zero. All 23 losing traces from the two
fresh four-probe blocks per model reproduced in separate replay.
The grouped fit reached the 128-piece cap once in eight probes.
The parent remains the reference.

The earlier value fit reduced conditional loss from
0.28937 to 0.25404 on 1,260 held-out reveals. In actual PUCT
evaluations of 196 feasible opening decisions, the parent chose
193 safe moves and the new weights chose 191. The parent remains
the reference for play.

Worst-reveal placement counts improved coverage on one of 154 opening
repair reveals over matched binary training, with the same 34 fully
covered parents. A later two-bag label fit covered both reveals on
six of 35 reached late-bag parents, compared with nine for the warm model.
Balancing one-bag and two-bag labels raised the new fit to eight.
The warm model remains the reference for action selection.

A separate exact-return fit raised held-out action coverage from 35 to
41 of 170 two-reveal positions and reduced its training loss from
2.648 to 0.801. The new fit increased the earliest adversarial failure
from draw 15 to draw 19 across 16 matched probes. Its mean over 64
fresh games capped at 1,024 pieces fell from 599.89 to 571.86. The
warm checkpoint remains the whole-game reference.

A revealed-piece value fit checked exact continuation counts for both
legal next draws after a placement. Independent Bend and Rust counts
agreed on 1,244 sampled replies. Paired ranking lowered held-out loss
from 0.312 to 0.167 and raised mean random play from 590.69 to 669.14
on 64 matched games capped at 1,024. In a fresh 2,048-piece panel the
means were 772.84 and 803.84. Seed-resampling intervals span zero.
A six-update counterexample retune survived six of seven fixed
failure traces and improved its matched random-play mean from
571.06 to 609.59. Fresh adaptive probes still found a loss by draw
ten. Both checkpoints remain experimental.

The enlarged phase-two catalogue adds 164 feasible first reveals on
582 new held-out parents. A paired value fit covers all three initial
reveals on 33 parents versus 31, while conditional loss falls from
0.1724 to 0.1525. Capped rollout mean rises from 560.67 to 588.16 in
one matched panel and falls from 906.19 to 763.00 in the longer fresh
panel. The earliest adaptive failure moves from draw 18 to draw 12.
A checkpoint blend improves one fresh rollout mean and still fails
all 16 adaptive probes. The parent remains the whole-game reference.

The final bag of a low-return query can be omitted when the
[deadline requires empty](REFERENCE.md#empty-returns-and-the-last-draw).
Two native checks verified the skew-piece obstruction. The phase-aware
search reduces the five-bag return deadline from empty to four bags.
The two-bag query with four occupied floor cells reduces to one bag.
Every one of the 210 such boards failed that query at height six and
two holes, agreeing with the previous unrestricted one-bag results.

The complete inverse now rules out guaranteed height-one
renewal under the six-row, two-hole caps. Rust and Bend
agreed on every layer for the exhaustive floor targets
with two, four, six and eight occupied cells. The decisive
suffix has five pieces for the two- and eight-cell targets
and six for the four- and six-cell targets. For a return
phase with zero occupied floor cells, saving S for the last
draw prevents an empty ending. The adversary can apply the
corresponding rule anew in every bag. This excludes a
guaranteed height-one return at any later exhausted-bag
boundary, regardless of the return deadline.

The [covered-hole row budget](REFERENCE.md#covered-holes-and-the-row-clear-budget)
preserved all 192 one-bag comparison verdicts and reduced expanded
states from 1,016,392 to 622,410. At the same work limit it settled
two previously unresolved two-bag losses. The earlier solver confirmed
both with a larger budget. A replay through the training labeler
produced identical label counts and checkpoint bytes.

Two matched training trials blended a checked late-bag return with
ordinary survival targets at 6×2. A positive label also required an
independent seven-draw survival check at every return leaf. The denser
trial collected 71 positive training positions and 49 held-out
positives. Its held-out loss fell from 0.3911 to 0.3785. In 96 matched
random games it reached a low board at 2.56% of bag boundaries, compared
with 2.92% for step 839. Mean placements fell from 617.5 to 569.2, and
all 16 adversarial probes still found failures. Step 839 remains the
reference for this trial.

The witness-based ranking trial at step 845 improved held-out
preference accuracy from 76 to 80 out of 100 compared with its
step 839 parent. Mean random play rose from 448.2 to 639.6 pieces.
The mean adversarial failure draw moved from 46.5 to 53.4, while the
earliest failure moved from draw 23 to draw 18. Two alternative
placements at draw eight preserve survival through that shortest
failure horizon.

A separate 926-comparison corpus used the penultimate bag turn and
the full following bag. An independent solver agreed on all
placements for 36 sampled turns. The six-update pairwise trial held
83 of 128 test comparisons, matching its parent and ordinary
control. In 96 matched games the new checkpoint averaged 590.8
placements compared with 623.5 for the parent. Mean adversarial
failure moved from draw 48.3 to 29.5. Step 839 remains the reference.

A follow-up used actual deviations by step 839 from the certified
opening policy. Higher preference weight improved held-out
comparisons from 14 to 20 out of 72. Its search preserved catalog
entry at four of 33 held-out visible turns on which the parent
left the catalog. The earliest adversarial failure fell from draw
23 to draw 17, and the parent averaged more placements in random
play. The new weights remain experimental.

A distillation control kept the parent's 26,305 model parameter
words byte-for-byte equal after resetting Adam's state. The fresh
optimizer ranking arm improved held-out rankings from 14 to 16 out
of 72, and preserved entry on two of 33 held-out turns where the
parent failed. It performed worse on matched random games and
adversarial probes. Step 839 remains the reference.

The [linear policy](Tetris/Linear.bend) uses raw board bits, with one affine
form per action in each observed piece and bag context. Bend checks its
maximum score, tie rule, and conditional closure and empty-board entry
theorem. The local example distinguishes replaying the selected move from
finding some preserving move. The checker rejected scratch mutations of the
tie comparison and the selected-move check. A concrete linear candidate
that passes both closure and entry remains open.

Three [affine obstruction laws](Proofs/LinearLaws.bend) rule out opposing
action rankings on balanced board diagonals, including a rectangle formed
by swapping the first columns of any two boards. The zero-score policy
loses on a checked two-bag prefix from empty. A scratch mutation weakening
the strict inequality failed the proof check. A legal adversary certificate
covering all coefficient assignments remains open.

A [four-board T→O witness](Examples/LinearTail.bend) makes the affine
obstruction concrete in the Bend engine. Each original has one surviving
T placement over the two drops, and swapping the first columns forces the
opposite rotation on both swapped boards. One affine form per action
cannot cover all four turns. A scratch mutation skipping the forced O
reply failed the proof check. Their reachability or forcing from empty
still needs proof.

The [Markov laws](Proofs/MarkovLaws.bend) check exact-state transition
equality, history splicing, and deterministic positional play from an
existentially closed family. The mathematical projection from a winning
history-dependent strategy is documented in REFERENCE. A maximum over two
affine forms repairs the T→O witness while retaining fixed visible-turn
selection. The exact one-form embedding and the bank's Markov choice both
check. The proof suite rejected always choosing column zero and ignoring
later forms in the bank. Winning entry and closure remain open.

The [process laws](Proofs/ProcessLaws.bend) formalize the two-stage choice
relation, player/adversary duality, monotonicity, additive trace counts,
and exact bag balance. Combining the bag and board balances gives a
checked 35-placement divisibility law for every exact successful cycle.
The two residue equations give a state-dependent phase on paths from
init. These results apply independently of any proposed strategy. The
ordinary check rejected both a universal replacement for the adversary's
draw quantifier and counting refills at outgoing masks.

The [horizon choice laws](Proofs/ChoiceLaws.bend) check that finite survival
iterates the exact choice operator, that surviving regions are nested, and
that player and adversary tests are complementary at every depth. From
finite failure evidence for each reply to a legal draw, they construct
one horizon at which that draw defeats every reply. A checked shaft
example survives one turn and loses within two. The reference derives the
infinite-horizon fixed point and 35-turn phase reduction mathematically.
The ordinary checker rejected mutations that made draws existential or
used the minimum reply cutoff as the common bound.

The [board codec laws](Proofs/BoardCodecLaws.bend) and
[catalog laws](Proofs/CodecCatalogLaws.bend) check a rule-defined dense
bijection with exact subtree counts, full-key snapshot selection, and
typed rank/select round trips. A native Bend emitter materializes two
fixture tables as source literals. The emitted tables checked equal to
the reference builds. The materialized native query had no table builder
or catalog lookup. The checker rejected a branch-boundary mutation and
an ignored hole cap. These proofs describe the accepted board language.
Reachability, the full Rust rule set and exact ID correspondence are
separate obligations.

The [reachability probe](Examples/RunCodecReachability.bend) sampled
4,096 IDs uniformly with replacement from the 396,487,310-board 10×4
two-hole carrier. The scan found no parent at cap 4 for 25 distinct IDs.
All 25 had a parent at cap 20. The other 4,071 had a cap-4 parent. The
estimated share excluded by the cap-4 scan is 0.61%, or about 2.42 million
IDs, with a 95% Wilson sampling interval of about 1.64 to 3.57 million.
This estimates only the capped no-parent class. The run took 195 s
elapsed and peaked at 5.75 MiB process RSS. The final executable
replayed all 25 findings. A separate native control at ID 340211224
also has no cap-4 parent. The Bend proof checks an actual five-row
clearing predecessor for that control and rejects a mutation that
ignores clearing moves. The optional kernel check requires the
unavailable pinned Lean 4.34.0. The raw CSV is retained under
`artifacts/codec/reachability/`. The [scope and reproduction commands](REFERENCE.md#reachability-sampling)
cover the capped-history premise.

#### Reachability exclusion iterations

1. Establish a counterexample under the full 20-row game. The
   [control](Examples/CodecReachability.bend) has a solid column and a
   separated height-20 column with two holes. Bend checks acceptance by
   both the original structural predicate and the streaming rules. The
   wide executable round-trips ID 12700963026976256 for the 10×20
   two-hole key, and the complete native predecessor scan returns false
   at cap 20. The checked scan soundness law supplies the exclusion
   implication. This result identifies one concrete ID in the
   unrestricted history model. A compact proof and exact prefix count
   for the broader family are open.

2. Use the existing unique, in-bounds placements in the predecessor
   scan. The completeness proof maps any successful rotation to its
   equal-shape representative and reuses inverse shift and board
   coverage. Six interleaved runs per revision reduced median retired
   instructions by 37.2% for each exhaustive negative control at cap
   4 and cap 20. The early positive control differed by less than
   0.1%, and peak RSS was unchanged. A separate short-circuit prototype
   saved 1.5–2.0% instructions on the negative controls and was left out.
   The ordinary suite, native controls, and a deliberate missing-action
   mutation checked as expected.

3. Prove the hole-mask factor for an isolated pair of height-20
   columns. Choosing two holes with at least one of them in the three
   rows below the top gives 51 masks. The
   [pair-count law](Proofs/CodecCapGapLaws.bend) equates grouping pairs
   by upper-only and mixed choices with counting by the higher hole.
   There are 72 ordered nonadjacent column pairs and 3,672 candidate
   boards. The native scan ruled out all 122 distinct probes that varied
   each axis independently. The full cross-product scan is separate.
   The counting factor runs without a board table. All 31 ordinary
   checks passed, and the checker rejected dropping the upper-only
   pair term.

4. Prove the position factor for two labelled nonadjacent columns at
   any width. Shifting the right column by one reduces the separation
   and board-edge tests to the bounds of an ordinary pair. The
   compressed count agrees with counting both role orders for each
   possible rightmost column. Multiplying by the hole-mask factor
   checks the 3,672 candidate layouts algebraically. All 31 ordinary
   checks passed. Counting adjacent columns fails the position law.

5. Count the rest of a partially read gapped column from the
   unread upper and lower slots, remaining hole quota, and whether
   an upper gap has already been seen. The terminal and branch
   laws check every quota state. A hole in the upper group satisfies
   the required gap, and a hole in the lower group only spends
   quota. This gives the correction count at intermediate prefixes
   without listing hole masks. The focused checks passed, and the
   checker rejected counting lower holes as upper gaps. The suite
   hit the CPU limit in unchanged entries. Row-sweep checking also
   hit the limit in a separate baseline checkout, and the unrestricted
   row check passed when isolated. The independent kernel still
   requires Lean 4.34.0.

6. Count complete-column suffixes by the two roles still needed and
   whether the next column borders an already selected role. The
   checked terminal and empty, solid, and gapped branch equation
   applies to every state and every gapped-column multiplicity.
   This supplies the complete-column part of the prefix counter
   with no stored table. The focused check passed and retaining an
   adjacency restriction across an empty column failed the branch law.
   The suite hit the CPU limit in the unchanged unrestricted-row entry.

7. Connect the complete-column and hole counters by weighing each
   possible disposition of the open column by its continuation count.
   The laws check the first cell, subsequent upper and lower cells,
   and closing the column. A prefix of occupied cells still admits
   both a solid and a gapped column, so its count adds both alternatives.
   All 31 checks passed. Dropping the upper-gap flag fails the upper-cell law.

8. Add a bit cursor with a state between columns and a state inside
   an open column. The tests for starting, splitting, and closing
   now check the actual cursor transition rather than just the
   count factors it calls. Both child counts add up to the current
   count, and an exhausted cursor agrees with pattern membership.
   All 31 checks passed. Skipping the role update when a column closes
   fails the cursor proof.

9. Remove the whole audited family with
   [CodecCapGapWide](Tetris/CodecCapGapWide.bend). The exhaustive native
   predecessor scan completed for all 3,672 distinct layouts at cap 20.
   The checked completeness and history laws justify the exclusions.
   The new codec rejects all 3,672 candidates. Its 10×20 two-hole
   capacity is 13,122,489,671,314,174, down from 13,122,489,671,317,846.
   The native probe checks the dense endpoints and IDs near the old
   witness. Across six interleaved runs per variant of 16 round trips,
   median retired instructions differed by 0.14% and peak RSS was
   identical at 1,916,928 bytes. All 32 checks passed. The audit receipt is
   `artifacts/codec/exclusion-iterations/03/exhaustive.csv`.

10. Prove the [general count-subtraction law](Proofs/CodecDifferenceLaws.bend)
    for every prefix and arbitrary admission and exclusion predicates.
    The admitted count partitions into retained and removed completions.
    The removed count is the intersection with the admitted language.
    Subtracting it gives the exact retained child weight for dense
    ranking and selection. This law is stated for mathematical counts.
    All 33 checks passed. Counting excluded but inadmissible boards
    fails the partition proof.

11. Prove that a backward-closed pattern excluding the empty board
    stays impossible along every finite successful Bend history.
    The closure premise needs only live, normalized, packed parents
    with valid bags. This handles impossible boards that have local
    predecessors inside the same pattern. An independent reading of
    the statement confirmed its conditional scope. A witness for
    closure of a larger concrete family remains open. All 33 ordinary
    checks and the existing negative controls passed.

12. Share the inverse traversal between the ordinary and filtered
    predecessor scans. The new completeness law covers any predicate of
    the target and parent board, evaluated only after matching an exact
    replay. An independent reading confirmed the false-scan implication
    for qualifying parents. Native controls retained IDs 340211224 and
    12700963026976256 and checked a predicate that accepts the empty
    predecessor of an O drop. On the cap-four negative fixture, two
    interleaved runs per variant differed by 0.014% in mean retired
    instructions and reported 16 KiB more peak RSS with the filter-capable
    scanner. This change supplies a tool for checking concrete families.
    The closed-family count in the codec remains 3,672.

13. Prove that merging a piece onto a live board cannot complete any
    overflow row. A placement replaces at most four consecutive
    columns. One edge column therefore keeps its old zero overflow
    bits, which forces the corresponding bits of the full-row mask
    to zero. The proof shares the live-column flags with the existing
    height bounds. Independent statement review confirmed the pre-clear
    scope, and the checker rejected a mutation that selected the wrong
    edge.

14. Compute the four root weights directly with the existing exact
    height-count transition. The new [arithmetic law](Proofs/CodecArithmeticLaws.bend)
    equates this table-free result to the root of the checked suffix
    builder for arbitrary width and height bound. An independent native
    word enumerator agreed on all four states for height bounds 0–4
    and widths 0–6. The larger 10×20 pattern totals 7,883,601,840,072
    candidate boards across three highest-hole rows. Their backward
    closure remains open.

15. Connect the full-height escape scan to backward closure. If the
    scan finds no outside parent for each member, every qualifying
    legal draw and play ending in that family starts inside it. The
    proof retains equality between the drawn turn's board and the
    original parent state's board. Independent statement review
    confirmed the exact family-wide premise, which still needs a
    witness for any concrete family.

16. Prove the source-to-destination row index for stable filtering.
    When every marked removal lies below an in-range, unmarked row,
    that row moves down by the exact removal count. This covers
    nonconsecutive marks and symbolic word widths. The proof shares
    the subtraction lemma with the existing return-row proof. The
    independent statement review confirmed the mask premises. The
    link to the actual top row after a game clear is a separate step.

17. Reduce the escape obligation for any two-board family to one scan
    per named member. The checked [example](Examples/CodecReachability.bend)
    starts with the audited cap-gap board and adds an O drop at
    columns 4 and 5. Bend checks the exact replay and the empty seed.
    Both native escape scans return false and the ordinary scan finds
    a parent for the board with the O. The native scans supply the
    example's two premises separately from ordinary proof checking.

18. Connect stable filtering to the actual four-step clear. A merge
    from a live, normalized board followed by a positive clear moves
    the pre-clear row at index 19 plus the full-row count to row 19.
    The equality covers all ten columns. Independent statement review
    confirmed its source-row scope. Attributing those cells to the
    dropped piece and proving their horizontal shape remain open.

19. Prove that reading a shifted column at row `r` reads its
    original bit at row `r + shift`. The law covers all native
    column words and natural row and shift indices, including reads
    beyond the word. The proof shares the high-zero padding lemma
    with stable filtering. This supplies the bit correspondence
    needed to lift piece geometry through a hard-drop shift.

20. Check the horizontal rows of all canonical pieces and
    rotations. Each packed row at indices 28–31 contains at most one
    run of occupied cells, including the case of an empty row.
    The law reads the actual zero-shift sprite window. The arbitrary
    hard-drop shift and placement on the board are subsequent steps.

21. Attribute the entire overflow row of a merge to the dropped sprite.
    For any row at or above index 20, every live parent column contributes
    zero. The exact merge union then gives the ten sprite-row bits.
    This is a pre-clear identity with a live-board premise. Independent
    statement review confirmed its scope.

22. Factor whole-column candidate completions into remaining cap
    arrangements and a bounded ordinary-height count. The laws cover
    every role and adjacency state, including too few slots to place
    the required caps. The first column partitions into solid cap,
    gapped cap with its hole multiplicity, and ordinary height.
    The native option enumerator agreed on 1,260 small states and
    the 10×20 bucket totals. The bit-prefix cursor for this larger
    pattern and its backward closure remain open.

23. Identify row 19 after a positive clear with the exact dropped
    sprite at row `19 + k`, where `k` is the number of cleared rows.
    The law composes the source-index proof and overflow attribution
    on a live, normalized board. It covers all ten columns of the
    clear result. The bridge to the accepted draw-and-play outcome
    and its line count remains open.

24. Share the whole-column and ordinary-first height profiles. One
    structural role match now supplies the ordinary suffix width.
    The ordinary-first branch adds one height and resets adjacency.
    The exact product and first-column partition use the same
    proof specification, removing 46 lines across the three source
    files. The differential runner and the 10×20 bucket totals agree.

25. Lift the finite sprite catalog proof to every vertical shift and
    row. Each shifted lane reads the same original row index. That
    index either lies in the checked four-row catalog or outside the
    packed-cell band, where the row predicate accepts the empty
    support. The law covers arbitrary natural shifts and row indices.
    The four-lane observation still needs its board embedding.

26. Define row contiguity on lists and check its agreement with the
    four-lane sprite test. Adding empty cells on either end preserves
    the predicate exactly. Taking a prefix preserves an existing run
    bound. The implementation builds right padding in a single append.
    Independent statement review confirmed the truncation premise.
    These laws support the actual ten-column placement proof.

27. Count open ordinary columns whose consumed top bits are all zero.
    The remaining height cap can be smaller than the bucket bound.
    The full-cap weight recovers the ordinary-first branch. Lowering
    the cap by one partitions off exactly the newly fixed positive
    height and its parity-adjusted suffix. The native option oracle
    covers the partial-height cases as well as the earlier full
    buckets. The remaining cap-column cases still need a shared
    bit-prefix cursor.

28. Connect an accepted draw and play from a normalized parent to the
    engine's raw clear. The successor board equals the cleared merge
    of the original parent and selected piece. Its reported line
    count equals the population of the merged full-row mask. The
    proof transports the exact board and piece through the draw and
    reuses the placement-fit and clear-completion laws. Independent
    statement review confirmed the normalization and acceptance premises.

29. Apply sprite attribution to accepted moves with positive line
    counts. For a live, normalized parent, the successor's row 19
    equals the exact landed sprite's row at index 19 plus the
    reported line count. The proof uses the accepted board and
    count equalities once and lives with the reusable attribution
    proof. Independent review confirmed the positive-line premise.

30. Lift the four-lane row predicate through the actual ten-column
    window update. The proof describes each board observation as
    empty padding around the sprite followed by a ten-column prefix.
    It covers right-edge clipping and selectors beyond the board.
    Every canonical sprite placed after any vertical shift therefore
    has at most one occupied run in each row. Independent statement
    review confirmed the generic window premise and selector scope.

31. Use the existing arithmetic parity test for a fixed positive
    column height. The checked parity law supplies the same
    parity-adjusted suffix weight as the reference recursion.
    A matched 10-million-call native benchmark cycled heights
    1–18, with four ordinary suffix columns and one cap choice.
    Two interleaved runs per variant produced identical checksums,
    with 28.3% fewer retired instructions for arithmetic parity
    and similar peak RSS. The full native counting oracle passed.

32. Expose the exact accepted zero-clear transition. Its merged
    full-row mask is zero, and the successor equals that merge.
    The union law expresses the same board as the parent OR the
    exact landed sprite. The proof reuses the accepted line count,
    the zero-count mask law and the exact merge identity.
    Independent review confirmed the normalized parent and exact
    zero-line outcome premises.

33. Compose accepted positive-clear attribution with the reusable
    canonical sprite row law. A successful positive clear produces a
    contiguous row 19. Equivalently, a gap between occupied cells in
    that row forces zero cleared lines. Independent review confirmed
    the live normalized parent and exact accepted replay premises.

34. Count the lower suffix for a candidate cap whose highest hole
    is fixed. The checked formula gives one completion when the
    second hole is already fixed and one per unread row otherwise.
    The zero and one next-bit branches partition the remaining count.
    The native oracle enumerates all splits of a six-bit lower word,
    including prefixes with too many holes. All candidate bucket
    totals are unchanged.

35. Prove that two occupied cells separated by at least one zero
    break horizontal contiguity. The reusable list lemma allows
    arbitrary trailing bits. Its public transition law applies to
    exactly two cells with zero margins beside them. When row 19 of
    an exact accepted successor has this pattern, the drop cleared
    zero lines. Independent review confirmed the exact row shape
    and accepted replay premises.

36. Prove backwards preservation of solidity at a single column.
    A solid column of an accepted zero-clear successor also has a
    solid parent column at that index. The indexed proof combines
    the exact successor union and the actual landing order for a
    live normalized parent. This handles ordinary columns even when
    some other column has a gap. Independent review confirmed the
    indexed scope and zero-clear premises.

37. Check canonical packed sprite column geometry. The occupied
    lanes are consecutive, adjacent occupied lanes share a row,
    and the sole single-lane orientations are vertical I. The
    proof uses the actual shape constructors and zero-shift window.
    Transport to the landed window and accepted board remains open.

38. Check the weighted bit prefix of a fixed-highest-hole cap.
    Rows above the chosen hole are forced filled. The chosen bit
    distinguishes the solid and gapped roles. The solid suffix is
    forced filled, while the gapped suffix counts exactly one lower
    zero. One split law covers the readable states. Native controls
    exercise both positive and zero continuation weights. The role
    weights are inputs to this stage.

39. Recover the exact two-cell gap from a column decomposition.
    Two columns have a set top cell at row 19 and at least one
    ordinary column separates them. Every ordinary column has
    height at most 19. The law gives the exact observation needed
    by the accepted zero-clear theorem. It shares row observation
    and column height proofs and leaves full family closure open.

40. Check the first-bit partition of a candidate column. Zero
    selects the ordinary-height prefix. One selects the weighted
    pair of cap roles, with each role's continuation calculated
    by the exact whole-column count. The proof preserves role
    adjacency, ordinary parity and the empty-column requirement.
    Native tests recompute the split for all three 10×20 buckets.

41. Check scalar vertical support for packed sprite lanes. A
    nonzero lane with the exact encoded bottom and a shift within
    its drop distance observes zero below the old column height.
    The zero lane is empty under any shift. Shared natural-number
    addition bounds replace duplicate proof bodies while the old
    helper names still resolve for existing callers. Lifting the
    scalar result to an indexed actual drop remains open.

42. Carry the scalar support bound through the actual hard drop.
    The canonical shape catalog supplies exact lane encoding, and
    the common minimum shift satisfies each lane's drop-distance
    bound. Window insertion transfers that fact to physical columns,
    including clipped empty lanes at the right wall. The public
    indexed law covers every live parent and proves that its landed
    sprite has no cell below the old height in the same column.
    The focused proof and all 35 ordinary entries passed, and both
    negative controls were rejected.

43. Prove that a successful zero-clear drop preserves the entire
    mask of every parent column already occupied at row 19. The
    landing proof forbids new cells below row 20 in such a column.
    Acceptance bounds the successor height by 20. A nonzero
    contribution would have a first occupied cell, contradicting
    one of those two bounds. This transfers the exact mask and
    all its holes once the parent top cell is established.
    The ordinary suite passed all 35 entries and rejected both
    negative controls.

44. Rule out an isolated landed ceiling cell above a hole at
    row 16, 17 or 18. The obstruction tests a single sprite column
    and its neighbors. Only shifts 9–12 can put a packed bit on
    row 19. Those four shifts reduce against all canonical piece
    orientations, and the row-index law handles all other shifts.
    The same neighbor scan works on the placed board because
    all clipped lanes at a fitting right-edge placement are zero.
    All 35 ordinary entries and both negative controls passed.
    A focused control detects a three-cell strip at the right
    edge and rejects that same condition for a four-cell I column.

45. Preserve the isolated gapped cap through an actual successful
    zero-clear drop. Accepted replay supplies horizontal fit and
    the live successor ceiling. The successor gap and neighbor
    bounds transfer to the sprite through the exact union. The
    checked obstruction denies the sprite the top cell, and the
    ceiling-column law proves equality of the whole cap mask.
    The same obstruction accepts a separately proved sprite gap
    for the later solid-cap case.
    All 35 ordinary entries passed and both negative controls
    were rejected.

46. Prove that a packed board with an occupied upper row must
    occupy every lower row. If every other column is absent on a
    selected lower row, the exact row union forces that cell in
    the selected column. A companion fold proof obtains the
    occupied upper row from any known column bit. This is the
    support argument for the solid cap once the ordinary
    parent columns and gapped cap are known to miss its row.
    The accepted zero-clear law now composes that argument
    with landing support and preserves the solid cap's full mask
    under those exact parent row premises.
    Reusing the existing bit proof kept the paired check within
    its CPU limit. All 35 ordinary entries and both negative
    controls passed.

47. Close the two-cap reachability proof for the full 20-row
    hard-drop game. Indexed column coverage forces zero clears,
    and the exact union carries every ordinary height bound back
    to the parent. The gapped cap survives first. Packed
    predecessor coverage then forces the other cap to supply the
    gapped cap's hole row, and its whole mask survives too.
    The same history induction handles a family parameter fixed
    at runtime as well as a closed predicate. Empty is outside
    every two-cap layout, so all successful histories avoid it.
    The exact counted pattern is a subfamily, including the
    two existing positive replay controls. The executable
    prefix language still needs to be connected to this predicate.
    All 35 ordinary checks and both negative controls passed.
    The focused reachability entry checks both cap orientations.

48. Implement a top-down, column-major exclusion cursor for a
    fixed highest-hole bucket. The native Bend oracle independently
    tests complete masks and agrees on the count and acceptance at
    every prefix of both 4×4 buckets, with 6 and 36 matching boards.
    Full-height controls exercise every split along five paths,
    including both cap orientations, all three highest-hole rows,
    and two wrong-bucket rejections. The executable cursor still
    needs the universal partition and board-predicate proofs. All
    36 ordinary entries and both negative controls passed.

49. Prove the local count equations for the fixed-bucket cursor.
    An exhausted boundary or rejected prefix counts its acceptance
    bit exactly. A fresh column, an undecided or fixed ordinary
    suffix, and every readable cap suffix each split into the sum
    of their two bit continuations. The ordinary proof handles
    both clipping above the height limit and closing an empty
    column. The cap proof includes closure into the next column.
    The next theorem must link the cursor's remaining cell count
    to those equations to obtain exact masses at every depth.

50. Prove exact accepted-suffix counts at every prefix from the
    initialized fixed-bucket cursor. The unread-cell invariant is
    preserved by each transition, including rejecting transitions
    and cap normalization. Induction gives equality with the full
    binary decision tree that scans and tests each completion.
    The statement covers arbitrary prefix lengths and valid
    dimensions. The next bridge is between terminal acceptance and
    the independently stated unreachable board predicate. All 38
    ordinary entries passed and both negative controls were rejected.

51. Run the larger two-cap exclusion in an opt-in native format.
    The two formats share the dense rank and select implementation.
    The new format passed the sampled boundary and nearby-ID
    round trips, rejected both the original excluded board and
    its O-lift, and observed exactly the predicted capacity drop.
    The original entry points retain the audited 3,672-layout
    ID format. The generic subtraction code has native evidence.
    Its full proof still depends on the bucket-disjointness and
    structural-language bridges. All 39 ordinary entries and both
    negative controls passed, along with both native formats and
    the reduced-board prefix checks.

52. Extend the backward-closure exclusion to two caps with one
    hole each. The higher hole fixes the first role and the lower
    hole moves to the other cap. A checked history law rules out
    all such boards from empty. Both orientations pass the
    board-predicate and structural controls, and the controls
    reject a reversed role and the old solid-cap witness.
    For a fixed highest hole, the same counts of separated
    labelled positions, lower-hole choices and ordinary height
    words give the same candidate total as the original family.
    The combined projection is 0.120154% of the raw 10×20 two-hole
    key, still 54 fixed-width bits. The later prefix-count pass checks
    the split-hole cursor; codec integration remains open. All 39 ordinary entries
    and both negative controls passed.

53. Test the denser part of the ID space near the O-lift witness.
    An independent native mask audit agreed on all twelve
    structural IDs immediately above the witness. Eleven matched
    the exclusion and one remained. The benchmark starts its
    second workload at that retained board and takes twelve
    consecutive family IDs, prepared outside the timed interval.
    Both formats round-trip the same input boards.

    In the second workload, paired structural encode and decode
    batches took 195 and 554–556 ms. Family batches took 195–196
    and 553–557 ms. All four processes peaked at 2,129,920 bytes
    RSS. Plans built in 2–3 ms. The spaced rerun also showed
    comparable timings, at 203 ms to encode and 798–803 ms to
    decode each batch. These are 12-board pilot workloads.

54. Verify how the fixed-bucket cursor reads an entire column.
    The independent word predicate gives an ordinary height by
    checking for one bottom run of filled cells, or classifies a
    solid or two-hole cap by its upper rows, designated hole cell
    and lower zero count. Bend checks exact agreement with the
    cursor's next column boundary or rejection, for all word
    widths and suffix states in scope. This establishes the
    column step needed to compare whole-board acceptance.

55. Verify the whole-board grammar and disjoint highest-hole
    buckets. The grammar consumes complete 20-cell columns and
    agrees with the runtime bit cursor for all three buckets and
    every word of the given width. To accept, the lower bucket
    must read a gapped cap. That same column fails the higher
    bucket: its designated hole cell is filled and its lower
    suffix contains the lower bucket's hole. The proof also
    covers rejection before either cap is reached. The board-mask
    correspondence and combined codec proof remain open.

56. Verify the combined count used by the native three-bucket
    cursor. Reading any prefix preserves disjointness between
    each pair of buckets. At the end of a word the sum of
    acceptance bits equals acceptance by their union. Induction
    on the remaining cells then proves the exact union mass at
    every prefix of the 200-bit layout, including the root and
    rejecting branches. The theorem calls the production
    `family_start`, `family_step` and `family_mass` functions.

57. Connect the gapped-cap classification to exact physical
    mask coordinates. The catalog mask proof checks low-first
    list interpretation, truncation and zero padding. The
    column-boundary laws show how top-down word chunks become
    right-to-left catalog masks. A gapped classification yields
    a constructive word with a filled upper part, the designated
    zero and exactly one lower zero. Bend checks that its decoded
    mask occupies row 19 and leaves row 16, 17 or 18 empty as
    appropriate. The disjointness proof now reuses that same
    word witness. Solid-cap and ordinary-mask facts, the placement
    of the two caps in the physical board, and the structural
    carrier proof remain open. A scratch mutation that interpreted
    the designated zero as a solid-cap decision failed the
    fixed-hole partition law. The native 4×4 differential and
    both 10×20 codec controls passed.

58. Verify the physical mask of each ordinary column and solid
    cap. Removing empty top cells preserves the decoded mask.
    An all-filled word decodes to the exact low-bit mask. The
    ordinary classifier therefore fixes both the length of the
    bottom run and its bucket height bound, and a solid cap
    decodes to the full 20-row mask. These are universal
    column facts for the three buckets.

59. Transfer the full-height reachability proof to the production
    filter. The typed column split preserves the whole-board
    parser. Its accepting role sequence yields the actual cap
    positions, their separation, and the height bound on
    every ordinary column of the decoded ten-column board.
    The same witness supplies both ceiling cells and the
    selected gap. The combined cursor's acceptance therefore
    contradicts every successful game history from empty with
    the decoded board as its endpoint. The proof allows all
    20 rows throughout that history.

60. Verify exact column populations and align the physical board
    with the structural catalog. Each ordinary height is both the
    physical height and number of occupied cells. The solid cap
    has height and population 20, and the gapped cap has height
    20 and population 18. The production catalog's right-to-left
    list contains exactly the masks of the physical decoder.
    These results supply the carrier proof's geometry and
    arithmetic inputs.

61. Verify structural inclusion for the production two-cap filter.
    The accepting parser's running statistics establish an
    empty common mask, a completely occupied row union through
    row 19, an even number of cells and exactly two holes.
    The proof applies to all 200-bit words and every applicable
    hole cap. This supplies the subset premise needed to
    subtract the exact exclusion mass from the base codec.

62. Subtract the actual exclusion mass from the structural
    reference mass at every 200-bit prefix. The subset law
    gives the partition at complete words, and induction
    combines the two branches at each earlier prefix.
    The resulting retained reference tree has a checked
    dense rank and select, with inverse laws for every word
    and in-range ID. The production wide row-sweep counts
    and query loops still need their reference equivalence.

63. Apply the same history proof to the one-hole cap family.
    Its gapped cap has 19 cells, so the ordinary heights have
    odd total to make the complete board even. The one-hole
    predicate has a checked full-height history exclusion and
    shape and parity controls. The native count probe combines
    the same 72 labelled placements with the odd ordinary
    height counts and one designated hole per bucket.
    It reports 456,789,446,784 candidate layouts out of
    285,434,877,052,351 structural IDs, or 0.160033%.
    The projected 284,978,087,605,567 IDs still require 49 bits.
    Removing 3,959,900,341,695 IDs, about 1.387322%, would fit
    the key in 48 bits. This is a capacity projection. The
    one-hole predicate has yet to be implemented as a prefix
    filter.

64. Verify the native exclusion walk against the counted exclusion
    tree at every valid prefix. With zero excluded completions the
    walk returns a zero offset. At a leaf it rejects exactly the
    accepted exclusion word. On a filled bit it adds the exact zero
    branch count and derives the one branch count by subtraction.
    This checks the encoder's exclusion offset. Structural rank,
    digit subtraction, and the native decode path need their own
    equivalence proofs.

65. Verify encoder rank correction over natural numbers at every
    valid prefix and hole cap of at least two. For a retained word,
    its structural rank is the sum of its exclusion offset and
    retained rank. A word excluded by the family or absent from the
    structural reference receives no ID. The correction uses the
    production exclusion walk. Its base rank and subtraction are
    exact reference operations.

66. Verify native multi-digit subtraction at every positive radix.
    Given canonical operands whose values cover a zero or one incoming
    borrow, the result has the exact natural-number difference and
    remains canonical within the same digit limit. The production
    wrapper uses this routine at radix `2^37`. Paired 36-board runs
    before and after the change showed similar query timings and
    peak RSS for both workloads. The next correspondence step must
    connect each query's concrete operands to the checked bounds.

67. Check the scalar subtraction helper used by the filtered query.
    For counts below the square of the radix, the lift has at most
    two canonical digits. For a canonical ID that covers the count,
    the helper returns the exact difference in canonical form. The
    zero-count fast path is included. In paired 36-board runs,
    mean query times differed by at most 4 ms and peak RSS rose by
    16 KiB. The query still needs to prove the width and ordering
    premises for each concrete subtraction.

68. Verify the wide decoder's branch choice against the scalar
    interval split. Canonical inputs compare by exact value. The
    zero branch gets the original index, and the one branch gets
    the exact canonical difference. With child query agreement,
    the native branch returns the same word as the reference.
    Paired 36-board runs had the same peak RSS and mean query times
    within 5 ms. The whole walk still needs exact valid counts and
    correspondence for the leaves and shortcut paths.

69. Check the complete structural decoder walk against table select
    for any canonical ID. The premise pairs each reachable row-sweep
    prefix with its exact canonical count and each leaf with the
    reference acceptance test. The proof checks branch offsets, the
    zero test at accepted leaves, and rejection of nonzero leaf IDs.
    The production decoder specializes this walk to the native mass
    function at radix `2^37`. Paired 36-board runs had mean query
    times within 7 ms and used 16 KiB less peak RSS after the change.
    The premise still needs to be established for that function and
    the structural catalog.

70. Check the complete filtered two-cap decoder walk against retained
    table selection. The proof covers the zero-exclusion shortcut,
    rejection at excluded leaves, the exact left retained count and
    the right exclusion count computed by subtraction. The root
    exclusion count need only fit in two digits. The proof propagates
    that bound to all descendants and derives each subtraction's
    ordering premise from the checked subset partition. Exact
    canonical structural counts and catalog leaf agreement remain
    premises, as does the two-digit bound at the starting prefix.
    In paired 36-board runs, mean query times differed by at most
    6 ms and peak RSS was identical. Whole-process retired
    instructions increased by 0.33% in both workloads.

71. Discharge the two-digit bound for the actual production root.
    Each bucket has at most 72 ordered cap placements, 18 lower-hole
    choices and at most 20 heights for each of eight ordinary columns.
    The three buckets together are bounded by `3888 * 20^8`.
    A symbolic product comparison places this strictly below the
    square of the native radix. The checked bound is indexed by the
    executable starting cursor and both native radix factors. The
    filtered selection proof carries this bound to each descendant.
    In paired 36-board runs, mean query times differed by at most
    3 ms and peak RSS rose by 16 KiB after naming the radix product.

72. Reduce the structural decoder premises to numeric count
    obligations against the residual automaton. Its reference tree
    already uses the native cursor's transitions and acceptance
    rule. An induction also handles rejected subtrees. It converts
    exact canonical suffix masses into the complete decoder
    correspondence premise. The optimized row count and equality
    between the residual and catalog languages remain open.

73. Verify actual native counts at rejected prefixes and short
    suffixes. Rejected prefixes return zero directly, including
    every descendant. With at most four unread bits, the native
    codec uses the residual recurrence directly. The checked
    `2^n` bound ensures its result fits one canonical digit.
    Longer live prefixes still use the row-sweep transfer. In paired
    36-board runs, mean query times differed by at most 4 ms and
    mean retired instructions by under 0.003%. Spaced-workload peak
    RSS increased by 16 KiB and nearby-workload peak RSS held steady.

74. Verify that changing numeric representation preserves the
    unrestricted row transfer. A value-preserving lift, addition
    and scale commute with the actual residue convolution, the
    leading-empty state, the whole row scan and the final lane read.
    The proof specializes to the codec's wide arithmetic at arbitrary
    split radix factors. The direct closed native instance reaches
    the checker's normalization limit. This compares numeric
    backends. Residual-language count correspondence remains open.

75. Implement the split-hole prefix cursor by swapping the cap-role
    bit at the highest-hole row and reusing every other transition
    and count. Bend checks that the swap only permutes the two
    children and that every initialized split prefix has its exact
    continuation count. An independent mask oracle matches all
    prefixes in the two 4×4 buckets. Full-height controls check both
    cap orientations and rejection of the original family witness.
    The two families project to 15,767,203,680,144 exclusions and
    13,106,722,467,637,702 retained IDs on the 10×20 two-hole key.
    That is 0.120154% fewer IDs, with 54 fixed-width bits. A checked
    physical-language bridge and dense codec integration remain open.
    All 59 ordinary entries and both negative controls passed. The
    focused checker also rejected a role step that duplicated one
    child instead of swapping the two.

76. Check the split-hole cursor against its complete-column grammar.
    Both forms of the cursor reuse the same reader proof. On the
    original decoded board, the role swap identifies the cap with
    the designated hole and preserves the other ceiling cell and
    the ordinary height bound. The full-height history law now
    excludes every layout accepted by a split bucket. Structural
    inclusion, pairwise disjointness and mixed-family IDs are open.
    All 60 ordinary entries, both negative controls and the native
    prefix oracle passed. Moving the flip one row up broke the
    checked column proof. The targeted independent verdict reached
    the 10 CPU second limit.

77. Prove the three original and three split buckets are pairwise
    disjoint at every valid prefix. A split bucket rejects the
    original family's full cap. A cap with a hole in the higher
    split bucket's designated row is invalid in the lower bucket.
    This prevents double counting when adding the six exact
    masses. Structural inclusion and mixed-family queries remain
    open. All 61 ordinary entries and both negative controls
    passed. The focused check rejected removing the requirement
    that the two split buckets have distinct ordered hole rows.

78. Measure a candidate with the second hole in an ordinary column.
    The two-cap predecessor proof only needs an ordinary height
    bound. The native projection counts 25,222,165,068,672
    candidate layouts with two holes distributed this way.
    An independent native parity convolution agreed in all
    three buckets. The three families project to 40,989,368,748,816
    exclusions, or 0.312360% of the 10×20 two-hole key, with
    54 fixed-width bits. This key would need to lose 31.360592%
    of its structural IDs to fit into 53 bits. The ordinary-defect
    prefix counter and its catalog correspondence are open.
    All 61 ordinary entries and both negative controls passed.

79. Prove split-hole structural inclusion for the actual 10×20
    catalog and every hole budget of two or more. Each cap is
    20 rows high with 19 cells. Their required occupied rows
    complement each other, and their two odd populations cancel
    in the board parity. The column fold tracks row coverage,
    parity, two holes and the required empty ordinary column.
    It reuses the original catalog acceptance proof. The same
    cap shape witness also serves the disjointness proof. All 63
    ordinary entries and both negative controls passed. Changing
    the inclusion statement to allow only one hole was rejected.

80. Add the opt-in native mixed format for original and split-hole
    exclusions. The mixed cursor sums all six buckets and uses the
    same rank offset and select walker. Bend checks exact distinct
    prefix counts, the structural subset, full-height unreachability,
    reference subtraction and inverse reference rank/select. The
    state-machine partition proof is reusable across filters.
    Native controls cover both split orientations, capacity,
    out-of-range rejection, and round trips at endpoints and near
    excluded layouts. Mixed capacity is 13,106,722,467,637,702
    instead of 13,122,489,671,317,846 for the two-hole key. That
    removes 15,767,203,680,144 IDs (0.120154%) with 54 fixed-width
    bits in both formats. A native capacity sweep at every hole
    budget from 2 through 16 found no bit-width reduction. Native
    endpoint and split rejection controls also passed at budgets
    3, 4, and 8. The mixed exclusion count fits in two radix digits.

    `make codec-cap-mixed-bench` compares the same 36 boards per
    run in A/B/B/A order, on spaced IDs and a window near a split
    exclusion. All eight processes round-tripped every board.
    Build was 3–4 ms after the first structural run (15 ms).
    Process RSS rose by 32 KiB for the spaced inputs and 16 KiB
    for the nearby inputs. Peak memory footprint was 1,556,864
    bytes in each run. Input generation is outside query timing.

    | Workload | Structural encode / decode | Mixed encode / decode |
    | --- | ---: | ---: |
    | Spaced | 1,065–1,066 / 3,978–4,001 ms | 1,065–1,068 / 3,976–3,981 ms |
    | Near split exclusion | 704–705 / 1,775–1,781 ms | 708 / 1,776 ms |

    The observed timing differences were below 1% on these inputs.
    All 67 ordinary entries and both negative controls passed.
    The focused checker rejected replacing one split transition
    with the original transition. The targeted independent verdict
    hit the 10 CPU second limit. Full native-to-reference query
    equivalence remains open, including the base row-sweep count
    correspondence.

81. Verify the native mixed skip walk and natural-number rank
    correction for every valid prefix. The walk's zero-mass
    exit returns a zero offset. A positive branch uses the
    exact zero-child mass and derives the remaining mass by
    subtraction. One generic proof serves the original and
    mixed counters, and rank correction uses the same
    arithmetic in both formats. All 69 ordinary checks and
    both negative controls passed. A mutant returning a nonzero
    skip on the zero-mass exit was rejected. The independent
    BendTT check cannot model the dependent template callbacks
    in this proof. The base row-sweep rank and full native
    digit and decode equivalence remain open.

82. Verify the mixed native selection loop given exact canonical
    structural counts and matching leaf tests, a canonical index
    and a two-digit starting removal count. The proof covers the
    zero-exclusion shortcut and both branch routes, including
    computing the right removal count by subtraction. The original
    format now specializes the same proof. The native codec is
    unchanged. All 71 ordinary checks and both negative
    controls passed. A mutant passing the parent removal
    count unchanged to the right child was rejected. The
    structural row-sweep premises and public ID guard
    remain to be verified.

83. Check the native structural rank against its table using the
    decoder's exact-weight and matching-leaf premise. The rank
    walker now takes a symbolic radix and weight function, with
    the production entry supplying the same radix and row sweep.
    The proof establishes the returned rank's value and verifies
    digit validity with at most one additional digit per bit.
    The public digit allowance and base weight premises still
    need proofs. All 72 ordinary entries, both negative controls
    and the native cap capacity checks passed. The focused checker
    rejected using the one-child weight as the rank offset.
    Independent verdict was blocked by the missing Lean 4.34.0
    toolchain.

    An A/B/B/A pilot used the prior mixed binary and the rank
    refactor on the same 36 boards per run. Spaced encode times
    were 1,065–1,067 ms before and 1,068–1,071 ms after. Near the
    split exclusion they were 704–705 ms and 706–708 ms. Every
    run round-tripped all boards. Decode differences were below
    1% and peak RSS was 16 KiB lower in the new binary on both
    workloads. Warm build times were 3–4 ms, with one 18 ms
    first run of the new binary.

    A separate native projection broadened the same two-cap
    geometry at the two-hole budget to include one-hole words
    and bottom holes that allow all ordinary columns to have
    positive height. Projected mass was 44,118,897,058,944
    (0.336208% of the structural key), far below the 31.36%
    required to drop one bit. This combinatorial estimate has
    no prefix-cursor or catalog proof.

84. Check how much of the board can matter to its last drop.
    Every touched successor column is bounded by the corresponding
    landed lane's height, including placements that clear lines.
    When the ceiling has separated occupied runs the height is
    exact, since a last move into that shape cannot clear.

    A native capacity survey over 323 small-hole keys and 100
    additional full-height keys identified a 20-row, 85-hole key
    requiring just 0.508081% of IDs removed to go from 198 bits to
    197. For 90 holes the threshold is 1.727564% for 199 to 198
    bits. A seeded native pilot drew 1,024 full-height bit layouts
    per key. At 85 holes, 15 of the 117 admitted layouts had no
    full-height predecessor. At 90 holes the result was 22 of 274.

    In the subgroup with all columns at height at least 16,
    keeping only the top nine rows and replacing the bottom
    changed 0 of 73 and 0 of 199 scan results respectively.
    Those subgroups contained 5 and 13 layouts with no parent.
    With a stricter seven-row roof the counts dropped to 0 of
    20 and 1 of 52. The nine-row survey ran in 47.54 s wall,
    47.10 s user and 2.06 MiB peak RSS. These are sample results,
    with no exact mass estimate or bit-width reduction claimed.
    The checked roof height is a necessary condition for a drop.
    Prove that the scan result is independent of the lower
    completion before treating sampled roof classes as exclusions.

    Every sampled no-parent board had a gap separating occupied
    runs in row 19. A prototype that infers one shift per placement
    and replays the restored parent matched the full scanner on
    all 365 sampled boards with this ceiling. Routing the same
    draws through this shortcut used 0.95 s user CPU against
    29.15 s for the full scan. A smaller local test checks sprite
    fit and hard-drop contact inside the touched columns. It ruled
    out 12 of the 117 admitted layouts at 85 holes and 21 of 274
    at 90 holes, with no conflicts with replay. Fit alone found
    six exclusions in each key. Neither prototype supplies
    an exact prefix count or a proved codec exclusion. The local
    fit-and-contact rule is the stronger candidate for a compact
    column automaton.

    All 74 ordinary checks and both standard negative controls
    passed. The focused checker rejected changing the successor
    height law to require an untouched lane. The native survey
    and all three reachability controls passed. The independent
    verdict requires the unavailable Lean 4.34.0 toolchain.

85. Verify the executable gapped-ceiling filter. Its first-lane
    height fixes the shift for each piece, distinct rotation, and
    fitting origin. Actual placement proves the local top fit and
    recovers its parent window by erasing the disjoint sprite.
    Replaying the landing shift in that window proves contact.
    Together with the ceiling gap's zero-clear law, Bend checks
    that every legal arrival passes and every history from empty
    avoids the exclusion. The proof reuses the actual game shape
    catalog, including rotation deduplication and right-wall
    clipping.

    On the original native survey, the checked filter excluded
    12 of 117 admitted layouts at 85 holes and 21 of 274 at 90,
    with zero conflicts against the full-height replay scan.
    A separate native pilot over two 65,536-draw streams found
    908 of 16,303 and 2,170 of 33,108 respectively (5.57% and
    6.55%). These are estimates for the filter, with exact
    compatible-prefix mass and the dense codec still open.

    A separate check of 266,750 admitted layouts compared the
    raw predicate with one keeping only each column's top run,
    capped at four or five cells. Four cells changed 5,508
    results. Five changed zero. A literal Bend witness verifies
    the four-cell mismatch on the full-height two-cap fixture.
    Its left cap's fifth cell supports a vertical I in the local
    test, while its isolated right ceiling cell prevents a
    clearing arrival. This supports using five cells in the
    counted alphabet. Universal agreement still needs a proof.

    All 75 ordinary checks, both standard negative controls, and
    the native roof and reachability probes passed. A contact-reversal
    mutant failed the focused proof. The independent verdict
    reached the 10 CPU second limit.

86. Count structural completions conditional on one complete
    column profile word. Compile each profile into forced bits,
    intersect it with any fixed cells, and multiply row
    polynomials indexed by occupied-cell population. Bend checks
    the row gate and Pascal coefficients, the catalog identity
    equating holes to summed column heights minus population, and
    the final hole and residue test. A 4×4 full enumeration
    independently agrees for the unconstrained profile, both
    assignments to a free cell, a tighter budget and a conflicting
    fixed cell. A 10×20 fixture has exact mass
    17,794,567,279,877,322,299,131,873,025,842,561,024 by a
    separate parity calculation. Its two fixed-bit children each
    have half that mass.

    With an 85-hole cap the same profile has mass
    17,794,407,741,831,208,510,464,983,205,089,632,274.
    Independent polynomial coefficients agree. The 16
    assignments of four free cells partitioned this mass.
    Across 1,024 count calls, the native pilot used 0.62 s
    CPU and 1.52 MiB peak RSS. A mutant allowing full rows
    failed the checked row-gate law.

    Prove that changing cells below a retained slice preserves
    sprite fit when the sprite is contained in the slice, and
    preserves contact height comparisons strictly above that slice
    after erasure. This supplies the per-column proof needed by
    the five-cell alphabet. Attaching its bounds to every canonical
    lane and covering whole search windows remain open. A count
    conditional on one profile gives no total exclusion mass. The
    array correspondence and sum over all excluded profiles still
    need proofs.

    A native pilot computed fit from the height and capped run
    and contact from the floor or one extra occupied cell in the
    run. It agreed with the current executable filter on all
    266,750 admitted layouts. All 78 ordinary checks, both
    negative controls, and the native count probe passed.
    The independent verdict for the upper-slice proof could not
    start without Lean 4.34.0.

87. Prove that on any playable-height board, the executable
    gapped-ceiling exclusion depends only on the height and upper
    five bits of each column. A landed lane is contained in this
    slice, and its contact threshold is strictly above any
    nonzero slice cut. The proof preserves lane fit, comparisons
    against the inferred landing shift, the canonical four-lane
    minimum, placement enumeration and the ceiling-gap check.

    A native pilot pinned one excluded 10×20 board's five-bit
    slices and obtained 113,049,796,047,276,049,766,794,917,694,637,393,343,252
    completions at an 85-hole cap. This is one profile class from
    the native counter. An independent row-pattern enumeration
    agreed. For the same board, pinning only each capped run and
    its first gap gave a class over 54 million times as large.
    That larger class still needs a transfer proof. Exact aggregation
    over all excluded classes and array correspondence remain open.
    All 79 ordinary checks and both standard negative controls passed.
    The focused check also rejected a scratch mutation changing the
    cut from five cells to four. The optional independent verdict
    reached the 10 CPU second limit.

88. Verify that the first gap below a column's top run is enough to
    decide an active aligned lane. The canonical catalog's packed
    lane intervals are contiguous and have no occupied cells below
    their declared bottoms. After a valid shift, a gap in the landed
    interval rejects the actual lane fit. Below the interval, the
    shared retained slice gives the same fit and landing-distance
    comparison after erasure. This reuses the distance proof with a
    variable cut. The next obligation is to derive the slice and gap
    from the executable profile reader and lift this lane result to
    the full board predicate.

    All 80 ordinary checks and both standard negative controls passed.
    A scratch proof of contiguity for a fabricated lane missing its
    interior row was rejected. The optional independent verdict
    requires Lean 4.34.0, which was unavailable for this check.

    A native pilot bucketed 524,288 seeded draws by their minimum
    column height at the 10×20, 85-hole key. Of 65,739 admitted
    samples, 3,573 were excluded. Restricting exclusions to board
    minimum column heights of 19, 18 and 17 retained 9, 225 and 873
    exclusions, respectively (0.0137%, 0.3423% and 1.3280% of
    all admitted samples). The existing estimate-to-bit threshold
    is 0.508081%. For the height-17 subset the five-cell board
    law bounds the exclusion decision to the upper eight rows. The
    lower twelve rows have identical structural row factors across
    profiles for a given prefix, so an exact upper-band count can
    reuse their contribution. The pilot provides sampling evidence
    and the subset's exact mass remains open.

89. Build lower-row coefficients once for each prefix of a board
    whose columns all extend above the cut. Query them for each
    upper hole and occupied-cell group, then sum the products of
    upper and lower multiplicities. Bend verifies that the split
    budget and cell residue preserve the original acceptance test
    and the wide product has the exact natural value. A native
    boundary test hit the compiler's 48-bit immediate limit when
    used as a single limb multiplier. Splitting each 37-bit digit
    into 11-bit chunks kept the intermediate calculations in range.

    The native join agrees with enumeration of all 65,536 layouts
    at 4×4. It found 2,488 completions at a ten-hole cap, with
    1,388 and 1,100 in the two assignments to a lower fixed bit.
    At three holes it found 192. The 10×20 lower-row exercises
    agree with exact independent polynomial coefficients for each
    parity at an 85-hole cap. The test also rejects a contradictory
    prefix, returns zero above budget and checks a 185-bit product.
    On a sampled excluded 10×20 roof, fixing all top-eight cells
    gave 31,011,894,081,729,429,635,262,629,583,166,250 lower
    completions. The segmented count, direct profile count, and
    independent row-pattern calculation agreed, including both
    assignments of a lower cell. Varying six upper cells below
    their columns' top five bits produced 64 roof classes. In a
    native A/B/B/A pilot, both methods returned the same sum over
    1,024 class queries. Rebuilding each class took 0.59 s CPU
    and 9.916 billion instructions. Reusing the lower table took
    under 0.01 s CPU at the timer's resolution and 56.4 million
    instructions. Peak memory footprint was 1.14 and 1.20 MiB,
    respectively. This measures the count after fixing the
    upper class and excludes aggregation and rank/select.

    The aggregate upper counter, array transfer proof and dense
    rank/select for this subset remain open. All 82 ordinary checks,
    both standard negative controls and the native probes passed.
    Dropping the upper occupied-cell contribution from the residue
    test failed the focused proof. The independent optional verdict
    could not run without Lean 4.34.0.

90. Prove upper-eight invariance for playable boards whose ten
    columns are all at height 17 or higher, then count excluded
    10×20 completions using only the upper-byte choices for each
    column-major prefix. The reference counter checks row coverage,
    full rows and the actual roof predicate on the upper
    representative, and passes the spectrum by holes and parity
    to the shared lower counter. Bend checks that visiting two
    groups of choices sequentially threads exactly the same
    accumulator as visiting their concatenation.

    At an 85-hole cap, an independent direct scan of all 1,048,576
    choices for the final column gave 323,602 excluded completions
    after nine fixed columns. The two next-bit counts were 155,289
    and 168,313. The upper producer matched all three and returned
    exact zero for an incompatible tall-column prefix. At eight
    fixed columns it counted 45,325,991,820 exclusions in 0.53 s CPU.
    At 144 fixed bits it counted 2,523,148,557,947,938 exclusions
    in 8.38 s CPU with a 1.23 MiB peak memory footprint. Both
    145-bit prefixes summed to the parent count. These are fixed
    prefix workloads. The empty prefix is deferred by the leaf
    allowance. Its raw Cartesian product has 240^10 choices.
    There are only 64 distinct height and upper-five-bit symbols
    per column, and placement windows span at most four columns.
    A full count still needs to combine equivalent partial words
    while preserving row coverage and the canonical prefix order.
    An A/B/B/A scratch pilot with the first seven columns fixed
    memoized roof decisions by the three remaining height and
    upper-five-bit symbols. At 144 fixed bits both paths gave the
    same count. The cached path used 0.10 s CPU and 1.76 billion
    instructions, versus 8.23–8.43 s and 122.06 billion for the
    guarded reference. Peak memory footprint was 3.27 MiB versus
    1.22 MiB. This pilot shares classification work for a fixed
    left context. Full-state aggregation remains open.

    All 85 ordinary checks, both standard negative controls and
    the native probes passed. A scratch mutation that counted an
    empty choice list as a leaf failed the split law. The independent
    verdict did not run because Lean 4.34.0 is unavailable.

91. Compile the canonical roof candidates by origin and check
    each four-column window when its last column arrives. The
    compiled plan agrees with the original scan at each origin,
    and any hit allows a branch to stop. Bend verifies that
    scanning the ten origins gives the original candidate result,
    that the rolling sequence including the three padded right-wall
    windows matches it, and that four ceiling states detect exactly
    a second occupied run. A separate law checks that accumulating
    only cell parity preserves the upper residue after each column.

    The native upper counter now keeps three columns, the ceiling
    state, row coverage and intersection, holes, and cell parity.
    It reproduced the direct fixture and both next-bit counts.
    A/B/B/A on the 144-bit prefix returned 2,523,148,557,947,938
    for every run. CPU time was 8.43–8.48 s for the guarded
    reference and 1.67 s for the rolling counter, with the same
    1.22 MiB peak memory footprint. At seven complete columns,
    the rolling counter and the earlier fixed-context cache both
    returned 34,920,648,410,017,019. The rolling run took 17.21 s
    CPU with a 1.23 MiB peak, and the cache took 2.70 s CPU with a
    3.27 MiB peak. Counting still uses the bounded branch traversal.
    Exact state merging and the empty prefix count remain open.

    All 86 ordinary checks, both standard negative controls and
    the native probes passed. A scratch mutant that dropped the
    origin-9 wall check failed the rolling proof. The independent
    verdict reached the 10 CPU second limit.

92. Count rolling upper cursors in two bounded hash tables,
    adding the multiplicities of paths arriving at the same
    complete state. Table slots are capped at three-quarters
    occupancy and 128 probes per insertion. A separate allowance
    charges outgoing byte transitions. Exhaustion returns
    `Deferred`. Geometry representatives keep the exact column
    height and upper five bits, while row coverage, holes and
    parity still observe each original byte.

    Bend checks that a successful state comparison gives full
    cursor equality, that every selected representative meets
    the existing roof equivalence premises, and that weight
    addition preserves counts for all continuations of a cursor.
    Native fixtures exercise an actual merge of two different
    bytes, a forced hash collision, both resource cutoffs, and
    the previous eight- and nine-column prefix counts. A mutant
    omitting cell parity from equality failed the cursor law.

    On the seven-column prefix, both raw and normalized hashes
    returned 34,920,648,410,017,019. Normalization reduced the
    largest table from 44,032 to 13,184 states and transitions
    from 10,625,527 to 3,202,807. CPU time was 18.67 s raw and
    5.88 s normalized, with roughly 33.4 MiB peak footprint
    for either. The earlier streamed reference used 17.21 s
    and 1.23 MiB. The six-column prefix deferred after
    1,946,776 transitions and 765,064 states at depth 20.
    The empty prefix deferred after 159,733 transitions and
    92,684 states at depth 17. Raising the probe allowance to 512
    in a scratch run still deferred both cases at the load limits
    of 786,432 and 98,304 states. A separate scratch grouping of
    equal geometry choices kept the seven-column result and state
    count and reduced CPU time to 4.41 s. It left layer width
    unchanged. The count for broad prefixes, complete array
    correspondence, and bit-width savings remain open. All 88
    ordinary checks, both negative controls and the native probes
    passed. The optional verdict could not start without Lean
    4.34.0.

93. Index roof layers by geometry and carry the exact hole and parity
    counts in sparse bins. The two layers each cap the number of
    occupied slots, the number of bins and the length of a probe.
    The transition fuel remains separate. Terminal rejects skip
    the coefficient shift.

    Bend checks key equality, the projection of each window and
    successor, agreement of the full and projected terminal tests
    under the hole cap, and parity agreement with the cursor.
    It also checks the sum and shift of every coefficient for
    arbitrary lists of bins. Native controls cover equal-key
    insertion across different hole counts and parities, a forced
    collision, and all three storage and work cutoffs in the fixture.

    For the seven-column prefix, both versions returned
    34,920,648,410,017,019. Transitions fell from 3,202,807 to
    845,047. Peak keys fell from 13,184 to 3,456 with 13,184
    peak bins. Paired native runs used 5.82–5.91 s user CPU
    before and 1.82 s after, with 33.4 and 34.3 MiB peak
    footprint respectively.

    The six-column prefix returned 12,908,185,896,768,686,282,195
    in 53,959,926 transitions, with 220,672 peak keys and
    1,158,144 peak bins. It used 97.89 s user CPU and about
    343 MiB peak footprint. Fixing the next bit to zero and one gave
    7,519,658,187,188,893,369,438 and 5,388,527,709,579,792,912,757,
    which sum to the unsplit count. This is a native partition
    check on the fixture. The empty prefix still deferred at
    depth 17 after 216,237 transitions, and at depth 20 after
    1,733,750 transitions with 763,381 peak keys and about
    344 MiB peak footprint. A general proof of the native
    arrays and prefix counts, the retained codec and any
    bit-width savings remain open. All 89 ordinary checks, both
    built-in negative controls and the native suite passed.
    Bend rejected scratch mutants that removed the parity
    swap or dropped the right odd coefficient. The optional
    verdict requires the unavailable Lean 4.34.0 kernel.

94. Replace the geometry's five-bit slice with a guarded capped top run.
    A column keeps its height and up to five consecutive filled cells
    from the top. Each check compares geometric fit and, when the lane
    fits, the residual drop distance relative to the proposed shift.
    The original column is used when the check fails. Bend checks
    coverage of all canonical shape lanes and all possible shifts,
    then applies the checked per-lane equality to the original window
    candidate test. The unmodified byte still determines the row
    observations and the hole and parity charges. The guard passed
    all 240 upper-byte options in the native fixture.

    The six-column result stayed 12,908,185,896,768,686,282,195.
    Transitions fell from 53,959,926 to 1,393,686 and CPU time from
    97.89 s to 2.32 s under the same table depth. Peak footprint
    fell from about 343 to 261 MiB. The seven-column fixture stayed
    exact and fell from 1.82 to 0.22 s CPU. The three-column
    fixture, with 60 fixed bits, returned
    7,213,751,262,199,923,152,454,759,722,830,871,403,514 in
    15.75 s CPU at depth 18 using about 117 MiB peak footprint.

    The empty prefix still deferred at depth 17. In a depth-20
    experiment it used 16,997,894 transitions before it reached
    the default bin budget. Raising that budget from two to six
    bins per table slot in scratch reached the 140 s CPU cutoff
    at about 903 MiB peak footprint. Both first-bit shards also
    reached the 155 s CPU cutoff, at about 880 and 784 MiB.
    Neither returned a count.

    A scratch pass evaluating placement eligibility once per
    representative and then threading all its original byte
    choices kept the three-, six- and seven-column counts.
    The three-column query used 12.62 s CPU against 15.75 s for
    the checked-in path. This pilot leaves the table and bin
    limits unchanged and the grouped path remains experimental.

    All 90 ordinary checks, both built-in negative controls and the
    native fixtures passed. Bend rejected scratch mutations
    that bypassed the guard or identified two distance outcomes.
    The optional verdict reached the 10 CPU second limit. Lean
    4.34.0 is also absent from the installed toolchains. The global
    exact count, native array correspondence, retained ID path
    and bit-width savings remain open.

95. Check a placement once per column representative and retain the
    original byte choices under it. Bend checks that summing any
    contribution of a representative and labeled byte gives the
    same total before and after grouping. It separately checks the
    byte count stored for fuel accounting. The runner can set a
    separate limit on bins while using bounded table depth and fuel.

    Native fixtures and the three-, six- and seven-column counts
    agreed with the previous counter. The three-column case fell
    from 15.75 to 12.70 s CPU with about 117 MiB peak footprint.
    A scratch alternative further combined repeated charges once
    both row summaries had reached their final values. It matched
    these fixtures and used 4.71 s CPU on the three-column case.
    That alternative has no checked equivalence yet.

    The 10×20, 85-hole empty-prefix run at depth 20 and eight bins
    per slot reached 258,603,361 transitions in 461.75 s CPU. Its
    last successful insertions held 734,607 keys and 8,388,600
    bins, just below the bin limit. The process used about 1.7 GiB
    peak footprint and returned `Deferred` with no exclusion
    count. The current structural counter put the exact 197-bit
    break-even removal at
    1,025,780,179,502,606,932,482,784,892,578,127,985,167,081,899,956,088,477,932
    IDs, approximately 0.508081% of structural capacity. The
    retained capacity and fixed-width savings remain open.

    Two depth-21 scratch runs each allowed 16,777,216 bins per
    layer and two billion transition units. The grouped baseline
    reached its 1,200 CPU second limit at about 2.59 GiB maximum
    RSS. The alternative with combined charges reached its 900 CPU
    second limit at about 2.18 GiB maximum RSS. Neither returned a
    count. A separate Bend check proved that multiplying every
    weight by the multiplicity preserves the hole and parity index.
    The proof for combining raw-byte contributions in that shortcut
    is still open.

    All 91 ordinary checks and the native suite passed. The
    grouping and fuel laws rejected scratch mutations that
    dropped a byte or failed to increment the group size. The
    optional kernel check requires the unavailable Lean 4.34.0.

96. Remove upper-row summaries from the roof count and restore their
    constraints through separate masked passes. The relaxed keys
    keep the placement windows and the separated-run state. Bend
    checks the projection, terminal gate, weighted union bound,
    exact one-row subtraction, and the retained capacity interval.

    For the 10×20, 85-hole key, two native variants agreed on the
    relaxed total and all 16 individual row penalties. Summing the
    penalties and subtracting gives the exclusion interval
    `[2640022314062339204852346414304571444106051511907937037898,
    2687751078054447963528337624884949834827512441368223754272]`.
    Both endpoints put the retained count at a minimum fixed-width
    size of 197 bits, down from 198. The removal fraction lies
    between 1.307634% and 1.331275% of the structural count.
    The serial `roof-bound` command reproduced the interval in
    294.48 s user CPU with about 239 MiB peak footprint. A scratch
    variant combining identical charges completed the 17 native
    queries in 114.01 total user CPU seconds.

    Bend checks that combining the prefix masks and uniform-row
    masks accepts the intersection of their byte sets. The exact
    row-correction recursion agrees with the existing eight- and
    nine-column prefix fixtures, which return 45,325,991,820 and
    323,602. The charge-combining variant also matches the three-
    and six-column counts in 4.37 s and 0.39 s CPU. The two children
    of the three-column prefix sum to the exact parent count.

    The charge-combining prototype completed the exact empty-prefix
    correction in 579.59 s CPU at about 200 MiB peak footprint. It
    reported an exclusion count of
    `2640471081675413486930183749282820986927611683106221099012`
    and a retained count of
    `199252564630200977888297862685940632313514844439698971791592`.
    The checked-in `roof-exact` separately reproduced both integers
    in 786.51 s CPU with approximately 201 MiB maximum RSS. The
    count falls inside the independently reproduced interval and
    removes 1.307856% of structural capacity. This completes the
    native empty-prefix count for this family and key.

    A separate scratch run reused the same upper spectra and
    applied lower-row coefficients for three hole budgets. Native
    capacity arithmetic returned these intervals.

    | Hole cap | Excluded share | Structural bits | Retained bits |
    | --- | --- | --- | --- |
    | 84 | 1.203725–1.226307% | 197 | 197 |
    | 85 | 1.307634–1.331275% | 198 | 197 |
    | 90 | 1.866152–1.896051% | 199 | 198 |

    All 92 ordinary checks, both built-in negative controls and
    the native suite passed. Focused mutants omitting a penalty or
    erasing the ceiling run state failed checking. Independent
    kernel verification requires the unavailable Lean 4.34.0.
    Native masked-array and prefix correspondence, the dense
    retained format, and setup and round-trip throughput for that
    format remain open.

97. Add the opt-in wide roof ID format. The shared branch asks
    for one exact exclusion count and derives the other child by
    subtraction. The checked branch law covers the runtime guards,
    both right-child counts, and their digit bounds. The retained
    subtraction law uses the same arithmetic for a prefix's ID
    capacity. Both laws assume exact canonical input counts.

    Use direct upper-byte enumeration for at most 65,536 candidate
    assignments within fuel. In the row-correction path, skip
    penalties for uniform rows contradicted by an already fixed cell.
    The original correction and small direct counter still agree on
    the nine- and eight-column fixtures.

    `make codec-roof-dense` checks the nine-column prefix at the
    10×20, 85-hole key. Of 407,356 structural layouts, 323,602
    are excluded and 83,754 retained. The first and last IDs
    round-trip, the all-occupied final column has ID 83,753, and
    the excluded board and out-of-range and noncanonical IDs
    are rejected. Inconsistent arithmetic and fuel exhaustion yield
    their expected outcomes. A scratch mutant that used the entire
    structural count as the right-child count failed the branch proof.

    The native A/B/B/A benchmark used the same six boards on each
    side, with four runs per format. The nearest prefix fixes nine
    columns. The wider prefix fixes eight; its measured boards
    share the same ninth column, with three low and three tall final
    columns. All batches round-tripped.

    | Fixed columns | Format | Setup | Encode six | Decode six | Max RSS |
    | --- | --- | ---: | ---: | ---: | ---: |
    | 9 | Structural | 0 ms | 0 ms | 1 ms | 1.78 MiB |
    | 9 | Roof | 0–1 ms | 4–5 ms | 5 ms | 1.94 MiB |
    | 8 | Structural | 0–1 ms | 2–3 ms | 3–4 ms | 1.84 MiB |
    | 8 | Roof | 112–113 ms | 718–721 ms | 719 ms | 1.97 MiB |

    Timings use machine-clock millisecond resolution. Max RSS is
    the largest process peak across each set of four runs. This
    measures prefix-local queries. The main observed cost is repeated
    exclusion counting as the query walks through the wider prefix.
    Full-root query costs and universal rank/select correspondence
    remain open. All 94 ordinary checks, both negative controls, and
    the roof native suites passed. The independent verdict needs
    Lean 4.34.0. Receipts are in `artifacts/codec/roof-dense/`.

98. Route intermediate products through the existing merged
    counter before falling back to row correction. Keep direct
    enumeration for products up to 1,024. The two first-bit
    children of the eight-column fixture agree with independent
    direct counts of 29,191,975,877 and 16,134,015,943. Their sum
    is 45,325,991,820.

    The same A/B/B/A six-board workload at eight fixed columns
    took 9–10 ms to prepare, 177–178 ms to encode and 176–178 ms
    to decode. Relative to the direct backend in iteration 97,
    preparation was about 11× faster and queries about 4× faster.
    Maximum RSS rose from 1.97 MiB to 2.25 MiB. At nine fixed
    columns, setup took 1 ms and each batch took 4–5 ms at
    1.95 MiB maximum RSS. The eight-column structural baseline
    still took 2 ms to encode and 3–4 ms to decode. The repeated
    prefix queries dominate the cost and no full-root latency
    follows from this fixture. On one profiled path, the first
    eight zero-child queries took 21 of 30 ms. See
    `medium-bench.log` and `walk-profile.log` in
    `artifacts/codec/roof-dense/`. All 94 ordinary checks, both
    negative controls, and both roof native targets passed.

99. Check the complete native encoder and decoder against the
    same retained reference. The two walks share a recursive
    interval and leaf invariant. The fork proof derives the branch
    decision and retained weight from an exact zero-child receipt
    and canonical parent counts. It takes evidence for both child
    walks. The decoder proof covers every canonical ID, including
    IDs outside the public capacity. The encoder proof covers both
    missing words and the numeric value of each returned ID.

    The native code skips subtracting a zero offset when selecting
    the zero child and skips adding zero when ranking that child.
    Four runs on each side of the eight-column benchmark had
    overlapping timings (176–180 ms for each six-board batch)
    and at most 2.27 MiB maximum RSS. Recounting prefixes remains
    the dominant cost on that workload. In isolated scratch
    checks, changing the selected right bit or dropping the
    right child's rank offset failed the relevant proof.

    The exhaustive native fixture fixed 186 bits and compared all
    16,384 completions to the direct catalog and roof predicates.
    It checked rejection for every omitted suffix, and both the
    expected consecutive rank and the decoded word for each of the
    2,036 retained suffixes. The reported capacity was 2,036,
    with zero disagreements in 12.85 s wall and 1.97 MiB maximum
    RSS. Run `make codec-roof-dense-exhaustive`. Native receipts
    are in `artifacts/codec/roof-dense/` under `walk-*.log`.

    At seven fixed columns, a separate six-board probe took
    134 ms to prepare, 3.62 s each to encode and decode, and
    18.31 MiB maximum RSS. The structural probe took 2 ms, 25 ms,
    and 43 ms, respectively. Prefix counting remains the cost
    center as fewer columns are fixed.

    A scratch Bend law checks that the adaptive counter gives zero
    exclusions at prefix `0000` for every hole cap and fuel at
    10×20. The prefix means the first column is shorter than
    17 and occupies the first contiguous ID interval. At hole
    cap 85, the structural counter puts 8.6318203% of the whole
    structural ID space in this interval. The two counts used
    0.24 s user CPU at 1.97 MiB maximum RSS. Both interval
    endpoints decoded to the same boards as the full structural
    codec and re-encoded to their original IDs. The three queries
    per endpoint took 33.92 s total user CPU at 2.42 MiB maximum
    RSS. This is a candidate shortcut for leading full-root IDs.
    The measurements and scratch law are retained with the other
    native receipts.

    The full retry passed all 96 ordinary checks and both negative
    controls. An unchanged cap-rank proof hit the CPU limit on the
    first suite and passed on its standalone retry. The two roof
    native targets and exhaustive audit passed. Independent kernel
    verification requires the unavailable Lean 4.34.0.

    These laws need corresponding prefix counts and terminal
    decisions for the actual plan. Universal native counter
    correspondence and an eleven-digit bound on encoder output
    remain open.

100. Open the first full-board interval without running the roof
     counter. Its prefix is `0000` in the established column-major,
     top-first order. The new root handle can encode and decode
     inside the interval before preparing the full dense plan.
     The full plan remains available lazily using the caller's fuel
     and can be retained with `warm`.

     Bend checks that the exclusion counter returns exact zero for
     the prefix at every hole cap and fuel and that the optimized
     setup returns the same plan as ordinary dense preparation at
     that prefix. With the established suffix readiness conditions,
     the native operations give the root reference assignments
     throughout the interval. The upper-bound branch passes
     the original canonical ID to the full decoder. A scratch
     mutation that prepended a one in place of the first zero
     failed the ordering proof.

     The 85-hole native fixture opened in 250 ms at zero roof fuel.
     It matched both interval endpoints against the full structural
     codec, re-encoded their original IDs, and sent the exact cut
     and a word outside the prefix to the deferred full counter.
     It also rejected noncanonical digits and an unsupported shape.
     The interval holds 8.6318203% of structural IDs at this key.
     The isolated probe opened in 247 ms and reached 2.47 MiB
     maximum RSS. Decoding ID zero took 7.76 s. The last ID
     took 5.77 s each to encode and decode. Structural counting
     still dominates near the full root. All 98 ordinary checks,
     both negative controls, and the native endpoint entry passed.
     Receipts are in `artifacts/codec/roof-leading/`.

101. Decode ID zero in the leading interval using the ordinary
     rank of the all-zero suffix. When that rank is zero, the
     checked reference rank/select inverse gives the requested
     word. A missing, deferred, unsupported, or nonzero rank
     leaves the ordinary suffix decoder in charge. The native
     leading selection theorem still holds for every canonical ID.

     On the same 85-hole endpoint workload, decoding ID zero
     went from 7,761 ms to below the timer's 1 ms resolution after
     opening. Open time was 248 ms and the last ID took 5,747 ms
     to decode and 5,769 ms to encode. Maximum RSS was 2.59 MiB
     across the isolated run. The last-ID latency still reflects
     repeated structural counting. All 98 ordinary checks, both
     negative controls and the native leading target passed. The
     wrong-word mutation failed the zero recovery proof.

102. Close the public encoder digit budget under the existing
     interval and capacity premises. The native rank walk
     preserves canonical digits with one extra slot per traversed
     bit. The reference puts every successful rank below the
     retained capacity, so a checked digit comparison reduces the
     loose arithmetic bound to the public eleven-digit limit.
     Both inverse laws now use the actual native entry points.
     Under the same premises, decode recovers every admitted
     board from its rank and encode recovers the original
     canonical digits of every decoded ID. Canonical digit
     comparison proves equality of the representations from
     equality of their numeric values. The remaining obligation is
     to build those premises for every prefix of an actual native
     plan. A scratch law checks that intersecting any two masks
     filters the existing upper-byte options by the new mask,
     with byte order and weights preserved. The proof is in
     `artifacts/codec/roof-leading/MaskRefinement.bend`.
     The full retry passed 99 ordinary checks and both negative
     controls after an unchanged roof proof hit the CPU limit.
     That proof also passed its standalone retry. Native leading
     and exhaustive suffix checks passed. Independent kernel
     verification requires the unavailable Lean 4.34.0.

103. Connect production roof prefix masks to physical board
     observations. The native splitter consumes exactly the
     supplied top-first bits of each column and hands the next
     column the remaining suffix. Its required and forbidden
     masks accept exactly those observations on the full board.

     The packed mask test factors at any row, including the cut
     after row 11 used by the native upper and lower counters.
     The lower coefficient builder sees exactly the forced and
     free cell counts obtained by reading the physical row.
     Intersecting an upper mask with another mask filters the
     existing bytes, preserving order and weights. The actual
     row-correction schedule applies this operation to each
     column, including conflicting or vacuous masks. These laws
     connect inputs to the counter. The histogram updates and
     weighted coefficient accumulation still need universal
     correspondence. A one-row displacement in the
     splitter and a dropped forbidden mask in the row schedule
     both failed their corresponding checks.

     A scratch A/B/B/A run reused and refined the option lists
     during row correction at the seven-fixed-column fixture.
     All four runs round-tripped the same six boards. The
     baseline took 3,605–3,615 ms to encode and 3,604–3,655 ms
     to decode. Incremental filtering took 3,590–3,610 ms
     and 3,598–3,605 ms. Retired instructions remained within
     0.03% and maximum RSS was about 18.3 MiB. The measured
     instruction counts did not justify adopting the prototype.
     All 100 ordinary checks and both negative controls passed.
     Receipts are in `artifacts/codec/roof-prefix/`.

104. Connect the upper row partition to the executable wide
     correction. For a single row, exact canonical receipts
     for the relaxed, empty, and full counts give an exact
     canonical mixed-row count. Bend checks that the two
     penalty counts add within the relaxed total, that the
     native range guard accepts, and that wide subtraction
     returns the reference mixed-class weight. The mutation
     that omitted the full-row penalty failed the proof.

     The production wrapper uses the same native radix. The
     proof parameterizes it to reason about each limb without
     expanding the large radix. The upstream histogram and
     coefficient proofs must still establish that the native
     receipts describe the intended weighted class at every
     recursive restriction.

     All 101 ordinary checks and both negative controls
     passed. The native count fixtures passed, and exhaustive
     dense rank/select across the 14-bit suffix retained
     exactly 2,036 boards with zero failures. The independent
     kernel verdict requires Lean 4.34.0, which is unavailable
     here. Receipts are in `artifacts/codec/roof-prefix/`.

105. Check the shared native histogram deposit. The proof
     shows that reading a bin returns the original table
     and its old value, and that adding a contribution
     rewrites only the selected leaf. The checker rejected a
     mutation that wrote the deposit to the neighboring bin.

     The law uses the native masked address. Proving the
     coefficient ranges and lifting the update through both
     loops are separate steps. An attempted direct
     specialization of the generic proof with the large
     fixed digit radix exceeded Bend's normalization stack.
     All 102 ordinary checks and both negative controls passed.
     Receipts are in `artifacts/codec/roof-prefix/`.

106. Verify the direct upper histogram's terminal deposit and
     the address arithmetic shared by the small counting
     arrays. Every candidate byte under any prefix masks carries
     at most seven holes. Advancing the cursor through at most
     ten bounded bytes therefore spends at most 70 holes. The
     terminal guard supplies the tighter configured cap, and an
     accepted completion increments the masked leaf for its
     reserved hole and parity address. The complete small address domain checks the
     native depth calculation for up to 201 requested slots and
     the selected logical position at all depths through eight.
     The actual allocator builds a perfect tree and its size
     agrees with the routing width. Mutations that dropped
     parity or incremented the slot index failed checking.
     The word traversal and weighted merge still need to lift
     these local results through their loops.

     A scratch lower-cache prototype replaced repeated suffix
     scans with one reverse pass at the row residue stride.
     It matched the native band fixtures, and all four runs of
     the 85-hole seven-fixed-column benchmark round-tripped the
     same six boards. Baseline encoding took 3.67–3.81 s and
     decoding took 3.65–3.74 s. The prototype took 3.74–3.78 s
     and 3.75–3.80 s, respectively. Retired instructions fell
     by 0.04% and peak RSS was 18.30 MiB on both sides. Those
     results did not justify adopting the prototype.

     A second prototype tracked the first and last occupied
     hash slot in each merge layer and skipped the empty ends
     in the same scan order. The merge fixtures passed, including
     the exact prefix counts and the table and transition budget
     cases. On the same seven-column A/B/B/A workload, encode
     fell from 3.65–3.66 s to 2.85 s and decode from 3.64–3.65 s
     to 2.85 s. Retired instructions fell by 24.4% and peak RSS
     stayed at 18.31 MiB. Native exhaustive rank/select
     checked all 16,384 suffixes and retained 2,036 with zero
     disagreements. A scratch Bend law checks that padding the
     ordered slot fold with empty entries leaves the result
     identical. Adoption still requires tying the occupied
     span and native array scan to that fold.

     The new entries passed under the existing per-entry limits.
     Across the full run and retries, 98 of 103 ordinary entries
     and both negative controls passed. The unchanged roof board,
     top and class entries and cap rank and select entries hit
     the CPU limit. Three other timed-out entries passed when
     retried with concurrent Bun JIT disabled. The independent
     verdict remains pending on Lean 4.34.0. Receipts and scratch
     sources are in `artifacts/codec/roof-prefix/`.


107. Use the occupied span in the production merge counter.
     Each layer tracks the inclusive first and last occupied
     address. Inserting a new slot covers it and preserves the
     bounds for previous writes. Replacing an existing bin
     keeps that span. The scan traverses the same increasing
     addresses between those endpoints. Bend proves the exact
     native equality with the full scan given read witnesses
     for the open ends and the interior, including the final
     budget and cutoff status. It also checks that the actual
     fresh layer supplies all-open read witnesses. Deriving the
     witnesses after arbitrary native writes is still open.

     Native count and rank/select fixtures passed. The merged
     singleton span stayed at its one address and a collision
     at the last slot wrapped to the first, covering both.
     The 14-bit exhaustive suffix fixture retained 2,036
     boards with zero disagreements. Mutations that changed
     the starting address or used the wrong lower bound failed.

     A/B/B/A on the final code used the same six boards at the
     10×20, 85-hole key with seven fixed columns. Encode fell from
     3.54–3.55 s to 2.76 s per batch and decode from 3.54 s to
     2.78–2.79 s. Retired instructions fell by 24.6% and peak RSS
     was about 18.34 MiB on both sides. Setup took 131–143 ms
     before and 115–128 ms with the span. The separate six-fixed-
     column merge count fell from 1.70 s to 1.48–1.49 s user CPU,
     with about 262 MiB peak RSS on both sides. Its exact count,
     transition use and peak table size matched byte for byte.
     Both children and the bounded root cutoff also matched.

     All 104 ordinary Bend checks and both negative controls
     passed. Native fixtures and benchmarks are recorded in
     `artifacts/codec/roof-prefix/`.

108. Prove exact observations before and after native array writes.
     The actual `Array.set` replaces exactly the selected leaf.
     The actual histogram deposit applies its combine function at
     that leaf. Reads of other leaves retain their previous values
     and both writes preserve the runtime array width. The laws
     cover arbitrary native addresses, including indices that
     alias under the array mask. The proof builds a reusable
     immutable tree view while the runtime uses the affine array.
     The logical position proof must still cover the full supported
     merge depth before these laws can establish all-open extremes
     for every constructed layer.

     All 105 ordinary Bend checks and both negative controls
     passed. A scratch mutation that reversed the value rule for
     matching and distinct leaves failed the pointwise proof.
     Receipts are in `artifacts/codec/roof-prefix/`.

109. Verify native logical routing symbolically through depth 31.
     For every 32-bit input, masking produces a position inside
     the tree. The native scan chooses that numeric position.
     An in-range input keeps its value through masking. On a
     perfect array, two in-range addresses reaching the same
     leaf must have equal numeric positions. The allocator
     supplies a witness of perfect depth, and the recovered
     width agrees with that depth.

     The argument splits an address at the next high bit.
     The left step keeps the reduced word. The right step
     subtracts exactly the half-width and adds that offset
     to the logical position. This replaces the older finite
     proof enumerating address positions through depth eight.
     The requested-slot allocation check still covers 201 slots
     separately. Native sets and histogram deposits preserve the
     perfect-tree witness. The merge-layer invariant must still
     establish the actual layout and probe address bounds and
     carry the read witnesses through successive writes before
     applying the scan proof end to end.

     The focused check fell from 5.88–6.77 s wall time to
     0.93–0.96 s in an interleaved comparison. The final module
     checked in 0.95 s. An isolated mutation adding one to the
     right-branch offset was rejected. All 105 ordinary entries
     and both negative controls passed across the default check
     and retries. The initial check hit the 10 s CPU limit on
     the merge module, and the continuation hit it on the
     aggregate examples. Both entries passed within the same
     limits on retry. Receipts are in `artifacts/codec/roof-prefix/`.

110. Verify the production merge layout and wrapped probes.
     For each depth through 31, the layout has exactly the
     corresponding power-of-two capacity and low-bit mask.
     Both the shared seed address and the insertion loop's next
     probe are in range, including a probe started at an arbitrary
     native word. The supported counter uses depths one through 20.
     An isolated mutation that removed the next-probe mask failed
     the exact bound. The native collision, aggregation, capacity
     and exact-count fixtures passed. The six-fixed-column run
     reproduced its count, transition tally, and peak table size
     byte for byte. The suite passed all 106 ordinary checks
     and both negative controls after an isolated retry of the
     aggregate examples under the same CPU limit. Receipts are
     in `artifacts/codec/roof-prefix/`.

111. Establish open reads at the edges of native merge layers.
     A fresh layer reads open everywhere. The actual seeded layer
     reads open at every in-range address outside its singleton
     span. For a successful insertion, an in-range address outside
     the widened span is distinct from the edited address and was
     also outside the previous span. Its previous open read is
     preserved. Replacing coefficients at a covered address
     preserves open reads outside the unchanged span. These laws
     use actual `Array.get`, `place`, and `replace_weights`; the
     immutable array snapshot occurs only in the proofs.

     A used probe observed in an in-range slot must be covered
     whenever all outside observations are open. The full probe
     loop still needs to supply its prior open-read witnesses.
     A checked scratch model builds a reusable certificate of
     outside-open reads from an actual fresh layer and looks up
     the certificate at any in-range U32 address. It also checks
     how to collect consecutive open-read witnesses from a
     certified pointwise rule. Preservation across complete
     layer construction is still open.

     The native collision, exact-count and cutoff fixtures give
     the same output as iteration 110. The six-fixed-column
     count and work receipt also match. The proof rejected a
     mutation that wrote to the address after the recorded slot.
     All 107 ordinary Bend checks and both negative controls
     passed. Receipts are in `artifacts/codec/roof-prefix/`.

112. Verify the open-read certificate through the native probe loop.
     A fresh layer supplies a reusable certificate that each
     covered offset is either inside the span or reads open.
     Native address recovery allows this certificate to be used at
     any in-range probe. In an occupied slot, the exact native
     read and the certificate prove coverage when joining weights.
     A collision with a different key makes no write and recurses
     to the bounded next address. An empty slot uses the existing
     insertion law. Fuel exhaustion gives no layer. Together
     these cases preserve each read outside a successful result.
     The whole-table theorem gathers those results at every
     address, reusing the input shape and span bounds as proof
     data. Successful insertion preserves the perfect array
     shape and span bounds alongside the read certificate. The
     actual seed supplies the combined invariant, and fresh
     allocations supply the base open reads. A checked scratch
     proof extracts leading and trailing open ranges from the
     certificate and collects exact interior reads from the
     native array. The full layer-construction induction and
     composition with the scan equality remain open.

     The checked loop takes the coefficient addition as a compile-
     time template. The production wrapper uses the existing
     `Weights.add`. Abstracting addition avoids expanding the full
     codec radix when Bend compares the collision branch types.
     An isolated collision mutation that wrote to slot zero
     without updating the span failed the proof. The native
     collision, exact-count and cutoff fixtures matched. The
     six-fixed-column A/B/B/A run returned the same count and
     work receipt, with 1.52–1.53 s CPU before and 1.53 s after.
     Retired instructions differed by less than 0.03% and peak
     footprint by 16 KiB. All 108 ordinary entries and both
     negative controls passed. The aggregate examples reached the
     10 s CPU cap in the suite and passed on an isolated retry
     under the same limit. Receipts are in
     `artifacts/codec/roof-prefix/`.

113. Verify the grouped stage scan from a certified layer.
     The whole-table certificate supplies the prefix and suffix
     witnesses. An immutable proof view recovers the exact native
     reads of the occupied interval. The endpoint bounds
     partition the full table into these three ranges, including
     spans touching either array edge. An empty span uses the
     all-open case. The proof specializes to the production
     `scan_layer` entry with its actual grouped choices, and
     covers the full returned state and both cutoff variants.

     The checker rejected an isolated mutation starting the span
     one slot late. All 109 ordinary checks and both negative
     controls passed. The aggregate examples hit the 10 s CPU
     limit in the suite and passed on an isolated retry under
     the same limit. The runtime source is identical to iteration
     112.

     A separate scratch copy templates coefficient addition
     through the grouped scan. Its checked proofs establish that
     fresh and seeded layers are certified and that a grouped
     scan into a certified destination preserves the certificate
     whenever it returns a layer. Its native fixtures match the
     original counts and work receipts. The runtime template
     change and the complete layer-scheduler induction remain
     open. The scratch path is recorded in
     `artifacts/codec/roof-prefix/current-layer-ready.txt`.

114. Verify that grouped transfer preserves a destination layer.
     Fresh and seeded layers establish the same invariant. It
     includes the array shape, span endpoints and every outside
     read. The proof follows empty coefficients, occupied
     probes, individual bytes, blocked and admitted groups,
     native slot traversal, and budget cutoffs. When a scan
     yields another layer, that layer satisfies the invariant.
     The running histogram case has no layer to certify.

     Coefficient addition is now a compile-time template in
     the scan, instantiated by production with `Weights.add`.
     The checker rejected a mutant that discarded the destination
     span in the empty-coefficient branch. Native collision,
     cutoff and exact-count fixtures matched. Six-fixed-column
     paired runs retained the same count, fuel and peak sizes
     at 1.52–1.53 s CPU before and 1.53 s after, with identical
     peak footprint and overlapping retired instruction counts.
     All 110 ordinary checks and both negative controls passed.
     The aggregate examples passed in isolation after hitting
     the suite's 10 s CPU cap. Receipts are in
     `artifacts/codec/roof-prefix/`.

115. Establish full-table equivalence of the native merge query.
     The scheduler takes its stage scan at compile time. Both
     variants use the same stage schedule, seed, fuel handling and
     continuation. A middle stage returns a certified source for
     the induction on the remaining schedule. Empty schedules
     and both cutoffs preserve the exact receipt. The last
     stage's scan equality carries through the terminal spectrum
     and lower-band sum. The public query specializes the
     checked induction to the production `Weights.add`.

     Bend rejected an isolated mutant that discarded the span
     on resuming the next stage. The two scans returned identical
     native reports for six fixed columns and for a depth-three
     cutoff with eight fixed columns. The exact case counted
     12,908,185,896,768,686,282,195 completions with 1,393,686
     charged transitions. The deferred case reported 41
     transitions. Paired six-column runs used 1.52 s CPU before
     and 1.53 s after, with wall times of 1.56–1.57 s on both sides.
     Peak footprint rose by 16 KiB and retired instructions
     differed by less than 0.1%. All 111 ordinary checks and
     both negative controls passed. The aggregate examples hit
     the suite's 10 s CPU cap and passed in isolation under
     the same limit.

     Checked scratch laws identify the exact numeric bin edited
     by a native deposit and follow all even and odd deposits
     in a weighted spectrum under explicit bounds. A separate
     equality connects the generic emitter to `Weights.emit`.
     Direct composition with the native radix still hits the
     checker's evaluation-stack limit. The general weighted-count
     correspondence remains open. Receipts are in
     `artifacts/codec/roof-prefix/`.

116. Verify weighted emission at an exact histogram bucket.
     For in-range native addresses, the physical deposit and
     replacement tests agree with numeric slot equality. The
     emission proof follows both
     writes for every sparse term, including repeated terms
     at the same hole and parity index. At a symbolic positive
     radix, the read value increases by exactly the reference
     coefficient. The native emitter uses the same two-write
     loop instantiated with `Digits.add`.

     The terminal allocation always covers the at-most-142
     reserved slots at depth eight or less. If the input hole
     bound plus the column charge is at most 70, the actual
     cap and shift supply valid addresses for every emitted
     parity pair. Shifts preserve the increased geometric
     bound, and coefficient merges preserve a shared bound
     for any digit radix. The native loop must still carry
     those bounds through every stage. Direct composition
     with the fixed production radix hits the checker's
     evaluation-stack limit.

     An isolated mutation that moved the odd write by one slot
     failed the read proof. Native exact-count and cutoff
     fixtures reproduced their previous reports. The paired
     six-fixed-column workload ran at 1.53–1.54 s CPU before
     and 1.54 s after with identical peak footprint. All 115
     ordinary checks and both negative controls passed. The
     aggregate examples passed in isolation after hitting the
     suite's 10 s CPU cap. A checked scratch proof relates
     terminal term extraction to the
     ordered reads and decodes the hole/parity address by
     division and remainder. Separate checked scratch proofs
     preserve byte bounds under grouping and bound the actual
     prefix-derived schedule to ten stages. Receipts are in
     `artifacts/codec/roof-prefix/`.

117. Verify terminal readout and bound the native stage schedule.
     The actual finisher returns the ordered even and odd reads
     for each hole count through the smaller of 70 and the cap.
     It omits zero entries, preserves remaining fuel and peak
     sizes, and excludes the array's padding. Quotient and
     remainder by two recover the same hole/parity addresses
     used by emission. The terminal read law proves both
     unsigned conversion and native routing for an admitted
     index at the production allocation depth.

     The prefix masks and column options produce at most ten
     native stages. Grouping preserves the hole bound of each
     original byte, so a shared geometry representative leaves
     the per-byte charge unchanged. The whole-layer geometric
     induction is still open. An isolated mutation swapping
     the quotient and remainder labels failed the readout law.
     Runtime source is unchanged. The first 115 ordinary entries
     passed in sequence. The aggregate example reached the 10-second
     CPU limit with concurrent JIT disabled, then passed in isolation
     with the default environment under the same caps. Both negative
     controls passed. Receipts are in `artifacts/codec/roof-prefix/`.

118. Verify the native insertion effect and layer hole support.
     Each successful probe yields one in-range address, its
     exact prior value, the open or matching-key condition,
     and equality to one update with the actual replacement
     spectrum. Generic pointwise array laws carry predicates
     through native reads and writes. The fresh and seeded
     layers have bounded hole labels, and the actual native
     offer preserves the bound. An intermediate column transfer
     advances it by at most seven, and the same shift fits the
     terminal histogram when the total bound is at most 70.

     The geometry merge now shares its traversal across native
     and symbolic digit addition. This lets Bend check label
     support using native addition without expanding the fixed
     radix. Numeric mass at that radix remains open. The native
     fixtures matched the prior build, including the six-column
     count, 1,393,686 transitions and peak table sizes. The
     A/B/B/A trial used 1.49 s CPU on both baseline runs and
     1.48–1.51 s on the candidate, with about 262 MiB RSS in
     both builds. A separate short-circuit terminal candidate
     matched the same receipts and showed no clear speed gain
     at six fixed columns. The three-column comparison hit its
     CPU cap before all paired runs, so the candidate was left
     out.

     All 119 ordinary entries passed. The default run reached the
     10-second CPU limit at the upper-counter proof. The remaining
     entries passed with concurrent JIT disabled and the aggregate
     example passed with the default environment, under the original
     caps. The proof index and both negative controls passed. A
     changed native write address was rejected by the existing span
     law before checking the new edit proof.

     A scratch proof lifts the support bound through a complete
     actual native grouped scan, assuming each input byte costs
     at most seven holes. The scheduler induction remains open.
     The scratch path is in
     `artifacts/codec/roof-prefix/current-stage-support.txt`.

119. Check hole support for the full grouped scan and its schedule.
     Every native read supplies a supported source slot and
     leaves the source array supported for the next read. The
     grouped scan threads the next-column support through each
     byte of each admitted group. Skipped groups, a saturated
     table and exhausted fuel preserve the same outcome cases.
     The public scan law uses production digit addition.

     For every prefix, every stage from the actual masks and
     column-option generator has byte costs at most seven.
     The schedule keeps the compact Boolean witness until an
     individual scan needs the per-byte proof. This lets the
     checker reuse the finite byte-domain proof without
     normalizing the whole list when building the schedule
     witness. Runtime source is unchanged. Both new entries, the
     proof index and both negative controls passed. The full run
     reached the 10-second CPU cap at the unchanged top-eight
     proof, and a suffix retry reached the same cap at the
     unchanged representative-class proof. A transitive import
     audit confirmed that the 119 earlier entries use identical
     sources to iteration 118, where they all passed.

     A separate scheduler proof now composes the actual scan from
     supplied per-stage byte bounds and passes the geometric
     bound to the final stage. Connecting it to the production
     prefix witness within the checker caps and identifying the
     numeric count remain open. Receipts are in
     `artifacts/codec/roof-prefix/`.

120. Carry the geometric bound through the actual prefix scheduler.
     The induction starts at the zero-hole seed. Each middle
     stage moves the common bound up by seven and deducts one
     stage from the remaining allowance. All byte bounds come
     from the actual masks and generator. Every final-stage proof
     receives the supported source layer and a bound of at most
     70 after its column. Empty schedules and both cutoff variants
     keep the executable fuel and peak sizes.

     Isolating the finite byte-domain proof lets the schedule
     reuse it without loading the upper-histogram proof. In an
     A/B/B/A comparison under the same checker caps, schedule CPU
     time dropped from 8.71 and 8.89 seconds to 1.81 seconds in
     both candidate runs. The scheduler support check now fits
     under the cap with the production prefix and length laws
     loaded together. The rebuilt merge fixture matches both
     reference receipts and the previous machine-code text section.
     All 123 ordinary entries, the proof index and both negative
     controls passed. The initial run reached the 10-second CPU cap
     at the existing cap selection proof. That entry and the suffix
     passed on retry under the same caps.

     Follow-up scratch laws prove that a successful native
     insertion adds exactly the incoming mass at its geometry key
     and hole/parity label, for any additive digit valuation.
     They use the real edit witness and an array-wide sum law.
     Numeric correspondence at the fixed radix and composition
     with the retained codec remain open. The scratch location
     is recorded in
     `artifacts/codec/roof-prefix/current-stage-support.txt`.

121. Verify the coefficient total of each native hash insertion.
     The array law lifts the exact change at a selected leaf to
     the total across the whole table. The insertion theorem uses
     the old and new slot from the native probe and applies that
     law to any geometry key and any hole/parity label. A
     successful insertion adds precisely the matching incoming
     coefficient. Probe and capacity cutoffs keep their existing
     outcome. A shared valuation now defines the counts used in
     both the spectrum merge and terminal emission proofs.
     A mutation that credited the wrong geometry key was rejected
     by the insertion proof. All 125 ordinary entries, the proof
     index and both negative controls passed. The suite resumed
     from the emission proof after correcting a type annotation.
     Runtime source is unchanged.

     The scratch arithmetic check verifies the fixed 2^37 radix
     when the statement and proof use the same factored expression.
     Comparing that expression with the existing radix or addition
     aliases still hits the checker stack limit. The transaction
     law is reusable with any additive coefficient operation.
     Actual grouped-scan count composition remains open.

122. Verify exact arithmetic at the factored radix and one native advance.
     The digit law checks natural-value addition at the product
     of two positive factors. Its explicit 2^37 specialization
     checks without expanding the result as a unary natural.
     Applying this law through the existing addition wrapper
     or through a larger template still hits the checker stack
     limit. That makes the scalar result a usable reference
     for a later specialization, with the production bridge
     still open.

     An intermediate native advance now has a count law. It
     shifts the actual incoming hole labels, flips parity when
     required, applies the cap, computes the projected key, and
     adds exactly the resulting coefficient there. An empty
     shifted spectrum adds zero. The proof covers the actual
     starting address and the collision probes. Fresh layers
     have zero total at each label. The seeded layer
     contributes the initial spectrum through one real array
     write. The grouped scan and terminal accumulation still
     need to compose these deltas.

     The full explicit-radix spectrum merge checks at the fixed
     radix when the factors are passed as ordinary data. The
     public law covers every hole/parity label and arbitrary
     input spectra. This avoids substituting the large natural
     into a proof template. The default runtime wrappers still
     need the corresponding proof.

     Moving key equality into the insertion proof removed the
     advance law's dependency on the upper-histogram proofs.
     The advance check used 6.42 CPU seconds after two attempts
     at the previous dependency layout hit the 10-second cap.
     All 128 ordinary entries, the proof index and both negative
     controls passed. The original suite stopped at its aggregate
     example under the CPU cap. The example passed in isolation,
     and the eleven entries affected by the final edits passed
     under the original caps. Runtime source is unchanged.

123. Compose exact additions through a native intermediate scan.
     The actual byte loop threads the observed layer total
     through each successful insertion. Every admitted group
     therefore contributes the sum for its original bytes.
     When a group is blocked, it charges fuel and adds zero.
     Neither fuel exhaustion nor a full destination supplies
     evidence of a completed count. The theorem holds for
     every geometry key and hole/parity label with additive
     coefficient arithmetic. The entry checked in 6.35 CPU
     seconds under the existing cap.

     The ungrouped reference law counts one guarded contribution
     per original byte, even when several bytes share a geometry
     representative. A second induction follows the actual span
     reads and adds precisely the sum of each visited slot's
     contributions. An open slot and an empty span add zero.
     Terminal transfers and the whole-scheduler count
     correspondence remain to be composed. All 131 ordinary
     entries, the proof index and both negative controls passed.
     The unchanged roof-board entry reached the CPU cap, and
     it passed when the suite resumed under the same caps.

124. Verify exact totals through the full terminal scan.
     The native terminal runner now supplies digit addition
     explicitly to its existing emitter. This lets the proof
     verify histogram depth without expanding the fixed
     radix. The final native scan adds the exact guarded sum
     for each reserved bin. The proof follows both the
     grouped original-byte loops and all source-span reads.
     It uses the actual per-slot hole support and acquires
     each exact physical read from its hole/parity label.
     A fresh terminal histogram has the designated zero digit
     at every address. A rejected gate adds zero, and a
     mutation depositing through that gate failed the count law.

     The three new entries checked in 6.13–6.97 CPU seconds.
     Across the split suite, 131 of 134 entries passed, including
     every entry whose imports changed. The proof index and both
     negative controls passed. `CodecRoofTop`, `CodecRoofClass`
     and `CodecCapRank` reached the 10-second CPU limit on retry.
     Their source and transitive imports are byte-identical to
     stage 123, where all three passed.

     The native fixture match covers default output and the
     six-fixed-column receipt, including count, work and peak
     sizes. In A/B/B/A comparisons, the previous build used
     1.53–1.55 seconds of user CPU and the new build used
     1.54 seconds on both runs. Peak RSS was 274,546,688 bytes
     in every run. The binary text changed and the integrated
     build matches the tested candidate's text.

     The count laws use an additive valuation for the default
     digit operation as a premise. The arithmetic witness and
     correspondence between the staged sums and the reference
     word count are the next dependencies.

125. Preserve raw geometry checks through column representatives.
     The mapped cursor starts at the same zero window and
     commutes with every raw byte transition. It retains the raw
     row observations, hole charges and parity. The single-shape
     class proof lifts to every compiled interior check and all
     three right-wall checks at the production shift bound.
     Replacing a byte's representative by the zero column fails
     the transition law.

     The shift bound is now passed through the representative
     predicate. This avoids expanding 33 shifts for every
     canonical lane during proof conversion. In A/B/B/A checks,
     both baseline class proofs reached the 10-second CPU cap.
     The new class proof checked in 4.10 and 4.05 user CPU seconds.
     The native fixtures reproduced the default output and the
     six-fixed-column count, work and peak sizes. In eight
     interleaved runs the baseline used 1.56–1.57 user CPU seconds
     and the final candidate used 1.54–1.58. Candidate peak RSS
     rose by 16 KiB.

     The 135-entry suite passed 132 entries, the proof index and
     both negative controls. The roof-board, roof-top and cap-select
     entries reached the CPU cap again on isolated retry. Each has
     the same source and transitive imports as its previous pass.
     All affected entries passed.

     These equalities connect placement and terminal decisions.
     Composing the source-layer coefficients with the raw-word
     recurrence and proving native digit additivity remain open.

126. Express a shifted roof coefficient by its exact prior label.
     A destination bucket above the hole cap or below the byte
     charge receives zero. Otherwise its contribution is exactly
     the source bucket at the remaining holes and XOR-adjusted
     parity. The Bend proof follows the actual sparse shift for
     any valuation of the digits, including spectra with repeated
     labels. A scratch mutation that skipped the source parity
     reversal failed this law. This supplies the per-byte
     coefficient for the pending whole-layer recurrence.
     The new entry, the full proof index and both negative controls
     passed through `make test ENTRIES=Proofs/CodecRoofShiftPreimage.bend`.
     The other 135 entries have the same import closures as stage 125.

127. Prove the native raw histogram's count of accepted words.
     An observed bin of a perfect histogram receives a deposit
     exactly when the masked indices agree. For two in-range
     addresses this is ordinary index equality. The raw count
     theorem follows the native array through each admitted and
     rejected branch and preserves its depth. The observed bin
     gains precisely the scalar recurrence's total, with the
     initial value carried through arbitrary prefilled arrays.
     From a fresh allocation the initial value is zero.
     Dropping the remaining choices from the recurrence failed
     the proof in a scratch mutation.

     Both new entries, the proof index and both negative controls
     passed through the focused `make test` run in 3.86 user CPU
     seconds. Existing check entry imports are unchanged. The
     native merge scheduler still needs correspondence to the
     word recurrence.

128. Count the same accepted words in forward column layers.
     Each raw byte contributes one successor when its placement
     gate allows it and its cumulative hole count fits. The proof
     preserves the number of accepted continuations in one
     forward step, then composes the steps through every stage.
     An over-cap cursor contributes zero because each later
     charge is nonnegative and the terminal gate requires the cap.
     The resulting forward terminal sum equals the observed
     bin of the actual raw histogram started from the initial
     cursor. Different paths remain separate contributions.

     The new entry, the proof index and both negative controls
     passed in 2.28 user CPU seconds through the focused
     `make test` run. Reversing the hole check failed the
     forward step proof in scratch.

129. Transfer the forward count through the compiled representatives.
     The proof uses a reusable witness for each actual compiled
     interior check. Mapping a raw forward layer yields exactly
     the next representative layer, with its byte order and
     multiplicity. A representative changes geometry while
     preserving the hole and parity address and the decision
     made by the terminal check. The direct native histogram
     therefore agrees with the representative forward terminal
     sum at every observed address. The prefix specialization
     checks the production masks, piece catalog and 33 shifts.
     Replacing a representative by the physical column in the
     mapped recurrence failed the transition proof in scratch.

     All 140 entries, the proof index and both negative controls
     passed. The roof-board and roof-top checks reached the CPU
     cap in the suite and passed on isolated retry with the same
     limits. The final focused suite, including the prefix
     specialization, used 7.27 user CPU seconds.

     The next dependency is to carry these multiplicities
     through the weighted hash layers and terminal deposits.
     Scratch checks in `../artifacts/codec/roof-prefix/` show
     that arbitrary per-label weighted sums can be pulled back
     through the actual shift and added through the sparse merge
     under the existing arithmetic premise. The directory is
     recorded in `current-roof-observation-shift.txt`.

130. Verify additive observations through a complete native layer.
     A sparse bin fold now handles both per-label counts and
     arbitrary label-weighted sums. A capped shift evaluates the
     score at the shifted holes and parity. The sparse merge
     adds the observations when the digit arithmetic is additive.
     The shared table proof checks the fresh and seeded allocations,
     each successful insert and byte transfer, and every completed
     grouped scan across its source span. Old per-bucket proofs
     reuse the same argument. Changing the parity of a weighted
     term or dropping the remaining original bytes rejected the
     corresponding proof in scratch.

     In paired A/B/B/A checks of `CodecRoofSpanMass`, the new
     proof took 6.05–6.09 user CPU seconds and used 558–565 MiB
     peak RSS. The baseline took 6.47–6.64 seconds and used
     597–615 MiB. These timings cover proof checking.
     All 142 entries, the proof index and both negative controls
     passed. The aggregate example reached the CPU limit once
     and passed its retry with the same limit. The final
     weighted arithmetic entry also passed after reusing the
     common multiplication law.

131. Use continuation scores on the actual native intermediate scan.
     A completed scan into a fresh layer preserves the exact weighted
     sum over its source span, using any score by geometry key,
     holes and parity. A byte's contribution is computed from its
     source spectrum using the score at the actual successor key
     and shifted label. The same observation gives the score of
     one empty word at the native seed when zero and one have
     their usual digit values. At a terminal key, the indicator
     for a hole and parity label gives exactly the coefficient
     admitted by the histogram's terminal predicate.
     Selecting the opposite terminal parity failed the proof
     in a scratch mutation. The new entry, the proof index and
     both negative controls passed in 8.16 user CPU seconds
     through the focused `make test` run. The other 142
     entries retain the import closures from step 130.

     The scheduler proof still needs to connect the source-span
     sum to the whole-layer observation at the pulled-back score
     and compose it with the representative recurrence. Production
     digit addition still needs its arithmetic witness.

132. Express a byte's pullback as a score on the source bins.
     The shift law now checks the same weighted fold on both sides.
     Before the byte, the score reads the destination at the increased
     hole count and shifted parity, with a zero above the cap. The
     score-addition law proves that adding two continuation scores
     adds their weighted totals. The next step is to fold those
     scores over the admitted bytes of an intermediate scan.
     Deliberately reversing the parity mapping and doubling the first
     score each caused its corresponding proof to fail. All 143
     entries passed across the split suite, along with the proof index
     and both negative controls. The unchanged aggregate example
     reached the 10-CPU-second limit with concurrent JIT disabled
     and passed with the default JIT setting at the same limit.

     A native performance pass tested delaying the parity swap until
     a bin passed the cap. In paired A/B/B/A runs, the baseline and
     candidate returned identical default, six-column and five-column
     reports. The six-column prefix took 1.50–1.51 user CPU seconds
     on baseline and 1.49–1.51 on the candidate, with about 262 MiB
     peak RSS for both. The five-column prefix took 3.20–3.23
     seconds on baseline and 3.19–3.20 on the candidate, with about
     50 MiB on both. Retired instructions changed by less than 0.1%
     on each workload. The full-root baseline reached the fixed
     25-CPU-second benchmark budget before producing a report.
     The candidate was dropped. Raw measurements are under the
     directory named by `../artifacts/codec/roof-prefix/current-shift-guard-bench.txt`.

133. Connect native address order to whole-table sums.
     On a perfect native array through depth 31, every in-range
     numeric read observes the element at the same position in
     the list view. The weighted sum of that list equals the
     recursive whole-table sum for every array shape and scoring
     function. The array laws are proof-only. A deliberate one-slot
     offset was rejected. The new entry, proof index and both negative
     controls passed. The remaining span proof must compose these laws
     over the visited positions and open slots outside the span.

134. Verify the weighted source-span sum against the whole table.
     The list view covers exactly the table capacity and carries the
     native read witness for every slot. With a valid span and open
     slots outside it, the native weighted sum equals the full table
     observed by that stage's slot contribution. The proof covers an
     empty span, either end of a nonempty span, and both padding ranges.
     All three affected check entries, the index, and both negative
     controls passed. A scratch proof with one extra interior position
     failed. The other 143 entries retained their prior import closures.
     The remaining stage proof must express each slot's contribution
     with the combined continuation score for the admitted bytes, then
     compose the stages with the representative recurrence.

135. Combine byte continuations into one score per source label.
     The grouped observation equals the guarded sum over the original
     byte list for any representative selector. The score for an admitted
     byte reads the successor key and its shifted hole and parity label,
     within the cap. A blocked byte contributes zero. The grouped slot
     contribution equals one weighted observation of the source spectrum
     using the sum of those scores. The next proof must lift this slot
     equation to the full layer and compose it with the schedule.

     The representative selector is abstract during the proof, and the
     byte proof has its own entry, so the grouped check fits the existing
     CPU limit. In paired A/B/B/A runs the shared fold checked in
     6.93–7.34 user CPU seconds with 542–597 MiB peak RSS. The direct
     recursion checked in 8.15–8.26 seconds with 528–626 MiB peak RSS.
     Both checked the same law. The shared fold is retained, with
     benchmark logs named by `../artifacts/codec/roof-prefix/current-stage-score-check-perf.txt`.
     All five affected entries, the index and both negative controls
     passed. The checker rejected a scratch version that ignores the
     geometry gate. The other 143 entries retained their import closures.

136. Verify one complete backward recurrence step on a native layer.
     The sum over the native table agrees with the combined score
     at each source key and label. From a certified source layer,
     a completed native intermediate scan into a fresh destination
     gives exactly that pulled-back observation under an additive
     digit valuation. Sharing the span observation definitions lets
     the whole-source proof check without loading the scan proof.
     The completed-stage entry checked in 7.84 user CPU seconds.
     All 16 affected entries, the index and both negative controls
     passed. The checker rejected a source parity reversal. The
     other 134 entries retained their prior import closures.
     Next, connect the terminal histogram to the same recurrence
     and compose the stages with the reference word count.

137. Verify the last column with the same backward recurrence.
     The terminal and intermediate proofs now share the weighted byte,
     choice and span observations. The terminal indicator selects the
     native coefficient after the actual geometry gate, hole charge
     and parity shift. The completed final scan adds the certified
     source layer's pulled-back observation to the requested histogram
     bin. The law takes an additive digit valuation and the existing
     label, geometry and source-span witnesses. The completed terminal
     entry checked in 6.94 user CPU seconds. All eight affected entries,
     the proof index and both negative controls passed. The checker
     rejected a scratch version selecting the opposite parity.
     The other 144 entries retained their prior import closures.
     The next proof carries the selected bin through sparse term
     extraction and composes the whole schedule from the native seed.

138. Verify the selected bin in the actual returned sparse spectrum.
     Looking up a reserved hole/parity label after the native finisher
     gives the same digit as reading that position in its source
     histogram. Omitted zero bins recover zero. The one-column native
     scheduler now returns the preceding continuation count at every
     reserved label whenever it closes, under the checked geometry,
     capacity and additive digit premises. This is the base case for
     composing the full schedule. The completed terminal entry checked
     in 8.13 user CPU seconds with the new result included. All four
     affected entries, the proof index and both negative controls passed.
     The checker rejected a scratch lookup that returns one for an
     omitted bin. The other 149 entries retained their import closures.

139. Compose the full native upper schedule from its actual seed.
     The backward score applies each column to the continuation for
     its suffix. The production scheduler preserves the table and
     geometric support witnesses and yields that score at every
     reserved label it returns on completion. The proof starts at the
     actual one-history seed and uses the prefix's real column masks.
     It takes additive witnesses for both intermediate digit merging
     and terminal deposits. Identifying those wrappers directly causes
     a checker stack overflow when it expands the radix. The proof
     states each premise on the exact operation used. The shared
     schedule budget reuses the same seven-hole bound throughout.
     The new scheduler entry checked in 8.19 user CPU seconds.
     All five affected entries, the proof index and both negative
     controls passed. A scratch score that dropped the suffix was
     rejected. The other 150 entries retained their prior import
     closures. The comparison with the representative word count and the
     native arithmetic witnesses remain open.


140. Prove equality of backward and forward counts for an exact label.
     Share the forward enumeration across the raw, representative and
     backward comparisons so all three use the same cap and placement
     checks. Bend verifies that projecting a cursor to its geometry key
     preserves each admitted byte's contribution when its hole and
     parity labels are carried separately. Induction over the remaining
     columns equates the backward score with the forward terminal sum.
     The proof keeps the column mode abstract. Fully specializing the
     production selector exposed a Bend staging error in the existing
     recursion, which passes a runtime suffix through a compile-time
     score parameter. Connecting the terminal sum to the production
     histogram read remains open.

     All three affected entries, the proof index and both standard
     negative controls passed. The checker also rejected a flipped
     parity mutation. The other 153 entries kept their prior import
     closures. The new proof used 9.07 user and 0.64 system CPU seconds
     with 1,368,293,376 bytes peak RSS in an isolated check. Dropping
     the backing proof imports left unimplemented laws, so the imports
     were retained. The native runtime source has no changes in this
     step. Independent kernel verification was skipped.


141. Check the production selector and separate parity from histogram proofs.
     The direct backward count recurses on the remaining schedule and
     current choices. Its column mode is ordinary data, so the forward
     proof covers the production 33-shift selector without a second
     specialization of the proof. A separate induction equates the
     direct and folded scores for all schedules under a pointwise
     selector witness. The actual native representative supplies that
     witness. Feeding the direct recursion into the scheduler proof
     exceeded the checker budget during development, so the scheduler
     retains the original weighted fold and uses a separate agreement
     law for composition.

     Extracting the two shared parity identities and the pure terminal
     score removed the histogram proofs from the forward entry's
     imports. The forward specialization alone took about 0.7 CPU
     seconds before adding the explicit selector-agreement check.
     Final checks in A/B/B/A order at the existing limits took 9.73
     and 9.25 CPU seconds for the previous entry and 3.78 and 3.92
     seconds for the new entry, including runner overhead. Peak RSS
     fell from 1,377–1,398 MB to 299–303 MB. These timings measure
     proof checking. The final logs are
     `../artifacts/codec/roof-prefix/backward-final-pair-*.log`.

     All eleven affected entries, the proof index and both standard
     negative controls passed. Replacing the chosen representative
     with the physical column failed both the forward and backward
     agreement proofs. The other 146 entries kept their prior
     import closures. Independent kernel verification was skipped.
     The completed native spectrum still needs the score equality
     transported through its result, and the reference histogram
     still needs the exact-label read.


142. Read the production reference histogram by exact hole/parity label.
     A bounded frontier gains at most seven holes per scheduled
     column, so each final cursor uses at most 70 holes even at a
     larger configured cap. The terminal gate and geometry bound
     put each accepted cursor's native address inside the allocation.
     Two in-range addresses agree after masking exactly when their
     numeric slots agree. The shared bucket law identifies that
     comparison with both label fields. At the native allocation
     depth, the raw histogram for every prefix therefore reads the
     direct representative backward count at each reserved label.

     The upper bucket proof now derives its arithmetic directly
     from small parity and address lemmas. Paired A/B/B/A checks
     took 9.90 and 9.73
     CPU seconds before and 1.68 and 1.95 seconds after. Peak RSS
     fell from 1,326–1,409 MB to 234–245 MB. The explicit native
     selector equality has its own entry so the reference proof can
     use the direct selector without checking that equality again.
     Logs are `../artifacts/codec/roof-prefix/upper-bucket-pair-*.log`.

     All 25 affected entries, the proof index and both standard
     negative controls passed. The checker also rejected a read
     that encoded the opposite parity. The other 136 entries kept
     their import closures. Independent kernel verification was
     skipped. Transporting the completed native spectrum through
     this count and discharging its digit arithmetic premises
     remain open.


143. Use a single direct count for the native scheduler and reference.
     The scheduler's column recurrence now pulls each weighted
     coefficient back to the direct successor count. It uses the
     original byte selector throughout. The same callback appears
     on both sides of the column proof, so the scheduler can check
     with its concrete merge key and compiled frontier plan. Every
     completed native spectrum returns that count at each reserved
     label under the additive and seed valuation premises.

     A separate induction aligns the fixed callback with the
     reference counter's runtime column mode. The reference
     histogram law transports its exact read to the native count
     using the separately checked production selector equality.
     The concrete scheduler entry took 8.49 CPU seconds and the
     reference transport took 6.54 CPU seconds in isolated checks.
     Inlining the selector witness and composing both complete
     proof closures exceeded the checker limit. The minimal
     native radix and digit-operation alias checks also exhausted
     the machine stack. Those experiments leave the digit wrapper
     premises and the combined check open.

     All eight affected entries, the proof index and both standard
     negative controls passed. The direct selector proof rejected
     a fixed callback replaced by physical column selection. The
     other 157 entries kept their import closures. Independent
     kernel verification was skipped.


144. Carry equal upper spectra through the native lower-band sum.
     The native weight lookup preserves the coefficient cache and
     equals the eligible lower-cell total under its digit deposit
     premise. The production summation now selects a single
     multiply-accumulate callback for one shared fold. A checked
     specialization proves the dot-product identity for the actual
     entry point under the deposit and accumulator premises.
     Equal valued coefficients at each paired label yield equal
     results through that entry point, including omitted zeros.

     The explicit factored digit operation still checks. Using the
     fixed radix directly in the native terminal callback, exposing
     its successor, and delaying its construction until after the
     digit cases each still triggered stack overflow in the broader
     checks. These trials were isolated. The proof of the default
     wrappers and the reference histogram's natural-to-digit
     readout remain open.

     A/B/B/A native replays gave byte-identical output for the
     brute-force lower cases and the merged-prefix fixtures. The
     lower fixture took 0.31–0.32 CPU seconds before and 0.31–0.33
     after, with 2.79 MB peak RSS in all four runs. The merge
     fixture took 0.20–0.21 CPU seconds on each side, with about
     19.1 MB peak RSS. The paired CPU ranges overlap for both
     fixtures. The receipt directory is recorded in
     `../artifacts/codec/roof-prefix/lower-band-replay-dir.txt`.


     All 76 affected entries, the proof index and both standard
     negative controls passed. The checker rejected a mutated dot
     product that read the next occupied-cell residue. The other
     91 entries kept their import closures. Independent kernel
     verification was skipped.


145. Verify the ordered readout of the reference histogram.
     The reference reader skips zero natural bins, decodes each
     positive bin as a hole count and parity, and passes the exact
     original natural count to the supplied digit conversion. The
     paired proof derives the reserved length from the configured
     cap and preserves the reverse slot order. A separate law
     constructs the exact readout view from any affine histogram.
     Checking the whole law with the default radix conversion still
     overflows the pinned checker stack. The symbolic readout checks
     without expanding that radix.

     The reference reader now computes quotient and remainder together.
     The native eight- and nine-column fixtures gave byte-identical
     before/after outputs. Four trials per build of one million
     142-slot synthetic readouts also matched. Baseline CPU time was
     1.00–1.04 seconds and candidate CPU time was 1.00–1.01 seconds.
     Retired instruction counts differed by less than 0.03%, with peak
     RSS near 1.6 MB on both builds. The optional brute-force direct
     fixture hit the 10-second
     CPU cap on the baseline. Receipts are recorded in
     `../artifacts/codec/roof-prefix/reference-terms-replay-dir.txt`.

     A separate scratch prototype bypassed byte enumeration when the
     masks fixed all eight bits. A native check matched the full
     ordered byte lists for all 65,536 eight-bit mask pairs. The
     setup-only fixture with nine known columns used about 66.5%
     fewer instructions at the same peak RSS. The 2,000 repeated
     nine-column counts used about 1% fewer instructions, and the
     eight-column count took 0.11 CPU seconds across both builds.
     This candidate stays in the receipt directory pending a proof
     of equivalence for the production interface.

     All 74 affected entries, the proof index and both standard negative
     controls passed. The other 94 entries kept their import closures.
     A scratch mutation of the slot divisor failed the hole/parity
     proof. Independent kernel verification was skipped.



146. Connect the paired histogram readouts to the native lower fold.
     Under an exact positive-count lift, the reference terms have
     the natural weighted total of their original bins. The native
     lower fold preserves its cache and adds this total to the
     initial value under its existing arithmetic premises. If all
     reserved sparse lookups equal the reference counts, the native
     digit and natural histogram readouts give identical valued
     results. The readout comparison permits zero suppression.

     A separate scheduler induction checks that every completed
     scan consists of exactly the paired terms of its terminal
     histogram. Intermediate continuations preserve this shape in
     the completed result. Cutoff results carry no counted total.
     The prefix-specific transport and default digit arithmetic
     remain obligations.

     All three new check entries, the proof index and both standard
     negative controls passed. The existing 168 import closures are
     unchanged. Scratch mutations that read the even amount for an
     odd reference bin and finish a terminal scan with a zero hole
     cap each failed the intended proof. Production source did not
     change. Independent kernel verification was skipped.



147. Connect the weighted comparison to the production prefix and receipt.
     The compiled reference histogram and native prefix scan now
     share the same definitions across proof entries. The weighted
     comparison transports every reserved label through its actual
     native closure and raw histogram read using their common
     continuation count. The receipt law checks that a completed
     scan reports the same weighted value as the reference readout.
     Cutoffs report Deferred, and both paths preserve work spent
     and peak sizes.

     The existing per-label native and reference proofs each
     supplied the required input callback in separate scratch
     checks. They took 8.83 and 6.67 CPU seconds with peak RSS of
     about 818 MB and 481 MB, respectively. The trial importing both
     bodies into the weighted comparison exceeded the 10-second CPU
     cap. The checked source keeps them as explicit proof inputs.
     The default lift and fold arithmetic still need to be
     discharged. Logs are recorded in
     `../artifacts/codec/roof-prefix/prefix-closure-dir.txt`.

     All four affected entries, the proof index and both standard
     negative controls passed. The other 168 entries retain their
     import closures. The checker rejected a changed cap at the
     reference readout and an Exact receipt substituted for a cutoff.
     Production source did not change. Independent kernel
     verification was skipped.



148. Stop scaling a limb once its remaining quotient is zero.
     The native multiplier skips the remaining splits, upper scale,
     and addition at that point. The existing product proof now
     covers that branch. The fixed-radix proof specializes the
     factored product as a whole function of both operands. Checking
     a separately written concrete equality for the default product
     wrapper still overflows the pinned checker stack.

     The A/B/B/A multiplication fixture matched its output on
     4,000,000 mixed single- and double-limb products per run.
     The candidate retired about 14.3% fewer instructions and took
     0.97 CPU seconds versus 1.05–1.06 before. Peak RSS was about
     1.6 MB on both builds. The lower-band and merged-prefix fixtures
     matched byte for byte, with overlapping CPU times and peak
     RSS within 16 KiB. The replay directory is recorded in
     `../artifacts/codec/roof-prefix/product-replay-dir.txt`.

     The native boundary fixture matched every limb of 121 products,
     including maximum limbs and both sides of split thresholds.
     All 81 affected entries, the proof index and both standard
     negative controls passed. The other 91 entries keep their import
     closures. A scratch mutation that dropped the last nonzero chunk
     failed the value proof. In one paired check of the product entry,
     CPU time was 7.58 seconds before and 7.00 after, with peak RSS
     of 667 MB and 551 MB, respectively.

     Isolated factorized proofs also checked the reference lift and
     multiply-and-add step at the fixed factors. Applying the lift
     proof directly to the default wrapper exceeded the checker stack.
     Independent kernel verification was skipped.



149. Verify the explicit arithmetic operations of the native roof fold.
     The lower coefficient scan carries the two radix factors into
     its guarded deposit. The weighted fold calls the factored
     multiply-and-add directly. The first product becomes the
     accumulator without an addition. The reference lifts a
     natural count using the same explicit radix. The existing
     proof entries now check those operations for symbolic factors
     and at the production radix, and the weighted proof files
     share the same premise types.

     The fully specialized receipt trial still exceeded the
     checker stack. A diagnostic copy of the compiler traced this
     to type conversion in weak normalization. The committed
     checks use the unchanged pinned compiler. The trial and trace
     are in the directory recorded by
     `../artifacts/codec/roof-prefix/fixed-operations-dir.txt`.

     The A/B/B/A lower-band, eight-column reference and merged
     prefix fixtures gave byte-identical output. CPU time ranges
     overlapped, peak RSS differed by at most 16 KiB, and instruction
     counts differed by less than 0.1% in each fixture. All 85
     affected entries, the proof index and both standard negative
     controls passed. The other 87 entries retain their import
     closures. The checker rejected scratch mutations that dropped
     the first product and changed the result of a rejected deposit.
     Independent kernel verification was skipped.



150. Verify one native lower coefficient layer as a convolution.
     The production scatter shares its loop with the generic proof
     version. Under the digit add and scale equations, the entire
     scatter adds the weighted choices at an observed slot and keeps
     the table depth. The layer law reads the actual source array and
     sums the contributions of all scanned coefficients, including
     the zero bins the implementation skips.

     In-range writes and destinations give the ordinary natural
     cell-index convolution. Zero-valued sources need no write
     bound. The actual physical row factor fits when the previous
     support bound plus the row width fits. The remaining sweep
     proof must establish this support from its seed through every
     row and match the coefficients to physical assignments.

     All 86 affected entries, the proof index and both standard
     negative controls passed. The other 89 entries retain their
     import closures. The checker rejected a one-cell write offset
     and a source scan that advanced by two slots. Independent
     kernel verification was skipped.

     A/B/B/A native lower-band and merged-prefix fixtures matched
     byte for byte. CPU time ranges overlapped, and peak RSS was
     identical within each fixture. The receipts are recorded in
     `../artifacts/codec/roof-prefix/lower-layer-replay-dir.txt`.



151. Carry the lower coefficient support through the seeded sweep.
     The native seed reads as one at index zero and zero in every
     other logical slot. Each fresh row computes the logical
     convolution, and every term is zero at or above the prior
     support bound plus the row width. The sweep preserves that
     support and the table depth through every row. The production
     12-by-10 specialization has 121 logical slots and a support
     bound of 120. The proof retains the digit add and scale equations,
     and it leaves the physical assignment count as a separate
     obligation.

     All three affected entries, the proof index and both negative
     controls passed. The other 174 entries retain their import
     closures. A timed full sweep entry used 2.78 CPU seconds and
     361 MB peak RSS. The checker rejected shifting the native seed
     by one slot and allocating the wrong depth for each row
     destination. Native source did not change. Independent kernel
     verification was skipped.


152. Identify every native lower coefficient with the row polynomial.
     The natural-number model starts with the empty band and multiplies
     by each row factor. Its binomial factors agree with the native
     factors, and the equality applies to every logical coefficient read.
     The proof keeps the digit arithmetic and address bounds explicit.
     Assembling the physical prefix row masks and transporting the count
     through the weighted lookup and upper traversal remain open.

     Moving the binomial proof out of the geometry entry brought one
     timed combined check from 9.65 to 3.03 CPU seconds, with 378 MB
     peak RSS on the final check. The runtime codec source was unchanged.
     All five affected entries, the proof index and both negative
     controls passed. Shifting the model coefficients by one slot was
     rejected at the row agreement proof. The other 174 entries retain
     their import closures. Independent kernel verification was skipped.


153. Carry the lower row polynomial through the native weighted join.
     An accepted native cache build returns the lower table used by the
     proof. Every selected cell index lies within its coefficient range.
     The native dot product uses exactly the lower polynomial weights
     for the supplied upper counts and preserves the cache. Completed
     merge receipts carry that value. Cutoffs stay deferred and both
     outcomes retain their work and peak counters. The 12-by-10 join
     discharges the address bounds. Digit equations and physical board
     assembly remain open.

     The new entry used 3.22 CPU seconds and 401 MB peak RSS, with
     the production specialization retaining the shared area expression
     to avoid expanding the full sweep during type checking. The
     focused entry, full proof index and both standard negative controls
     passed. Shifting the first polynomial coefficient used by the sum
     or reporting a cutoff as exact was rejected. The other 179 entries
     retain their sources and imports. Independent kernel verification
     and runtime benchmarks were skipped. Native runtime source was
     unchanged.


154. Interpret the polynomial using physically positioned row words.
     The word table enforces each forced occupied or vacant cell. Its
     count for a consistent row equals the corresponding binomial
     coefficient, and every accepted word has exactly the forced
     population plus the requested free-cell population. Giving empty
     and full rows zero weight yields the native factor. Replacing every
     factor by its physical histogram preserves the full lower
     polynomial and the actual weighted merge receipt under the
     arithmetic, address and mask-consistency premises.

     A version specialized directly to twelve rows hit the checker CPU
     cap. The generic composition checked in 3.10 CPU seconds with
     365 MB peak RSS. Both affected entries, the proof index and both
     standard negative controls passed. The checker rejected a forced
     occupied cell interpreted as vacant and a full row admitted by
     the physical histogram. The other 179 entries retain their
     sources and imports. Native runtime source was unchanged.
     Independent kernel verification and runtime benchmarks were skipped.


155. Count the explicit lower-board assemblies.
     The reference lists actual bit rows and assembles them into
     complete lower layouts. Each accepted word occurs once in its
     row table and each rejected word occurs zero times. The proof
     counts the Cartesian extensions in each occupied-cell bucket
     and equates the bucket length to the native merge's coefficient
     under the existing premises. Whole-layout membership and
     uniqueness against the reconstructed column-board predicate
     remain open.

     The new entry checked in 3.10 CPU seconds with 421 MB peak
     RSS. The focused check, proof index and standard negative
     controls passed. The checker rejected dropping a Cartesian
     branch and relabeling the occupied branch as vacant. A native
     2-by-2 example produced four layouts with free masks, two with
     a fixed row, and zero with conflicting masks at the two-cell
     population. The other 181 entries retain their sources and
     imports. Independent kernel verification was skipped.


156. Prove exact occurrences through one assembly step.
     A layout's occurrence count is the convolution of its own
     predecessor and row counts. Unique components can produce
     exactly one copy at their combined population. Missing
     components produce zero copies. Both results transfer to the
     actual next table. Direct bit inspection determines the unique
     admissible free-cell count, with a proof that it lies within
     the range emitted by the row generator. The next step derives
     the occurrence witnesses directly from the groups and carries
     them from the seed through every row.

     The focused entry checked in 3.25 CPU seconds with 437 MB
     peak RSS. The proof index and standard negative controls
     passed. The checker rejected ignoring the predecessor layout
     and treating a forced one as a freely chosen one. The other
     182 check entries have the same sources and imports.
     Independent kernel verification and runtime benchmarks were
     skipped.


157. Derive row occurrences from the actual groups and start the sweep.
     Physical inspection rejects contradictory masks and rows with
     zero or full occupancy. An eligible row has one occurrence in
     the complete group list, with its population as the group label.
     The exact next-bucket law now takes the inspected word directly.
     The empty seed contains one copy at zero and supplies the first
     step's predecessor. Propagating the predecessor occurrence
     across all remaining layers is still open.

     The new entry checked in 2.93 CPU seconds with 422 MB peak RSS.
     The focused check, proof index and standard negative controls
     passed. The checker rejected admitting full rows and dropping
     the predecessor population from the destination. The other
     183 entries retain their sources and imports. Independent kernel
     verification and runtime benchmarks were skipped.


158. Carry exact layout occurrences through the full lower sweep.
     Every typed sequence of positioned row words has exactly the
     predicted occurrence at each in-range bucket of the seeded
     sweep. A valid layout occurs once at its accumulated occupied
     total. A disallowed row or a total outside the table leaves no
     occurrence. The proof establishes the single-predecessor
     witness at every layer. The row-to-column correspondence and
     upper-band join still need board-level proofs.

     The focused check took 2.96 CPU seconds with 417 MB peak RSS.
     The proof index and standard negative controls passed. The
     checker rejected resetting the accumulated occupied-cell count
     and preserving a population beyond the last slot. A native
     3-by-3 fixture returned one occurrence at the correct total and
     zero for the wrong total, insufficient capacity and a forbidden
     cell. The other 184 entries retain their sources and imports.
     Independent kernel verification was skipped.


159. Connect the full lower sweep to native column masks.
     Rectangular transposition preserves every swapped coordinate
     and is its own inverse. Reading and reconstructing native U32
     columns preserves the lower cells. The dimensioned sweep
     recipe and its top-first rectangular grid round-trip both ways.
     Native row reads use the same lower cells at decreasing
     physical indices, and the exact occurrence law applies to those
     reads. The combined native column predicate and the upper
     partition remain to be checked.

     Both new entries, the proof index and the standard negative
     controls passed. The combined native row entry took 3.04 CPU
     seconds with 397 MB peak RSS. The checker rejected inverting a
     transposed bit and shifting the native row read. A native
     3-by-4 fixture produced the expected top-first rows and
     reconstructed columns with the bit above the cut cleared.
     The other 185 entries retain their sources and imports.
     Independent kernel verification was skipped.


160. Check native lower eligibility and the complete prefix mask split.
     With the native column and mask widths matched, row inspection
     accepts exactly the native row bits that satisfy the prefix
     masks and have strictly intermediate occupancy. It returns
     the exact direct population. The full sweep uses this native
     predicate in its exact occurrence law. The prefix observed on
     the original columns is the conjunction of the lower mask
     gate and the shifted upper mask gate. The complete upper
     partition and joint budgets still require proofs.

     The new entry checked in 4.18 CPU seconds with 488 MB peak RSS.
     The focused check, proof index and standard negative controls
     passed. The checker rejected admitting a full row, ignoring a
     forbidden bit and shifting the upper split. A native 3-by-3
     fixture counted three occupied cells and rejected a forbidden
     bit, a full row, an empty row and insufficient capacity.
     The other 187 entries retain their sources and imports.
     Independent kernel verification was skipped.


161. Apply the whole-board hole and parity budget to the native receipt.
     The lower segment equals a full population scan filtered by
     the combined budget. Lower and upper hole charges add to the
     difference between total hull area and total occupancy. Storing
     upper parity is sufficient for the width-ten gate. For a supplied
     upper spectrum, a completed native receipt gives the weighted
     count of lower assemblies that satisfy the combined budget,
     under the existing arithmetic, address and mask premises.

     Pulling the budget lemmas out of wide-digit arithmetic and
     reusing the small parity proof reduced the same A/B/B/A budget
     check from 9.57–10.01 to 2.75–2.94 CPU seconds. Peak RSS
     went from 646–739 MB to 354–393 MB. The final receipt entry
     took 3.26 CPU seconds and 387 MB peak RSS. All four affected
     checks, the proof index and standard negative controls passed.
     The checker rejected a budget that ignored upper holes. A
     small native fixture gave identical segmented and full weights
     at both tested parities and for an exhausted hole budget.
     The other 186 entries retain their sources and imports.
     Independent kernel verification was skipped.


162. Interpret raw upper histogram counts as lists of physical words.
     The prefix-derived raw histogram records exactly the length
     of the corresponding explicit list of column masks. Exact
     option membership rules out duplicates within a single
     column. Every byte in the native 240-code domain carries
     the correct physical population and hole charge, and folding
     accurate bytes gives the cursor's physical hole total and
     occupancy parity. Full-word occurrence and the physical label
     test for each listed word remain to be composed.

     The upper-word entry checked in 1.98 CPU seconds with 251 MB
     peak RSS. The options and label entry checked in 2.42 CPU
     seconds with 285 MB peak RSS. Both affected checks, the proof
     index and standard negative controls passed. The checker
     rejected an above-range byte, a blocked branch and an extra
     hole charge. A native three-column fixture matched both
     nonempty histogram buckets and an empty bucket. It also
     confirmed option membership at the minimum, a masked-out
     code and the first code above the range. The other 190
     entries retain their sources and imports. Independent kernel
     verification was skipped.


163. Prove exact upper-word occurrences by single-path replay.
     The reference words now store raw bytes in stage order. Their
     per-layout occurrence count equals the traversal restricted to
     those bytes, and the native options supply at most one match for
     every position. The prefix list has one copy exactly when replay
     reaches its observed bucket. The comparison law identifies exact
     U32 words. Applying the physical hole/parity label theorem to a
     successful replay remains open.

     The membership entry checked in 2.97 CPU seconds with 308 MB
     peak RSS. Both affected entries, the proof index and standard
     negative controls passed. The checker rejected ignoring a
     leading byte and accepting an empty target with stages left.
     A native three-column fixture agreed for two matching routes,
     a wrong bucket, a reordered word and two short words. The other
     191 entries retain their sources and imports. Independent kernel
     verification was skipped.


164. Classify the unique upper replay by physical hole count and parity.
     The terminal cursor carries the hole count and occupancy parity
     computed from the layout's literal bytes and stays within the
     70-hole geometric bound. Every reserved address has one copy of
     that layout exactly when replay completes, the terminal test
     accepts, and the physical label matches. The packed histogram
     connection to the whole-board predicate remains open.

     Reusing the existing address bounds removed 24 lines of proof.
     In an A/B/B/A check of the physical-bin entry, the original used
     4.18–4.51 CPU seconds and 427–441 MB peak RSS. The shorter proof
     used 4.23–4.26 seconds and 404–424 MB. That gives a lower observed
     memory range with overlapping CPU times. This pass changed
     proof-check performance only.

     The trace entry checked in 4.51 CPU seconds with 340 MB peak RSS.
     Both new entries, the proof index and standard negative controls
     passed. The checker rejected traversing a blocked window and
     flipping the physical parity. A native three-column fixture
     agreed on both matching addresses, wrong parity, wrong hole
     count and terminal rejection at a tighter cap. The other 193
     entries retain their sources and imports. Independent kernel
     verification was skipped.


165. Discharge mask consistency at the production prefix merge.
     The native prefix splitter gives disjoint required and forbidden
     masks in every column. Every lower-cache window passes its
     conflict test, and the masks give consistent physical lower rows.
     For admissible scheduler limits in the 10×20 codec, the actual
     merge uses the prepared 12×10 table. Its completed receipt has
     the joint-budget lower assembly weight for the emitted spectrum
     under the existing digit arithmetic premises. A cutoff still
     carries the scheduler's transition count and peak sizes.

     The proof entry checked in 5.05 CPU seconds with 442 MB peak RSS
     at the pinned limits. A native fixture matched the count and
     counters for six cases, including exact counts of 1 and 323,602,
     a fuel cutoff, and a table cutoff. The proof index, focused
     entries and built-in negative controls passed. The checker also
     rejected a scratch replacement of the overlap test with a union.
     The 195 existing entries retain their source and imports.
     The local, board and top roof checks hit the CPU cap on both
     the preceding commit and this change. The full suite and
     independent kernel verification were skipped. Connecting the
     emitted spectrum to the complete physical upper language
     remains open.


166. Weight the packed spectrum by explicit physical layout counts.
     The proof accepts the direct reference read and packed lookup
     of each reserved label as separate contracts. Their common
     continuation count equals the length of the qualifying upper
     layout list. The paired sparse fold has the same joint-budget
     sum as weighting these list lengths by the lower assembly
     coefficients. A receipt law transfers this equality to an
     exact result and carries cutoff work and peak sizes unchanged.

     The new entry checked in 4.17 CPU seconds with 482 MB peak RSS.
     The existing native-key and native-reference entries passed
     individually. A single combined check exceeded the 10 CPU
     second cap, including an attempt to compose the whole production
     receipt. The committed laws accept the prerequisite proof values
     explicitly and rerun under the existing limit.

     The new entry, native mask receipt, upper physical-bin entry and
     both standard negative controls passed. The checker rejected
     a scratch reversal of the parity lanes. Native comparisons
     agreed at all reserved bins for a nine-column prefix, a fully
     fixed prefix and a zero-hole cap. Their weighted totals in the
     small lower test model were 1,063, 7 and 0. A zero-fuel run
     deferred, as expected. The full suite and independent kernel
     verification were skipped. The whole-board correspondence,
     digit arithmetic premises and adaptive traversal remain open.


167. Reconstruct a complete roof board from its two physical bands.
     Splitting and joining are inverse on rectangular grids, including
     an empty band. At the production cut the upper bytes are the
     native column masks shifted down by 12. The top-first lower
     sweep reads the very same cells using the reversed row index.
     The two mask tests recover the full prefix predicate. Catalog
     population adds across bands for every board, and the catalog
     hole count adds the lower vacancies and upper holes whenever
     every column reaches the cut.

     The three new entries checked in 1.01, 7.31 and 4.25 CPU seconds
     with 182, 530 and 503 MB peak RSS, respectively. All three,
     the weighted layout entry, the proof index and both standard
     negative controls passed. The checker rejected shifting the
     upper band by one extra row. A native 10×20 fixture recovered
     the original board at the production cut and at both endpoints.
     Its native upper bytes, 112 occupied cells and 78 holes agreed
     with the split counts. The full suite and independent kernel
     verification were skipped.

     Full structural row gates and the raw upper placement test
     still need to be matched to the executable exclusion predicate.


168. Identify the catalog's full and empty row gates across the cut.
     The catalog's raw row intersection and union agree with the
     physical row reductions. With an occupied top row, its prefix
     occupancy test requires every represented row to be occupied.
     The 10×20 structural gate then equals the lower sweep's strict
     population interval, the upper zero-common and 255-occupancy
     gate, and the unchanged numeric budget. Folding a represented
     upper byte word into the actual terminal cursor gives the same
     upper gate, with its existing ceiling-run, right-wall and hole
     tests.

     The three new entries checked in 0.48, 1.13 and 2.18 CPU
     seconds and used 143, 200 and 273 MB peak RSS, respectively.
     The weighted layout entry, proof index, and standard negative
     controls also passed. The checker rejected replacing the
     eight-row occupancy mask by a seven-row mask. Native fixtures
     admitted a known board and rejected an empty row below the cut,
     a full row above it, and a tighter cap. The empty-top fixture
     demonstrated the need for the top-row premise. Native terminal
     fixtures separately agreed on the valid word, full and empty
     upper rows, and cap rejection. The full suite and independent
     kernel verification were skipped.

     A native A/B/B/A comparison repeated twice tested using the
     already proved prepared cache in place of the lower-cache
     guard. Each run made 4,096 fully fixed queries and 1,024
     nine-column queries with caps 84 and 85. Both variants returned
     checksums 53,248 and 278,617,088. Baseline CPU time was
     1.15–1.21 s with 1,835,008 bytes peak RSS. The candidate used
     1.16–1.19 s with 1,818,624 bytes. The CPU ranges overlapped and
     the production path was retained.

     The full rolling placement path still needs to be matched to
     the executable exclusion predicate.


169. Connect the selected upper word to canonical roof exclusion.
     Replay factors into byte selection and a geometry run. Selection
     preserves the requested byte sequence and proves its stage count.
     With the compiled catalog, the geometry run tests each rolling
     window, all three padded wall windows and the direct physical
     ceiling row. If the options select the word and its physical
     columns equal those of the supplied roof board, the trace
     returns that board's executable roof exclusion.

     The three new entries, terminal row check, proof index and both
     standard negative controls passed. A scratch mutation skipping
     the right wall failed the rolling proof. Native fixtures exercised
     the fixed-prefix selection, an unavailable byte, and a candidate
     visible only in the rightmost wall window. The full ordinary
     suite and independent kernel check were skipped.

     In an A/B/B/A proof-check comparison, a direct composition
     checked the canonical equality in 17.36–17.94 CPU seconds
     and peaked at 502–531 MB RSS. The retained composition checks
     the rolling equality before using the canonical scan law.
     It took 14.68–14.88 CPU seconds, about 16% less, and peaked at
     528–559 MB RSS. The native codec runtime was outside this
     comparison. Logs are under the ignored roof-prefix artifacts.

     The remaining join needs option selection for every eligible
     upper word and the full board's projection witness. The digit
     arithmetic and adaptive prefix correspondence remain open.

170. Prove that the native schedule selects every eligible upper word.
     The witness proves selection for ten columns with codes in
     16 through 255 and already matching the prefix's upper masks.
     Each stage reuses the native proof of one option for its code.
     The complete chosen word preserves every requested code in order.
     The prefix split and selection law share the same mask predicate.
     The proof changes add no work to the native counting path.

     The focused suite passed the new law, the canonical trace,
     the band prefix split, the upper-eight board law, the proof
     index and both negative controls. A separate native fixture
     agreed on both range endpoints, the adjacent invalid codes,
     wrong widths, and a fixed-prefix match and mismatch. The
     checker rejected weakening the lower byte limit to 15.
     The full suite and independent kernel check were skipped.

     The original board still needs to supply the upper range and
     projection witnesses. The native digit arithmetic and adaptive
     prefix correspondence remain open.


171. Prove the concrete full-board projection preserves roof exclusion.
     On a playable board with every column at height 17 or higher,
     zeroing the twelve lower rows keeps every column tall and
     keeps its shifted upper word. The resulting witnesses are
     sufficient for the canonical roof decision. The projection
     and the catalog band proof share the same column height
     predicate.

     The focused suite passed the projection, band population and
     hole totals, upper word availability, the proof index and
     both negative controls. The checker rejected shifting the
     upper band back by eleven rows. Two native fixtures with
     different roof decisions each agreed across 512 choices of
     lower masks. The full suite and independent kernel check
     were skipped.

     The full-board geometry proof still needs the native upper
     word's range witness and the identification of the selected
     word's physical columns with this projection.


172. Connect the native roof trace to the original full board.
     Height bounds yield the actual upper codes in 16 through 255.
     The selected codes reconstruct the same ordered physical lanes
     as the upper-board projection. For playable boards with every
     column at height 17 or higher and compatible upper prefix
     masks, Bend checks that the compiled trace equals the original
     board's canonical exclusion. The five-cell proof keeps the
     piece catalog symbolic until the final specialization so the
     complete composition fits the checker limit. Applying the
     same approach to the local pruning proof reduced the rolling
     checker entry's CPU time from 10.85–11.17 s to 8.85–9.07 s in
     A/B/B/A order. Peak RSS was 225–234 MB before and 216–242 MB
     after. Every check accepted the same public laws. The
     final full-board entry checked in 18.56 CPU seconds and
     peaked at 556 MB RSS.

     The focused checks, proof index, and both negative controls
     passed. Native CPU fixtures agreed on excluded and retained
     boards at the empty and fully fixed prefixes, and rejected
     heights 16 and 21 from the upper byte domain. A scratch
     mutation reconstructing the lanes one row too low failed
     the proof. The full suite and independent kernel check were
     skipped. The qualifying-word cardinality, native digit
     arithmetic and adaptive prefix counts still need to compose.

     A scratch Metal probe used the pinned compiler and the pure
     roof filter on deterministic boards. CPU and GPU runs each
     found 5,305 exclusions in 65,536 boards. With four CPU threads
     the small batch took 0.06 s wall. Metal took 2.01–2.22 s wall
     with a 512 MiB heap limit. At 1,048,576 boards the CPU found
     83,384 exclusions in 1.07–1.09 s wall. The larger GPU batch
     exceeded the 128 MiB heap configuration's minimum and Metal
     aborted the 512 MiB trials with an interactivity error.
     The project continues on CPU.


173. Characterize the reserved upper bin by the full-board filter.
     A successful trace carries exactly the raw byte word's row
     intersection and union. Reordering the terminal gates gives
     a one-or-zero occurrence test in terms of row coverage,
     physical hole cap and hole/parity label, and roof geometry.
     For a compatible playable tall board, the tested geometry
     is its original full-board exclusion. The row test also
     equals both the catalog upper gate and the eight-row grid
     predicate.

     The three entries checked in 4.76, 18.83 and 4.72 CPU
     seconds, respectively, under the existing limits. The focused
     suite, proof index and both standard negative controls
     passed. The checker rejected substituting a seven-row
     occupancy mask. A native CPU fixture admitted the matching
     bin once and returned zero for the conflicting prefix, hole
     count and parity. It also rejected an empty and a full row.
     The full suite and independent kernel check were skipped.

     The remaining count step is to lift these pointwise
     occurrences through the lower buckets and band bijection,
     then connect their full-board cardinality to the production
     arithmetic and adaptive prefix walk.


174. Identify the weighted prefix count with explicit completion pairs.
     For each reserved upper label, materialize the Cartesian product
     of its upper layouts and the lower buckets that pass the joint
     budget. The length of the resulting reference list is exactly
     the weighted sum, and the native receipt inherits that length
     under its existing contracts. The lower membership proof keeps
     one inspected admissible layout at its eligible population and
     zero otherwise. Each label's pair multiplicity is exactly its
     upper occurrence count times this lower result.

     The new entry checked in 5.67 CPU seconds at 536 MB peak RSS.
     The focused suite, proof index, and both standard negative
     controls passed. A scratch mutant that dropped the upper label
     contribution failed checking. On CPU the explicit pairs and
     weighted sum both gave one fully fixed completion, two when
     the last two bits were free (matching a direct scan of four
     boards), and zero at a tight hole cap. A repeated-pair control
     matched the product of three upper and two lower occurrences.
     The full suite and independent kernel check were skipped.

     The total still needs the membership and uniqueness theorem
     across all labels and transport through the full-board bijection,
     then the production arithmetic and adaptive prefix guarantees.


175. Prove pointwise membership across the complete pair list.
     For each pair, there is one possible reserved label, given by
     the physical holes and occupied-cell parity of its upper word.
     Summing both parities at every reserved hole count retains
     exactly the contribution at that label. An out-of-range label
     contributes zero. The upper-bin and filtered lower-layout laws
     give an exact zero-or-one indicator for the complete list,
     including prefix incompatibility, row eligibility and budget.

     The proof uses indexed evidence for the finite labels, so the
     result applies to runtime inputs as well as fixed fixtures.
     A board-specific projection uses the same native lower recipe
     and takes the geometry equality from the earlier full-trace
     theorem. The direct combined closure exceeded the fixed 20
     CPU second limit, so the two laws check separately. The new
     physical pair check used 7.58 CPU seconds and 555 MB peak RSS.
     The projection adapter used 7.44 CPU seconds and 594 MB RSS.

     The focused checks, proof index and standard negative controls
     passed. Removing the hole-label comparison failed the fold
     proof. A native CPU fixture matched direct classification of
     all four completions with two bits free. The two admitted
     boards each occurred once and the other two occurred zero
     times. A different upper prefix and an out-of-range label
     also returned zero. The full suite and independent kernel
     check were skipped.

     The pair-list membership proofs still need to transport
     through reconstructed full boards to cardinality, then
     connect to the production arithmetic and adaptive query.


176. Reconstruct every emitted roof pair as a whole board.
     The lower bucket sweep supplies an exact rectangular grid for
     each raw layout, with both lower round trips checked. The
     upper enumeration supplies a ten-column grid with eight rows
     whose packed values equal all the original native columns.
     The finite upper byte check covers every option code from 16
     through 255 before applying symbolic prefix masks. The complete
     prefix pair list transports the two witnesses through the budget
     filter, the product, and the reserved label scan. The resulting
     board projects to the original pair and the deterministic
     reconstruction recovers every originally projected board.

     A separate CPU-only scratch check used a 90 CPU second cap
     (120 wall seconds) to compose the canonical geometry and exact
     pair indicator in one invocation. It passed in 21.66 CPU
     seconds with 831 MB peak RSS. The ordinary suite used the
     20 CPU and 60 wall second limits per entry. The whole-board
     reconstruction entry checked locally in 6.75 CPU seconds
     with 525 MB peak RSS. The full and focused CPU runs together
     passed all 219 configured entries and rejected both standard
     negative controls. The optional independent kernel check was
     skipped. Scratch mutations that erased lower cells or dropped
     upper cells failed the round-trip proofs.
     A native CPU fixture at a 198-bit prefix recovered the two
     admitted boards from their original cells and rejected both
     other completions. The fixture used 0.10 CPU seconds and
     1.74 MB peak RSS.

     Remaining work is to identify the exact acceptance gates on
     the reconstructed grid, transport the counted pair population
     to canonical board cardinality, and discharge production digit
     arithmetic and adaptive-prefix correspondence.

177. Transport roof prefix counts to physical boards and canonical lower gates.
     The actual lower sweep prepends rows from the top down. A checked
     range identity shows its final raw layout is in bottom-first
     physical order for both accepted and rejected boards. Splitting a
     typed board therefore yields exactly the same pair as packing its
     columns and running the native inspection and upper shift.

     Reconstructing the explicit pair list preserves the weighted
     prefix sum and every board's occurrence count. The structural
     board comparator is sound and reflexive, and each board occurs
     zero or one time under the exact upper trace and lower budget
     predicate. Under the weighted-bin and native-budget contracts,
     exact native receipts carry that same board count and deferred
     receipts preserve their counters. The lower inspector agrees with
     canonical row eligibility, prefix masks and occupied cells.
     The slot bound never discards an otherwise accepted occupied
     total. With compatible upper masks the lower gate uses the entire
     canonical prefix. Upper trace hole and occupancy totals match
     the catalog for the same columns.

     The final population entry, including the receipt law, used 10.25
     CPU seconds with 664 MB peak RSS. The canonical lower and full-prefix
     entry took 12.78 CPU
     seconds with 883 MB peak RSS. The 198-bit native fixture matched
     both projections on all four completions and found exactly two
     boards. The merge receipt at depth 2 and fuel 32 returned 2.
     With fuel 0 it returned deferred. The fixture also matched the
     lower and full-prefix observations and upper catalog totals and
     rejected a conflicting lower prefix bit and empty or full lower
     rows. It used 0.50 CPU seconds and 2.49 MB peak RSS. Shifted-row
     and omitted-row-gate mutations failed the checked laws. Together
     the full and focused CPU runs passed all 225 configured entries
     and rejected both standard negative controls. The optional
     independent kernel check was skipped.

     Remaining work is to finish the upper availability and row-gate
     correspondence and combine both bands' observations into the
     canonical catalog and roof membership tests. The production digit
     arithmetic and adaptive-prefix guarantees remain open.

178. Close the upper admission and catalog budget laws.
     Successful selection and replay require that each upper byte
     came from its actual prefix options. Each selected byte lies
     in 16 through 255 and satisfies both compiled masks. The lower
     byte bound implies height seventeen in the original column.
     Together with the earlier forward bound this makes the
     height requirement exact on playable boards. The guarded
     geometry law applies the canonical roof decision with
     compatible upper masks and returns false outside that domain.

     The upper parity label and the canonical lower population
     enforce precisely the full catalog hole and parity budget when
     all columns reach the band cut. The 10-by-20 grid produces the
     exact playable game board in column order. A canonical roof
     exclusion implies the occupied top row needed by the catalog
     row law.

     The first combined geometry proof was close to the routine CPU
     cap, and the older bin entry timed out when it also imported the
     new proofs. Abstracting the Boolean split and isolating the new
     admission and guarded geometry laws kept the final checks within
     the 20 CPU second limit. The final guarded check used 17.42 CPU
     seconds with 633 MB peak RSS. The budget check used 12.30 CPU
     seconds with 887 MB peak RSS.

     The native CPU fixture matched the canonical roof on a compatible
     board, rejected an upper prefix conflict and columns at heights
     16 and 21, and admitted the height-17 boundary. It rejected a
     nine-column layout. The game projection recovered the exact
     native columns and was playable. Both budget implementations
     agreed on the admitted, excessive-hole and odd-cell cases.
     Mutations that admitted incompatible options or ignored upper
     parity failed the proof checks. The full and focused CPU runs
     passed all 230 configured entries and rejected both standard
     negative controls. The optional independent kernel check was
     skipped.

     The remaining occurrence proof must combine the canonical band
     checks and show that the native upper-label guards are redundant
     when the canonical roof and budget gates pass. Production digit
     arithmetic and every adaptive prefix query still need a single
     verified receipt contract.

179. Prove exact canonical board occurrences.
     For an arbitrary physical 10×20 grid, prefix, and hole cap,
     the reference population includes the board once exactly when
     every column reaches height seventeen, the board matches the
     prefix, the canonical roof filter excludes it, and the
     structural catalog accepts it. Otherwise it occurs zero times.
     Successful geometry implies the fixed upper-hole bound and a
     passing joint budget implies the configured upper-hole bound.
     The two physical row gates and the joint budget recover the
     full catalog decision.

     The composed law passed `make verify-roof-canonical` in 36.18 CPU
     seconds and 33.62 wall seconds with 1.48 GB peak RSS. Its dedicated
     limit is 60 CPU and 120 wall seconds. The routine check limits
     remain 20 CPU and 60 wall seconds. The optional independent
     kernel check was skipped.

     A native CPU fixture enumerated all four and all 256 completions
     of two prefixes at hole cap 85. The canonical predicate, explicit
     population, and native merge receipt agreed at two and 128
     excluded boards, respectively. Point checks also agreed on one
     admitted board and four rejections covering prefix, odd cell
     count, hole cap, and column height. Bend rejected a mutation
     that changed the canonical floor to eighteen. The resumed
     routine suite covered all 233 entries and rejected both
     standard negative controls.

     The production digit arithmetic and adaptive counter must still
     be tied to this exact population for every prefix.

180. Connect a completed fixed-limit merge to the physical population.
     At each reserved label the raw reference histogram and the native
     scheduler use the same backward count. The compiled representative
     selection and reserved-label bounds now supply that comparison
     directly. The legal depth gate supplies the address depth bound.
     Combining the upper and lower receipts shows that a completed
     merge returns the exact reference population length. A cutoff
     reports Deferred with the original work and peak counters.

     The prefix bin entry passed in 15.86 CPU seconds with 935 MB peak
     RSS. The composed `make verify-roof-receipt` check passed with
     the existing extended allowance. Its final run used 53.39 CPU
     seconds and 61.43 wall seconds with 1.59 GB peak RSS alongside
     the routine suite.

     The same receipt specializes to the actual digit radix. The
     fixed-radix proof discharges the guarded deposit, fused product,
     zero and one equations. It keeps the native addition, merge
     addition and row-weight scaling equations explicit. Attempts to
     derive these last equations from the factored versions made Bend
     expand the fixed radix during type conversion and exhaust its stack.

     Bend also proves that the adaptive middle branch uses the actual
     depth-ten, two-bins-per-slot merge report before any deferred
     fallback. That check used 4.89 CPU seconds with 488 MB peak RSS.
     Bend rejected a mutation that claimed the branch uses three bins
     per slot. The native CPU merge fixture reproduced 45,325,991,820
     for its eight-column prefix and confirmed separate table and
     transition budget deferrals. All 235 routine entries passed. Two
     checks that exceeded their CPU limits in parallel passed on serial
     retry. Both routine negative controls were rejected. The optional
     independent kernel check was skipped.

     The direct and row-corrected branches still need correspondence
     proofs.

181. Verify the direct histogram and physical board receipt.
     The direct upper readout now takes its digit radix explicitly.
     The existing counter entry points pass the same fixed radix as
     before. With the radix symbolic, Bend checks that the native
     upper spectrum is read from the raw reference histogram in
     reserved hole and parity order. Each reference bin counts the
     physical upper layouts. The lower assembly and budget laws use
     those counts to prove the actual adaptive direct receipt.

     The fixed-radix proof establishes the digit lift, guarded deposit,
     fused product, and seed values. It still assumes the scatter
     addition and scaling equations. The empty-option shortcut and
     the row-corrected path remain open.

     The ordinary histogram check used 4.69 CPU seconds and 505 MB
     peak RSS. The composed receipt passed with 66.33 CPU seconds
     and 2.62 GB peak RSS after increasing its CPU allowance from
     60 to 90 seconds. The routine check budget is unchanged.
     Bend rejected a mutation that omitted the histogram bins.

     The full native merge fixture agreed with the previous build.
     Exhaustively checking 983,040 candidate final columns reproduced
     323,602 exclusions for the nine-column prefix, split into 155,289
     and 168,313 by the next bit. At 1,200 native direct queries per
     batch in A/B/B/A order, every batch returned 258,881,600 as the
     sum of the counts. Baseline CPU time was 0.49 seconds in both
     batches and candidate CPU time was 0.48 seconds in both.
     Peak RSS was 1,769,472 bytes in all four batches. The pilot
     showed no material throughput or memory change.

     All 236 routine checks and all three extended checks passed.
     Two reference proof callers needed the updated readout signature
     and passed on retry. Both standard negative controls were rejected.
     The optional independent kernel check was skipped.

182. Prove the public adaptive option gate.
     Valid public queries reach the dispatcher with the actual
     compiled column check and both workload limits. The stage
     construction preserves each option set. If any set is empty,
     every upper label has an empty layout list and the full
     excluded-board population is empty. The actual counter returns
     exact zero at any fuel value, including zero.

     Passing the radix factors through dispatch lets Bend check the
     public call without expanding the radix. The multiplication is
     performed on the direct path. The new laws passed the routine
     gate in 9.96 CPU seconds and 655 MB peak RSS. The extended
     direct receipt rechecked in 58.65 CPU seconds and 1.88 GB peak
     RSS, compared with 66.33 CPU seconds and 2.62 GB in the previous
     checkpoint. The other two extended proof checks also passed.

     The native fixture returned zero for four empty top bits in the
     tenth column at zero fuel and rejected a 201-bit prefix as
     unsupported. Bend rejected a mutated shortcut that returned one.
     Four alternating batches of 1,200 direct queries returned the
     same checksum. Baseline CPU time was 0.51–0.54 seconds per batch
     and candidate time was 0.53–0.54 seconds. Peak RSS was 1,769,472
     and 1,785,856 bytes respectively. These samples show no clear
     throughput change. All 237 routine entries passed and the two
     standard negative controls were rejected. The optional independent
     kernel check was skipped.

183. Verify row-correction receipts at one recursive step.
     The production correction returns the first non-exact receipt
     in whole, empty-row, full-row order. Given three sound exact
     counts it returns an exact canonical count for the mixed-row
     class. The proof reuses the checked wide-digit subtraction and
     the disjoint partition of one row. It covers deferred and
     unsupported children at all three positions.

     The routine correction entry used 7.30 CPU seconds and 579 MB
     peak RSS. Bend rejected a mutation that replaced a deferred
     whole result with Unsupported. Full recursive correctness still
     requires the relaxed leaf and forced-mask proofs.

184. Verify the native seven-row correction and its prefix pruning.
     The executor takes an explicit radix and a compile-time leaf
     callback. The native entry supplies the current prefix masks,
     key, cap and budget to that callback. The required radix equals
     the ordinary digit radix. The induction keeps the previous
     forced masks in every branch and applies the checked partition
     and receipt rule at each row.

     When all restricted columns have an admissible byte, the
     combined masks agree with every occupied and empty cell fixed
     by the prefix. A conflicting forced row therefore gives an
     exact zero leaf without attempting the merge. Every descendant
     inherits the conflict, so the native recursion would return
     exact zero for an entire pruned subtree. The combined theorem
     derives both skipped model counts from the leaf and physical
     partition contracts. No independent pruning premise remains.

     The full native fixture matched the previous build. Four
     alternating batches each ran 24 corrected queries on the
     eight- and nine-column prefixes. Every checksum was
     543,915,785,064, with 0.76 CPU seconds and 18,595,840 bytes peak
     RSS per batch. This pilot showed no CPU or memory difference.
     Bend rejected mutations that dropped the previous forbidden
     mask from an empty child or returned one for a conflicting
     leaf. All 239 routine entries and three extended checks passed.
     A routine CPU-limit retry passed serially. Both standard
     negative controls were rejected. The optional independent
     kernel check was skipped.

     The production fallback still needs exact canonical relaxed
     leaf receipts and a proof that its physical masked population
     satisfies the row partition. The adaptive and dense prefix
     invariants remain open.

185. Partition the physical population used by relaxed row correction.
     The reference selects upper words by the original prefix and
     roof geometry. Each word carries its count of lower layouts
     meeting the combined hole and occupied-cell parity budget.
     The proof identifies the native forced-bit update with checking
     a physical row while preserving every previous mask. A nonempty
     word cannot have a row that is both full and empty. Splitting
     each contribution by the row’s three cases preserves the total
     for any fixed population, including this full-height model.

     Native runs on three nine-column prefixes agreed with the
     reference for the relaxed, forced-empty, forced-full and
     corrected counts. Two fixtures had nonzero uniform classes.
     The relaxed count fell from 4,538 to 3,679 on the empty-row
     fixture and from 428,735 to 213,207 on the full-row fixture.

     The weighted partition took 8.23 CPU seconds and 593 MB peak
     RSS. The concrete population check took 11.65 CPU seconds and
     688 MB peak RSS. All 241 routine entries and all three extended
     checks passed. Bend rejected both standard negative controls
     and a mutation that dropped an existing forbidden mask.
     Independent kernel verification was skipped. No executable
     codec path changed.

     The remaining proofs must connect exact native relaxed-leaf
     receipts to these counts in the supported domain and identify
     the corrected root with the canonical full-board population.

186. Specialize the correction theorem to one full-height query.
     Every descendant carries the same prefix masks, key, hole
     cap and fuel. Only the forced masks and table depth change.
     The recursive proof and its zero-branch arguments now take
     leaf correctness for that query alone. The full-height
     theorem uses the physical partition directly and binds the
     leaf premise to the compiled masks for that query.

     The composed proof passed the routine check in 10.40 CPU
     seconds and 826 MB peak RSS. Four CPU workers completed all
     241 routine checks. All three extended checks and both
     standard negative controls passed. A six-row mutation
     exhausted its extended budget before reporting a verdict.
     Independent kernel verification was skipped. Exact masked
     leaf receipts and canonical root correspondence remain open.

187. Finish the 90-hole empty-prefix count with a longer CPU budget.
     The CPU-only native `Bound.exact` run used the 10×20
     full-height key with a 90-hole cap and one billion transition
     units per leaf. The process finished in 849.77 CPU seconds
     and 959.15 wall seconds, below its 1,200 CPU second cap, and
     peaked at 209,125,376 bytes RSS.

     The run reported 7,629,856,076,530,984,872,264,220,937,949,315,628,126,845,522,274,452,297,501
     excluded IDs out of a structural capacity of
     408,796,735,418,215,333,920,538,135,347,489,639,987,309,183,030,581,643,405,418.
     The removal share was 1.866418054617%, within the prior
     measured interval for this key. The remaining
     401,166,879,341,684,349,048,273,914,409,540,324,359,182,337,508,307,191,107,917
     IDs require 198 fixed-width bits, down from 199. Independent
     integer arithmetic reproduced the subtraction and widths.
     These are native-run results. Universal native-leaf and dense
     codec correspondence remain on the proof frontier.

188. Verify the forced-row schedule against the physical leaf count.
     Restricting every allowed byte list before the geometry walk
     gives the same list as filtering the finished physical layouts.
     The proof preserves the order, column bits, and lower-board
     weight of every retained layout. Summing the restricted list
     gives the masked count at row depth zero, which is the model
     used at a leaf of the correction recursion.

     The proof is parametric in the shape plan and lower polynomial.
     This keeps the checker from expanding the full 12-row assembly
     while it checks the masking theorem. The focused check used
     10.52 CPU seconds and 708 MB peak RSS.

     The native leaf agreed with the reference on 12 queries across
     three nine-column prefixes. The fixtures include unrestricted,
     forced-empty, forced-full and contradictory masks. The two
     nonzero uniform counts were 859 and 215,528. Bend rejected a
     mutation that kept a physical entry despite a failed mask.
     All 242 routine entries passed, including three serial retries
     at the ordinary CPU budget. All three extended proofs passed
     and both standard negative controls were rejected. Independent
     kernel verification was skipped. Native canonical receipt
     soundness for the masked schedule remains open.

189. Verify the native relaxed scheduler for forced-row queries.
     The forced masks preserve the number of column option lists.
     Every byte selected by the actual compiler contributes at
     most seven holes. With at most ten columns, those facts give
     the scheduler its 70-hole bound. The plain prefix and forced
     schedule proofs now share the same seed and layer argument.

     For each reserved hole and parity bin, a closed relaxed
     spectrum carries the backward recurrence’s exact count under
     the existing digit-addition equations. The next comparison is
     between that recurrence and the weighted physical layouts.
     The native lower-band join and canonical leaf receipt still
     need to be verified for the relaxed path.

     The focused scheduler proof used 10.18 CPU seconds and
     872 MB peak RSS. All 35 dependent routine entries passed,
     including two serial retries under the ordinary CPU cap.
     The other 207 passed on identical inputs in the preceding
     check. All three extended checks passed and both negative
     controls were rejected. Independent kernel verification was
     skipped. This was a proof-only change.

190. Identify relaxed scheduler bins with physical upper words.
     The physical enumerator can emit a lower-board weight or the
     indicator of a selected hole and parity label. For labeled
     counts it applies the same cap pruning as the scheduler.
     The proof keeps the actual byte word while using the checked
     representative equivalence at every interior and right-wall
     decision. Holes and occupied-cell parity stay tied to the
     original bytes across every transition.

     The compiler supplies the required geometry certificates for
     any option list. With those certificates and the scheduler’s
     digit-addition premises, each reserved bin of a completed
     native masked spectrum equals its physical multiplicity.
     The next step is to sum these multiplicities against their
     lower weights and prove the canonical native join receipt.

     The native fixture matched all 568 reserved bins across
     four schedules. The unrestricted, forced-empty, and
     forced-full schedules had 213, 107, and 106 physical upper
     words. Contradictory masks left every bin empty. Bend rejected
     a mutation that assigned the opposite parity to each word.

     The composed bin proof used 30.78 CPU seconds and 978 MB
     peak RSS under `make verify-roof-bins`. Parameterizing the
     representative bound avoids repeatedly expanding fixed-width
     geometry during the inductive proof. Its composed entry
     runs under the 60 CPU and 120 wall second extended gate.
     All 242 routine entries and all four extended checks passed.
     Both standard negative controls were rejected. Independent
     kernel verification was skipped.

191. Verify the weighted physical sum of the relaxed bins.
     A single roof layout contributes to exactly one hole and
     parity bin. The lower population uses only that parity.
     An upper word over the cap has no eligible lower completions,
     and adding another byte cannot decrease its hole count.
     The finite dot product is additive across branches, so the
     guarded bin counts give exactly the weighted physical total.
     The checked corollary uses the actual forced-row compiler and
     its byte and stage bounds for a ten-column query.

     Four native leaf fixtures matched the weighted dot product
     and the physical reference. Their counts were 323,602, 859,
     215,528, and zero. Four further comparisons used a positive
     synthetic lower polynomial to exercise cap cutoffs, including
     nonzero totals of 151 and 938 at caps 35 and 38. The reference
     and dot product agreed on all eight fixtures. Bend rejected
     a mutation that removed the hole-label equality test.

     A separate law equates the dot product with the native
     paired readout order, including its odd-before-even ordering.
     The readout order matched the same eight fixtures. The new
     routine entry used 12.47 CPU seconds and about 1 GB peak RSS.
     All 243 routine entries and four extended checks passed.
     Both standard negative controls were rejected. Independent
     kernel verification was skipped. The remaining proof must
     connect the native sparse digits to this total and verify
     the canonical join receipt.

192. Verify the native masked join and its guarded scan.
     The sparse readout contributes every reserved label at its
     exact physical weight, including labels omitted because their
     counts are zero. The production lower join therefore gives the
     physical count under the digit addition, scaling, deposit, and
     accumulation equations. The report proof also preserves
     transitions and peak scheduler sizes when a scan defers.

     The production scan uses this receipt when every column has
     options. The proof checks the actual geometry compiler and
     transfers the result through the production cache builder.
     The fixed-radix arithmetic specialization and the physical
     count for a scan with an empty option column remain open.

     Native runs matched four expected counts of 323,602, 859,
     215,528, and zero. The three compatible exact cases and two
     fuel cutoffs also matched the transition and peak counters.
     Both paths returned zero on contradictory masks. Bend rejected
     a mutation that advanced the hole label of an emitted term.

     The composed proof used 79.79 CPU seconds and 2.69 GB peak RSS
     on CPU under the 90 CPU and 180 wall second gate. All 244 routine
     entries and five extended checks passed. Both standard negative
     controls were rejected. Independent kernel verification was
     skipped.

193. Preserve canonical digits during bounded scaling.
     A factor at most the radix produces a carry smaller than
     the factor at every limb. The emitted digits stay canonical
     and the result uses at most one additional limb. The same
     bound applies to the factored implementation used by the
     roof-band weights.

     The two laws passed in 7.42 CPU seconds with 522 MB peak
     RSS. This supplies one operation in the proof that native
     counts fit the digit bound. The accumulated roof count's
     complete canonical digit proof is still open.

194. Verify the empty-option branch of the masked roof scan.
     If any column's compiled options are empty, the physical
     enumeration contributes no layouts. The production scan
     returns exact zero and reports zero work at every fuel budget.
     The proof shares the option guard with the plain prefix count.

     Nine CPU fixtures checked the scan and physical reference.
     They included three positive counts, conflicting masks, and
     single empty option sets at the first, middle, and last columns.
     Two smaller fuel budgets deferred on the nonempty schedule.
     Bend rejected a mutation that emitted a layout for an empty
     option set. The standalone proof used 13.52 CPU seconds
     and 766 MB peak RSS under the routine gate.

195. Verify the exact value of the production masked scan.
     Both paths through the native guard now have one value law.
     An exact result equals the population of the compiled masked
     schedule under the digit equations. The Boolean premise is
     equality to the actual guard and can always be instantiated
     with that guard and reflexivity. The scope includes depths
     through 31 and every fuel budget. A deferred result carries
     no count.

     The composed CPU check passed in 131.67 CPU seconds with
     2.99 GB peak RSS under the 135 CPU and 270 wall second gate.
     All 246 routine entries passed, including the new scale check
     and the final empty-option recheck. Both negative controls
     were rejected. The existing extended proof entries had no
     source changes in their dependency trees. Independent kernel
     verification was skipped.

     The fixed-radix attempt reached a checker stack overflow
     when unfolding the radix alias in the native addition law.
     The eleven-limb bound and the final recursive row-correction
     composition remain open.

196. Carry normalized digits through the native roof-band join.
     Chunked multiplication, guarded lower deposits, and the
     multiply-and-accumulate step preserve normalized digits.
     The full segmented lower lookup and band fold preserve
     their coefficient cache, and the exact native join report
     carries a normalized result. These laws require normalization
     of the coefficients and emitted upper counts. The native
     radix is checked to hold the 2,048 multiplier in the proof.
     Explicit call equalities keep the large unary radix out of
     comparisons in the weighted fold.

     A normalized exact value bounded by a canonical structural
     capacity inherits that capacity's digit limit. The source
     invariants and structural comparison for masked scans remain
     to be composed with the fixed-radix value proof.

     The operator check took 7.52 CPU seconds. The final join check
     and negative controls took 9.13 CPU seconds. Peak RSS was 511
     and 623 MB respectively. Three native fixtures covered
     zero, a product wider than a native word, and a joined count
     with two upper terms. The product proof rejected a mutation
     that retained a noncanonical zero limb. Both standard negative
     controls were rejected. Independent kernel verification was
     skipped.

197. Identify the masked value with the prepared correction count.
     For a full-height 10×20 row query, the physical masked
     schedule has exactly the prepared row model's weighted
     count at zero mixed rows. The proof uses the same lower
     assembly, upper plan and forced masks and transports the
     enumerated list before taking its count. It applies to every
     plan and does not consume fuel.

     The standalone composition passed in 32.64 CPU seconds with
     2.08 GB peak RSS. It has its own 60 CPU and 120 wall second
     check. The ordinary masked enumeration entry keeps its
     previous proof and budget. Applying the identity to the
     exact, normalized, bounded production leaf is still required
     before invoking recursive row correction.

198. Bound lower-row weights and verify the native scale.
     Each row has at most as many free cells as mask columns.
     For at most thirteen columns each generated coefficient is
     at most 1,716. Legal-row filtering preserves that bound.
     The proof covers the actual binomial term writer used by
     the lower coefficient sweep.

     The production scale has its exact natural-number valuation
     at the configured radix. For factors within the lower-row
     bound, it also preserves normalized digits. The proof uses
     an explicit equality for the native entry call to avoid
     unfolding the large unary radix during comparison.

     The focused check and standard negative controls used
     7.60 CPU seconds and 515 MB peak RSS. The row-weight proof
     rejected a mutation that added 1,717 to each legal weight.
     Independent kernel verification was skipped.

199. Carry normalization from the lower coefficient seed to the native cache.
     A checked read uses the array invariant at the actual
     address. A scatter changes one coefficient using the
     bounded scale and normalized addition. The same invariant
     is preserved across each row and across the full sweep.
     The ten-column specialization discharges the mask width,
     seed, and scaling premises. The production cache builder
     inherits the resulting invariant through its checked
     prepared-cache equality.

     Native addition preserving normalization is the remaining
     premise of the cache law. The emitted upper counts and the
     structural capacity comparison remain open. The native
     scaling value equation is available separately from step 198.

     The routine proof and standard controls took 10.58 CPU seconds
     with 773 MB peak RSS. A native fixture matched three reference
     coefficients and found canonical digits in all 121 meaningful
     slots for each of two masks. The scatter proof rejected a
     mutation that emitted a noncanonical zero limb. Independent
     kernel verification was skipped.

200. Share the native array deposit proof between coefficient and histogram code.
     Any pointwise array invariant closed under addition survives the
     actual read, combine, and write. The lower-cache proof now uses
     this law for scatter updates.

     Both focused entries, the 11 affected routine entries, and
     the standard negative controls passed. The 135 CPU second
     roof-leaf check reached its cap during the parallel checks.
     Independent kernel verification was skipped.

201. Preserve normalized upper digits through bin updates and readout.
     Bend checked hole-cap filtering, parity shifts, and the native
     sparse merge under normalization-preserving addition. The same
     array law from step 200 covers both terminal histogram deposits.
     Reading the final histogram produces normalized join terms when
     every coefficient is normalized. Normalization across the full
     upper scheduler and the native addition equations are still open.

     Both focused entries and the standard negative controls passed.
     The bin proof rejected a parity-shift mutation that introduced a
     noncanonical zero digit. Independent kernel verification was skipped.

202. Bound the raw relaxed leaf through its masked schedule.
     The reference enumeration adds at most the product of its option
     counts times a uniform bound on the terminal weight. The actual
     masked compiler contributes at most 240 options per input column,
     so ten columns give at most 240^10 upper paths. Bounding the
     physical terminal weights and deriving the limb budget remain open.

     On the 10×20 cap-85 key, with upper row bit 0 required full, a
     native query at the fully fixed board
     `824278, 611405, 210933, 146939, 547125, 275546, 317309, 621688, 392811, 69639` returned relaxed count 1.
     The structural checker rejected the board, so the structural
     capacity of the complete prefix is zero. The nine-column prefix
     had relaxed count 215,528. This pins the structural comparison
     to the corrected count.

     The focused check and standard negative controls used 13.65 CPU
     seconds and 714 MB peak RSS. All 253 routine entries, the proof
     index, both negative controls, and all seven composed roof
     checks passed. Independent kernel verification was skipped.

203. Bound the sum of the physical weights in one lower row.
     For consistent masks, the accepted population weights are bounded
     by the sum of the corresponding Pascal row. The bound is two
     raised to the number of free cells. Empty and full row filters
     only reduce that sum. The focused Bend check, proof index, and
     both negative controls passed. Independent kernel verification
     was skipped.

204. Bound the entire relaxed masked count with the physical lower band.
     A coefficient can receive at most the 121 source slots times
     the aggregate row weight times the previous coefficient bound.
     The twelve-row assembly and the 121-term terminal fold give a
     uniform bound regardless of the upper label, parity, or cap.
     Bend checked the composition with the production masked schedule
     and bounded its formula by a symbolic power of two. The actual
     ten-column prefix masks give exponent 291. Consistency of their
     lower rows is available from the prefix validity theorem.

     The native digit fixture computed `240^10 × 121^13 × 2^120`
     and checked that it fits eight 37-bit limbs. The direct Nat
     fixture exceeded the native 48-bit immediate range; the wide
     digit version uses repeated checked small-factor operations.
     Direct normalization of the concrete comparison exhausted the
     routine budget. A larger scratch attempt was stopped at about
     9.1 GB peak RSS. The formal comparison to the configured radix
     and the canonical masked receipt remain open.

     All 254 routine entries passed after rerunning four entries
     against the final source. The proof index and both negative
     controls passed. All seven composed roof checks passed after
     retrying the relaxed join under its existing 90 CPU second cap.
     Independent kernel verification was skipped.

205. Fit the relaxed leaf ceiling within the native digit limit.
     A full word of maximum digits is one less than the corresponding
     radix power. This witness lets the existing comparison law convert
     a strict value bound into a digit-count bound for a normalized
     number. The configured upper and lower radix factors contribute
     at least 13 and 14 bits, respectively. The resulting 297-bit
     lower bound on eleven limbs exceeds the relaxed ceiling exponent
     of 291. Both arithmetic proofs stay symbolic at large values.

     Bend checked that a normalized native number with the exact
     count within the ceiling supplies the canonical eleven-limb
     weight required by row correction. The conditions still have to
     be supplied for each actual masked receipt. A separate assertion
     for eight limbs hit the ordinary CPU limit while expanding the
     full lower radix factor. The eleven-limb proof and standard
     negative controls passed. Independent kernel verification was
     skipped.

206. Specialize the canonical weight proof to native forced-row masks.
     The actual prefix supplies a consistent lower row mask and exactly
     ten columns. An equality relating the exact count to the assembled
     masked population transports its binary ceiling. With normalized
     digits, the resulting weight fits the native correction format.

     The combined proof and standard controls used 14.23 CPU seconds
     and 905 MB peak RSS. Exposing the exact assembly expression in the
     equality type avoided expanding a reference population during
     checking. A scratch mutation to seven digits was rejected by the
     binary budget check. All 255 routine entries, the proof index,
     both negative controls and all seven composed roof checks passed
     after bounded retries. Independent kernel verification was skipped.

     The composed prototype using the native prepared-receipt wrapper
     exhausted the checker stack. The isolated assembly conversion
     and the exact masked reference weight both checked. The radix
     wrapper for native addition also still exhausted the stack.
     The checked reference-weight law remains the arithmetic input
     for completing the native receipt proof.

207. Certify normalized exact receipts for the prepared masked count.
     The proof relates the 121-slot lower assembly to the prepared
     lower model through the slot-count equality. It uses the same
     upper byte masks and compiled plan on both sides. Given the
     exact count and normalized digits, the receipt has the eleven
     limbs required by row correction. Deferred and unsupported
     receipts carry no count.

     The composed Bend check passed in 141.54 CPU seconds and 2.46 GB
     peak RSS. The proof keeps assembly conversion separate from
     receipt inspection. Loading the proved masked-weight body also
     avoids the reduction triggered by the scratch law-only import.
     Independent kernel verification was skipped.

208. Compose the prepared receipt with the actual native scan.
     The theorem uses the configured digit valuation and the actual
     report from the masked scan. Its exact-count witness comes from
     the production scan law, including the zero receipt when a
     column has no options. Under the digit arithmetic and output
     normalization premises, the result satisfies the eleven-limb
     row-correction format for the compiled prepared count.

     The composed Bend gate passed in 151.39 CPU seconds and 2.71 GB
     peak RSS. The proof connecting the prepared count to the full
     recursive query still needs integration. The prepared-mask law
     passed its regular gate. A scratch bridge exceeded its resource
     cap when comparing the full query expressions. The native merge
     addition wrapper also still hits the checker stack limit.
     All 255 routine entries and all seven composed roof checks
     passed after bounded retries. Both negative controls and the
     proof index passed. Independent kernel verification was skipped.

209. Use one plan for the masked scan and the recursive count query.
     Reassembling its interior checks and border gives the same plan.
     Rewriting the prepared query with that equality lets the masked
     partition law apply without evaluating two copies of the plan.
     The theorem equates the masked population and the recursive
     reference at zero mixed rows.

     The composed prepared-mask gate used 34.10 CPU seconds and 1.43 GB
     peak RSS. Independent kernel verification was skipped.

210. Compose native masked scans through the seven-row correction core.
     Each leaf uses the prepared count for its actual forced masks.
     The production depth selection supplies the scan's range premise.
     The row and radix equalities carry the canonical receipt into
     correction. The configured scale, deposit and accumulation
     equations come from their existing checked proofs. Exact results
     from `Bound.corrected_fixed` therefore carry the canonical count
     of the seven-mixed-row model under the two native addition
     equations and leaf normalization.

     The composed gate passed in 255.66 CPU seconds and 5.04 GB peak
     RSS. The public prefix-length guard checked separately. The
     equality between its selected branch and the correction core
     still hit the checker stack limit. The checked result applies
     to the core called directly by the codec's fallback.

     Native 85-hole fixtures returned 323,602 at nine fixed columns
     and 45,325,991,820 at eight. A direct last-column enumeration
     reproduced the nine-column count in 12.8 CPU seconds with
     1.67 MB peak RSS. All 255 routine entries and all seven composed
     roof checks passed after bounded retries. The proof index and
     negative controls passed. Independent kernel verification was
     skipped.

211. Share the native layer invariant and verify both emission branches.
     A single checked slot insertion now carries either hole bounds or
     normalized digits. The initial occupied slot supplies normalized
     coefficients at any radix of at least two. An actual `Merge.emit`
     preserves them in the next layer or terminal histogram under the
     corresponding native addition closure laws. The focused check took
     9.62 CPU seconds and 789 MB peak RSS.

     The factored addition equation checked at the configured quotas
     with an explicit radix argument. Changing the statement to use the
     fixed native wrapper still overflowed the checker stack with a
     270-second CPU allowance, after about seven CPU seconds. The
     native addition equations and whole-scheduler normalization remain
     open.

     All 255 routine entries passed after a serial retry of the one
     entry that reached its CPU cap during the four-worker run. The
     proof index and both negative controls passed. Independent kernel
     verification was skipped.

     The deep masked-scan check reached the old 270-second CPU cap
     while other checks were running. The heavy budget now allows 330
     CPU and 420 wall seconds. With the other Bend checks finished, the
     retry passed in 254.34 CPU seconds, 238.54 wall seconds, and 4.30 GB
     peak RSS. All seven composed roof checks passed.

212. Verify normalized digits through the native grouped layer scan.
     The scan proof now accepts an invariant and a preservation proof
     for one original byte. The digit instance reuses native emission
     preservation through grouped choices, repeated source reads, and
     fuel exits. The hole-bound theorem uses the same scan proof. All
     three focused check entries and both negative controls passed.
     The focused checks used 16.80 CPU seconds in total and peaked at
     780 MB RSS.

213. Carry digit normalization through the actual masked spectrum.
     The existing scheduler induction now accepts the per-layer
     invariant. The digit instance starts with the native seed,
     preserves normalization through each intermediate layer, and reads
     normalized terms from the terminal histogram. Its inputs are the
     production forced-row option lists, with at most ten columns and
     depth at most 31. It uses the two native addition closure premises
     and a normalized one at the selected radix. The focused spectrum
     entry passed in 11.02 CPU seconds with 817 MB peak RSS.

     All 255 routine entries passed across the initial suite and
     focused reruns. Four callers needed the original hole-support
     slot-read signature, now provided by a specialization. Two
     routine checks reached their CPU limit under concurrent load
     and passed on serial retry. The proof index, negative controls,
     and all seven composed roof checks passed. The heaviest check
     used 279.45 CPU seconds and 3.54 GB peak RSS. Independent kernel
     verification was skipped.

     The lower cache and weighted join have separate normalization laws.
     Connect the actual cache snapshot to the join, combine it with
     the new spectrum law, and discharge the remaining native addition
     premises to close normalization for the prepared leaf. The
     direct attempt to pass a runtime array witness to the fixed
     weighted sum hit the checker stack limit.

214. Verify normalization of the weighted join on the actual cache.
     The array proof now carries the radix through its ordinary index.
     An update needs addition closure only at that index. The lower
     sweep and terminal histogram use the digit predicate directly.
     This keeps the fixed radix out of specialization of the recursive
     array proof. Explicit equalities also connect the accepted weight
     branch to its segmented loop before comparing digit invariants.

     The fixed weighted fold accepts a runtime array tree and its
     pointwise invariant. The native cache wrapper snapshots the actual
     array, runs the fold proof, and transports the result to the actual
     join using exact cache equality. Cutoff results and every completed
     weighted sum are covered. The focused proof run passed four entries
     and both negative controls in 37.48 CPU seconds total, with 898 MB
     peak RSS.

215. Verify normalized digits for the actual masked measure.
     Specialize the upper invariant at the configured radix and prove
     the ten-column mask width from the prefix generator. The join
     consumes the normalized cache built by the actual lower sweep and
     the normalized spectrum built by the compiled plan. If any option
     column is empty, the same result invariant checks the measure's
     exact zero. The theorem covers every full-height prefix mask and
     forced-row pair for layout depths at most 31, under the native
     addition closure premises.

     The integrated measure and the negative controls passed. The run
     used 13.89 CPU seconds with 803 MB peak RSS. Connect this theorem to
     the correction's leaf contract at each configured depth and
     establish the native addition equations and closure.

     All 255 routine entries and all seven composed roof checks
     passed. The relaxed join hit its CPU limit during the parallel
     run and passed in 80.33 CPU seconds on serial retry. The deep
     leaf check used 292.06 CPU seconds and 3.62 GB peak RSS.
     Independent kernel verification was skipped.

216. Supply leaf normalization inside the native row correction.
     Apply the masked measure law at the production depth selected
     for each number of fixed rows. The existing depth law gives
     the scan range premise and the full-height key equality
     transports the invariant to the exact correction leaf call.
     The corrected count now assumes only exact value and
     normalization preservation for each native addition operation.

     The composed leaf gate passed in 287.41 CPU seconds,
     324.36 wall seconds, and 3.59 GB peak RSS. The proof index and
     both negative controls passed. Comparing the configured radix
     alias with its expanded product still overflowed the checker in
     an isolated arithmetic test. Independent kernel checking was
     skipped.

217. Check the configured native addition laws.
     Keep the two radix factors available until both operands are
     nonzero. Both public adders keep their signatures, and the
     nonzero branch shares the existing carry loop. The generic
     factored call agrees with the explicit-radix addition.
     Composition with the existing arithmetic proofs establishes
     exact value and digit normalization separately for the actual
     native digit and parity-bin adders.

     The native default controls matched the preceding build byte for
     byte. All 16,384 suffix assignments in the exhaustive check
     produced the same 2,036 retained words, with zero failures.
     Four alternating six-board runs at eight fixed columns all
     round-tripped. User CPU was 0.38–0.40 seconds for the previous
     build and 0.38–0.39 for the new one, with about 2.4 MB peak RSS
     in both. These samples show no clear throughput change.

     Specializing the entire correction directly with the checked
     arithmetic still overflows the checker. The focused attempt to
     specialize masked normalization reaches the fixed-radix
     comparison between the lower table alias and the pointwise
     array invariant. The checked correction entry retains its
     arithmetic parameters, each of which now has a separate proof.
     An isolated checker experiment that compares identical child
     terms before unfolding them accepted the focused masked
     normalization proof. Pinned verification still uses the original
     checker. A mutation dropping the left operand failed the factored
     call proof under the pinned checker.

     All 255 routine entries and both negative controls passed
     across the suite and focused reruns. All seven composed roof
     checks passed. The conditional correction check used 261.98
     CPU seconds, 247.10 wall seconds, and 3.89 GB peak RSS.
     Independent kernel verification was skipped.

218. Prove normalization for the production lower prefix cache
     with the configured native arithmetic. Keep the radix symbolic in
     the sweep's array invariant, and transport the normalization
     proofs across the radix equality at each add and scale. The new
     law checks the actual builder for every full-height prefix and
     hole cap. The change is confined to the proof modules.

     All 255 routine entries, both negative controls and all seven
     composed checks passed across the suite and isolated reruns.
     The full-bin and relaxed-join checks reached their CPU limits
     during the parallel suite and passed in isolation. The deepest
     composed check used 294.83 CPU seconds, 340.58 wall seconds and
     3.57 GB peak RSS. Independent kernel verification requires the
     unavailable Lean 4.34.0.

     A focused scratch check accepted a grouped scan with a configurable
     proof index and witness. The native upper scheduler and finished
     correction still need the composed proof with the checked arithmetic.

219. Normalize every exact receipt of the native masked count.
     The grouped scan and scheduler share an index transition. Hole
     support advances by seven per column. Digit proofs keep the radix
     index fixed and use equality to justify the physical adders.
     This covers intermediate sparse merges, the terminal histogram,
     both option-guard branches, and the lower-band join. The native
     masked-measure law supplies the two checked addition closures.

     The focused checker accepted the production law in 13.85 CPU
     seconds, 11.49 wall seconds and 893 MB peak RSS. All 255 routine
     entries, both negative controls and all seven composed checks
     passed across the suite and isolated reruns. Three routine checks
     and the relaxed join hit CPU limits during the parallel run.
     The deepest check used 320.30 CPU seconds, 400.03 wall seconds
     and 2.69 GB peak RSS. Independent kernel verification was skipped.

     The refactor is confined to proof code. Exact canonical counts
     from the full row correction still need the value proof and
     normalization law in the same composed check. A candidate reached
     the parallel wall limit and is under isolated verification.

220. Discharge the remaining arithmetic premises of the fixed native
     row correction. Use the checked native masked-measure normalization
     at every correction depth. Supply the exact value equations for
     the native digit and parity-bin adders. The composed law now checks
     every prefix, hole cap and fuel value for the full-height key.
     Each exact receipt has canonical digits for the seven-mixed-row
     model. The law leaves resource cutoffs as non-exact receipts.

     The first parallel scratch attempt reached its wall limit.
     Isolated scratch verification passed with 258.94 CPU seconds,
     242.90 wall seconds and 4.66 GB peak RSS. The integrated proof
     passed the standard composed gate with 259.23 CPU seconds,
     242.30 wall seconds and 2.89 GB peak RSS. The proof index and
     negative controls passed again. The other checks do not import
     the two correction modules changed in this step. Independent
     kernel verification was skipped.

     Focused scratch proofs also established that the public adaptive
     counter calls the same correction core for large products and
     on deferral of the intermediate merge. The branch proofs have
     yet to be integrated. The corrected model's correspondence to
     the canonical board population and its structural capacity
     bound remain open.

221. Check both public adaptive routes into fixed row correction.
     The large-product route passes the original prefix, cap and fuel
     directly to the correction. The intermediate route gives the
     same correction receipt when the merge returns Deferred. Both
     proofs use the actual prefix and option guards. The existing
     zero and direct-count paths keep their contracts.

     All 255 routine entries, both negative controls, and all seven
     composed checks passed on CPU. The focused dispatch check took
     9.58 CPU seconds and 662 MB peak RSS. Independent kernel
     verification was skipped. The remaining count bridge identifies
     the corrected weighted model with canonical excluded boards.

222. Check the terminal weight of the corrected population.
     The seven row tests agree with the canonical row masks once the
     separated ceiling runs supply the eighth mixed row. The bound check
     in the canonical terminal adds no lost mass, since over-cap words
     already have zero lower-band weight. For each completed word
     represented by a packed grid, the two models contribute the same
     weight. This leaves the sum across the complete option schedule
     and its comparison to structural capacity to prove.

     The new routine entry passed in 14.03 CPU seconds with 843 MB
     peak RSS. The proof index and both negative controls passed.
     The other entries and seven composed checks passed in the
     preceding sweep and have no dependency on the new module.
     Independent kernel verification was skipped.

223. Compose the public dispatch with the proved native correction.
     For a supported full-height prefix, a large option product or a
     deferred intermediate merge now gives the checked weighted
     mixed-row count whenever the public counter returns Exact.
     The integrated composed gate passed in 264.32 CPU seconds,
     248.13 wall seconds and 4.11 GB peak RSS. The proof index and both
     negative controls passed. The correction modules are exercised
     by this gate. Independent kernel verification was skipped.

224. Carry the terminal weight equality through the complete option schedule.
     Every byte offered by the compiled column masks fits its eight-bit
     representation. The proof uses that bound to rebuild the packed grid
     at each leaf. It follows both the accepted child and the remaining
     choices, using the same geometry gate as the raw histogram. With
     any lower coefficient model, the corrected seven-row population
     equals the sum of canonical terminal weights over the actual schedule.
     The composed root check applies this to every full-height prefix
     with the production masks, compiled plan and assembled coefficients.
     The identification of that sum with the canonical histogram's
     hole-and-parity readout and the structural capacity bound remain open.

     The focused check and both negative controls passed on CPU.
     The focused test used 13.95 CPU seconds, 11.33 wall seconds and
     883 MB peak RSS. The integrated correction root check took 69.30 CPU
     seconds, 72.35 wall seconds and 2.16 GB peak RSS. Bend rejected a
     scratch mutation omitting the remaining choices at a branch.
     All 257 routine entries passed within their normal limits,
     with two unchanged entries rerun serially after parallel CPU
     cutoffs. Independent kernel verification was skipped.

225. Prove that the canonical histogram and the terminal-weight
     traversal give the same prefix count. A completed word deposits
     in exactly one reserved hole-and-parity bin if its terminal gate
     passes. The checked remaining-hole budget keeps every read within
     the geometric address range. Addition and the geometry gate commute
     with the weighted sum, so the result holds across every choice.
     The explicit layout readout uses the same bin counts and weights.

     The focused `make test` passed with both negative controls in
     18.88 CPU seconds, 17.11 wall seconds and 925 MB peak RSS.
     All other routine entries retain their sources and imports.
     The physical population composition and structural capacity
     comparison remain open. Independent kernel checking was skipped.

226. Connect the corrected prefix count to physical boards.
     The complete schedule proof and the canonical layout readout
     identify the same sum. The physical population theorem equates
     that sum with the number of reconstructed boards. The composed
     equality applies to every full-height prefix, hole cap and fuel
     parameter. The population's existing occurrence theorem identifies
     its members with the canonical ceiling exclusion and catalog gates.

     The composed check passed using 192.20 CPU seconds, 180.70 wall
     seconds and 4.01 GB peak RSS. The 90 CPU second check reached its
     limit. All seven existing composed checks passed. The proof index
     and both negative controls passed. Independent kernel checking was
     skipped. The structural capacity comparison and the dense native
     query proofs remain open.

227. Put canonical physical boards in the structural codec's word order.
     Encoding and decoding are inverse for every column count at 20
     rows. An exact collected leaf list reconstructs its source word.
     The catalog's reversed scan yields the same full-row mask,
     occupied-row mask, cell count and hole count as the grid.
     A separate theorem equates each compiled column observation with
     the corresponding top-first word prefix. These results supply the
     representation bridge for comparing the two prefix counts.

     The focused test and both negative controls passed in 7.18 CPU
     seconds, 4.95 wall seconds and 714 MB peak RSS. Existing proof
     entries retain their imports. Independent kernel checking was
     skipped. The population and prefix interval counts still need
     to be connected through the word representation.

228. Count exact word populations in the ordinary reference tree.
     The generic occurrence law partitions a word list at each actual
     next bit and counts exactly one completion for each admitted leaf.
     The interval law proves that a population whose words all match
     the fixed prefix has the same length after restricting it to that
     prefix and removing the fixed bits. Together the laws give the
     complete reference interval count from occurrence and prefix
     evidence. The physical population still needs that specialization.

     The focused Bend check used 7.04 CPU seconds, 4.76 wall seconds
     and 854 MB peak RSS. Existing routine and composed entries retain
     their proof sources. Independent kernel checking was skipped.

229. Prove the structural capacity bound for the physical roof count.
     Mapping every grid to its exact word preserves its occurrence
     count. The structural reference with an explicit prefix predicate
     uses the same admission, ceiling, and fixed cells at every leaf.
     It therefore counts the physical exclusions exactly. The
     structural capacity is the physical exclusion count plus the
     retained count for every full-height prefix. This leaves agreement
     with the corresponding subtree of the unrestricted reference and
     its native row-sweep weights to establish.

     The 90 CPU second scratch check reached its limit. The integrated
     composed check passed in 143.26 CPU seconds, 134.08 wall seconds
     and 4.36 GB peak RSS under the heavy allowance. No executable or
     existing proof entries changed. The index and standard negative
     controls passed. Independent kernel checking was skipped.

230. Prove the interval partition in the ordinary reference tree.
     A physical member observes the whole fixed prefix. The filtered
     and unfiltered removal predicates therefore agree on every leaf
     below that prefix. The physical population count is exactly the
     removed weight there, and subtracting it gives the retained weight
     for any full-height 10×20 prefix and hole cap. Walking that prefix
     from the reference root gives the same subtree. The native cursor
     visits the same bits, and a nonempty native query reads them in
     chronological order.

     The composed subtree check passed in 197.98 CPU seconds,
     219.12 wall seconds and 4.29 GB peak RSS. The native exhaustive
     target checked 16,384 suffix assignments, retained 2,036, and
     reported zero failures. All 262 routine entries, the proof
     index and both negative controls passed. Runtime sources are
     unchanged. Independent kernel verification was skipped. Native
     structural weights and adaptive receipts still need to supply
     the proved intervals to the complete rank/select plan.

231. Connect the small and completed intermediate counts to the public
     dispatcher. A legal small option product reaches the direct
     counter at the same key, prefix, and fuel. The intermediate path
     returns a completed exact receipt unchanged. The native route
     transports canonical receipt evidence to the actual query, and
     the structural partition proves that its zero-capacity shortcut
     returns a canonical zero exclusion count.

     The dispatch and route checks used 8.38 and 10.25 CPU seconds.
     Bend rejected a scratch mutation that returned one exclusion
     instead of zero on a structurally empty prefix. Specializing the
     direct arithmetic receipt with the existing native arithmetic
     proofs still overflows the pinned checker. All 262 routine
     checks passed after three unchanged entries were retried serially.
     The larger correction dependency hit the wall limit alongside the
     routine suite and passed its retry in 292.00 CPU seconds and
     297.98 wall seconds. No runtime code changed. Independent kernel
     verification was skipped. The candidate
     composition of the zero- and one-child physical counts reached
     the checker limit. Its scratch proof is retained for the deferred
     prefix-split fallback. The checked ordinary subtree partition
     still supplies the reference interval at each individual prefix.

     CPU performance prototypes preserved native outputs. A
     lower-band residue suffix array replaced the coefficient scan
     with one lookup. The dense exhaustive case still found zero
     failures, and six-board paired runs with seven and eight fixed
     columns had overlapping CPU and encode/decode timings.

     A sample of the full-root correction found substantial allocation
     cleanup in hash insertion and coefficient merging. A prototype
     using explicit hash-probe outcomes in place of the per-probe
     continuation retired 7.8% fewer instructions on a capped root scan.
     Both versions deferred at the same transition and had the same
     counters. The completed full-root relaxed count visited 26,219,040
     transitions with identical results and reduced retired instructions
     by about 0.6%. RSS stayed near 191 MiB. The last baseline overlapped
     proof checks, so the timing is unsuitable for a speedup claim.
     A four-thread prototype also evaluated the outer row correction
     and its uniform penalties in parallel. It reproduced the exact
     three-column count, with 13.65–13.84 s baseline user CPU and
     13.79–13.92 s parallel user CPU. The fixed columns already make
     the correction row mixed, so both penalties skip and this trial
     leaves speed on nontrivial parallel branches unmeasured. A
     synthetic test with an active uniform branch returned zero in
     both implementations. All three prototypes stayed in scratch.
     Raw logs are under `../artifacts/codec/roof-prefix/` in
     `suffix-bench/`, `probe-insert/`, and `parallel-correction/`.

232. Resolve a common prefix once for repeated roof-codec queries.
     The prepared interval keeps the same suffix cursor and enclosing
     rank offset. The proof checks both prefix branches, then verifies
     encoding and canonical decoding against the counted reference
     given exact split, suffix readiness and digit premises.

     A/B/B/A at the 10×20, 85-hole key reused the next two columns
     from the seven-column starting plan and the next one from the
     eight-column plan. Each run encoded and decoded the same six
     boards. Every enclosing ID matched the baseline. Milliseconds:

     | Starting plan | Mode | Build | Encode six | Decode six | Max RSS |
     | --- | --- | ---: | ---: | ---: | ---: |
     | Seven fixed columns | Ordinary | 122–141 | 3022–3116 | 3052–3085 | 18.36 MiB |
     | Seven fixed columns | Prepared slice | 666–689 | 5 | 4–5 | 18.36 MiB |
     | Eight fixed columns | Ordinary | 13–17 | 192–247 | 197–205 | 2.22 MiB |
     | Eight fixed columns | Prepared slice | 39–44 | 6–7 | 4–6 | 2.22 MiB |

     Preparation includes creation of the same enclosing plan used
     by the baseline. The proof check passed in 9.01 CPU seconds.
     Both timings had other local proof work running. The large
     differences establish the benefit on the shared-prefix batches.
     Full-root cold query latency and unrelated batches were not
     measured. The native guard checks rejected IDs just below the
     slice, at its end, and with a noncanonical digit representation.
     Bend rejected an isolated mutation that dropped the offset on a
     one branch. The standard dense exhaustive check passed with
     2,036 retained boards and zero disagreements across 16,384
     suffixes. Independent kernel verification was skipped. Raw
     measurements are in `../artifacts/codec/roof-prefix/shared-prefix/`.

233. Check the physical split between the two next bits. Project the
     prefix-bearing query to its hole cap when building the ordinary
     reference tree. The two child counts then use an identical rule
     and context. The composed Bend proof checks that physical boards
     counted at a parent prefix are accounted for exactly once in the
     zero and one branches whenever a bit remains.

     The generalized scope check passed in 6.54 CPU seconds. The
     composed subtree proof passed in 272.24 CPU seconds, 310.26 wall
     seconds, and 4.11 GB peak RSS using the existing heavy budget.
     Runtime sources are unchanged. Independent kernel verification
     was skipped.

234. Retry deferred roof counts on bounded next-bit prefixes. Exact
     probes are reused immediately. A deferred prefix can make two
     smaller requests, clamped to the remaining word length. Only a
     pair of exact receipts supplies a sum. The proof checks that
     every resulting exact count has the requested value and fits
     the canonical eleven-limb representation, under exact backend
     receipts, the prefix law and the count capacity premise.

     On the eight-column fixture the ordinary count at 8,000 fuel
     was 45,325,991,820. At fuel 1,000 per call, depth zero deferred
     and depth six recovered that same count. The retry also
     prepared the plan, assigned enclosing ID 31,239,388,450 to the
     fixture word, and decoded it back. The standalone receipt used
     1.38 CPU seconds and 18.20 MiB process peak RSS. The fixture
     validates availability at smaller per-call budgets and gives
     no total-work speedup measurement. The Bend proof entry and
     native fixture passed. Bend rejected a mutation omitting the
     right child from the sum. Independent kernel verification was
     skipped. Raw results are in `../artifacts/codec/roof-prefix/deferred-split/`.
     In a follow-up at caps 70, 75, 80, 84, 85 and 90, all six
     ordinary 1,000-fuel calls deferred and all six depth-six retries
     matched the exact 8,000-fuel count, including zero at cap 70.
     A separate zero-removal slice prepared successfully at zero fuel
     with an always-deferred counter and matched its enclosing ID.

     All 266 routine manifest entries passed across the two-worker
     sweep and the two focused retry entries. The proof index and
     both standard negative controls passed.

235. Derive retry readiness from local prefix evidence. The generic
     proof covers the exact depth clamp and both appended-bit steps.
     A caller supplies a receipt law for valid prefixes and a split
     law with a digit bound, instead of a recursive retry witness.
     The routine Bend entry passed in 8.40 CPU seconds. Independent
     kernel verification was skipped.

     On the 85-hole, eight-column fixture the ordinary probe at
     fuel 8,000 took 9–21 ms and peaked at 2.03 MiB. Depth-four,
     -five and -six retries took 53–54, 117 and 297–331 ms with
     per-call fuel 4,000, 2,000 and 1,000 respectively. Their peak
     was about 18.05 MiB. All returned the same exact count.
     Logs are in `../artifacts/codec/roof-prefix/retry-composition/`.

236. Prove that a representative column and ceiling bit determine the next
     relaxed geometry key. A scratch counter combined repeated hole and
     parity charges where its row summaries were already settled. Each
     native A/B/B/A query kept the 10×20, 85-hole key, the same initial
     prefix and fuel, and one CPU thread with GPU disabled. The two builds
     returned identical exact integers.

     | Fixed columns | Baseline query wall | Prototype query wall | Baseline user CPU | Prototype user CPU | Peak RSS, baseline / prototype |
     | --- | ---: | ---: | ---: | ---: | ---: |
     | Three | 18.73–19.08 s | 7.63–8.06 s | 14.01–14.39 s | 5.64–5.70 s | 68.5–68.7 / 68.5–68.9 MiB |
     | Six | 1.21–1.41 s | 0.54 s | 1.09–1.13 s | 0.46–0.48 s | 21.7 / 21.8 MiB |
     | Eight | 10 ms | 5 ms | below timer resolution | below timer resolution | 2.1 / 2.1 MiB |

     Other local checks ran during both builds' measurements. The root
     query and cutoff equivalence were outside this comparison. The
     production scanner still uses the original byte order, and the
     prototype stays in ignored artifacts. The ordinary relaxed merge
     check passed in 0.75 user CPU seconds. The checker rejected changing
     the proved successor to always mark an empty ceiling bit.
     Independent kernel checking requires the unavailable Lean 4.34.0.
     Reproduction sources and timing logs are under
     `../artifacts/codec/roof-prefix/retry-composition/charge-prototype/`.

237. Check equal continuation scores for grouped relaxed bytes. The proof
     carries the shared geometry and ceiling bit through the actual
     placement gate and verifies the same hole/parity update for any
     continuation score and source label. The focused Bend check passed
     in 8.09 user CPU seconds. The whole-source, completed-stage and
     scheduler-score checks also passed. The checker rejected a mutation replacing
     the second byte's parity with the first byte's parity in the proof.
     Native retry reproduced its exact count, enclosing ID and decode.
     The routine manifest run checked 263 of 266 entries and both
     standard negative controls. The three entries that hit their CPU
     limit passed under the original limit when run in isolation.
     Independent kernel verification remains open.

238. Connect appending a native bit to the ordinary subtree route.
     Bend checks that appending one bit makes exactly the corresponding
     branch, for any starting route and prefix. The focused entry passed
     in 10.64 user CPU seconds. The separate physical retry composition
     exceeded the 330 CPU second heavy check. The checked route identity
     supports composing the child law at the route level, before
     expanding either side to physical board counts.

239. Finish the matched one-thread full-root pilot at the 10×20, 85-hole
     key. The plain and grouped scratch executables each returned the
     published exact exclusion, the integer starting `2640471081675413`
     in pass 96. The plain run used 846.62 s user CPU and 908.59 s wall.
     The grouped run used 642.80 s user CPU and 701.50 s wall. Peak RSS
     was 199.2 MiB in both runs. This is a 24.1% reduction in user CPU
     in the pair. The runs shared the host with other work. Logs are
     in `../artifacts/codec/roof-prefix/retry-composition/charge-prototype/`.

240. Add the opt-in relaxed scanner using counted ceiling, hole-charge
     and parity groups per representative column. Both scanners use the
     same traversal and row-correction machinery. The new proofs check
     multiplicities, original fuel units, the compact continuation
     score, spectrum scaling through a capped shift and both actual
     single-charge emission targets under their stated premises. The
     terminal proof derives the native address bound from the same
     geometric hole bound used by the plain path.
     Bend rejected a scratch mutation that dropped a repeated occurrence.
     The native suite passed, including charged counts of 1, 323,602 and
     45,325,991,820, a zero from incompatible masks, a fuel cutoff and an
     oversized-prefix rejection. The 266 existing routine entries
     passed across the manifest run and focused reruns. The three
     standalone charge entries passed in 7.74–8.39 user CPU seconds,
     and the standard negative controls passed. Keeping the charge
     laws in standalone entries removes their check cost from the
     ordinary scan's proof imports. The full charged scan and receipt
     invariant remains open. Independent kernel verification remains open.

     A/B/B/A of the implemented counter used one CPU thread, GPU off,
     the 85-hole key, identical prefix bits, and the same fuel. The three
     prefixes returned identical exact integers across builds.

     | Fixed columns | Plain count user CPU | Charged count user CPU | Peak RSS plain / charged |
     | --- | ---: | ---: | ---: |
     | Three | 13.54–13.78 s | 4.81–4.94 s | 68.8–69.2 / 69.3 MiB |
     | Six | 1.11–1.12 s | 0.35–0.37 s | 21.7 / 21.7 MiB |
     | Eight | 30–40 ms | 30 ms | 17.8 / 17.8 MiB |

     The paired dense benchmark passed both counters through the same
     focus, encoder and decoder. Each run produced the same six IDs in
     the same order and decoded all six boards. Seven-column plan setup
     fell from 145–149 ms to 76–78 ms. Eight-column setup fell from
     44–56 ms to 35–40 ms. The encode and decode timing ranges
     overlap across the paired batches.
     This comparison isolates the row-correction counter in both
     variants. The default dense codec keeps its adaptive dispatcher
     and the plain scanner. Logs and harnesses are in
     `../artifacts/codec/roof-prefix/retry-composition/charged-validation/`.

241. The implemented `roof-charged` executable reproduced the full-root
     exclusion and retained capacities from pass 96 for the 10×20,
     85-hole key. It reported the same 198-to-197-bit reduction. The run,
     including structural capacity readout, used 645.85 s user CPU,
     758.55 s wall and 199.6 MiB peak RSS on one CPU thread with GPU
     disabled. The printed capacities satisfy exact subtraction and the
     two adjacent power-of-two bounds. The raw receipt is in
     `../artifacts/codec/roof-prefix/retry-composition/charged-validation/root-charged.log`.
     The dense exhaustive fixture reported zero disagreements and the
     bounded-retry fixture reproduced the same count, ID and decode.

242. Prove the intermediate counted-charge scan against the original-byte
     reference. A complete source-slot expansion adds exactly the grouped
     contribution. Exact scaling and the checked grouping pass identify
     that sum with the guarded original-byte sum. The native occupied-span
     traversal adds those observations across every visited slot. For a
     ready source layer, the completed stage satisfies the existing
     whole-source continuation recurrence under the additive join and
     scaling premises. The prepared charges also preserve each original
     byte's hole cost bound for the terminal proof.

     The focused proof entries passed at the existing routine limits.
     Bend rejected changing the real expansion to discard all choices
     after the first group. The CPU-only native count suite passed. All
     ten extended checks from the preceding implementation pass finished
     successfully, including correction population, structural capacity
     and subtree counting. The charged terminal loop, preservation of
     stage invariants, and end-to-end charged prefix receipt remain open.
     Logs are in `../artifacts/codec/roof-prefix/retry-composition/charge-expand/`.

243. Compose complete charged intermediate and terminal scans. The
     charged scan preserves the destination's array shape, occupied
     span, open padding and next-stage hole bound. The terminal loop
     preserves histogram depth and gives the exact selected-bin
     observation across the occupied source. The scheduler proof
     preserves both layer premises and reproduces the relaxed backward
     count through the actual seeded masked prefix schedule whenever
     it completes. Its arithmetic premises are exact wide addition and
     scaling. The lower-row join, digit normalization and final public
     receipt still need to be composed for this backend.

     All 276 routine entries passed across the 272-entry manifest run
     and four standalone checks. Both standard negative controls and
     the proof index passed. The checker rejected shortening the
     charged occupied-source scan by one slot at
     `codec_roof_charged_scan_observation`. The executable used in the
     matched CPU benchmarks remains the same. Evidence is in
     `../artifacts/codec/roof-prefix/retry-composition/charge-expand/`.

244. Connect the charged scan to the physical lower-row join. For each
     masked scan with nonempty column options, the actual prepared cache
     and the sparse native histogram produce the weighted physical
     population with the exact digit arithmetic premises. A bounded
     scan preserves its cutoff, work and peak-size counters. The two
     counter paths share the prepared-cache proof. The composed charged
     entry passed in 162.77 user CPU seconds and 157.45 seconds wall,
     with 3.73 GB maximum RSS. The runtime executable is unaffected.

245. Bound every multiplier by the production column option count.
     Grouping and counting the charges preserve the total number of
     original bytes. Each individual multiplicity is bounded by that
     total, and each masked schedule produces at most 240 raw options
     per stage. The focused proof passed in 8.00 user CPU seconds. Logs
     are in `../artifacts/codec/roof-prefix/retry-composition/charge-join/`.

246. Share the native charged scan's invariant traversal. Bend now
     checks both hole support and digit normalization from the same
     slot reads, skip decisions and cutoff paths. The initialized
     masked scheduler emits normalized terms assuming normalized
     scaling through a multiplier of 240, digit addition and a
     normalized seed. The entry passed the routine check in 14.46
     user CPU seconds. A direct specialization with the configured
     native radix reached the machine stack limit. The production
     radix and lower-join normalization still need to be composed.

247. Verify the empty masked-query branch and lift canonical charged
     leaf receipts through the seven-row correction. The empty-option
     guard returns exact zero with zero work, and conflicting forced
     rows supply the zero branches needed by the shared correction
     induction. The composed traversal checks at a symbolic positive
     quota. It still requires the charged leaf proofs instantiated at
     that quota. Changing the production empty guard to emit one
     failed at the shared `run_zero` proof. The CPU-only native count
     suite passed, including the charged zero, exact counts and deferred
     cases. The plain relaxed-join gate passed under its existing budget
     after keeping its original proof path. The charged join recheck
     passed in 171.19 user CPU seconds. All 278 routine entries passed
     across the manifest run and focused reruns, with all 13 entries
     affected by the final edits rechecked. The proof index and both
     standard negative controls passed. Logs are in
     `../artifacts/codec/roof-prefix/retry-composition/charge-join/`.

248. Specialize charged normalization at the configured native radix.
     Pass the radix as a symbolic index with an equality to the native
     arithmetic through emission, scan and scheduler stages. This
     prevents the checker from expanding the wide radix during each
     type comparison. The final proof uses the existing native
     normalization laws for scaling, addition, the seed and the
     lower-cache join. It covers both outcomes of the public mask
     guard. The composed entry passed in 20.76 user CPU seconds and
     the registered extended gate passed in 23.75 seconds under
     concurrent validation. The routine suite passed its 278 entries
     across the manifest run and two quieter reruns at the normal
     budget. The carried-over extended checks all finished successfully.
     Explicit single-thread CPU-only native validation covered the
     count fixtures and all 2,036 retained IDs in the exhaustive
     dense fixture, with zero round-trip failures. Both unsplit
     exact-value compositions reached the wall limit under concurrent
     workloads. Logs and the isolated diagnostic compiler are in
     `../artifacts/codec/roof-prefix/retry-composition/charge-native/`.

249. Separate the charged prefix decision from the row-correction
     invocation. At a supplied quota, Bend checks that the guarded
     path preserves a canonical prepared receipt for fitting prefixes
     and returns unsupported after 200 bits. The routine proof
     entry passed in 9.93 user CPU seconds. Specializing the
     dependent receipt through the fixed-radix wrapper still reaches
     the checker stack limit. An A/B/B/A run of the six native
     charged fixtures used one CPU thread with GPU disabled and
     produced identical values and cutoff outcomes. Each batch used
     0.09 seconds of user CPU and the routed binary used 16 KiB
     more peak RSS. Logs are under
     `../artifacts/codec/roof-prefix/retry-composition/charge-native/thunk-guard/`.

250. Check the physical value of each exact charged masked receipt
     under the arithmetic premises, including zero when a column has
     no options. The nonempty case reuses the existing lower join and
     the same cutoff receipt. The registered charged join check
     passed in 242.09 user CPU seconds and 3.94 GB maximum RSS.
     Moving the shared lower-join lemmas into a separate
     entry increased the plain composed check cost, so the checked
     plain proof path stays in place. The logs are under
     `../artifacts/codec/roof-prefix/retry-composition/charge-native/minimal-value/`.

251. Verify the native restriction over a fitting slice of one
     column. A live endpoint before the boundary preserves both row
     masks and holds the exact concatenated partial word. Reading the
     last cell instead folds the completed word into both masks and
     resets the current word. The proof permits an existing partial
     column, untouched suffix columns, and any hole budget. The
     routine check passed in 10.98 user CPU seconds and rejected a
     scratch mutation replacing the occupied-row union with an
     intersection. Compose this law across arbitrary prefixes to
     supply the row-sweep invariants.
     The logs are under
     `../artifacts/codec/roof-prefix/retry-composition/charge-native/structural-fold/`.

252. Compose the column update across any list of complete words.
     The native cursor consumes those words in order and returns
     their exact row intersection and union at every live endpoint,
     with no unfinished cells in the next column. The routine check
     passed in 10.67 user CPU seconds. The remaining bridge splits an
     arbitrary prefix into complete words and an optional final slice.
     Logs are in
     `../artifacts/codec/roof-prefix/retry-composition/charge-native/structural-fold/rows/`.

253. Verify prefix geometry from the actual input list. The proof
     splits each column into a complete word and the untouched tail,
     or a partial word and its exact unread length. Restoring either
     split recovers the input. The catalog initial cursor then agrees
     with the independently packed intersection, union and current
     word whenever the native result is live. The proof covers
     empty prefixes and truncation at the board edge. The routine
     entry and smoke controls passed in 12.48 user CPU seconds.
     Bend rejected a scratch splitter that dropped the untouched tail.
     Logs are under
     `../artifacts/codec/roof-prefix/retry-composition/charge-native/structural-fold/list-prefix.UHsVxM/`.

254. Verify exact native hole payment for a fitting column slice,
     then compose the payments across the actual catalog bit prefix.
     The reference charges a zero only below an occupied cell in
     the same column. The cursor returns the total initial budget
     less those charges or rejects exactly when the budget cannot
     pay. The catalog law fits every supported height and uses the
     native initial balance. The registered entry passed in 10.70
     user CPU seconds including both smoke controls. Bend rejected
     a scratch model that omitted the debit of a complete column.
     The 280-entry suite at `3423e4b7` also passed, including a
     focused rerun after the roof trace guard hit its CPU limit.

255. Verify the native occupancy residue at every live catalog
     prefix. Counting only the consumed filled bits and reducing
     modulo the catalog modulus gives the observed residue. The
     implementation's increment and wrap are checked for moduli
     one, two and four. The single prefix proof entry checks
     geometry, payments and residue. It passed in 10.32 user CPU
     seconds including both smoke controls. Bend rejected a
     scratch occupancy model that skipped its filled-bit increment.

256. Compose geometry, payments and residue into the exact native
     acceptance test at an input prefix. The test rejects a failed
     payment and uses the observed masks and residue on live states.
     Whole column words recover their mask fold after flattening, and
     the streaming packed word agrees with the catalog's mask of its
     bottom-first bits. The proof entry and both smoke controls passed
     in 9.25 user CPU seconds. The carried-over extended roof checks
     passed, including the charged join and canonical digit checks.
     The row-transfer count and the complete catalog-statistics bridge
     remain open.

257. Split an arbitrary full-width board word into complete physical
     columns. The split has exactly the configured number of columns,
     flattens to the original input bits, and folds to the structural
     catalog's exact statistics. The proof reuses the existing typed
     word cut and the catalog's mask and drop laws. The registered
     check and both smoke controls passed in 9.92 user CPU seconds.
     The 280-entry snapshot at `f078813c` passed in full.

258. Discharge native numeric admission for all valid keys. The
     initial cap is at most 392, so nine bits suffice and converting
     the cap through a machine word preserves it. The debit bound
     shows why clipping the cap at the board size preserves every
     acceptance decision. Residue zero also agrees with the natural
     test for each of the three catalog moduli. The registered gate
     passed in 10.25 user CPU seconds with both smoke controls.

259. Connect the streaming structural decision to the original catalog
     at every complete word for every valid key. The catalog's mask,
     population and hole folds equal the prefix observations. The first
     whole column makes the two common-row mask seeds interchangeable.
     The registered check and both negative controls passed in 10.73
     user CPU seconds. Equality of the counted trees and correctness of
     native row transfers are still separate obligations.

260. Lift the complete-word theorem to equality of the catalog and
     residual reference trees. Follow the same bit route through both
     roots and compare the leaf labels. The existing uniqueness proof
     equates the two counted trees. At every valid prefix the count of
     its catalog subtree is the reference mass of the residual cursor
     after those bits. The registered proof and both negative controls
     passed in 15.30 user CPU seconds. Bend rejected a scratch proof
     that used the zero route in place of the one route. The native
     row sweeps still need to be proved against this common mass.

261. Verify the tracked sweep's local group bounds. The dropped count
     fits the actual loop limit exactly when it fits both the started
     columns and the hole budget. Choosing newly opened columns keeps
     the resulting active count bounded, and accounting for the
     distinguished column keeps the row population in range. Every
     affordable destination packs into the logical table at the
     computed residue. The minimum threshold arithmetic is shared with
     the value proof. Both registered proof entries and both negative
     controls passed in 11.53 user CPU seconds total.

262. Verify the actual tracked row deposit at an in-range logical
     destination. With a positive modulus, a fitting allocation and
     an affordable row, the destination slot fits the array and the
     native unsigned address preserves it. The observed read gains the
     contribution exactly at that destination, and the array depth is
     preserved. The check and both negative controls passed in 11.51
     user CPU seconds. The grouped loops still need a full weighted
     count invariant.

263. Verify both guards of the actual tracked row transfer and compose
     the two choices for its distinguished column. The observed slot
     gains the sum of their exact contributions under the additive
     valuation premise. Denied choices leave the table unchanged.
     The registered entry and both negative controls passed in 11.37
     user CPU seconds. The earlier frozen suite at `f077b9f6` passed
     all 280 entries and both controls.

264. Check the native nested loops against the exact two binomial
     sums under additive and scaling valuation. The source dispatcher
     uses the checked decoded bounds, skips empty coefficients and
     starts the loop at the exact affordable dropped-count cutoff.
     The registered check and both negative controls passed in 11.13
     user CPU seconds. The distinct frozen suite at `11194bad` passed
     all 280 entries and both negative controls.

265. Prove the full native tracked row advance under additive and
     scaling valuation. Each source read preserves the source table.
     Induction over the actual scan adds the grouped sum at each
     destination. The fresh-layer law starts this scan at zero in
     the actual allocated target. The final tally's numeric value is
     the sum along the selected residue lane. The registered entry and
     both negative controls passed in 9.93 user CPU seconds. A scratch
     mutation that repeated an opened count failed the group proof.

266. Verify the native tracked seed and factor the dispatcher's
     numeric contribution into a unit row weight times the source
     coefficient. The two binomial sums preserve this scaling.
     A sound zero test makes the skip branch contribute the same zero
     as ordinary multiplication. Thus the native source sum is a
     natural matrix update. Both registered checks and both negative
     controls passed in 22.82 user CPU seconds total.

267. Connect the initialized native scan to a natural coefficient
     vector through every row. Matching source reads imply matching
     matrix products, and every destination in the next vector has
     a checked native read. The final tally follows the bounded
     residue-lane ordinals and gives the same natural sum. This checks
     the entire tracked count-rows path under the stated allocation
     and arithmetic premises. The registered entry and both negative
     controls passed in 9.47 user CPU seconds. The frozen suite at
     `313fc1be` passed all 280 entries and both controls after the
     roof full-bin proof passed on its serial retry.

268. Specialize the whole tracked-count theorem to the actual scalar
     operations and to the wide add, scale, lift and zero test at
     symbolic radix factors. Direct substitution of the production
     factors and direct use of the fixed-radix operations both hit
     the checker's machine stack, so only the symbolic wide theorem
     is registered. The check and both negative controls passed in
     10.49 user CPU seconds. The scalar and wide native regression
     targets passed. A scratch change moving the actual initial unit
     to slot one failed the full tracked-count proof.

269. Count concrete suffix row words under every started-column mask.
     The labelled tree accepts exactly the requested dropped and opened
     quotas, every word has one such group, and each group has exact
     subtree counts. The product proof applies even when the two sets
     of columns are interleaved. Physical row population, next active
     count, and quota bounds agree with the grouped formulas. The
     registered ordinary entry passed in 14.34 user CPU seconds with
     both negative controls.

270. Verify that an individual physical suffix row projects to the
     grouped guard and destination for either first-column bit. The
     full hole check implies membership in both enumeration ranges.
     Rows in one group give the same contribution, so each matrix
     entry can use the exact counts of concrete labelled words under
     any compatible started mask. The registered entry and both
     negative controls passed in 14.01 user CPU seconds. A scratch
     mutation opening an already active column failed the labelled
     language proof. The frozen suite at `ebc86e22` passed all 280
     entries and both controls after the trace guard's serial retry.

271. Identify the tracked matrix entry with direct enumeration of
     all positioned suffix row words. Every typed word occurs once,
     and directly testing the words of a counted tree reproduces its
     count. Within a quota, summing physical contributions gives the
     matrix term. Exchanging the finite quota and word sums selects
     one group per in-range word. A word above the dropped-count
     cutoff contributes zero for both first-cell choices. The
     registered entry and both controls passed in 13.95 user CPU
     seconds. In isolation, omitting additional dropped groups
     failed the quota-grid law. The frozen suite at `c8a17083`
     passed all 281 entries and both controls on the first attempt.

272. Construct a physical reference sweep that expands each source
     occurrence into one successor for each admitted row and first-cell
     choice. It keeps the exact started mask. Every accepted successor
     fits the logical table and decodes to the same projected state.
     The empty seed and every repeated expansion preserve that property.
     The full one-layer histogram equals the sum of matrix weights over
     source occurrences. The focused entry and both negative controls
     passed in 14.23 user CPU seconds total. A scratch mutation that
     discarded the prior started mask failed the per-choice credit proof.
     The frozen suite at `3702fa4b` passed all 281 entries and both
     negative controls.

273. Group concrete source occurrences by their logical slots. A
     reusable finite-sum proof equates the literal weighted population
     with its dense dot product, including repeated indices. The
     actual matrix update gives the exact projected histogram at every
     row, from the verified empty seed. The tracked native count equals
     the final concrete residue tally under its existing arithmetic
     and allocation contracts. The focused entry and both negative
     controls passed in 14.48 user CPU seconds. A scratch mutation
     that counted only the first occurrence failed the column sum proof.
     The frozen suite at `110d7366` passed all 281 entries and both
     negative controls.

274. Identify the final residue-lane tally with direct acceptance of
     each concrete history occurrence. Exact division shows that a
     fitted slot contributes at the ordinal determined by its quotient
     if its remainder matches, and contributes zero otherwise.
     Swapping the finite sums preserves multiplicity, and decoding a
     projected slot recovers the occurrence's actual recorded residue.
     The focused entry and both negative controls passed in 15.94 user
     CPU seconds. A scratch mutation testing the next residue instead
     failed the per-occurrence proof.

275. Retain the selected full-width word at every step in the physical
     reference sweep. Erasing the recorded words gives the exact
     previous population in order, and the residue tally agrees.
     Every seeded trace has the expected number of rows and replays
     top-down to the saved state using the scheduled row constraints.
     The focused check and both negative controls passed in 16.47 user
     CPU seconds. The scalar and wide native row-sweep targets passed.
     The checker rejected both a trace that recorded a filled
     distinguished cell as empty and a replay that consulted the
     empty-cell gate for a filled cell. The frozen suites at
     `4330e787` and `b429d78f` each passed all 281 checks and both
     negative controls.

276. Prove exact membership of each full row sequence in the seeded
     sweep. A singleton counted tree isolates the requested row among
     all candidate words. Every matching parent replays to the same
     inspected state, so the next multiplicity is the parent count
     multiplied by the success test for the new step. The full induction
     gives one occurrence for successful replay and zero for rejection.
     The focused check and both negative controls passed in 14.17 user
     CPU seconds. Counting each success twice failed the insertion
     proof. The frozen suite at `fcf982f9` passed all 281 checks and
     both negative controls.

277. Encode the counted physical row traces in the catalog's
     column-major order at arbitrary rectangular dimensions. The two
     layouts round-trip, every decoded word has the required height,
     and the catalog extracts the exact transposed physical masks in
     right-to-left order. The residue-filtered encoded population has
     exactly one copy of each word whose replay accepts and no copies
     of a rejected word. Its length equals the physical tally. The
     focused check and both negative controls passed in 20.25 total
     user CPU seconds. The checker rejected both a column written
     bottom-first and a population filtered using the next residue.
     The frozen suite at `390ba58e` passed all 281 checks and both
     negative controls.

278. Verify the replay residue against the catalog's cell count.
     Every successful step preserves the correct remainder of the
     exact occupied-cell sum. Transposition and the catalog's
     column decoder preserve that sum. The required residue from
     `prefix_factors` accounts for occupied cells restored in the
     partial column. Under the exact consumed residue and restored
     cell split, the combined replay tests use the complete-board
     residue condition. The focused check and both negative controls
     passed in 16.29 total user CPU seconds. Removing the restored
     cells from the executable residue formula failed the prefix
     residue proof. The frozen suite at `9440ada9` passed all 281
     checks and both negative controls.

279. Derive the restored residue premises from the live prefix.
     The live cursor packs the consumed portion of the current column
     exactly. Reassembling the supplied physical words adds the unread
     cells to the cursor's consumed population, so its restored replay
     accepts precisely the catalog's whole-board residue on a successful
     sweep. The focused check and both negative controls passed in
     18.26 user CPU seconds. Zeroing the restored cells broke the
     partial-column cell-split law. The frozen suite at `67e5e398`
     passed all 281 checks and both negative controls.

280. Verify the catalog's full-row and internal-gap rules through the
     sweep's native row guard. The scan accepts arbitrary empty rows
     above the highest occupied row, including the empty board. The
     same guard on the pending row gives the whole-row decision when
     supplied exact completed-column flags and above-row occupancy.
     The registered focused check and both negative controls passed in
     2.23 user CPU seconds. An isolated mutation that ignored occupancy
     above the row failed the native guard proof.

281. Verify all three live prefix masks with the same physical-column
     induction. The open slice remains the input to residue restoration,
     and the completed columns give their exact union and intersection
     from the native initial masks. Both registered focused entries and
     both negative controls passed in 20.54 total user CPU seconds.

282. Verify the native row mask decoder against physical bit reads.
     Four fields read the required, forbidden, full and occupied masks
     at the given row. The fifth checks occupancy strictly above it.
     The focused check and both negative controls passed in 3.24 user
     CPU seconds. Including the current row in the above-row scan broke
     the law. The frozen suite at `e5fd0186` passed all 281 checks
     and both negative controls.

283. Recover physical occupancy on both sides of a sweep row.
     The completed-column fold agrees with the typed intersection and
     union of the supplied columns. Feeding those masks to the native
     decoder yields the physical row flags. Successful replay on the
     pending columns stores the exact columnwise union of its supplied
     higher rows. The two focused entries and both negative controls
     passed in 25.65 total user CPU seconds.

284. Verify the geometry of a replay step on the whole physical row.
     The completed masks agree with the ordered column grid and decode
     the current and higher rows exactly. The union of replayed pending
     rows supplies the other half of the above-row flag. The accepted-step
     law uses the joined physical row rule with the existing fixed-cell
     and debit gates. An isolated mutation that omitted higher pending
     cells failed the split-step proof. The final three focused entries
     and both negative controls passed in 38.71 total user CPU seconds.
     Sharing the grid operations avoids loading the replay closure for
     the geometric rectangle proof. The frozen suite at `05086344`
     passed all 284 checks and both negative controls. The scalar and
     wide native row-sweep fixtures passed at that revision.

285. Verify the catalog geometry through the entire physical replay.
     A row substitution now preserves the exact saved replay state,
     including rejection. The aligned replay splits into the catalog's
     full-row and occupied-prefix test on the joined board and the
     unchanged fixed-bit and hole-debit checks. The native completed
     column fold supplies the two exact masks for all rows, including
     empty prefixes. The composed entry replaces the separate completed
     and split-step checks in the routine registry. Both affected
     entries and both negative controls passed in 34.02 total user CPU
     seconds. An isolated mutation that checked only the pending
     rectangle failed the whole-board geometry proof. The frozen suite
     at `ad6695f6` passed all 284 checks and both negative controls.

286. Verify the row debit against the catalog hole count.
     A row charges precisely its empty cells with an occupied cell
     above them. Summing that term across rows agrees with the native
     column measure. A successful debit replay stores that total, and
     monotonicity replaces its repeated cap checks with one comparison
     against the final pending rectangle. The composed prefix admission
     law uses the full-board row rule, the supplied fixed-cell checks,
     and the catalog's pending hole cap. It replaces the geometry-only
     entry in the routine registry. The three focused entries and
     both negative controls passed in 43.85 total user CPU seconds.
     A scratch mutation that erased above-row occupancy from the hole
     charge failed. The frozen suite at `c3278dae` passed all 283
     checks and both negative controls.

287. Verify fixed-cell admission for the native prefix factors.
     The replay's fixed-bit predicate is an exact test of the first
     physical column. The generated masks pin every consumed top bit
     and leave the unread lower bits free. For a typed split of the first
     column, the native factor context accepts exactly when its top slice
     matches the consumed word. Other pending columns do not affect this
     result. An isolated mutation that forced unread cells empty failed
     at the native mask law. The three focused entries and both negative
     controls passed in 51.14 total user CPU seconds. The frozen suite
     at `9877ff12` passed all 283 entries and both negative controls after
     one serial retry.

288. Verify the original hole cap at the live cursor.
     The restored cap plus the completed columns' holes equals the
     initial cap clipped to the board area. Catalog measurement of
     the assembled continuation adds precisely those completed
     charges. The live pending comparison therefore agrees with the
     original whole-board comparison for any packed continuation at
     a valid key. The live residue proof now shares the same typed
     column decomposition. The three affected entries and both
     negative controls passed in 50.11 total user CPU seconds. The
     frozen suite at `558586d4` passed all 284 entries and both
     negative controls after two serial retries.

289. Verify structural replay at the actual live cursor.
     The decoded rows and the packed continuation have identical catalog
     statistics. The cell-count proof now reuses this law. The actual
     factor context supplies the completed-column geometry, and replay
     uses the original catalog hole cap on the assembled board alongside
     the joined grid's row tests and the fixed-cell test. The combined
     entry checks both earlier admission and budget proofs in one import
     closure. The three affected entries and both negative controls
     passed in 49.09 total user CPU seconds at ordinary limits. A
     scratch mutation charging leading empty cells as holes failed at
     the prefix budget proof. Exchanging the replay's occupied and full
     masks failed at the context equality. The frozen suite at
     `5844a6bc` passed all 285 entries after two serial retries.
     Both native row-sweep suites and the dense roof fixture passed on
     one CPU thread with GPU disabled. The exhaustive fixture checked
     all 2,036 retained IDs with zero failures.

290. Verify the catalog rule at the restored replay.
     Joining the completed-column rows and the decoded continuation
     reconstructs the exact decoded whole-board word, including when
     no column is complete. Catalog statistics therefore agree on
     both representations. The live replay's full-row, internal gap,
     hole and cell residue tests now compose to the original catalog
     rule for the restored suffix, with the actual fixed-cell check
     still explicit. The combined entry imports the checked live
     admission and residue proofs in one closure. Three affected
     entries and both negative controls passed in 44.27 total user
     CPU seconds. The unchanged masked admission entry had reached
     the ordinary CPU limit during a concurrent run and passed on
     the final serial run. A scratch claim substituting zero for
     the original hole cap failed in the composed proof. The prior
     snapshot at `3406de73` passed all 284 ordinary entries and both
     negative controls.

291. Verify exact reference-leaf admission for the restored suffix.
     The fixed-cell replay compares the actual packed candidate's
     top slice with the consumed bits. Comparing physical bit lists
     connects top-first packed words to bottom-first row replay.
     Restoring the consumed slice discharges the fixed-cell check.
     Collecting all board bits and collecting just the unread bits
     from the reference route's saved buffer give identical input
     to the catalog leaf. The composed entry now checks the fixed
     mask laws as part of the same import closure. That entry and
     both negative controls passed in 16.50 total user CPU seconds
     at the ordinary limits. A scratch change accepting arbitrary
     candidate top slices failed at the packed-top proof. The
     frozen suite at `619f96e3` passed 282 of 283 ordinary entries
     and both negative controls. Its standalone masked admission
     entry hit the CPU limit even on retry. That entry now checks
     inside the composed entry within the ordinary limit.

292. Verify the exact reference occurrences among unread suffixes.
     Stripping a fixed top slice uses the reference word population's
     bit partition. It preserves the occurrence of every restored
     suffix and preserves total length given support of the slice.
     An arbitrary unread word splits into the lower part of the open
     column and the untouched columns without loss. The encoded
     replay's occurrence law and the exact catalog leaf law now give
     one copy per admitted unread word and zero copies otherwise.
     The two affected entries and both negative controls passed in
     17.52 total user CPU seconds at ordinary limits. Inverting the
     stripped bit in an isolated control failed at the occurrence
     proof. The frozen suite at `e94069cf` passed all 282 entries
     and both negative controls.

293. Match the live replay population to the catalog subtree count.
     Each successful replay row satisfies its fixed-mask test.
     Decoding each emitted word, splitting the open column and
     comparing its fixed top slice prove support for the whole
     population. Stripping the slice preserves total length. The
     reference occurrence fold now accepts a context-dependent
     width and a readiness witness while retaining the original
     fixed-width interface. The live application uses that fold to
     obtain the exact count from the original saved prefix.
     The generic population and word interval checks and both
     negative controls passed in 7.73 total user CPU seconds.
     The composed count check passed in 17.90 user CPU seconds
     under the existing extended budget. It includes the prior
     standalone occurrence entry, which hit the routine CPU cap.
     A scratch mutation clearing the saved prefix failed the
     live count proof. The frozen suite at `da303c8a` passed
     all 282 entries and both negative controls after one retry.

294. Connect the actual tracked sweep to the catalog subtree count.
     The production splitter reconstructs the typed open column and
     untouched suffix. The native modulus decodes to the reference
     modulus. Both dispatch paths receive the same restored factors.
     For tracked dispatch, the exact native tally gives the size of
     the encoded replay population and so the original catalog count.
     A scalar instance discharges the arithmetic equations. The
     production arguments meet the existing logical table bound's
     dimensions and cap premises. The native allocation contract and
     the untracked and fixed-radix wide compositions remain open.
     The extended tracked check passed in 17.27 user CPU seconds
     and 15.50 wall seconds. The standalone call and tracked arithmetic
     tests passed at the ordinary limits with both negative controls.
     An isolated off-by-one in the unread
     length failed the typed count-call law. The frozen ordinary suite
     at `699f3c7b` passed all 281 entries and both negative controls.
     The composed roof structural capacity regression also passed in
     162.60 user CPU seconds. Production code stayed at that revision.

295. Prove the two untracked cutoffs at the actual live prefix.
     The saturated cutoff bounds the entire restored rectangle. The
     unread-cell cutoff splits the open column at its fixed top slice.
     Its measured holes equal the paid prefix charge plus the new
     debit, and untouched columns contribute their own measured holes.
     The existing whole-board gate then proves that every restoration
     meets the original catalog cap whenever production skips tracking.
     The exact unrestricted row transfer and residue tally remain open.
     The extended check passed in 15.90 user CPU seconds and 13.74 wall
     seconds. The ordinary prefix-charge and whole-board budget checks
     passed with both negative controls. In a scratch copy, forcing the
     dispatch predicate to skip all tracking failed the live cutoff
     proof. Production code stayed unchanged.

296. Count the physical row choices in each untracked coefficient bin.
     A weighted Pascal identity reduces the diagonal sum to binary
     branching, then identifies both with the explicit physical word
     enumeration. The actual coefficient loop applies that identity
     to the two distinguished cell choices and the started-history
     row gate. At valid catalog moduli the bin test is exact remainder
     equality. The weighted Pascal, physical coefficient, and existing
     untracked arithmetic checks passed in 17.95 user CPU seconds
     combined with both standard negative controls. An isolated
     mutation that omitted the first-column one from the physical
     score failed the coefficient proof. Production code stayed
     unchanged. Convolution and the leading-empty history still need
     to compose with the complete physical population.

297. Compose the unrestricted physical row update.
     For moduli one, two, and four, the actual scalar convolution equals
     the sum of rotated row weights multiplied by prior residue counts.
     The rotation selects exactly the physical cell counts whose
     addition gives the destination remainder. Substituting the physical
     coefficient law gives the production update from its effective
     source, including the optional leading-empty history at zero.
     The composed check passed in 19.38 user CPU seconds and 17.04 wall
     seconds. A scratch mutation routing the modulus-two lane one as
     lane zero failed the convolution law. The input-history invariant
     across the complete scan remains open. Production code stayed
     unchanged.

298. Project explicit row histories through the initialized untracked scan.
     The reference keeps physical row words in the supported residue
     bins. Each selected row extends every prior history once. The
     separate leading flag contributes one zero layout in residue zero.
     Taking lengths commutes with the complete scalar update and with
     final selection after the scan. The extended check passed in 15.89
     user CPU seconds and 13.95 wall seconds. The ordinary physical row
     check and both negative controls passed. A scratch mutation
     dropping the leading layout failed the projection proof.
     The reference membership and multiplicity bridge to the catalog
     remains open. Runtime source stayed unchanged.

299. Connect the live untracked dispatch to its physical history tally.
     The actual nonempty native call uses the typed prefix splitter,
     restored masks, and destination residue. When its cutoff disables
     hole tracking, exact lift, addition and scaling reduce the output
     to the checked scalar scan and its explicit history count. The
     scalar specialization discharges these operations. The composed
     check passed in 17.42 user CPU seconds and 15.42 wall seconds.
     The ordinary arithmetic check and both negative controls passed.
     A scratch mutation fixing the history readout to residue zero
     failed at the untracked count bridge. Catalog language and exact
     multiplicity for the new physical list remain open.

300. Prove exact layout occurrences across an unrestricted row update.
     Selecting a wanted row extends each matching predecessor copy
     once exactly when the row is admitted. The existing physical word
     enumeration gives one copy of the wanted suffix. The destination
     law uses the true new residue and reduces to one source lane when
     the predecessor copies are located there. Restoring the separate
     leading history adds one copy for the all-zero layout in lane
     zero. The extended check passed in 16.38 user CPU seconds and
     17.05 wall seconds. The ordinary physical and arithmetic checks
     and both negative controls passed. An isolated mutation bypassing
     the row gate failed at the destination occurrence law. The older
     tracked occurrence module reports six unresolved imports as a
     standalone entry at both the baseline and this revision. Its
     composed import closure checks in the new target. The whole-scan
     occurrence induction and catalog admission comparison remain open.

301. Verify complete unrestricted occurrences by single-path replay.
     A wanted layout is either rejected, still leading and all zero,
     or started at one exact residue. A zero continuation and a start
     are disjoint. The effective input has one occurrence precisely
     when replay is live. The row transition puts a started occurrence
     in its exact destination and keeps a leading occurrence outside
     the bins. Induction over the initialized scan gives exactly one
     copy for each layout accepted at the requested residue and zero
     otherwise. The composed check passed in 16.49 user CPU seconds
     and 15.58 wall seconds. The ordinary physical and arithmetic
     checks and both negative controls passed. A scratch replay that
     read the mask one row too high failed the induction. Catalog
     admission and suffix transport remain open.

302. Relate an unrestricted replay step to the tracked physical gate.
     The row predicate splits into its started case and a zero choice
     with no occupied cells above. Exact zero-word comparison agrees
     with the physical cell count. On a live replay whose leading flag
     agrees with above-row occupancy, the step accepts exactly the
     shared fixed-cell and geometric gate. The composed check passed
     in 16.33 user CPU seconds and 14.70 wall seconds. The ordinary
     row check and both negative controls passed. A scratch mutation
     clearing the above-row occupancy failed the geometry law. The
     whole-board phase alignment, residue and suffix bridge remain
     open. Runtime source stayed unchanged.

303. Match unrestricted replay to whole-board geometry and residue.
     The leading phase agrees with physical occupancy through every
     aligned row. Under that invariant the whole replay accepts exactly
     the existing board row predicate and fixed-cell masks. A separate
     cell-count induction verifies the physical pending remainder and
     zero population in the leading phase. The filtered vote combines
     all three conditions. The composed check passed in 17.64 user CPU
     seconds and 17.50 wall seconds. The ordinary row checks and both
     negative controls passed. A scratch mutation ignoring completed
     columns failed the phase proof. Applying the actual live-prefix
     alignment and hole cutoff, then transporting occurrences to the
     unread word, remain open at this stage.

304. Compare unrestricted history occurrences with live catalog leaves.
     For every unread suffix at a valid nonempty live prefix, its
     restored physical layout occurs exactly once when the catalog
     accepts the suffix and zero times otherwise. The proof uses the
     actual untracked dispatch and its hole cutoff. It aligns the
     supplied prefix masks and relates the physical row and residue
     test to the original leaf. The extended check passed in 16.63
     user CPU seconds and 15.04 wall seconds. Both focused ordinary
     entries and the two negative controls passed. Inverting the first
     unread bit failed the catalog occurrence law. Transport of all
     emitted histories to unread suffixes and aggregate count equality
     remain open.

305. Check exact depth and fixed-cell support of unrestricted histories.
     Each generated row extends a layout of the previous depth and
     passes its first-column mask. The separate leading-empty layout
     obeys the same invariant before bin-zero restoration. The scan
     carries the invariant through every row and through readout of
     any residue. The extended check passed in 17.32 user CPU seconds
     and 16.17 wall seconds. Both focused ordinary entries and both
     negative controls passed. A scratch law requesting an extra row
     failed at the statement's proof. Encoding and stripping these
     supported layouts still need to be related to the catalog count.

306. Transport unrestricted histories to packed unread suffixes.
     Encoding the full-height layouts preserves the multiplicity of
     each decoded word. The live mask proof gives the observed top
     slice in every packed word. Stripping that slice preserves the
     complete population's length. The extended check passed in
     19.65 user CPU seconds and 19.01 wall seconds. Both focused
     ordinary entries and both negative controls passed. A scratch
     law that counted only the decoded zero word failed at the
     occurrence proof. The catalog subtree count composition is next.

307. Prove the aggregate catalog count for the actual untracked dispatch.
     Split any unread word into the open column and following
     columns, restore its saved top cells, and transport multiplicity
     through encoding to the original leaf. The exact suffix counts
     sum to the original catalog subtree. Length preservation and the
     checked row counter give the actual native value at every valid
     typed nonempty live prefix where hole tracking is disabled. The
     scalar proof supplies its arithmetic. The generic result uses
     exact addition, free scaling and lifting. The extended check
     passed in 20.59 user CPU seconds and 20.05 wall seconds. Both
     focused ordinary entries and both negative controls passed.
     Clearing the saved word prefix in the scalar contract failed at
     the scalar law. Fixed-radix specialization and canonical output
     bounds remain open.

308. Prove per-lane closure for the unrestricted scan.
     The actual modulus-one, modulus-two and four-lane convolution
     preserves a per-value predicate under closed addition and
     scaling at admissible coefficients. The scan carries the
     predicate through every active lane, the possible leading-empty
     addition, and the selected output. This gives the transfer needed
     for normalized wide digits once the production operations
     discharge the premises. The focused check and both negative
     controls passed, and a scratch mutation selecting the next
     residue failed at the output proof. Direct fixed-radix
     specialization still hits the checker stack limit.

309. Normalize the actual unrestricted wide row scan.
     The production add, scale, zero and one discharge the per-lane
     premises at catalog width. The proof carries the radix and weight
     ceiling as data with exact equality witnesses. Matching the
     conclusion through that same type lets the pinned checker finish
     without expanding the fixed constants. The standalone check used
     9.22 user CPU seconds and 7.34 wall seconds. Three focused ordinary
     entries and both standard negative controls passed. The
     production proof closure also rejected the wrong-residue mutant.
     Public dispatcher transport, numerical catalog equality and
     the fixed public limb budget remain to check.

310. Carry digit normalization through the live unrestricted dispatch.
     The actual count call equals the prefix counter, whose untracked
     branch equals the unrestricted scan on the same factors. The
     catalog column check establishes the suffix-width premise at
     every valid typed live prefix. The check used 16.80 user CPU
     seconds and 15.44 wall seconds. Both focused ordinary entries
     and both standard negative controls passed. A scratch mutation
     flipped the required dispatch branch and failed at the dispatch
     law. The outer wide codec thresholds, numerical equality, and
     fixed limb budget remain separate.

311. Prove exact catalog values for the unrestricted wide call.
     The arithmetic proof takes exact addition and scaling and the
     two actual seeds. It carries the radix as checked proof data.
     The resulting native scan equals the scalar scan in value, and
     the shared live dispatch equation connects both to the scalar
     catalog correspondence. The extended check used 16.63 user CPU
     seconds and 15.38 wall seconds. Three focused ordinary entries
     and both negative controls passed. The checker rejected a
     scratch mutation observing the next output lane. Public codec
     branch selection and canonical limb bounds remain separate.

312. Bound canonical wide weights and check the public long dispatch.
     A counted binary tree has at most one entry per suffix word.
     The resulting power bound combines exact value and normalized
     digits into the public eleven-limb certificate through 291
     unread bits. Beyond the 47-bit scalar threshold, the actual
     public count selects that kernel, so the public law covers
     unrestricted suffixes of 48 through 291 bits. The extended
     check used 17.72 user CPU seconds and 16.55 wall seconds.
     Three focused ordinary entries and both negative controls
     passed. Changing the dispatcher cutoff to 46 failed at the
     public-call proof. The scalar lift and the larger catalog
     capacity bound remain open.

313. Certify the public scalar lift and combine the arithmetic branches.
     A scalar below the radix squared lifts exactly in at most two
     canonical digits. The binary suffix bound supplies that premise
     at the 47-bit threshold. The count dispatcher accepts the scalar
     radix as a parameter and the public wrapper supplies the same
     configured factors. The combined law covers 5 through 291 unread
     bits at valid live prefixes that skip hole tracking. The
     extended check used 17.15 user CPU seconds and 15.27 wall seconds.
     The focused codec checks and both negative controls passed.
     Replacing the scalar count with zero failed at the route proof.
     The four-bit shortcut retains its residual-tree certificate.
     Catalog transport for that shortcut and the full catalog limb
     bound remain open.

     The CPU-only A/B/B/A pair matched all native outputs. The 512-query
     fixture used 0.22 user CPU seconds in every run. On the standard
     20×10 fixture, the baseline used 0.26 seconds twice and the candidate
     used 0.29 and 0.26 seconds. Peak process footprint increased by
     16 KiB in the paired runs. Build output size was 392,440 bytes on
     both sides. The remaining native fixtures also matched, including
     378 zero-hole configurations and 32,770 wide products.
     Logs are in `../artifacts/codec/scalar-lift-abba.AekKMU/`.

314. Connect the short and rejected counts to the original catalog.
     A typed prefix has exactly the full board width when joined to
     its unread bits. The chronological prefix leads to the same
     cursor and subtree in the executable and the catalog reference.
     The public shortcut agrees with that subtree for zero through four
     unread bits, and a rejected cursor has exact canonical zero weight
     at every suffix length. The combined live law now covers all
     three dispatch branches through 291 bits when hole tracking is
     skipped. The composed check used 18.03 CPU seconds and 15.04 wall
     seconds. Scratch changes that erased the saved prefix or returned
     zero for every short suffix failed checking. The native wide
     fixtures passed, and the exhaustive roof suffix fixture found
     2,036 retained boards with zero failures. All 288 routine entries,
     the proof index and both standard negative controls passed.
     Independent kernel verification was skipped. The full catalog
     limb bound and tracked public weights remain open.

315. Verify the array capacity used by the tracked prefix counter.
     Shifting a native word right reduces a power-of-two range test
     by the same number of bits. The actual log search uses that
     relation at each step. A request for at most 65,536 slots yields
     a depth of at most 16 with room for the whole request, including
     capacities at powers of two. The tracked branch supplies the
     size bound from its restored dimensions, modulus and hole
     cutoff. Its scalar count now equals the original catalog count
     at every valid typed live prefix where hole tracking is enabled,
     with the allocation proved internally. The composed check took
     18.09 CPU seconds and 19.40 wall seconds. The checker rejected a
     scratch change that sized the array from capacity minus two.
     All 289 routine checks, the proof index and both standard
     negative controls passed across four CPU batches. The scalar
     and wide native row-sweep fixtures passed. Independent kernel
     verification was skipped.

316. Verify both hole-tracking cases of the public scalar dispatch.
     For any valid typed live prefix with 5 through 47 unread bits,
     the actual tracking test picks the corresponding exact scalar
     count proof. The shared lift checks that this count fits in two
     canonical radix digits and represents the original catalog subtree.
     The composed check took 20.23 CPU seconds and 21.57 wall seconds.
     All 289 routine checks, the proof index and both standard negative
     controls passed in four CPU batches. Returning zero on the scalar
     branch failed the dispatch proof. Independent kernel verification
     was skipped.

     A separate CPU-only trial compared sharing the existing wide
     scaler across both tracking routes. Four interleaved samples
     per revision used the 10×20 two-hole and 85-hole keys, at one
     interior ID and the last ID. Every capacity, decoded board and
     re-encoded ID matched. Median retired instructions rose by
     0.149–0.174% at two holes and 0.079–0.080% at 85 holes.
     Median peak footprint matched in all four workloads. At 85 holes
     the interior query took 5.25 versus 5.26 user CPU seconds and
     the last-ID query took 6.81 versus 6.89. This candidate remains
     an experiment while specialization of the tracked wide arithmetic
     exceeds the Bend checker's stack. Receipts are in
     `../artifacts/codec/tracked-wide-shared-scale.su2mm6/`.

317. Check the public scalar count at every fitting chronological prefix.
     A positive unread length gives a checked decomposition into whole
     columns, an open column and unread columns. The reconstruction
     preserves the catalog key, the ordered bits and the remaining length.
     The public count law uses that decomposition for 5 through 47 bits
     and the existing shortcut for 0 through 4 bits. It supplies the same
     canonical catalog weight at live, terminal and rejected prefixes.
     The composed check took 20.00 CPU seconds and 20.69 wall seconds.
     All 290 routine checks, the proof index and both standard negative
     controls passed in four CPU batches. Removing the bit-list equality
     from the transport failed the proof. Independent kernel
     verification was skipped.

318. Identify the exact catalog subtree after replaying a raw prefix.
     For every valid key and fitting chronological prefix, the
     residual subtree at the native replay cursor equals the original
     counted catalog subtree. This matches both branches and every
     leaf. The count law now takes the mass of this same tree. Bend
     checked the route and the raw-prefix entries and rejected a
     scratch mutation that substituted the empty prefix for the input.
     The public scalar prefix check passed. All 290 routine entries,
     the proof index and both standard negative controls passed in
     four CPU batches. Independent kernel verification was skipped.
     Supplying native rank and select with canonical weights
     throughout the tracked wide route remains open.

319. Verify native rank and select from fitting scalar suffixes.
     The query walk passes the radix directly to its counter and
     digit arithmetic. Checked replay of an appended bit gives the
     same child cursor as the walk and preserves the prefix width.
     The scalar count law then proves every child interval. For
     every valid key and fitting chronological prefix with at most
     47 unread bits, native rank gives the reference numeric rank,
     and native select gives the reference outcome for any canonical
     index. The runtime entry uses the same walk and configured
     radix. The tracked wide weights and filtered public composition
     remain open.

     The focused check, proof index, and native scalar and wide
     suites passed. All 290 routine entries and both standard
     negative controls passed in four CPU batches. Bend rejected
     substituting the one-child weight for the zero-child interval
     split. Independent kernel verification was skipped.

     CPU-only A/B/B/A used one thread, the 10×20 two-hole and 85-hole
     keys, and an interior and last ID for each. All capacities, IDs
     and decoded boards matched. Median retired instructions differed
     by at most 0.03% on the four workloads. Median peak footprint
     was 16 KiB lower in each pair. At 85 holes the interior and last
     queries used 5.74 versus 5.69 and 7.48 versus 7.52 user CPU
     seconds, respectively. Receipts are in
     `../artifacts/codec/prefix-ready-cpu.yhmHja/`.

320. Prove both native codec round trips at fitting scalar suffixes.
     Native rank preserves digit normalization. The exact subtree
     capacity bounds every returned ID and narrows its proof to the
     public eleven digits. The native decoder then recovers the
     original word. In the other direction the selected word's
     numeric rank is the original index, and canonical digit
     uniqueness gives equality of the encoded IDs. The round-trip
     argument is reusable for any suffix with checked interval
     weights and leaves. The public instances cover up to 47 unread
     bits. The focused check and proof index passed. Bend rejected a
     mutation that replaced the recovered ID by zero. All 290 routine
     entries and both negative controls passed. Two entries reached
     their routine CPU limits during concurrent arithmetic experiments
     and passed in the resumed checks at the same limits. Independent
     kernel verification was skipped.

321. Prove the native digit bound at the full catalog width.
     The configured dimensions bound every fitting suffix by 392
     bits. Its counted table contains at most one entry per binary
     word. The configured radix is at least 2^36, so eleven digits
     cover the complete bound. Every normalized representation of
     the exact structural prefix count now fits the native digit
     limit. This discharges the size premise for wider prefixes
     once their exactness and normalization are established.

     The standalone Bend check passed in 36.29 user CPU seconds
     with 6.72 GiB maximum RSS. It uses the extended check budget
     and runs separately from routine batches. The round-trip
     change's 290 routine checks passed before adding this
     standalone entry. Independent kernel verification was skipped.

322. Certify unrestricted public weights at every catalog width.
     The full digit bound now applies directly to the executable
     wide count when the live dispatcher skips hole tracking. The
     raw-prefix law reconstructs the same tracking decision from the
     reached cursor, then applies the checked arithmetic and the full
     digit bound. The law covers all fitting chronological prefixes
     through 392 unread bits when that gate is disabled, including
     terminal and rejected cases. The tracked wide route remains open.

     The pinned composed check passed with 41.42 user CPU seconds,
     33.83 wall seconds, and 5.96 GiB maximum RSS. Bend rejected
     inverting the reconstructed tracking gate. The proof index,
     all 290 routine entries, and both negative controls passed.
     Independent kernel verification was skipped.

323. Verify digit normalization through the native tracked sweep.
     The scan, grouped factor loops and final tally preserve a
     pointwise invariant. Its arithmetic witnesses carry the radix
     as a value, which lets the checker verify the scan while keeping
     the large radix symbolic. The tracked count uses the shared
     wide multiplier. Every tracked factor is at most 1,716, so it
     uses the direct multiplication path. The production law checks
     normalization through the actual tracked dispatch at each valid
     typed live prefix. Exact numerical correspondence on that path
     remains open.

     The focused normalization check, native wide fixtures and the
     existing unrestricted-wide and scalar-prefix compositions passed.
     Bend rejected a scratch mutation reducing the coefficient bound
     to 1,715. A/B/B/A measured the 10×20 two-hole and 85-hole keys at
     interior and last IDs on one CPU thread. Every capacity, decoded
     board and re-encoded ID matched. Median retired instructions
     increased by 0.07–0.18%, with matching median peak footprints.
     At 85 holes the interior and last queries used 5.255 versus
     5.225 and 6.765 versus 6.830 user CPU seconds respectively.
     Receipts are in `../artifacts/codec/shared-tracked-normal.Ke5pQ0/`.
     All 290 routine entries, both standard negative controls, and
     the proof index passed. Independent kernel verification was skipped.

324. Prove the exact catalog value of the native tracked count.
     The existing coefficient argument now takes an observation context
     as data. The scalar proof uses a unit context. The production digit
     proof supplies the configured radix as a value and reuses exact
     addition, scaling, zero testing and the two initial coefficients.
     When the actual dispatcher tracks holes at a valid typed live
     prefix, the digits represent the original catalog subtree count.
     This change affects proof code only.

     The focused tracked value, tracked allocation, scalar and
     unrestricted wide prefix checks passed. A scratch proof that
     replaced the unit seed with zero failed at the seed obligation.
     The unrestricted full-width check passed a repeat at its existing
     limit in 45.22 user CPU seconds. A scratch assembly of exact
     weights at all raw prefixes still hits the pinned checker's stack
     limit. The tracked canonical budget and public composition remain
     to check together.
     All 290 routine entries, the proof index, and both standard
     negative controls passed, including retries at the same limits
     for two roof checks. Independent kernel verification was skipped.

325. Certify structural weights and round trips at full catalog width.
     The native tracked count supplies the exact canonical eleven-digit
     weight at every typed live tracked prefix. A single wide prefix
     decomposition transports both native count routes to chronological
     prefixes. The public count agrees with the catalog at every fitting
     prefix, including the shortcut, scalar, wide, and rejected cases.
     The native structural rank and select proofs now use these weights
     at every descendant. Both round trips hold at every fitting suffix
     without the former 47-bit restriction.

     The pinned public-weight check passed in 42.98 user CPU seconds,
     with 7.87 GiB maximum RSS for the check. The full suffix walks,
     guarded unrestricted result, tracked weight, and catalog digit
     budget passed their focused targets. All 290 routine entries, the
     proof index, and both standard negative controls passed. Bend
     rejected a scratch mutation returning zero from the scalar count
     dispatch. Independent kernel verification remains open. The
     compile-plan connection, public ID guard, and filtered wrappers
     remain to compose.

326. Check the compiled two-cap capacities and the public ID guard.
     Compiling starts from the structural empty-prefix cursor and stores
     its exact canonical count. The counted two-cap and mixed compilers
     subtract their native exclusion counts from that value. Bend checks
     the resulting eleven-digit capacity against the retained reference
     count for every 10×20 carrier with at least two allowed holes. The
     explicit radix and lazy exclusion count keep symbolic arithmetic
     separate from the large closed count terms during verification.
     The structural and filtered decoders share a bounds check that
     accepts exactly canonical digits with value below the certified
     capacity. The native filtered rank and select compositions remain
     open.

     All 291 routine checks, the proof index, and both standard negative
     controls passed, including a final recheck of the 28 dependent
     entries. Bend rejected removing the exclusion subtraction and
     allowing equality at the decoder's upper bound. Native tests on
     the public compile entry points rejected malformed IDs and
     round-tripped boundary and near-exclusion IDs in all three formats.
     The focused compiled-capacity and structural round-trip checks
     passed. Independent kernel verification remains open.

     On one CPU thread with GPU disabled, four A/B/B/A groups each
     round-tripped 36 boards per run. The groups measured structural
     spaced, counted-family spaced, counted-family nearby, and mixed
     split-nearby queries. The median instruction changes ranged from
     -0.021% to +0.001%. Median peak footprint matched across all
     groups. The median build times were 3–4 ms, with encode and
     decode timings in the receipts. The measured capacities stayed
     at 13,122,489,671,317,846 structurally, 13,114,606,069,477,774
     for the counted family, and 13,106,722,467,637,702 for the mixed
     family. Both filtered capacities still require 54 bits.
     See `../artifacts/codec/cap-plan-326.zCYigD/final-summary.log`.

327. Check the public counted and mixed decoders.
     The compiled plan retains the exact root exclusion count for
     both query paths. The checked decoder uses that count, the
     production structural prefix weights, and the capacity guard.
     At every applicable 10×20 key, it returns the retained reference
     word for each canonical in-range ID and rejects every other ID.
     The public entry specializes the proved decoder to the configured
     radix. Public filtered rank and both native round trips still
     need composition.

     `make verify-cap-decode` passed in 46.98 user CPU seconds,
     43.35 wall seconds, and 7.98 GiB maximum RSS. The pinned checker
     rejected bypassing the decoder guard. All 291 routine entries,
     the proof index, and both standard negative controls passed.
     The roof full-bin check passed a repeat at the same CPU limit.
     The original, mixed, and audited native controls passed at the
     same capacities. The independent kernel verdict requires the
     unavailable Lean 4.34.0.

     Single-thread, CPU-only A/B/B/A batches round-tripped 36 boards
     per process in the spaced structural, near-exclusion counted
     and near-split mixed workloads. Median retired instructions
     rose by 0.073–0.079% and median peak footprint matched at
     1,540,480 bytes. Median plan build stayed within 3–4 ms.
     Timing and resource receipts are in
     `../artifacts/codec/cap-decode/final-summary.log`.

328. Check public encoding and both native inverses.
     The counted and mixed encoders reject exactly the words omitted
     by their retained references. A successful result is the exact
     retained rank in canonical digits within the eleven-digit bound.
     The native offset agrees with the counted exclusion tree, is
     bounded by its total, and is covered by the structural rank.
     Both encode/decode compositions now recover the original board
     or the original canonical digit sequence. The public wrappers
     specialize these laws to the configured radix.

     `make verify-cap-encode` passed in 47.71 user CPU seconds,
     55.43 wall seconds, and 7.19 GiB maximum RSS. The pinned
     checker rejected omitting the rank correction. All 292 routine
     entries, the proof index, both standard negative controls and
     the three native codec controls passed. Two unchanged roof
     entries reached their CPU limits in the batch and passed on
     reruns at the original limits. Independent kernel checking
     requires the unavailable Lean 4.34.0.

     The three one-thread CPU-only A/B/B/A workloads each round-tripped
     36 boards per process. Median retired instructions changed by
     -0.037% to +0.065%. The median peak footprint rose by 16 KiB.
     Timing varied with other active local work. See the matched
     build, encoding, decoding and footprint receipts in
     `../artifacts/codec/cap-encode/benchmark-summary.log`.

329. Verify and expose grouped adaptive roof correction.
     Common receipt proofs now serve both scanners. The charged
     scanner's exact masked count and normalized digits supply the
     checked seven-row correction. For each fitting full-height
     prefix, every exact result has the canonical value of the common
     physical count model. The opt-in adaptive entry switches only
     the large-product and deferred intermediate routes. Tiny and
     completed intermediate queries keep their ordinary receipts.

     The focused dispatch proof passed at the routine limit. Bend
     rejected forcing the plain scanner in the large-product case.
     The composed charged proof reached its former 330 CPU second
     limit. It passed in 374.40 user CPU seconds, 405.02 wall seconds,
     and 5.52 GiB maximum RSS under the standalone 600 CPU / 750 wall
     budget. The shared plain correction proof passed its existing
     gate in 269.39 user CPU seconds. All 293 routine entries, the proof
     index and both negative controls passed, including two roof checks
     that passed on retry at their original budgets. Native controls
     passed direct, merge, correction, missing-option, fuel and overlength
     cases. The exhaustive reference checked all 16,384 suffixes with
     zero disagreements. Independent kernel verification remains open.

     CPU-only A/B/B/A used one thread and the 10×20 85-hole key.
     Exact counts matched. The dense runs returned the same IDs
     in order and decoded each back to its input board.

     | Workload | Plain user CPU | Grouped user CPU | Peak RSS plain / grouped |
     | --- | ---: | ---: | ---: |
     | Count, three fixed columns | 13.66 s | 4.875 s | 68.94 / 69.27 MiB |
     | Count, six fixed columns | 1.07 s | 0.355 s | 21.70 / 21.70 MiB |
     | Two round trips, six fixed columns | 19.07 s | 8.85 s | 22.16 / 22.16 MiB |
     | Six round trips, seven fixed columns | 6.165 s | 5.065 s | 18.40 / 18.37 MiB |

     At six fixed columns, median setup, encode and decode wall
     times were 1.096, 10.292 and 10.314 s for the plain route and
     0.472, 4.715 and 4.790 s for grouped correction. Other local
     proof checks ran during the benchmark. These are focused
     suffix queries. Full-board query throughput still needs
     measurement. Sources and receipts are under
     `../artifacts/codec/roof-charged-route/`.

330. Reuse exact roof splits across several hinted board paths.
     Opening creates an empty cache over the ordinary dense plan.
     Each successful hint installs its path using the same split
     receipts and retains both previously prepared and cold branches.
     Bend checks readiness after opening and warming and exact equality
     of the public encoder and decoder with the corresponding ordinary
     operations for every admissible cache. This includes canonical digit
     guards and unchanged IDs. Scratch mutations attaching a prepared
     child to the wrong branch and changing the invalid-ID outcome both
     failed checking. All 295 routine entries passed across the manifest
     and parallel batches. The proof index, both standard negative
     controls, and `make codec-roof-memo` also passed. The independent
     kernel still requires the unavailable Lean 4.34.0.

     CPU-only A/B/B/A used one thread and the 10×20, 85-hole key
     with six columns fixed. Two hints share the first three suffix
     columns. The three-board batch queries both hinted boards and a
     third board whose path takes an unprepared branch. All twelve
     round trips returned the same three IDs in order across runs.
     Both modes rejected the capacity endpoint and a noncanonical ID.
     The cold batches used 13.49–13.65 user CPU seconds. The warm
     batches, including setup and both hints, used 2.55–2.61 seconds.
     Peak RSS was 22.25 MiB in all four runs. Warming took 2.14–2.23
     wall seconds and all subsequent query batches were below the
     timer's millisecond resolution. Logs are in
     `../artifacts/codec/roof-memo/`.

     A separate native 200-bit `Dense.focus_with` run using the
     adaptive grouped backend started with no precomputed root
     receipt. It reproduced the exact retained capacity from pass
     96 in 551.95 user CPU seconds and 554.04 wall seconds with
     199.70 MiB peak RSS. This measures actual whole-board plan
     setup, including structural capacity. Query throughput outside
     the leading interval remains open. The cache proof is about
     equality to the ordinary walk and does not discharge that walk's
     outstanding adaptive count premises.

331. Combine coefficient scaling, shifting and capping in a single
     traversal on the grouped roof path. Bins above the cap skip
     multiplication and a unit charge uses the ordinary emitter.
     Bend checks that the actual metered update returns precisely
     the scale-then-shift result for both intermediate layers and
     terminal histograms. The existing bucket, support, span and
     digit proofs use this equality. A mutation that kept an
     over-cap bin failed checking. The composed charged correction
     check passed in 369.41 user CPU seconds, 410.35 wall seconds
     and 4.66 GiB maximum RSS under the existing standalone budget.
     All 180 affected routine entries passed, giving 297 passing
     entries together with the verified unaffected entries. The
     proof index, standard negative controls and native memo
     comparison passed. Independent kernel verification remains open.

     A/B/B/A used the same 10×20, 85-hole key, one CPU thread and
     GPU disabled. The three-fixed-column count returned the same
     exact count and retired 9.06% fewer instructions. Three cold
     round trips with six fixed columns used the same IDs and
     retired 7.57% fewer instructions. Peak RSS changed by at most
     32 KiB. A CPU-only native exhaustive control checked all
     16,384 suffixes, with 2,036 retained words and zero
     disagreements. A separate prototype that removed three
     lazy merge branches reduced instructions by only 0.04%
     and stayed in scratch.

     A one-thread full-board round trip using the prior grouped
     emitter and the precomputed root count reached its 1,200 CPU
     second limit. It produced no flushed result. Peak RSS was 196
     MiB. The test board begins outside the leading interval.
     A follow-up with the fused emitter logs the encode and decode
     stages separately. These runs measure query cost after setup.
     A separate fused full-root build reproduced the capacity in
     pass 330. It retired 3.77% fewer instructions, used 598.47
     user CPU seconds and 662.29 wall seconds, and peaked at
     199.59 MiB RSS. The earlier build used 551.95 user CPU seconds.
     The two executions used different scheduling priorities and
     shared the host with different workloads. A subsequent pair
     held priority, thread count and the expected capacity fixed.
     The baseline and fused runs used 567.57 and 579.78 user CPU
     seconds, respectively. The fused route retired 3.83% fewer
     instructions. Other local jobs varied between runs. Both
     comparisons showed less instruction work and longer elapsed time.
     Receipts are under `../artifacts/codec/roof-memo/` and
     `../artifacts/codec/roof-memo/shift-trial/`.

332. Encode roof IDs without building a root exclusion count. Only a
     one bit skips a preceding zero interval. The route counts those
     intervals and checks admission at the complete word. Bend proves
     the exact retained reference rank from canonical receipts on that
     path, then bounds successful public IDs by eleven digits using
     the retained reference capacity. Mutations that lost the
     accumulated offset on a zero bit or admitted an excluded leaf
     failed checking. Both new routine entries passed and the 297
     previously checked entries' source is unchanged. The proof index,
     standard negative controls and `make codec-roof-rank` passed.
     The independent kernel still requires the unavailable Lean 4.34.0.

     A/B/B/A used the grouped counter, one CPU thread and GPU off for
     three cold encodes with six fixed columns at the 10×20, 85-hole
     key. The two routes returned identical IDs. Ordinary setup took
     352–408 ms and sparse setup rounded to zero in this fixture.
     Ordinary runs used 6.53–6.92 user CPU seconds and sparse runs
     used 3.48–3.61 seconds, including setup. The sparse route retired
     47.36% fewer instructions and peak RSS fell from 22.16 to 20.83 MiB.
     The control encoded an empty full board at zero fuel, rejected
     an excluded board and an invalid prefix length, and preserved a
     counter deferral. Receipts are under
     `../artifacts/codec/roof-sparse-rank/`.

333. Decode from zero intervals without a counted root. At each fork
     the new decoder queries just the structural and removed counts
     needed to choose its next branch. On a zero branch with no
     exclusions, it finishes with structural selection. It checks
     both leaf admission and that the remaining rank is zero. Bend
     proves reference selection for all canonical IDs under exact
     zero-interval and leaf receipts, early rejection for malformed
     IDs, and both inverse laws with the sparse encoder under the
     shared counted reference. Mutations accepting a nonzero leaf
     rank or changing the malformed-ID result failed checking.
     Both new routine entries, the proof index, both standard
     negative controls and `make codec-roof-select` passed. Sources
     for the 299 earlier routine entries are unchanged. Independent
     kernel verification remains open.

     Both native decoders recovered the same three words from sparse
     IDs at the 10×20, 85-hole key with six columns fixed. All
     ordinary and sparse runs used one CPU thread and GPU off.
     Ordinary plan setup took 529–559 ms and sparse setup rounded
     to zero. The matched processes, including the common generation
     of input IDs, retired about 3.75% fewer instructions. Decode wall
     times overlapped and varied with other local work. The controls
     rejected the capacity endpoint and a malformed ID, returned
     unsupported for a bad prefix, and preserved deferral.
     Receipts are under `../artifacts/codec/roof-sparse-select/`.

334. Test reusing the upper spectrum across two lower masks. The two
     prefixes fix 69 bits each and differ in one lower-band bit. The
     scratch build shares each upper geometry scan and weights its
     spectrum with two separately built lower tables. Both counts
     matched their independent native runs. A/B/B/A on one CPU thread
     with GPU off used 5.04–5.29 user CPU seconds independently and
     2.24–2.32 seconds with reuse. Both peaked at 54.20 MiB RSS. The
     shared run retired about half as many instructions.

     Bend checks that the shared upper-mask guard implies identical
     column option schedules for every pair of forced row masks. The
     shared leaf returns the same two receipts as the ordinary leaf
     calls once their schedules agree, including the zero when a
     lower table is unavailable. The whole correction recursion and
     its reuse across a rank path still need integration and proof.
     On the full-board benchmark word, 98 of the 100 skipped
     intervals permit the tall upper options and there are just 42
     distinct upper masks among those 98. This counts opportunities
     to reuse a spectrum. It does not measure full-board speedup.

     The staged ordinary 200-bit round trip, reusing the known root
     count, reached its 1,800 CPU second limit during encoding,
     before decoding started. Peak RSS was 195.8 MiB. A four-thread
     sparse prototype reached the same CPU limit during encoding
     after 873.51 wall seconds, using 404.77 MiB peak RSS. Its
     focused suffix test returned the same ID as the serial route
     and its numeric rank proof checked in scratch. The serial
     sparse full-board encode also stopped at its 1,800 CPU second
     limit. The spectrum experiment and its proofs are under
     `../artifacts/codec/roof-band-reuse/`.
     The full-board runs are under `../artifacts/codec/roof-memo/`
     and `../artifacts/codec/roof-sparse-rank/`.

335. Verify a reusable spectrum plan for the full row correction.
     Identical upper masks force equal native column options for
     every restriction and equal decisions about skipped penalties.
     Bend checks the complete normal, empty and full correction
     branches and the public prefix guards. Reading a plan returns
     the ordinary charged correction receipt for the target, with its
     own lower-table weights and the saved configuration and fuel.
     The proofs rejected ignoring required upper cells and dropping
     a full-row penalty. The cache is reusable across any number
     of fitting lower prefixes with the matching upper masks.

     The CPU-only A/B/B/A run counted three fitting prefixes at
     the 10×20, 85-hole key, including lengths 69 and 70. All four
     runs produced the same exact integers. Independent counting
     used 7.79–7.86 user CPU seconds and a prepared spectrum used
     2.13–2.15 seconds including setup. Each set of three reads
     took about 1 ms after preparing the tree. The prepared runs
     retired 66.6% fewer instructions and all runs peaked at
     54.23 MiB RSS. The controls rejected an upper mismatch and
     reproduced the low-fuel deferral. Both new routine entries,
     the proof index, both standard negative controls and
     `make codec-roof-spectrum` passed. The 301 earlier routine
     entries' source is unchanged. Independent kernel verification
     remains open. Logs are under `../artifacts/codec/roof-spectrum/`.

     Preparation enumerates the needed correction branches eagerly.
     It can evaluate more leaves when a scalar query would defer
     early. The current cold sparse-rank prototype reuses one
     compatible tree on the large-product adaptive route. Its
     full-board run is separately metered. Whole-path integration
     with the production adaptive counter remains open.

336. Reuse the upper spectrum in the native sparse encoder.
     The cache preserves the exact adaptive receipt and carries one
     plan scoped to the same hole cap and fuel. Encoding tries the
     cache on large-product queries for lower column bits, with the
     ordinary direct, intermediate and leaf routes retained. Bend
     checks both encoders agree on every result, including rejection
     and deferral. A scratch mutation losing the offset at a zero bit
     failed the rank induction.

     In single-thread CPU-only A/B/B/A trials at the 85-hole key,
     encoding three boards with six columns fixed took 2.00 user CPU
     seconds with reuse and 3.41–3.44 seconds ordinarily, with the
     same IDs. The measured instructions fell from 49.41–49.42
     billion to 29.45 billion and maximum RSS was about 20.94 MiB.
     A board with four fixed columns gave the same ID with both
     algorithms in 9.88–9.89 versus 20.02–21.04 user CPU seconds.
     Instructions fell from 229.65–229.68 billion to 118.83–118.85
     billion and maximum RSS was 48.7–49.0 MiB across the trials.
     The eight affected routine entries, proof index, both standard
     negatives and `make codec-roof-rank codec-roof-select` passed.
     The full serial routine run was still in progress. Independent
     kernel verification remains open. Logs are under
     `../artifacts/codec/roof-spectrum/`. Full-board cold throughput
     and whole retained-roof correspondence remain open.

337. Reuse the adaptive cache in sparse selection.
     Bend checks receipt equality at each branch and selection outcome
     equality for every key, prefix, ID and fuel. The decoder reuses the
     ordinary sparse routing, structural shortcut and leaf guard. A scratch
     mutation ignoring the leaf remainder failed the walk proof. The
     seven affected routine entries, proof index, both standard negatives
     and `make codec-roof-select` passed. Independent kernel verification
     remains open.

     On one CPU thread with GPU off, A/B/B/A decoder-only runs at 85
     holes recovered the same three six-fixed-column boards. Cached
     decoding used 4.33–4.42 user CPU seconds versus 6.36–6.41, with
     the same 21.52 MiB peak RSS. On one four-fixed-column board it used
     24.19–24.69 versus 47.42–48.84 seconds. Retired instructions fell
     from 519.53–519.63 billion to 269.10–269.12 billion. Peak RSS was
     49.05 MiB with reuse and 48.70 MiB ordinarily. The input IDs were
     taken from the matched native rank benchmark, so these times do
     not include encoding.

     The single-thread full-board sparse-rank prototype from pass 335
     completed on the 85-hole `sample(3)` board with no fixed prefix.
     Under a 1,800 CPU second cap it returned
     `154758076149510810708528089969390421616497532926455984645324`
     in 1,407.09 user CPU seconds and 1,424.83 wall seconds, with
     195.63 MiB peak RSS. The earlier ordinary sparse runs reached
     their 1,800 CPU second caps on the same board. A one-second
     stack sample during the cached run showed the merge-table scan,
     bin-list merges and runtime reference drops as hot operations.
     The full-board decode replay is separately metered. This is one
     completed full-board encoding, with cold latency still impractical.
     Receipts and the prototype source are under
     `../artifacts/codec/roof-spectrum/`.

     The full serial run finished with 303 passed entries. Its
     receipts and the final affected checks cover all 306 current
     entries, recorded in `final-manifest`. A scratch bin merge
     replaced three branch closures with an explicit comparison.
     It preserved all three corrected counts and retired about
     0.15% fewer instructions. The CPU intervals overlapped and
     peak RSS matched, so the candidate stayed outside production.
     See `../artifacts/codec/roof-spectrum/merge-branch/`.

338. Check the decomposition needed to rank by column.
     Bend checks that a prefix block's skipped mass plus its suffix
     rank reproduces the original rank. It also checks that lower bits
     only affect lexicographic order when the upper blocks agree.
     The ordinary check, proof index and standard negative controls
     passed. A scratch mutation letting the lower bits override a
     smaller upper block failed the comparison proof.

     A CPU-only A/B/B/A prototype with four fixed columns at 85 holes
     counted the next upper bytes below 223. Both methods returned
     `20326971310488150232163687362262328`. A single filtered schedule
     took 2.25–2.27 user CPU seconds, versus 10.83–11.21 for the seven
     separate prefix corrections. Retired instructions fell from about
     113.3 billion to 30.4–30.5 billion, and peak RSS rose from about
     48.4 to 54.1 MiB. The full-board trial with the grouped upper
     intervals started separately. The native range schedule and its
     composition with the physical prefix counter still need proofs.
     Receipts and scratch source are under
     `../artifacts/codec/roof-physical-343/`.

339. Partition the mass skipped by a whole block.
     The skipped mass ahead of any bit prefix is exactly the sum
     of the skipped removed and retained populations for an arbitrary
     structural rule and exclusion. The proof charges the same zero
     subtrees as ordinary rank and applies the existing subtraction
     partition at each one. The result lets a full encoder compute
     structural rank once and deduct one accumulated exclusion count.
     The ordinary check and proof-index validation passed. The native
     grouped counter must still supply that sum.

340. Compose successive skipped blocks for an absent target.
     The checked full-word law decomposes exact earlier mass at any
     split. It applies to the exclusion tree where a retained target
     has no accepted leaf. The native range differential also passed
     three upper-bound controls with seven fixed columns and a
     four-column comparison at 90 holes. The empty range at 16 was
     exactly zero. The checks exercised upper bounds 17, 128, 223 and
     255 for nonempty ranges at the two measured hole caps. The source
     and receipts are in `../artifacts/codec/roof-physical-343/`.
     The grouped full-board prototype completed the 85-hole
     `sample(3)` encode from an empty prefix. It returned the same ID
     as pass 337 in 802.39 user CPU seconds and 836.91 wall seconds.
     The previous one-plan encode used 1,407.09 user CPU seconds and
     1,424.83 wall seconds. Peak RSS changed from 195.63 to 199.38 MiB
     and retired instructions fell from 10.99 to 5.84 trillion.
     This run includes native structural rank and the exact leaf
     acceptance check, with no counted root setup. CPU was 43.0%
     lower on this board. Pass 343 records the completed replay.
     The runtime remains a prototype pending the physical range proof,
     and cold latency still exceeds practical codec throughput.

341. Expose the single-column upper range counter and check its options.
     For every requested byte, Bend proves the selected column retains
     its original number of copies below the exclusive bound and zero
     copies otherwise. All other option lists are unchanged. The native
     entry uses this filter for every row-correction restriction.
     The checker rejected changing the exclusive bound to inclusive.
     The new routine entry, affected example, proof index, standard
     negative controls and native spectrum suite passed. The native
     controls reproduce both measured hole-cap counts and check empty,
     deferred, out-of-range column and overlength-prefix results.
     The physical population proof for the filtered scan remains open.

342. Partition weighted roof mass and preserve the range scan's guards.
     Bend checks additivity for any split of a selected column's option
     list, including arbitrary earlier columns and the rest of the
     schedule. The strict range and its complement sum exactly to the
     original weighted mass. Range narrowing commutes with forced rows,
     preserves the scheduler's hole and option bounds, and cannot revive
     an empty column. Prefix conflicts return exact zero in the native
     range leaf. The seven-row native correction is checked conditional
     on canonical leaf receipts for the narrowed population. The routine
     entries, proof index and standard negative controls passed. The
     range leaf's native weighted value and canonical digits still need
     composition.

343. Replay the cold full-board ID.
     The one-thread CPU-only decoder recovered all 200 bits of the
     original 85-hole board from pass 337 with the empty prefix.
     The `round_trip=1` receipt took 2,495.56 user CPU seconds and
     2,589.04 wall seconds. Maximum RSS was 195.64 MiB. The grouped
     encoder produced exactly the same ID in pass 340. These two
     independently run native paths complete a cold round trip on one
     board. Full-board query latency remains impractical.
     See `../artifacts/codec/roof-spectrum/full-decode.log` and
     `FullDecode.bend` in that artifact directory.

344. Compose native charged correction with the physical cardinality.
     Bend now checks the configured receipt against the exact physical
     exclusion population at every fitting 10×20 prefix. If the receipt
     is exact its digits are canonical and equal the population size.
     The composition rewrites the population equality at the goal
     before applying the existing canonical correction proof. Earlier
     versions reached the CPU cap or the checker stack limit. The final
     proof passed the pinned ordinary checker under the standalone
     1,200 CPU second cap. Its reproduction target is
     `make verify-roof-physical-correction`. Other adaptive routes and
     full rank/select composition remain open.

345. Match the empty range leaf to its weighted reference.
     Bend checks that any empty narrowed option column gives an exact
     zero native receipt and a zero weighted population. The proof keeps
     the original count of ten columns when applying the compiled geometry
     and covers arbitrary fuel. The extended ordinary check passed after
     the routine CPU limit was reached. Reproduce it with
     `make verify-roof-range-empty`. Nonempty weighted receipts remain
     open.

346. Split the first scan interval across four CPU threads.
     The partitioned prototype returned the same full-board 85-hole ID
     as pass 340. It scanned four disjoint subranges for the first
     column's upper byte and retained the later serial work.
     Wall time was 824.27 s versus 836.91 s for the grouped serial
     prototype. User CPU time was 2,132.58 s versus 802.39 s, and
     maximum RSS was 635.56 MiB versus 199.38 MiB. This single
     paired comparison gave a 1.5% wall-time reduction for 2.66 times
     the CPU time and 3.19 times the RSS. The production counter
     still uses the shared serial scan for this workload.
     See `../artifacts/codec/roof-physical-343/parallel-rank.log`
     and `ParallelRangeRank.bend` in that artifact directory.

347. Check the native range leaf digit normalization.
     Exact narrowed receipts carry normalized digits through the actual
     seed, grouped scheduler, and native lower-band join. The theorem
     covers empty option lists and deferral at any fuel. Rewriting the
     raw receipt before applying the normalization argument avoided
     expanding the concrete radix. The pinned ordinary check passed
     under `make verify-roof-range-digits`. Exact weighted values and
     the range limb bound are separate obligations.

348. Preserve additive splits through mixed-row correction.
     Bend checks that a partition at every forced-mask leaf remains
     additive after requiring any number of mixed rows from zero
     through seven. The proof cancels the now-equal empty and full
     penalties. The routine check passed. The checker rejected a
     scratch mutation that dropped a forced empty row in the induction.
     The particular strict range and complement still need their
     forced-mask split instantiated.

349. Reuse a prepared full-root count to scan the smaller first interval.
     The single-thread CPU prototype used the reproduced 85-hole root
     count from pass 96. For the full-board sample from pass 340,
     it scanned upper bytes 201 through 255 and subtracted their
     exclusion count from the root count. The unchanged later
     columns produced the same complete ID. Wall time fell from
     836.91 to 498.53 s, user CPU from 802.39 to 486.86 s, and
     maximum RSS from 199.38 to 125.36 MiB. This is one paired
     query with the root count already prepared. The earlier
     independent full-root build used 786.51 user CPU seconds.
     The prototype hard-codes the recorded root in its test fixture.
     Five additional checks matched the exact parent count against the
     sum of both intervals at the 85- and 90-hole keys. These included
     four, six and seven fixed columns and both empty interval boundaries.
     With four fixed columns and a prepared parent, the 85-hole scan
     took 1.85 s on the complement versus 3.02 s directly. The 90-hole
     scan took 1.98 s versus 3.95 s. Preparing those parent counts took
     2.48 s and 3.70 s respectively. See `complement-controls.log`.
     Integration needs range correspondence and a verified prepared
     plan. See `../artifacts/codec/roof-physical-343/ComplementRangeRank.bend`
     and `complement-rank.log` in the same directory.

350. Check the native range leaf value and population bound.
     With the exact arithmetic contracts for the grouped scheduler
     and native lower join, every exact nonempty range receipt has
     the weighted count of its narrowed schedule. The proof uses
     the existing scatter addition contract to avoid importing
     the unfiltered charged receipt proof as a dependency.
     A separate bound uses the fact that narrowing never increases
     the product of option-list lengths. Bend checks that the
     narrowed count is at most `2^291`, the existing raw-leaf
     ceiling. The pinned ordinary checks passed at the composed and
     heavy allowances. Configured normalization, arithmetic and
     this count bound still need the canonical receipt composition.

351. Connect numeric intervals to chronological bit order.
     Bend checks that the natural number of a big-endian typed word
     fits its declared width and that comparing those values gives
     exactly the codec's lexical comparison. This applies to eight
     upper bits and all other widths. The routine check passed.
     Reading the physical packed board into that word is a separate
     step of the interval-to-prefix proof.

352. Identify the native shifted byte with the physical upper word.
     Bend checks that reversing the bottom-first word preserves its
     value, including padding into a native 32-bit column. For every
     playable twenty-bit column the actual shift by twelve yields the
     chronological top-eight value. The resulting strict comparison
     agrees with the codec's lexical test against any eight-bit bound.
     The routine check passed. Counting the corresponding union of
     physical prefix subtrees remains open.

353. Match the projected upper block to the full codec column.
     Bend checks that taking the first eight bits from the full
     top-first column gives exactly the reversed typed upper band.
     The argument holds at any cut: appending a lower bit to the
     reversed word leaves its already complete upper prefix unchanged.
     The routine check passed.

354. Supply canonical native receipts for every forced-row range leaf.
     The actual range scan counts the forced-row model on completion.
     The proof covers a missing option column and any supported
     scheduler depth. It composes the numeric value, configured
     arithmetic, digit normalization and the raw-leaf bound into the
     eleven-limb format. The pinned ordinary check passed.
     Reproduce it with `make verify-roof-range-leaf`. The configured
     public correction and the skipped-prefix population still need
     their final composition.

355. Count strict prefix intervals against exact word populations.
     A zero cutoff bit descends into the matching zero population.
     A one cutoff bit charges the entire zero population and
     recurs into the one population. From exact zero-or-one word
     occurrences, Bend checks that this list count is the reference
     rank walk's skipped mass at any chronological route. The routine
     check passed. The roof range counter still needs to supply this
     physical word-population count.

356. Compose the whole configured range correction.
     At every fitting 10×20 prefix and selected column, each exact
     guarded `count_config` receipt has the canonical count of
     the seven-mixed-row narrowed population. The proof checks
     the native prefix and column guards, the configured radix, and
     the exact forced-row leaf supplied to recursive correction.
     It covers arbitrary byte bounds, hole caps and fuel. Deferred
     receipts carry no count. The pinned ordinary check passed.
     Reproduce with `make verify-roof-range-configured`.
     Physical skipped-prefix correspondence and dense rank/select
     composition remain open.

357. Identify the physical upper words kept by range narrowing.
     Bend checks that filtering the byte choices in one scheduled
     column produces exactly the original physical upper layouts
     passing that cutoff, at any histogram address and cursor.
     The compilation of narrowed option lists preserves the same
     result, including order and multiplicity. The routine gate
     passed. The lower-weight and full-board correspondence remain
     separate proof steps.

358. Preserve physical lower weights in the narrowed upper readout.
     Bend checks that the seven-mixed-row model of a narrowed schedule
     equals the sum over selected upper layouts with their original
     lower weights, grouped by holes and parity. Narrowing preserves
     the existing stage, byte and total hole bounds. A scratch
     mutation that selected the first column for later-column
     cutoffs was rejected by the physical upper-word proof.
     The preceding full routine sweep passed 312 entries and both
     standard negative controls. The new range proofs have separate
     focused checks.

359. Count the actual accepted upper and lower layout pairs.
     The weighted range readout equals the number of pairs passing the
     cutoff. The proof distributes the cutoff through pairing and
     uses the exact lower list length for each hole and parity bin.
     The pinned composed check passed in 169.38 wall seconds with
     150.31 user CPU seconds and 3.37 GiB peak RSS. A simpler
     unfolding of the fixed-dimension pair root reached the previous
     check limit. The explicit pair-root rewrite allows the check to finish.

360. Match the native range cutoff to the selected column in codec order.
     The checked comparison uses the first eight bits of the requested
     column of the encoded board at every column index. It preserves the
     harmless missing-column case. A separate checked law identifies those
     same bits at the front of an aligned suffix. The routine check passed.
     Bend rejected a scratch proof that used the next column for all later
     requested indices.

361. Measure a prepared first-byte checkpoint and check exact ranges.
     At 85 holes, a CPU-only one-thread prototype derives the excluded
     count below 196 from the previously prepared full root and the
     complementary interval. Building this additional checkpoint took
     374.43 seconds. With the checkpoint, encoding the same sample whose
     first byte is 201 took 410.59 seconds and returned the same ID as
     the prepared-root comparison's 498.18 seconds. Combined elapsed time
     was 785.36 seconds with 126.14 MiB peak RSS. This is one sample,
     and its extra checkpoint pays back only through reuse. The prototype
     stays outside the public codec.

     Seven CPU-only controls matched independently counted full-board
     layouts with nine fixed columns, including empty and full byte
     intervals and partial last-column prefixes. The whole byte domain
     contained 323,602 exclusions. The receipts are
     `checkpoint-rank.log` and `range-physical-controls.log` in
     `../artifacts/codec/roof-physical-343/`.

362. Count the reconstructed full physical boards under a strict range.
     Bend checks that every pair reconstructs a board with the same
     cutoff result and that the seven-mixed-row model counts exactly
     those boards. It also checks that the physical test reads the
     actual shifted native columns. The pinned standalone physical check
     passed in 359.06 wall seconds, 376.52 user CPU seconds and
     5.67 GiB peak RSS. The production receipt and the composition with
     skipped reference intervals are separate checks.

363. Preserve the selected range when stripping a fixed prefix.
     Bend checks that exact per-word cutoff decisions lift to the whole
     population as long as every full word observes that prefix.
     The native column cutoff agrees with skipping the corresponding
     number of chronological bits. At an aligned route it agrees with
     the comparison against the first eight unread bits. Both new
     routine checks passed. The complete routine rerun stopped at the
     unchanged full-bin entry's CPU limit after 188 passes. The remaining
     entries for that run have separate receipts.

364. Erase redundant prefix tests from the whole counted subtree.
     Two reference rules that agree on words observing the prefix give
     identical counted trees below it. The existing capacity equality
     follows by reading the count of that tree. The routine scope check
     and `make verify-roof-subtree` passed. The composed regression
     used 249.78 user CPU seconds.

365. Correct structural ranks by subtracting earlier exclusions.
     Bend checks that subtracting the accumulated earlier removal
     count from a retained board's structural ID gives its exact
     retained reference ID. It also checks rejection of every excluded
     or structurally invalid board. The routine check passed. Bend
     rejected a scratch mutation that returned the uncorrected ID.
     The focused final run passed all five entries and both standard
     negative controls. The full manifest audit found 319 distinct
     routine passes across the original and continuation batches.
     The unchanged full-bin entry exceeded the 20 CPU second
     routine cap twice and passed at the existing extended limit,
     with 20.77 user and 0.84 system CPU seconds.

366. Check the guarded native range receipt against the physical population.
     The pinned standalone check proves that every completed configured
     range count carries the canonical count of actual excluded full
     boards under the selected-byte cutoff. The theorem combines the
     configured scheduler and all lower-band weights, without runtime
     board enumeration. The check used 1,109.78 user CPU seconds,
     1,127.40 wall seconds and 4.85 GiB peak RSS. The final alignment
     with the reference rank intervals remains a separate gate.

367. Identify physical roof range counts with the intervals skipped by rank.
     Bend checks that filtering the physical board population by a strict
     byte cutoff equals the ordinary reference rank mass at a column
     boundary. Encoding and removing the fixed prefix preserve the
     counts. The pinned composed proof passed in 288.54 wall seconds,
     298.73 user CPU seconds and 4.11 GiB peak RSS. With fewer concurrent
     checks, the unchanged full-bin entry also passed within its original
     routine budget. All 320 routine entries have successful receipts
     across the batches, and both negative controls passed.

368. Try a simpler full-height exclusion that drops the contact test.
     Bend checks that every original fit-and-contact candidate is
     also a fit-only candidate. A gapped-ceiling board with no fit
     is unreachable from empty under the full 20-row history theorem.
     The routine check passed. The checker rejected a scratch
     mutation that removed the gapped-ceiling prerequisite.

     A CPU-only survey of 524,288 seeded raw layouts per key called
     the checked filter on every structurally admitted board. At
     85 holes it excluded 949 of 66,014 admitted layouts (1.438%).
     Only 211 of those layouts had all columns at least 17 high
     (0.320%). At 90 holes the corresponding counts were 2,176 of
     132,839 (1.638%) and 583 (0.439%). The survey found zero
     exclusions that passed the original fit-and-contact filter and
     used 3.22 user CPU seconds and 9.58 MiB peak RSS. The 85-hole
     point estimate is above its 0.508% bit boundary. The 90-hole
     estimate is below its 1.728% boundary. Exact masses remain open.

     In a separate A/B/B/A 85-hole scan over the same raw layouts,
     fit-only took 1,189 ms in both trials, and fit plus contact
     took 1,206–1,215 ms. The filtered outputs differ as expected.
     Shared board generation and structural checks are included.
     This measures membership evaluation. Dense ID performance
     still needs exact counts and a separate benchmark. See
     `fit-only-core-survey.log` and `fit-only-timing.log` in
     `../artifacts/codec/roof-physical-343/`.

369. Compose the native roof range with the ordinary rank intervals.
     The pinned checker verifies that a completed guarded byte-range
     receipt carries the exact excluded mass skipped by reference rank
     at a fitting 10×20 column boundary. The full composition used
     1,348.49 user and 21.24 system CPU seconds, 1,292.33 wall seconds
     and 5.60 GiB peak RSS, within the standalone 1,800 CPU budget.
     `make verify-roof-range-rank` reproduces the same gate. Complete
     native rank and select still need their respective walk proofs.

370. Reduce fit-only geometry to a compact column profile.
     Bend checks that every landed lane occupies at most four rows,
     a column's height and four top cells determine the fit, and the
     whole candidate preserves that substitution. A vertical I fits
     column 15 and fails column 14 although they share height and
     their top three cells. Columns of height at least 16 retain
     the complete fit summary in the fixed top eight rows. The
     existing guarded representatives preserve canonical fit.

     The earlier 85-hole sample contained 400 fit-only exclusions
     among 66,014 admitted boards with the minimum-column-height
     condition imposed on the exclusions. That is 0.606% of all
     admitted boards, above the 0.508% bit-width threshold. At 90
     holes the corresponding count was 1,061 of 132,839 (0.799%).

     A bounded native prototype retained original byte weights and
     counted the height-16 subset on CPU. Its top-four and capped-run
     profiles matched full-board enumeration on a complete word
     and the two 181-bit prefixes of a nine-column fixture, giving
     1, 160,641 and 109,294. The capped-run and guarded representatives
     returned the same relaxed root total in 28.91 and 40.04 user CPU
     seconds with 313 and 429 MiB peak RSS, respectively. Under the
     same 2,097,152-bin cap the top-four profile deferred. These
     receipts omit the seven mixed-row constraints. Final counts and
     the proof of the prototype schedule remain separate.

371. Move each fit check to the shape's rightmost occupied column.
     Bend checks the shifted window for every canonical shape and
     proves that a zero-padded anchor cannot pass. The early prototype
     matched the exact prefix controls with the seven mixed-row
     constraints. At the 85-hole root it returned the same relaxed
     count as the delayed scan, using 7.69 instead of 28.91 user CPU
     seconds and 162 instead of 313 MiB peak RSS.

     Two one-thread CPU prototypes with all seven upper rows
     corrected reported exactly
     `1205984915994693241755103026956384695092973937004541969357`
     exclusions in the height-16 fit-only subset. That is 0.59734%
     of the structural language and reduces the capacity from 198 to
     197 bits. The delayed scan used 572.62 user CPU seconds and
     210 MiB peak RSS. The early scan used 183.95 user CPU seconds and
     59 MiB. The complete-prefix scheduler and the resulting native
     dense codec still need their proof and timing gates. See
     `fit-band-root_exact.log` and `fit-band-early_corrected.log`
     under `../artifacts/codec/roof-physical-343/`.

     With six fixed columns and one CPU thread, interleaved delayed
     and early scans returned the same retained ID and round-tripped
     the same 80-bit suffix. The delayed encode/decode took
     1,982–2,060 / 3,893–3,944 ms and the early version took
     1,625–1,635 / 3,108–3,128 ms. The structural-only control took
     22 / 50–52 ms. In a second interleaved comparison, using direct
     row tracking only for at most 65,536 upper layouts gave the
     same ID in 967 / 2,137–2,205 ms, at about 23 MiB peak RSS
     versus 19 MiB for the early masked correction. The direct
     root run reached its 360 CPU second cap without a count.
     These timings describe one fixed-prefix workload. See the
     `fit-band-bench-*` and `fit-band-adaptive-*` logs.

372. Carry checked representatives through the right-edge fit gate.
     Bend verifies that guarded column classes survive the shift and
     zero padding used by the actual gate. Combined with the existing
     class fit equality, this covers every canonical piece and rotation.
     The pinned check passed in 21.12 wall seconds with 20.31 user
     CPU seconds and about 414 MiB peak RSS. Reproduce with
     `make verify-roof-fit-end-class` under the 60 CPU and 120 wall
     second allowance. The full scan and the
     bridge from the cheaper capped-run symbol remain open. The
     248-byte bridge draft exceeded the shorter proof budgets and
     was set aside under `FitRunDraft/` in the artifact directory.

     The board-wide proof and the fit profile share their upper-band
     helpers in `Proofs/CodecRoofTopFitSupport.bend`. The smaller fit
     profile import closure reduced the routine check from 18.22–18.30
     to 15.06–15.37 user CPU seconds on the pinned M1 Pro setup. The
     extracted lemmas preserve the same height, shift and projection
     equalities. The board-wide and right-edge dependent checks passed.

     An affine lower-table reuse prototype reproduced the exact
     85-hole root count, using 266.08 user CPU seconds and about
     59 MiB peak RSS. The earlier correction took 183.95 user CPU
     seconds on its recorded run. At six fixed columns, interleaved
     controls averaged 4.96 total user CPU seconds per round trip
     compared with 5.00 for reuse, at about 19 MiB in both variants.
     Every run returned the same ID and complete suffix. These
     measurements gave no consistent speedup, so the reuse
     prototype stayed outside the codec. See `fit-band-cached-root.log`
     and `fit-band-lower-*` under
     `../artifacts/codec/roof-physical-343/`.

The A/B/B/A native pilot round-tripped the same 12 spaced boards
per run. Plan build was 2 ms throughout. Structural encode/decode took
202–208/799–820 ms per batch, and the family format took 203/801 ms.
Process peak RSS was 2,048,000 bytes throughout. This pilot showed
no timing difference beyond the spread of the structural runs.

The 36-board follow-up ran both spaced and near-exclusion workloads
in A/B/B/A order. Every batch round-tripped all 36 inputs. Plan build
was 2 ms in seven runs and 11 ms in the first structural run.

| Workload | Structural encode / decode | Family encode / decode | Structural / family peak RSS |
| --- | ---: | ---: | ---: |
| Spaced | 659–660 / 2440–2442 ms | 660–661 / 2434–2444 ms | 2,244,608 / 2,228,224 bytes |
| Near exclusion | 586–589 / 1659–1661 ms | 587 / 1661–1664 ms | 2,277,376 / 2,277,376 bytes |

Mean retired instructions for the whole process, including input
construction, increased by 0.008% and 0.027%, respectively. The two
formats had similar query timings at this sample size. Reproduce with
`make codec-cap-family-bench`. The final measurements are in
`../artifacts/codec-cap-batch36-final.log`.

For the 10×20 two-hole key, the raw capacity is
13,122,489,671,317,846 and the opt-in family capacity is
13,114,606,069,477,774, a 0.060077% reduction. Both require
54 fixed-width bits. A 53-bit ID would require excluding
4,115,290,416,576,854 layouts from the raw capacity, about 31.36%.

All 30 passes from 12 through 41 passed `make test`. The final
suite checked 35 entries and rejected both negative controls.
The final `codec-height-count`, `codec-reachability` and
`codec-cap-gap` native targets also passed. The independent
`make verdict` check requires Lean 4.34.0, which is unavailable
in the current toolchain.

The [codec optimization laws](Proofs/CodecOptimizationLaws.bend) check
fixed-order counted-tree uniqueness, prefix rank and local decode
equivalence, the exact weight of skipped levels, and the least dense ID
capacity with a witness for every smaller capacity. The construction
and lookup performance work follows the staged plan in
[REFERENCE.md](REFERENCE.md#optimizing-the-codec).
The fixture checks rejected dropping the prefix offset or counting only
one assignment of a skipped bit.

The [hole-free compiler](Tetris/CodecHoleFree.bend) builds the even-cell,
zero-hole codec from shared column suffix states. The counted root and
its dense inverse laws check universally for that word language. The
compiled probe builds and checks 10×4 and 10×20 without visiting all
boards, with counts matching the Rust fixtures. The full language
and ID comparison to the original Bend structural rule is checked for
the complete 2×2 and 2×3 fixtures.
Both fixture controls detected the deliberate admission of a hole or a
full floor. In 12 interleaved native invocations per key, median process
wall time was 4.22 ms for 10×4 and 4.31 ms for 10×20. This covers startup,
one build and the ID probes. The 10×20 process reached 2,162,688 bytes
of peak RSS in the three resource-measured invocations.

The [count-driven codec](Tetris/CodecCounting.bend) specializes rank
and select on a suffix count provider. The [generic
laws](Proofs/CodecCountingLaws.bend) check both queries against an
ordered reference tree given exact suffix counts. The [arithmetic
provider](Tetris/CodecArithmetic.bend) computes up to four count values
per column for the even-occupancy, zero-hole model. The [arithmetic
laws](Proofs/CodecArithmeticLaws.bend) check all four boundary counts and
the initial cursor count against the shared tree for arbitrary widths
and row caps. Complete 2×0, 2×2 and 2×3 fixtures check all words, all valid
IDs and the first out-of-range ID. Native 10×4 and 10×20 counts and
endpoint probes pass. The general proof of query-cursor correspondence
and support for positive holes are open. The independent BendTT exporter
reports the generic exact-count premise as out of scope in two query laws.
The ordinary Bend checker accepts both laws.

In 16 interleaved process invocations per implementation and shape,
median startup, build and endpoint query time was 3.38 ms for arithmetic
and 3.49 ms for the shared tree at 10×4. At 10×20 it was 3.41 ms and
4.09 ms, respectively. At 10×20 the arithmetic process reached
1,605,632 bytes of peak RSS against 2,195,456 bytes for the shared tree
in each of three runs. An eight-process interleaved query comparison
per implementation and shape ran 30,000 round trips on one root per process.
The arithmetic profile reached about 425,000 versus 467,000 round trips/s
at 10×4 and 102,000 versus 110,000 at 10×20. The smaller profile trades
away some repeated-query throughput on these workloads. The ordinary
checker rejected separate mutations to the height sum and the empty-column
transition.

The closed-form height sum now finds the total weight of all possible
positive heights with division and multiplication. The modulo-based
parity toggle also agrees with the recursive reference at every
height. In a 12-process interleaved comparison with 30,000 checked
round trips per process, the updated provider reached 444,000 round
trips/s at 10×4 and 117,000 at 10×20. The prior count-only implementation
reached 424,000 and 102,000, and the shared tree reached 466,000 and
109,000. The profile stores the same count values per column. At 10×20
the updated native probe reached 1,622,016 bytes of peak process RSS in
all three samples. The fixtures preserve the dense IDs, and the universal
laws rejected separate wrong-divisor and wrong-modulus mutations.
A candidate with special cases for caps below four was slower at both
shapes and was discarded.

The [modular codec](Tetris/CodecModular.bend) supports zero holes for
all three occupancy moduli. It stores two sets of residue counts per
column boundary and uses grouped arithmetic to pick one height per
column. The [grouped-count law](Proofs/CodecModularLaws.bend) checks the
sum for all caps and weight values. Complete Bend fixtures match every
word and ID with the structural builder at 3×2, 2×3 and 4×2.
The native suite also compares all 65,536 words at 4×4 and compares
the boards returned for 30,000 IDs per shape at 10×4 and 10×20 with
the earlier arithmetic codec. The count law or the fixtures caught
separate mutations to the group remainder and residue order.

In a 12-process interleaved benchmark with 30,000 checked round trips
per process, the guarded modular API reached 690,000 round trips/s
at 10×4 and 366,000 at 10×20. The previous arithmetic codec reached
439,000 and 117,000, while the shared tree reached 458,000 and 108,000.
At width ten the modular profile stores four counts per boundary,
including the terminal boundary.

The guarded native builder accepts 10×26 and rejects 10×27 under its
conservative 48-bit bound. The native probes also confirm rejection
of invalid geometry, positive hole budgets, and out-of-range IDs.
Universal modular query equivalence and checked native bounds remain
open. Independent kernel verification of
the new law requires the unavailable Lean 4.34.0 toolchain.

The [wide zero-hole codec](Tetris/CodecWide.bend) uses two
native limbs per count. The [unified constructor](Tetris/CodecZero.bend)
keeps the native path for keys admitted by its guard and selects wide
counts for the rest of the zero-hole catalog geometry. The
[wide laws](Proofs/CodecWideLaws.bend) check normalization, addition,
scaling, both subtraction cases, and numerical ID conversion.
They also check constructor availability and the `32^14` upper
bound on the number of height vectors. The checker caught separate
mutations that dropped an add carry and a subtraction borrow.

An independent arbitrary-precision residue recurrence matched the native
wide count on all 378 width and row-cap pairs. The first and final IDs
round-tripped for every pair. The 14×28 case has
57,749,556,422,928,464,669 IDs. Native tests select and rank ID `2^48`
and the final ID at 12×28, 13×28 and 14×28. An independent oracle matched
24 decoded boards at those shapes. A 12-process interleaved comparison
with 30,000 checked round trips each measured approximately 210,000
round trips/s at 10×4 and 160,000 at 10×20 after switching wide select
to skip complete groups. The initial wide variant reached 173,000
and 127,000. The original native path reached 702,000 and 370,000.
Universal query correspondence, wider positive-hole counts, and
native arithmetic bounds beyond these checks remain open. The
independent kernel requires unavailable Lean 4.34.0.

The [factored codec](Tetris/CodecFactored.bend) implements the algebraic
constructor with a constant-sized persistent plan. It counts suffixes
by binomial column factors and inclusion–exclusion on rows. The
[row laws](Proofs/CodecFactoredLaws.bend) check both pointwise cancellation
and exact total weight over any finite collection of completions. The
checker rejected a scratch mutation that added the full-row terms.
Complete fixtures of sizes 1×2, 2×2, 3×3 and 4×2 match the original
structural predicate, rank and select. At 10×4 the native probe matches
58,623,895 IDs for one hole and 396,487,310 for two holes, checks both
ends and the first out-of-range ID, and matches 128 sampled decoded
boards per key against the graph. The sample also checks rank after
decoding. Every stored suffix count in the certified count-only
builder agrees for both 10×4 configurations. Three isolated native
runs of the two-hole codec took a median of 1.69 seconds for 512 checked
round trips at 1.66 MiB peak process RSS. Universal equivalence of the
executable count, support for larger geometry, and independent kernel
verification remain open.

The optional algebraic power table stores 7,260 coefficients for
10×4 with two holes. Four interleaved native runs per backend measured
a median of 0.11 seconds for 512 checked round trips, including process
startup and construction, at 1.83 MiB peak process RSS. That revision's
table-free path took 2.12 seconds and 1.64 MiB, versus 1.70 seconds
and 1.66 MiB for the previous table-free revision. Bypassing cache
lookup in the inner function did not recover that slowdown.

Three additional [laws](Proofs/CodecFactoredLaws.bend)
cover lookup by exponent, the exact payload size and the budget bound.
The native probes audit all stored suffix counts for one- and two-hole
10×4 keys with and without the table. A budget of 7,259 coefficients
takes the table-free path for the two-hole key. A wrong exponent
was rejected by the native probe. A false payload size was rejected
by the ordinary checker.

The subsequent traversal follows the cached trie during the row sieve
itself. Three more laws check height lookup, the coefficient vector
after any complete path, and the cache-miss outcome when the
coefficient budget does not fit. The checker rejected swapped row
branches and an off-by-one height lookup. Four interleaved runs per
revision at 10×4 with two holes reduced median wall time for 512
cached round trips from 0.10 to 0.08 seconds. Peak process RSS rose
from 1.83 to 1.84 MiB. The table-free medians were 2.12 and 2.11
seconds. The universal correspondence between the cached dot product
and the residual board count remains open.

Four [convolution laws](Proofs/CodecConvolutionLaws.bend) connect
the cached coefficient representation to one exact column
multiplication. They show that summing through the hole cap before or
after that multiplication gives the same coefficient, including in
the executable flat layout. The checker rejected skipping the zero-hole
bucket and shifting the prefix table by one slot. Four interleaved
runs per revision at 10×4 with two holes showed the same cached median
of 0.08 seconds and table-free medians near 2.10 seconds for 512 round
trips. Peak process RSS was unchanged in both modes.

The cache now builds powers directly from a cumulative seed. Two
more [laws](Proofs/CodecConvolutionLaws.bend) prove identical
coefficients across the entire table after one or any number of
multiplications. The [prepared lookup law](Proofs/CodecFactoredLaws.bend)
uses that result to retain the same exact coefficient contract. The
native 6×6 three-hole probe checks a 52,464-coefficient table,
24 round trips, and 18,955,444 IDs, matching the certified count-only
builder's capacity. Six interleaved process runs per revision measured
39% fewer median retired instructions for construction and capacity
reporting. Peak process RSS fell from 2.98 to 2.73 MiB. Both wall-time
medians rounded to 0.01 seconds. The checker rejected a mutation
that advanced the seed before storing exponent zero.

The [factor-order laws](Proofs/CodecFactorOrderLaws.bend) show that
the partial-column factor can move across any number of full-column
factors at a shared table cap. Bend checks the residue wrapping,
hole guards, weighted double sum, full table equality, and canonical
residues of the generated factors. It also checks that the two
executable table-free branches agree for a canonical query and
normalized factors. The table-free path now uses a cumulative
product for such queries. At 10×4 with two holes, four interleaved
runs per revision of 512 checked table-free round trips reduced
median wall time from 2.11 to 2.00 seconds and median retired
instructions by 3.7%, with unchanged 1.66 MiB peak process RSS.
The proof checker rejected an altered residue adjustment and a cumulative branch that omitted the repeated
factor.

The [cap laws](Proofs/CodecCapLaws.bend) prove that a smaller column
factor is exactly a filter of the larger factor, restriction preserves
every retained coefficient through repeated convolution, and a
budgeted cache query gives the on-demand result at a smaller cap.
The `restrict_holes` constructor shares a table between codecs at the
same geometry. The native audit reuses the 7,260-coefficient 10×4
two-hole cache for zero and one hole, matches every stored reference
suffix count, and checks sample IDs and the cap-increase rejection.
Six interleaved runs per mode constructed 6×6 codecs for caps one,
two, and three and reported the same three capacities. Sharing reduced
logical coefficient positions from 118,044 to 52,464, median retired
instructions by 41%, and peak process RSS from 4.36 to 2.75 MiB.
Both wall-time medians rounded to 0.01 seconds. The checker rejected a
discarded cache-hit result, and the native probe rejected a version
that permitted raising the cap.

The [cache domain laws](Proofs/CodecCacheDomainLaws.bend) complete
the comparison between cached and table-free factored queries.
The executable guard rejects cached lookups outside the prepared
height, exponent, hole cap, or positive matching modulus. Bend checks
the signed row tally and suffix count, then capacity, encode and
decode for plans built with any prepared table. The native coverage
probe checks fallback from tables with the wrong modulus or too
little height, exponent, or hole cap. Removing the hole-cap check
was rejected by both the checker and the native probe.
The `compile_reusing` constructor also reuses tables across
geometries. Its native audit shares the 10×4 two-hole table with a
6×3 one-hole plan and matches 9,879 IDs, every stored reference
suffix count, and sampled rank and select results. For 512 checked
10×4 two-hole round trips, four interleaved runs per revision left the
cached wall-time median at 0.08 seconds and peak process RSS unchanged.
The guard raised median retired instructions in cached mode by 0.3%.
Exactness against the structural board language remains open.

The [binomial laws](Proofs/CodecBinomialLaws.bend) count distinct
free-cell words with exactly the requested holes. They connect the
Pascal coefficient to the generated ordered list of column terms and
check that the executable multiplicative step has zero remainder.
The writer evaluates the recurrence with one running coefficient.
The remaining bridge must prove that the column masks supply the
correct free-cell counts and that the combined factors count precisely
the completed boards in the residual language.

The [row sweep](Tetris/CodecRowSweep.bend) now provides an unsigned
suffix count with two rolling layers and a fixed-size prepared plan.
Its [local laws](Proofs/CodecRowSweepLaws.bend) check the binomial
step, product multiplicity and the empty and full row decisions.
The native probe checks rank on every board and select on every ID
in four tiny fixtures. It also checks 128 sampled IDs plus the
boundaries and every stored reference suffix count on each of 10×4
with two holes, 6×6 with three holes and 9×5 with two holes. The
last has 1,145,436,868 IDs and extends beyond the signed factored
backend's native guard. The 10×4 audit rejected a scratch version
that ignored holes in the first unfinished column. Universal
suffix-count correspondence remains open.

Six interleaved runs per mode measured 512 checked 10×4 two-hole
round trips, including startup and construction. The row sweep took
a median 0.21 s at 1.77 MiB peak RSS. On the same workload, table-free
inclusion–exclusion took 2.00 s at 1.69 MiB and the 7,260-coefficient
cache took 0.08 s at 1.81 MiB. Skipping empty states and rejected
writes before indexing reduced the row sweep's retired instructions
by 7.3% from its first implementation.

The [wide row sweep](Tetris/CodecRowSweepWide.bend) accepts the full
catalog and stores counts beyond the 48-bit native word size. Three [digit laws](Proofs/CodecDigitsLaws.bend)
check value-preserving addition, scaling, and scalar lifting.
Removing an incoming carry was rejected by the ordinary checker.
The native checks matched all 378 zero-hole capacities against
the dedicated height codec. They checked 128 10×4 two-hole IDs
against the memoized structural codec and checked wide round
trips at 10×20 with two holes. The 14×28 saturated-cap count
matched a separate parity calculation with 8,190 even and 8,192
odd allowed row masks. It has a 391-bit capacity and round-trips
ID `2^335` and the last ID. The 14×28 zero-hole probe also
matched the reference capacity and checked IDs at and beyond
the scalar boundary. Universal board-language correspondence
and the machine-checked native bounds remain open.

Six interleaved 10×4 two-hole runs per mode with 512 checked
round trips measured a 0.225 s median for the hybrid wide
constructor and 1.305 s when using limbs for every suffix. The
scalar median was 0.23 s after sharing the transfer and 0.22 s
before. Peak RSS for the hybrid was 1.80 MiB. An isolated 14×28
saturated-cap probe completed construction and three checked
round trips in 5.00 s at 1.81 MiB peak RSS.

The [unrestricted row transfer](Tetris/CodecFreeRows.bend) keeps
a single all-empty flag and up to four counts by residue. It
uses neither the hole axis nor the started-column axis when the
hole budget cannot bind. Six [laws](Proofs/CodecFreeRowsLaws.bend)
check the Pascal weights, empty and nonempty partition, split
scaling formula, modulus-four convolution and empty finish.
The scalar fixtures compare every board and ID at and immediately
below the shortcut cutoff over all three catalog moduli.
The checker rejected a swapped residue transfer. A direct 2×2
prefix check rejected taking the shortcut one hole too early.
An independent 12×28 saturated count matched the 334-bit capacity
from row weights `[990, 1024, 1056, 1024]` and checked ID
`2^300` and the last ID. The 14×28 parity fixture retains its
independently checked 391-bit capacity.

For six interleaved runs, the 14×28 saturated probe took 0.03 s
median wall time at 1.75 MiB peak RSS for construction and three
checked round trips. The preceding grouped sweep took 4.87 s at
1.83 MiB. Median retired instructions fell by a factor of 160.
On 512 checked 10×4 two-hole round trips the medians were 0.21 s
and 0.22 s, respectively.

The [hole-bound laws](Proofs/CodecHoleBoundLaws.bend) prove the
catalog's per-column and whole-board hole bounds from its actual
32-bit masks. A saturated cap gives exactly the same counted
reference tree as erasing the cap, including the same dense
rank and select order. The executable cutoff checks in both
directions, and its restored budget admits every measured
unfinished rectangle after subtracting the packed prefix
charge. The checker rejected a cutoff one hole early or late
and a restored budget with an extra hole. The restoration law
is an arithmetic result about the measured completion.
The reachable state and executable count still need an
end-to-end correspondence, including the native arithmetic bounds.

The [streaming charge laws](Proofs/CodecPrefixChargeLaws.bend)
check the actual packed-cell append, exact hole charge over any
fitting top-first prefix, and restoration of that charge in the
factor builder. They also check the executable 32-bit debit and
rejection against natural-number payment. The local restored
balance persists while a column remains open. Closing it retains
the paid balance, updates the row intersection and union, and
clears the exact current word. The induction from a full board
prefix to its reachable row masks, geometry and residue remains
open, as does the complete row-count proof. The checker rejected
a dropped debit, a reset to a nonzero word, and a lost occupied bit.

This change uses the proved physical population count in the
factor builder. In six interleaved native runs per revision,
the 512 checked 10×4 two-hole round trips took a median of
0.22 s versus 0.21 s, with retired instructions up 2.3%.
The 14×28 unrestricted fixture measured 0.025 s versus 0.02 s
for construction and three checked round trips.

The row sweep now also skips the rolling tables when the remaining
budget covers the holes that the unread cells can still spend.
The first-column limit is attained by an all-empty tail below an
occupied cell, or by a top cell followed by empty cells in an
unstarted column. Five checked [laws](Proofs/CodecPrefixChargeLaws.bend)
establish those witnesses, the general first-column bound, the
cutoff at equality and the combined budget guarantee with untouched
columns. The checker rejected lowering the started-column bound
by one and delaying the cutoff at equality. A native 10×20 probe
after 19 leading zeros in the first column agrees with an
independent parity count at the unread-cell bound of 171 holes.
Six interleaved runs per revision took a median of 14 million
retired instructions for that single prefix count, down from
781 million. Median peak memory footprint fell from 1.52 to
1.13 MiB. The 512 checked 10×4 two-hole round trips still took
0.22 s, with 0.19% more retired instructions. The standard
10×20 two-hole and saturated 14×28 fixtures retained their
median times of 0.27 s and 0.03 s. Both native row-sweep suites
and the ordinary proof suite passed. Independent kernel
verification needs the pinned Lean toolchain.

#### Board codec iterations

1. Share the remaining-length geometry between the residual transition
   and both suffix counters. The [geometry laws](Proofs/CodecPrefixChargeLaws.bend)
   recover the untouched columns and unread cells from a valid decomposition
   and check that the transition closes exactly on the last cell.
   Both proofs reuse the existing quotient-and-remainder law.
   The checker rejected an off-by-one change in each calculation.
   All 29 ordinary entries and the scalar, wide, and factored native
   suites passed. Median retired instructions differed by less than
   0.1% across the 10×4 query, 10×20 and 14×28 probes.
2. Prove the split works for every remaining length at a positive
   column height. Rejoining its result recovers the input exactly,
   and the returned offset always fits inside a column.
   The proofs reuse the same arithmetic as the wide ID digits.
   All 29 ordinary check entries passed. Isolated negative controls
   rejected dropping the whole-column count and returning an offset
   that preserves the length while overflowing the current column.
3. Generalize the factor-order proof for taking one step backward.
   The [cursor law](Proofs/CodecPrefixChargeLaws.bend) checks both
   coordinates after consuming a cell, including the step from an
   exact column boundary into the next column. The residue-only
   result follows by projecting the same proof. The checker rejected
   failing to decrement within a column and failing to borrow at
   the column boundary. All 29 ordinary check entries passed.
4. Compare a native cursor carrying both coordinates with the
   existing division-based cursor. Six interleaved runs per variant
   preserved the checked counts and round trips across the 10×4
   queries, standard 10×20, and the zero-hole and saturated 14×28
   probes. Median retired instructions differed by at most 0.05%
   and median peak memory footprint was identical. Keep the
   smaller runtime cursor and share the decrement operation with
   the proof library's existing remainder retreat. All 29 ordinary
   checks passed, including both isolated decrement mutations being rejected.
5. Prove [wide multiplication by splitting a digit](Proofs/CodecDigitsLaws.bend).
   The two-part operation returns the same value, digit and carry
   as direct division at the combined radix. For a bounded digit
   and a carry smaller than a positive factor, the product plus
   carry fits below radix times factor and the outgoing carry
   stays smaller than the factor. All 29 ordinary checks passed.
   The checker rejected losing the incoming carry to the upper
   product or dropping the place value of the upper remainder.
6. Use one pass through the wide count for a large row weight.
   The [digit law](Proofs/CodecDigitsLaws.bend) equates the whole
   result with direct scaling, including its digit representation.
   Removing factor splitting makes the scalar convolution proof
   reduce directly. The native suite checks 32,770 products
   against the former scaling formula, covering every factor
   through 16,384 on maximal and alternating three-digit counts.
   An incorrect starting carry fails the checker. In six interleaved
   runs per revision, the saturated 14×28 probe retired 19.7% fewer
   instructions and saturated 12×28 retired 2.9% fewer. The 10×4
   repeated-query, standard 10×20 and zero-hole 14×28 probes stayed
   within 0.1% of baseline instructions. Median peak memory
   footprint was identical in all five comparisons. Both native
   row-sweep suites and all 29 ordinary entries passed.
7. Apply the carry bound to both stages of a split product.
   For a normalized input digit and a carry below the factor,
   the [bounds law](Proofs/CodecDigitsLaws.bend) checks the two
   partial products against their own radices and keeps the
   final carry below the factor. Small boundary witnesses show
   why both input conditions matter. All 29 ordinary checks passed.
8. Prove the entire Pascal row weighs exactly `2^n` for `n`
   free cells. The [binomial law](Proofs/CodecBinomialLaws.bend)
   follows from a recurrence for any tail of a Pascal row. The
   result gives the residue counters a single budget for every
   combination of occupied and empty cells. All 29 ordinary
   checks passed, and the checker rejected dropping a weight
   from the sum.
9. Bound the weights produced by the unrestricted residue loop.
   The [row laws](Proofs/CodecFreeRowsLaws.bend) give one budget
   for all four bins and bound each bin by 16,384 for widths
   through 14. The budget holds for arbitrary row flags and
   moduli. The checker rejected doubling a deposit. All 29
   ordinary checks passed.
10. Tie the row-weight budget to the catalog query width.
    The [suffix law](Proofs/CodecPrefixChargeLaws.bend) proves
    at most thirteen untouched columns for every valid key
    and in-range nonempty query. A boundary witness reaches
    thirteen on a 14-column board and produces fourteen one
    cell beyond the range. All 29 ordinary checks passed.
    An isolated profile precomputation matched the benchmark
    counts. It reduced retired instructions by 3.5% on saturated
    14×28 and raised them by about 1% on saturated 12×28 and
    the standard and zero-hole probes. Keep the existing loop.
11. Bound each individual grouped factor by 1,716 for at most
    thirteen untouched columns. The [binomial laws](Proofs/CodecBinomialLaws.bend)
    prove this exact maximum, with six picked and seven spare cells
    reaching it. A fourteen-cell witness reaches 3,432 and makes
    the width premise material. Share the arithmetic helper for
    transporting an upper limit across equality. All 29 ordinary
    checks passed.
12. Prove the state decoded from every natural index inside
    the rolling table's logical size has bounded active columns,
    holes, and residue. The [row-sweep law](Proofs/CodecRowSweepLaws.bend)
    reuses quotient and remainder bounds at each radix. Literal
    witnesses exercise the last slot and the first index outside
    the table. Increasing the decoded column count fails the
    checker. All 29 ordinary checks passed.
13. Use the [natural slot](Tetris/CodecRowSweep.bend) as the
    input to the native address conversion. The
    [slot laws](Proofs/CodecRowSweepLaws.bend) prove that packing
    bounded coordinates stays inside the logical table and that
    decoding the packed slot recovers the original state. The
    checker rejected exchanging the hole and residue fields.
    All 29 ordinary checks and both native row-sweep suites
    passed. Six interleaved runs per variant showed less than
    0.1% change in median instructions and equal median peak
    memory footprint across the four probes.
14. Prove the reverse slot round trip at every positive modulus.
    Repacking a decoded natural index recovers that index.
    Together with the forward bounds and inverse, this gives a
    bijection between bounded row states and logical table slots.
    All 29 ordinary checks passed.
15. Prove that a representable natural slot survives conversion
    through the executable U32 address. The proof uses generic
    word-increment and conversion lemmas, then instantiates the
    result at 32 bits. A boundary check covered a packed slot,
    and a three-bit wrap witness checked the need for the range
    premise. All 29 ordinary checks passed.
16. Bound the tracked table at catalog dimensions by a
    sixteen-bit range and discharge the U32 conversion
    premise for bounded row states. The cutoff itself bounds
    the cap whenever the table is used. The proof composes
    symbolic word widths to avoid expanding large numerals.
    All 29 ordinary checks passed.

17. Prove that both grouped coefficient walks produce exact
    Pascal weights after any allowed number of steps, and each
    weight is at most 1,716 at catalog width. The
    [walk laws](Proofs/CodecRowSweepLaws.bend) model the shared
    recurrence. Two isolated benchmarks rejected first-row
    seeding and bit-mask residue updates. On the 10×4 repeated
    queries they increased instructions by 4.6% and 1.5%,
    respectively. All 29 ordinary checks passed.

18. Prove the final tally's arithmetic progression enumerates
    exactly the logical slots in the requested residue. The
    [lane laws](Proofs/CodecRowSweepLaws.bend) prove the stride,
    in-range indexing, and decompose any member back to its
    ordinal. A prototype that filtered last-row writes increased
    instructions for repeated 10×4 queries by 18.4%, so the
    production tally keeps its existing transfer. All 29 ordinary
    checks passed.
19. Prove that comparing two packed numbers first compares
    their high parts and uses their low parts only to break
    a tie. The [order law](Proofs/CodecDigitsLaws.bend) holds
    at any positive radix for bounded low digits. All 29
    ordinary checks passed. Swapping the low-digit comparison
    fails the checker.
20. Prove that the executable wide comparison agrees with
    natural numeric order for every pair accepted by the
    validity check at a positive radix. The
    [comparison law](Proofs/CodecDigitsLaws.bend) reuses packed
    order and descends through the digit chains. The production
    validity check uses the native radix and eleven-digit limit.
    All 29 ordinary checks and both native row-sweep suites passed.
    Boundary witnesses crossed a digit boundary and rejected a redundant
    zero. The checker rejected reversing the order of zero and a
    positive number. The optional kernel check requires Lean 4.34.0.

Compared with the pre-iteration baseline at `6471165f`, the final native
wide binary retired 19.7% fewer instructions on the saturated 14×28 probe
and 2.9% fewer on the saturated 12×28 probe. The 10×4 repeated-query,
standard 10×20 and zero-hole 14×28 probes stayed within 0.1%. Each median
uses six runs per revision with interleaved order. Median peak footprint
differed by 16 KiB across the probes.

The [memoized structural compiler](Tetris/CodecMemo.bend) extends the
nonenumerating construction to positive hole budgets and all three
cell moduli. Six [laws](Proofs/CodecResidualLaws.bend) check its dense
bijection against the streaming rule. Complete small fixtures match
the original structural language and rank order. The 10×4 native
probes pass for one and two holes. A packed index and reuse of the dead
suffix reduced individual process peak RSS samples from 4,554,752 to
3,932,160 bytes and from 7,110,656 to 5,980,160 bytes, respectively.
The interleaved median wall times were 50.39 ms and 112.53 ms with the
final builder, including process startup, the build, and the ID probes.
The wall-time comparison did not establish a speedup. The fixtures
detected deliberate omissions of the hole charge and cell residue.
The two final 10×4 runs used 5,901 and 11,564 entries in the build cache.
These are memo entries, before any merging of distinct states that
have equal decision subgraphs.

The [count-only compiler](Tetris/CodecMass.bend) retains exact suffix
counts for the streaming structural language, including positive hole
budgets. Six [laws](Proofs/CodecMassLaws.bend) check exact count, rank and
select for every well-typed cache and at the public capacity, encode
and decode entry points. The checker also accepted a fixture with an
entry stored under a different state's key and rejected scratch
changes to the branch sum and whole-state comparison. Full small-word
comparisons against the structural builder cover moduli one, two and
four. Native 10×4 tests compare 2,000 decoded IDs for each of one and
two holes against the graph. Independent kernel verification requires
Lean 4.34.0, which is unavailable on this host.

Both builders now erase the cost of proving cache-hit equality. In
12 interleaved process runs per configuration, the graph's 10×4
two-hole startup, build and endpoint probes fell from 114.78 ms to
22.12 ms. The count-only builder took 19.71 ms and used 3.69 MiB peak
process RSS against 5.72 MiB for the graph. For one hole the updated
graph and count-only variants took 12.59 ms and 11.42 ms, with peaks
of 3.77 MiB and 2.67 MiB. Adding 2,000 checked round trips at two holes
took 33.57 ms end to end with the updated graph and 91.33 ms with
counts. The graph remains faster for repeated queries.

The [packed query image](Tetris/CodecPacked.bend) projects the count
memo into a native array with two machine words per internal slot.
Terminal and rejecting suffixes share reserved addresses. The builder
checks each residual link and its count, and writes only backward
links. The [packed laws](Proofs/CodecPackedLaws.bend) prove link
encoding, the packed value bound, and exact rank and select edge
steps. A separate audit confirmed their scope. The native probe
matches 2,000 decoded IDs per 10×4 key for one and two holes and
checks rejection and maximal link values. The 10×4 keys use 5,333
and 10,625 populated records. Native array payloads are 128 KiB
and 256 KiB, including capacity rounded to a power of two.

In the 10×4 two-hole interleaved comparison, packing used 3.92 MiB
peak process RSS versus 5.72 MiB for the graph. Startup, build and
endpoint probes took 34.25 ms for the packed image, 21.39 ms for
the graph and 18.87 ms for the count map. With 2,000 checked round
trips included, those times were 47.47 ms, 32.47 ms and 88.09 ms.
A 30,000-round-trip comparison including construction measured
233.28 ms for the packed image and 181.76 ms for the graph, with
4.39 MiB and 6.21 MiB peak RSS. The proof checker rejected a swapped
link encoding and an incorrect one-edge route. The independent
kernel check requires Lean 4.34.0, which is unavailable here.

The proof of whole-image agreement, broader native count bounds and
a validated persisted image remain open.

The [image checker](Tetris/CodecImageCheck.bend) replays both branches
of a packed array against the streaming residual rules. A present
result carries an exact count, and its [law](Proofs/CodecImageCheckLaws.bend)
connects that count to the reference tree. The [versioned row
snapshot](Tetris/CodecPackedSnapshot.bend) supports independent
loading through replay, with limits on records and visits. Checked
fixtures reject a forged dead root, a wrong branch count, an address
that would wrap during array access, mismatched key or version,
row-count mismatches and exhausted budgets. Three separate mutants
triggered the branch-count, address and full-key fixtures.

The 10×4 native runs replay 5,864 states for one hole and 11,528 for
two holes. Direct replay and snapshot load each compare 2,000 decoded
IDs per key against the graph. Across 12 interleaved runs per mode,
the two-hole median was 20.5 ms to verify an existing array and
21 ms to hydrate and verify a row snapshot. The interval excludes
the original build and query probes. A 10×5 two-hole snapshot also
loaded, checking 38,975 states for 4,310,476,895 IDs. A load-only native
probe decoded a precomputed literal. Its generated C includes no
codec builder or scalar reference function. The universal theorem
for complete loaded-image query equivalence and a byte-level file
format remain open. The independent kernel requires Lean 4.34.0,
which is unavailable here.

The new [ReturnSearch.bend](Tetris/ReturnSearch.bend) searches from the empty
board and each discovered exhausted-bag board of height at most one. It requires
every completed board to remain at height at most six and every branch to reach
a low bag boundary within five bags. The producer branches on all available
pieces, searches one move after seeing each piece, and deduplicates exact
successors. Its separate Bend acceptance pass replays every branch, enforces
the 35-placement bound, checks entry from `Game.init()`, requires every leaf
board to have a solved root, and rejects conflicting choices for the same
visible turn. There is **no checked return candidate yet**. Bend checks that
any verified family composes into safe play for every finite legal prefix
from the actual initial state. A companion law proves that one lookup on the
visible turn reproduces every recorded placement.

The verifier now requires every root board to lie in the height-one return
target, and a checked Bend law extracts this property for the whole family.
Further checked laws prove exact board-membership lookup, exact successor and
clear-count equality before treating two placements as duplicates, and equality
of the direct move scan with the reference action-list scan. The placement
coverage and uniqueness laws establish exactly one representative per
successful outcome within the envelope.

A native pilot at structural fuel 32 returned UNKNOWN on one and four threads.
Four threads reduced wall time from 7.32 to 2.30 seconds, with peak RSS 1.67
versus 2.21 MB. The eight-hour runner now tries successive fuel values so a
time-limited run retains completed-budget evidence. It reports elapsed time
and sampled RSS every minute during long attempts. Live Bend progress also
records root counts and heights, first-piece branch status, and placements
tried and queued at the first move of each root. The subtree solver runs as
before, with checked equivalence for the batch checkpoints. The present search
recomputes overlapping subgames and can retain large response trees. The
depth cap gives no practical fixed memory guarantee.

Sorting moves by a fixed height/clear/move score slowed a paired fuel-32 run
from 2.24–2.25 to 4.17–4.69 seconds, so the active search retains its canonical
placement order and full backtracking. The score would not by itself establish
one global policy when backtracking can select a different move for the same
visible turn.

At structural fuel 36 on four threads, direct scanning reduced paired wall
times from 8.47/8.48 to 7.11/7.13 seconds and user CPU time from 28.34/28.36
to 23.65/23.66 seconds. The result stayed UNKNOWN, and a separate RSS sample
reported 2,277,376 bytes for both versions. This does not establish performance
at the full eight-bag horizon.

The eight-hour run used revision `28f8ab60`, four low priority native threads
and a 1 GiB sampled RSS cutoff. Fuel 32, 36, 40, 44, 48 and 52 finished with
UNKNOWN in 3 s, 8 s, 43 s, 4m 11s, 22m 44s and 1h 51m 35s, respectively.
They tried 99, 111, 117, 123, 129 and 135 distinct first placements at the empty
root. No root was solved. Fuel 56 received the wall cutoff after 5h 40m 37s
without finishing the first batch. Peak sampled RSS was 2,272 KiB. Structural
fuel counts solver calls and backtracking. Reaching a return after two bags
requires fuel 57 even if every placement is the first choice. This run did
not reach its eight-bag placement cap. Closure remained unresolved.

The search now offers a placement beam with default width four. It limits the
player's choices at each revealed turn and keeps all legal draw obligations.
A separate short circuit skips later draw checks once one has failed. At fuel
64 on four threads, the new width-four search took 2.12 seconds in both paired
runs, versus 6.29 and 6.15 seconds with the same short circuit at width zero.
Width two reached fuel 100 in 1.03 seconds. All ended UNKNOWN. The beam
search has yet to produce a closed return family.

The next pass dispatched all seven opening-piece lanes together and skipped
exactly redundant height and move generation work. At width four and fuel 72
on eight threads, the previous build took 8.89–8.92 seconds and the updated
build took 2.69–2.84 seconds. At fuel 80, one comparison took 28.91 versus
11.24 seconds. Both workloads returned UNKNOWN. The new defaults use up to
eight available native threads. The parallel checkpoint and pruning
equivalence laws passed the ordinary Bend checks.

Lane profiling identified T as the most expensive opening at fuel 72,
width four. Splitting its batch at eight threads or more and eliminating
duplicate scans for rejected successors reduced the next fuel-80 pilot
from 11.77 to 8.30 seconds. Bend checks that this schedule returns the same
ordered lane result and the same count as serial execution. The exact
per-lane cache prototype had low reuse and was slower at every tested
capacity, so it stayed outside the runner.

Opt-in renewal diagnostics now report complete recursive work, placement
filtering, depth-specific failure reasons, sampled wider-beam outcomes and
outstanding root and draw obligations. Lane snapshots include local remaining
fuel and distinguish direct return hits from completed placement continuations.
Isolated lane profiles capture wall and CPU time. The fast search executable
retains its original code. At fuel 72,
width four and eight threads, the diagnostic executable returned the same
UNKNOWN in 10.46 seconds, between fast controls at 2.74 and 2.00 seconds.
The generator equivalence proof and the finite diagnostic comparisons passed.

The fair opening scheduler now runs the ranked placements as resumable jobs
within each first-draw lane. The ordinary Bend checks passed the fuel
partition, initial worker state and ordered publication laws. A matched
60-second pilot reached all 28 opening jobs at width four. Neither schedule
solved any of the seven opening draws. The longer eight-bag fair run spent
about 99.7% of its expansions in the last bag and left all opening draws
unresolved. The follow-up uses the fair schedule at width four with a five-bag
cap. A return at the fifth exhausted-bag boundary is eligible. If it fails,
the branch stops at 35 placements. Each accepted root is checked against that
same cap.
See [the trial results](REFERENCE.md#search-trials).

In the five-bag width-four trials, late occupied-row ranking raised the
rate of direct target hits. Combining it with exact terminal probing and
skipping unavailable draws raised the measured rate from about 1.77 to
6.79 hits per second. The empty root still had zero solved opening draws.

The follow-up retained a direct fixed-column cell count, a six-placement
scoring window, and a tighter final-piece cell budget. Repeat trials reached
9.95–9.99 hits per second and left all seven opening draws unresolved.

The ordinary Bend suite checks twenty-nine entries and two negative controls. The
public index links 409 laws to their proof bodies across 42 subjects. The
original monolithic proof entry exceeded its 10-second CPU cap during the value
work. Splitting strategy and bounded-search laws preserved all 241 existing
statements and proof bodies and kept each check within the original caps.
The check closure includes all pure Bend files. The value check also rejected
two scratch mutations, replacing the minimum over draws with a maximum and
accepting initial entry unconditionally. The independent kernel
requires Lean 4.34.0, which is unavailable on this host. The Rust
correspondence remains open.
